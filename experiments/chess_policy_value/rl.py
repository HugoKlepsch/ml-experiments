"""Actor-critic self-play: the policy head learns from how its own games end, with no search.

    python -m chess_policy_value.rl runs/2026-11-10x128/model-00601.7M.pt --openings data/2026-11 \\
        --run runs/rl/2026-11-10x128-ac --games 2000000

selfplay.py improves the policy through search: the policy learns what a
400-node search found at every position. Here the network plays with no search,
one network call per move, so a game costs about 1/400 as much, but all a game
teaches is how it ended. This is policy-gradient reinforcement learning (the
family of AlphaGo's RL policy network), with the value head as the critic.
Each iteration:

1. The learner (the network being trained) plays --games-per-iter games against
   one opponent drawn at random from the pool: the starting network, the last
   --pool-size snapshots of the learner (one every --snapshot-every
   iterations), or the learner itself. The learner has White in half the games.
   Each game starts from the position after 8 half-moves of a human training
   game. Every move is sampled from the policy over the legal moves, at
   temperature 1, because the games must come from the policy being trained. The
   opponent plays the same way.

2. Every position where the learner had more than one legal move gets an
   advantage: how much better the game went than the value head expected. With
   the value head's forecast v (win minus loss, for the side to move) at the
   learner's successive positions and the result z (+1, 0 or -1), each move's
   step is the next forecast minus this one (z minus v after the last move).
   The advantage sums the steps from that move on, weighted 1, λ, λ², ... (GAE,
   generalized advantage estimation, with no discount). With --gae-lambda 1 it
   is z - v; with 0, only the change right after the move. The iteration's
   mean advantage is then subtracted (--no-center-advantages keeps it). A value
   head that misjudges these games would otherwise raise or lower every sampled
   move together. Subtracting a constant doesn't change the expected gradient,
   only its noise.

3. A PPO update: --epochs passes over those positions in minibatches of
   --batch. The policy loss raises the probability of moves with a positive
   advantage and lowers the others'. The ratio of a move's new probability to
   its probability when it was played is clipped to 1 ± --clip, so a few passes
   can't move the policy far from the one that played. The value head learns
   the result by cross-entropy, as in train.py. --kl-coef > 0 adds a penalty
   for drifting from the starting network's policy (the anchor RLHF uses).

The network stays in eval mode while it learns: batch norm keeps the starting
network's statistics, so the policy being trained is exactly the policy that
played the games.

Every --checkpoint-every games, rl.py writes model-NNNNNNNg.pt (the number of
games played) for match.py --watch to put on the Stockfish ladder. It also
plays the starting network: both sides play their top move, from
--duel-games/2 held-out openings, each opening once with each colour. The
result goes to duels.jsonl, a quick progress check while the ladder catches up.
rl.jsonl gets a line every iteration. last.pt keeps the optimizer, counters and
pool (saved with each snapshot), so --resume carries on, and done.json marks
the end.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .duel import elo_difference
from .encoding import DRAW, LOSS, WIN, encode_board_into, encode_move
from .match import game_end
from .match import sample_openings as heldout_openings
from .model import ChessNet, count_parameters, load_model, save_model
from .selfplay import sample_openings

ROW_FIELDS = ("squares", "meta", "rule50", "legal", "action", "logp", "value", "ply")


def legal_log_probs(policy_logits: torch.Tensor, legal: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Log-probabilities over each position's legal moves (indices `legal`, the first `counts` of each row).

    (B, NUM_MOVES), (B, W) int64, (B,) -> (B, W), with -inf in the padding.
    """
    logits = policy_logits.gather(1, legal)
    mask = torch.arange(legal.shape[1], device=legal.device)[None] < counts[:, None]
    return logits.masked_fill(~mask, float("-inf")).log_softmax(1)


@dataclass
class Choices:
    squares: np.ndarray  # (B, 64) uint8
    meta: np.ndarray  # (B,) uint8
    rule50: np.ndarray  # (B,) uint8
    legal: np.ndarray  # (B, W) int64, padded with 0
    counts: np.ndarray  # (B,) legal moves per position
    choice: np.ndarray  # (B,) the chosen move's position in the legal list
    logp: np.ndarray  # (B,) its log-probability
    value: np.ndarray  # (B,) the value head's win minus loss, for the side to move


@torch.no_grad()
def choose_moves(model, boards: list[chess.Board], legal_moves: list[list[chess.Move]], device,
                 generator: torch.Generator | None = None) -> Choices:
    """One network call for all `boards`: sample a move for each from the policy, or with no generator take its top move."""
    n = len(boards)
    squares = np.zeros((n, 64), np.uint8)
    meta = np.zeros(n, np.uint8)
    rule50 = np.zeros(n, np.uint8)
    counts = np.array([len(m) for m in legal_moves], np.int64)
    legal = np.zeros((n, int(counts.max())), np.int64)
    for i, (board, moves) in enumerate(zip(boards, legal_moves)):
        meta[i], rule50[i] = encode_board_into(board, squares[i])
        black = board.turn == chess.BLACK
        legal[i, : len(moves)] = [encode_move(m, black) for m in moves]

    def tensor(a):
        return torch.from_numpy(a).to(device)

    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        policy_logits, value_logits = model(tensor(squares), tensor(meta), tensor(rule50))
    logp = legal_log_probs(policy_logits.float(), tensor(legal), tensor(counts))
    if generator is None:
        choice = logp.argmax(1)
    else:
        choice = torch.multinomial(logp.exp(), 1, generator=generator)[:, 0]
    wdl = value_logits.float().softmax(1)
    return Choices(squares, meta, rule50, legal, counts, choice.cpu().numpy(),
                   logp.gather(1, choice[:, None])[:, 0].cpu().numpy(), (wdl[:, WIN] - wdl[:, LOSS]).cpu().numpy())


class Game:
    def __init__(self, fen: str, learner_white: bool):
        self.start_fen = fen
        self.board = chess.Board(fen)
        self.learner_white = learner_white
        self.plies = 0
        self.rows = {chess.WHITE: [], chess.BLACK: []}  # kept positions of each side, in order
        self.winner = self.ending = None

    def finish(self, end) -> None:
        self.winner, self.ending = end if end is not None else (None, "move limit")

    def z(self, color: bool) -> float:
        """The result for `color`: +1 won, 0 drawn, -1 lost."""
        return 0.0 if self.winner is None else (1.0 if self.winner == color else -1.0)

    def learner_score(self) -> float:
        return (self.z(self.learner_white) + 1) / 2


def play_games(learner, opponent, starts: list[tuple[str, bool]], device, max_plies: int,
               generator: torch.Generator | None = None, keep: bool = True) -> list[Game]:
    """Play every (start FEN, learner has White) to its end, all at once; return the games.

    `opponent` None means the learner plays itself, and both sides' positions
    are kept. Otherwise only the learner's are. With no generator both sides
    play their top move instead of sampling. A position with one legal move is
    played without the network and not kept.
    """
    games = [Game(fen, white) for fen, white in starts]
    active = games
    while True:
        still = []
        for game in active:
            end = game_end(game.board)
            if end is None and game.plies < max_plies:
                still.append(game)
            else:
                game.finish(end)
        active = still
        if not active:
            return games

        groups: dict[bool, list] = {True: [], False: []}  # learner to move?
        for game in active:
            moves = list(game.board.legal_moves)
            if len(moves) == 1:
                game.board.push(moves[0])
                game.plies += 1
                continue
            learner_turn = opponent is None or (game.board.turn == chess.WHITE) == game.learner_white
            groups[learner_turn].append((game, moves))
        for learner_turn, group in groups.items():
            if not group:
                continue
            c = choose_moves(learner if learner_turn else opponent, [g.board for g, _ in group],
                             [m for _, m in group], device, generator)
            for i, (game, moves) in enumerate(group):
                board = game.board
                if keep and learner_turn:
                    game.rows[board.turn].append((c.squares[i], c.meta[i], c.rule50[i], c.legal[i, : c.counts[i]],
                                                  int(c.choice[i]), float(c.logp[i]), float(c.value[i]), board.ply()))
                board.push(moves[c.choice[i]])
                game.plies += 1


def gae(values: np.ndarray, z: float, lam: float) -> np.ndarray:
    """Advantages over one side's successive positions, from the value head's forecasts there and the result."""
    steps = np.append(values[1:], z) - values
    out = np.zeros(len(values), np.float32)
    total = 0.0
    for k in range(len(values) - 1, -1, -1):
        total = steps[k] + lam * total
        out[k] = total
    return out


def collect(games: list[Game], lam: float) -> dict[str, np.ndarray]:
    """The kept positions of `games` as training arrays, with advantages and results."""
    rows, advantages, results = [], [], []
    for game in games:
        for color, side in game.rows.items():
            if not side:
                continue
            z = game.z(color)
            advantages.append(gae(np.array([r[6] for r in side], np.float32), z, lam))
            results.append(np.full(len(side), WIN if z > 0 else DRAW if z == 0 else LOSS, np.int64))
            rows.extend(side)
    n = len(rows)
    counts = np.array([len(r[3]) for r in rows], np.int64)
    legal = np.zeros((n, int(counts.max()) if n else 1), np.int16)
    for i, r in enumerate(rows):
        legal[i, : counts[i]] = r[3]
    return {
        "squares": np.stack([r[0] for r in rows]) if n else np.zeros((0, 64), np.uint8),
        "meta": np.array([r[1] for r in rows], np.uint8),
        "rule50": np.array([r[2] for r in rows], np.uint8),
        "legal": legal,
        "counts": counts,
        "action": np.array([r[4] for r in rows], np.int64),
        "logp": np.array([r[5] for r in rows], np.float32),
        "value": np.array([r[6] for r in rows], np.float32),
        "ply": np.array([r[7] for r in rows], np.int64),
        "advantage": np.concatenate(advantages) if n else np.zeros(0, np.float32),
        "result": np.concatenate(results) if n else np.zeros(0, np.int64),
    }


@dataclass
class UpdateSettings:
    epochs: int = 2
    batch: int = 2048
    clip: float = 0.2
    value_weight: float = 1.0
    kl_coef: float = 0.0


def update(model, start_model, optimizer, scaler, arrays: dict[str, np.ndarray], settings: UpdateSettings, device,
           rng: np.random.Generator) -> dict:
    """PPO passes over one iteration's positions; returns averages over its minibatches."""
    model.eval()  # frozen batch-norm statistics: the trained policy is the one that played
    amp = device.type == "cuda"
    n = len(arrays["action"])
    keys = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "kl_to_start")
    sums = dict.fromkeys(keys, 0.0)
    steps = 0
    for _ in range(settings.epochs):
        order = rng.permutation(n)
        for start in range(0, n, settings.batch):
            idx = order[start : start + settings.batch]
            width = int(arrays["counts"][idx].max())
            b = {k: torch.from_numpy(arrays[k][idx]).to(device) for k in
                 ("squares", "meta", "rule50", "counts", "action", "logp", "advantage", "result")}
            legal = torch.from_numpy(arrays["legal"][idx, :width].astype(np.int64)).to(device)
            mask = torch.arange(width, device=device)[None] < b["counts"][:, None]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                policy_logits, value_logits = model(b["squares"], b["meta"], b["rule50"])
                with torch.no_grad():
                    start_logits, _ = start_model(b["squares"], b["meta"], b["rule50"])
            logp_all = legal_log_probs(policy_logits.float(), legal, b["counts"])
            logp = logp_all.gather(1, b["action"][:, None])[:, 0]
            log_ratio = logp - b["logp"]
            ratio = log_ratio.exp()
            adv = b["advantage"]
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - settings.clip, 1 + settings.clip) * adv).mean()
            value_loss = F.cross_entropy(value_logits.float(), b["result"])
            probs = logp_all.exp()
            safe_logp = logp_all.masked_fill(~mask, 0.0)
            entropy = -(probs * safe_logp).sum(1).mean()
            start_logp = legal_log_probs(start_logits.float(), legal, b["counts"]).masked_fill(~mask, 0.0)
            kl_to_start = (probs * (safe_logp - start_logp)).sum(1).mean()
            loss = policy_loss + settings.value_weight * value_loss + settings.kl_coef * kl_to_start

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                stats = {
                    "policy_loss": policy_loss, "value_loss": value_loss, "entropy": entropy,
                    "approx_kl": ((ratio - 1) - log_ratio).mean(),  # KL(old || new), the low-variance estimator
                    "clip_fraction": ((ratio - 1).abs() > settings.clip).float().mean(),
                    "kl_to_start": kl_to_start,
                }
            for k, v in stats.items():
                sums[k] += float(v.detach())
            steps += 1
    return {k: round(v / max(steps, 1), 5) for k, v in sums.items()} | {"steps": steps}


def duel(model, start_model, openings: list[str], device, max_plies: int) -> dict:
    """Both networks play their top move from each opening, once with each colour; the score is `model`'s."""
    starts = [(fen, white) for fen in openings for white in (True, False)]
    games = play_games(model, start_model, starts, device, max_plies, generator=None, keep=False)
    scores = [g.learner_score() for g in games]
    elo, half_width = elo_difference(scores)
    return {"games": len(scores), "wins": scores.count(1.0), "draws": scores.count(0.5), "losses": scores.count(0.0),
            "score": round(float(np.mean(scores)), 4), "elo": round(elo, 1), "elo_95": round(half_width, 1),
            "mean_plies": round(float(np.mean([g.plies for g in games])), 1)}


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def cpu_state(model) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="the checkpoint to start from")
    p.add_argument("--openings", type=Path, nargs="+", required=True, help="preprocessed directories")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--games", type=int, default=1_000_000, help="games to play in all")
    p.add_argument("--games-per-iter", type=int, default=256)
    p.add_argument("--max-plies", type=int, default=400, help="half-moves before a game is called a draw")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=2, help="passes over each iteration's positions")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--center-advantages", action=argparse.BooleanOptionalAction, default=True,
                   help="subtract each iteration's mean advantage")
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--kl-coef", type=float, default=0.0, help="penalty on KL(learner || starting network)")
    p.add_argument("--pool-size", type=int, default=20, help="snapshots kept as opponents, besides the start")
    p.add_argument("--snapshot-every", type=int, default=25, help="iterations between pool snapshots")
    p.add_argument("--checkpoint-every", type=int, default=50_000, help="games between model files and duels")
    p.add_argument("--duel-games", type=int, default=512)
    p.add_argument("--opening-count", type=int, default=50_000, help="training openings to draw games from")
    p.add_argument("--opening-shards", type=int, default=8, help="training shards the openings come from")
    p.add_argument("--log-every", type=int, default=10, help="iterations between printed lines")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="carry on from <run>/last.pt")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    args.run.mkdir(parents=True, exist_ok=True)
    (args.run / "pool").mkdir(exist_ok=True)
    last_path = args.run / "last.pt"
    if last_path.exists() and not args.resume:
        raise SystemExit(f"{args.run} already has a run in it; pass --resume or pick another --run")

    start_model, _ = load_model(args.model, device)
    learner, _ = load_model(args.model, device)
    opponent = ChessNet(**start_model.config).to(device).eval()
    optimizer = torch.optim.AdamW(learner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    settings = UpdateSettings(args.epochs, args.batch, args.clip, args.value_weight, args.kl_coef)
    iteration = games = positions = 0
    pool: dict[int, dict] = {}  # iteration -> weights on the CPU
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        learner.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        iteration, games, positions = state["iteration"], state["games"], state["positions"]
        for it in state["pool"]:
            pool[it] = torch.load(args.run / "pool" / f"snap-{it:06d}.pt", map_location="cpu", weights_only=True)["state_dict"]
        print(f"resuming at iteration {iteration:,} ({games:,} games), pool {sorted(pool)}", flush=True)

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config |= {"openings": [str(d) for d in args.openings], "network": start_model.config,
               "parameters": count_parameters(start_model),
               "device_name": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
               "torch": torch.__version__}
    (args.run / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    train_openings = sample_openings(args.openings, args.opening_count, seed=args.seed, shards=args.opening_shards)
    duel_openings = heldout_openings(args.openings, args.duel_games // 2, seed=args.seed) if args.duel_games else []

    def checkpoint():
        name = f"model-{games:07d}g.pt"
        save_model(learner, args.run / name, games=games, positions=positions, iteration=iteration)
        if duel_openings and games:
            t = time.monotonic()
            result = duel(learner, start_model, duel_openings, device, args.max_plies)
            append_jsonl(args.run / "duels.jsonl", {"model": name, "games_played": games, **result,
                                                    "seconds": round(time.monotonic() - t, 1)})
            print(f"duel {name} vs start: {result['wins']}-{result['draws']}-{result['losses']},"
                  f" score {result['score']:.3f}, {result['elo']:+.0f} ± {result['elo_95']:.0f}", flush=True)

    def save_last():
        save_model(learner, last_path, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                   iteration=iteration, games=games, positions=positions, pool=sorted(pool))

    if games == 0:
        checkpoint()  # the starting network, so the ladder rates it under the same conditions
    next_checkpoint = (games // args.checkpoint_every + 1) * args.checkpoint_every
    window = {"games": 0, "positions": 0, "play": 0.0, "train": 0.0, "start": time.monotonic()}
    while games < args.games:
        rng = np.random.default_rng([args.seed, iteration])
        generator = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + iteration)
        options = ["start", *sorted(pool), "self"]
        pick = options[rng.integers(len(options))]
        if pick == "start":
            opp = start_model
        elif pick == "self":
            opp = None
        else:
            opponent.load_state_dict(pool[pick])
            opp = opponent
        starts = [(train_openings[rng.integers(len(train_openings))], i % 2 == 0) for i in range(args.games_per_iter)]

        t0 = time.monotonic()
        played = play_games(learner, opp, starts, device, args.max_plies, generator)
        t1 = time.monotonic()
        arrays = collect(played, args.gae_lambda)
        raw_mean, raw_std = float(arrays["advantage"].mean()), float(arrays["advantage"].std())
        if args.center_advantages:
            arrays["advantage"] -= raw_mean
        stats = update(learner, start_model, optimizer, scaler, arrays, settings, device, rng)
        t2 = time.monotonic()

        iteration += 1
        games += len(played)
        positions += len(arrays["action"])
        endings: dict[str, int] = {}
        for g in played:
            endings[g.ending] = endings.get(g.ending, 0) + 1
        record = {
            "iteration": iteration, "games": games, "positions": positions,
            "opponent": pick if isinstance(pick, str) else f"snap-{pick:06d}",
            "score": None if opp is None else round(float(np.mean([g.learner_score() for g in played])), 4),
            "draws": round(sum(g.winner is None for g in played) / len(played), 4),
            "mean_plies": round(float(np.mean([g.plies for g in played])), 1), "endings": endings,
            "kept": len(arrays["action"]),
            "advantage_mean": round(raw_mean, 4),  # before centering
            "advantage_std": round(raw_std, 4),
            **stats, "seconds_play": round(t1 - t0, 2), "seconds_train": round(t2 - t1, 2),
        }
        append_jsonl(args.run / "rl.jsonl", record)
        window["games"] += len(played)
        window["positions"] += len(arrays["action"])
        window["play"] += t1 - t0
        window["train"] += t2 - t1
        if iteration % args.log_every == 0:
            elapsed = time.monotonic() - window["start"]
            score = "-" if record["score"] is None else f"{record['score']:.3f}"
            print(f"iter {iteration:,}  games {games:,}  vs {record['opponent']}: score {score}"
                  f"  draws {record['draws']:.2f}  plies {record['mean_plies']:.0f}  entropy {stats['entropy']:.3f}"
                  f"  kl_old {stats['approx_kl']:.4f}  clip {stats['clip_fraction']:.3f}"
                  f"  kl_start {stats['kl_to_start']:.3f}  value {stats['value_loss']:.3f}"
                  f"  |  {window['games'] / elapsed * 3600:,.0f} games/h,"
                  f" play {window['play'] / elapsed:.0%} train {window['train'] / elapsed:.0%}", flush=True)
            window = {"games": 0, "positions": 0, "play": 0.0, "train": 0.0, "start": time.monotonic()}

        if iteration % args.snapshot_every == 0:
            pool[iteration] = cpu_state(learner)
            save_model(learner, args.run / "pool" / f"snap-{iteration:06d}.pt", iteration=iteration, games=games)
            while len(pool) > args.pool_size:
                oldest = min(pool)
                del pool[oldest]
                (args.run / "pool" / f"snap-{oldest:06d}.pt").unlink(missing_ok=True)
            save_last()
        if games >= next_checkpoint or games >= args.games:
            next_checkpoint = (games // args.checkpoint_every + 1) * args.checkpoint_every
            checkpoint()

    save_last()
    (args.run / "done.json").write_text(json.dumps({"iteration": iteration, "games": games, "positions": positions}))
    print("done", json.dumps({"iteration": iteration, "games": games, "positions": positions}), flush=True)


if __name__ == "__main__":
    main()
