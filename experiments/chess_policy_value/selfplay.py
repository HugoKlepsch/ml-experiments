"""Self-play: the network plays itself with search, and learns from those games.

    python -m chess_policy_value.selfplay play runs/2026-11-10x128/model-00601.7M.pt \\
        --openings data/2026-11 --out data/2026-11-10x128-sp400/games-01 --games 12000 --nodes 400
    python -m chess_policy_value.selfplay score runs/2026-11-10x128-sp400/gen-01/model-00002.5M.pt \\
        --data data/2026-11-10x128-re400 --log runs/2026-11-10x128-sp400/human-eval.jsonl

This is the loop AlphaZero runs, started from our network trained on human
games instead of from random weights. In each game both sides are the same
network searching --nodes positions per move (the bot's PUCT search). Every
position it searched is kept with what the search found, as reanalyse.py keeps
it for human games:

    target_moves, target_shares, search_value   as in reanalyse.py
    move     the move played
    result   how this game ended, for the side to move (WIN, DRAW, LOSS)

so the output serves as train.py --data with --target search: the policy learns
the search's visit shares and the value head learns who won the network's own
games, not a human's. Fine-tuning on that and playing again with the new
network is one generation; selfplay_run.sh runs several.

Every game starts from a position after 8 half-moves of a human training game
(--openings), so games differ from the first move. For --sample-plies more
half-moves the move is drawn at random in proportion to the search's visits,
and at every searched position the root's priors are mixed with Dirichlet
noise; both are AlphaZero's ways of keeping self-play from repeating itself.
After that the side to move plays the search's choice, as the bot does. A
position with one legal move is played without a search and not kept. A game
still going after --max-plies half-moves is scored as a draw.

Each worker process plays --width games at once and searches all their current
positions in one batched call (reanalyse.search_many). Games are handed out in
chunks of --chunk; each chunk writes train-NNNNN.npz and test-NNNNN.npz (every
--test-every-th game is held out) and appends its games to games.jsonl and
games.pgn. Chunks already written are skipped, so running it again resumes.

score evaluates checkpoints on held-out positions as train.py does, for
instance on reanalyse.py's human games: move match against the human, agreement
with the first network's search, and the value head against human results.
"""

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from .data import load_shards, shard_paths
from .encoding import decode_board, encode_board, encode_move, result_for_mover
from .match import game_end
from .model import load_model
from .preprocess import FIELDS
from .reanalyse import TARGET_FIELDS, load_network, search_choice, search_many, targets

SHARD_FIELDS = {**FIELDS, **TARGET_FIELDS}


def sample_openings(data_dirs, count: int, ply: int = 8, seed: int = 0, shards: int = 4) -> list[str]:
    """`count` positions after `ply` half-moves of human training games, as FENs.

    Drawn from the distinct positions in the first `shards` training shards,
    repeating some only if there are fewer than `count`. The ladder and duels
    take their openings from held-out games instead.
    """
    fens = set()
    for path in shard_paths(data_dirs, "train")[:shards]:
        with np.load(path) as z:
            rows = np.flatnonzero(z["ply"] == ply)
            squares, meta, rule50 = z["squares"][rows], z["meta"][rows], z["rule50"][rows]
        fens.update(decode_board(squares[i], int(meta[i]), int(rule50[i]), ply).fen() for i in range(len(rows)))
    if not fens:
        raise SystemExit(f"no positions at ply {ply} in the training shards of {data_dirs}")
    fens = sorted(fens)
    rng = np.random.default_rng(seed)
    return [fens[i] for i in rng.choice(len(fens), count, replace=count > len(fens))]


class _Game:
    def __init__(self, game_id: int, fen: str):
        self.id = game_id
        self.start_fen = fen
        self.board = chess.Board(fen)
        self.plies = 0  # half-moves played here, after the opening
        self.rows: list[dict] = []  # one per searched position; the result is added when the game ends


def _pgn_result(winner) -> str:
    return {True: "1-0", False: "0-1", None: "1/2-1/2"}[winner]


def play_games(network, games: list[tuple[int, str]], settings: dict, rng: np.random.Generator) -> list[_Game]:
    """Play every (game id, start FEN) to its end, `width` at a time; return the finished games.

    settings: max_nodes, c_puct, batch, width, noise (alpha, fraction) or None,
    sample_plies, max_plies.
    """
    queue = iter(games)
    active: list[_Game] = []
    finished: list[_Game] = []
    search_settings = {k: settings[k] for k in ("max_nodes", "c_puct", "batch")}
    while True:
        while len(active) < settings["width"]:
            nxt = next(queue, None)
            if nxt is None:
                break
            active.append(_Game(*nxt))
        if not active:
            return finished

        to_search = []
        for game in list(active):
            end = game_end(game.board)
            if end is not None or game.plies >= settings["max_plies"]:
                winner, ending = end if end is not None else (None, "move limit")
                game.result, game.ending = _pgn_result(winner), ending
                for row in game.rows:
                    row["result"] = result_for_mover(game.result, row.pop("black"))
                active.remove(game)
                finished.append(game)
                continue
            moves = list(game.board.legal_moves)
            if len(moves) == 1:  # forced: nothing to search or learn
                game.board.push(moves[0])
                game.plies += 1
            else:
                to_search.append(game)
        if not to_search:
            continue

        results = search_many(network, [g.board for g in to_search], width=len(to_search),
                              noise=settings["noise"], rng=rng, **search_settings)
        for game, (root, tree) in zip(to_search, results):
            board = game.board
            black = board.turn == chess.BLACK
            if game.plies < settings["sample_plies"]:
                i = int(rng.choice(len(tree.visits), p=tree.visits / tree.visits.sum()))
            else:
                i = search_choice(tree)
            squares, meta, rule50 = encode_board(board)
            target_moves, target_shares, search_value = targets(root.moves, tree, black)
            game.rows.append({
                "squares": squares, "meta": meta, "rule50": rule50, "move": encode_move(root.moves[i], black),
                "ply": board.ply(), "elo": 0, "game": game.id, "black": black, "target_moves": target_moves,
                "target_shares": target_shares, "search_value": search_value, "nodes": tree.nodes,
            })
            board.push(root.moves[i])
            game.plies += 1


def _arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    out = {k: np.zeros((len(rows), *shape), dtype=dtype) for k, (dtype, shape) in SHARD_FIELDS.items()}
    for j, row in enumerate(rows):
        for k in SHARD_FIELDS:
            out[k][j] = row[k]
    return out


def _save(path: Path, arrays: dict[str, np.ndarray]) -> None:
    partial = path.with_name(f"partial-{path.name}")  # not matched by shard_paths()'s <split>-*.npz
    with open(partial, "wb") as f:
        np.savez(f, **arrays)
    os.replace(partial, path)


def game_pgn(game: _Game, label: str) -> str:
    board = chess.Board(game.start_fen)
    for move in game.board.move_stack:
        board.push(move)
    pgn = chess.pgn.Game.from_board(board)
    pgn.headers["Event"] = f"self-play, {label}"
    pgn.headers["White"] = pgn.headers["Black"] = label
    pgn.headers["Round"] = str(game.id)
    pgn.headers["Result"] = game.result
    pgn.headers["Termination"] = game.ending
    return str(pgn) + "\n\n"


# play: one network per worker process, loaded once.
_network = None
_settings: dict = {}


def _start_worker(model_path: str, device: str, settings: dict) -> None:
    global _network, _settings
    torch.set_num_threads(1)
    _network = load_network(model_path, device)
    _settings = settings


def play_chunk(task) -> dict:
    """Play one chunk of games and write its train and test shards; return its games and counts."""
    index, games, out, test_every, seed, label = task
    start = time.monotonic()
    finished = play_games(_network, games, _settings, np.random.default_rng(seed))
    out = Path(out)
    rows = {"train": [], "test": []}
    for game in finished:
        rows["test" if game.id % test_every == 0 else "train"].extend(game.rows)
    nodes = sum(row["nodes"] for game in finished for row in game.rows)
    _save(out / f"test-{index:05d}.npz", _arrays(rows["test"]))
    _save(out / f"train-{index:05d}.npz", _arrays(rows["train"]))  # written last: marks the chunk done
    records = [{"game": g.id, "start": g.start_fen, "moves": [m.uci() for m in g.board.move_stack],
                "result": g.result, "ending": g.ending, "plies": g.plies, "kept": len(g.rows)} for g in finished]
    return {"chunk": index, "games": records, "pgn": "".join(game_pgn(g, label) for g in finished),
            "positions": sum(len(r) for r in rows.values()), "nodes": nodes, "seconds": time.monotonic() - start}


def play(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"max_nodes": args.nodes, "c_puct": args.c_puct, "batch": args.batch, "width": args.width,
                "noise": None if args.noise_fraction == 0 else (args.noise_alpha, args.noise_fraction),
                "sample_plies": args.sample_plies, "max_plies": args.max_plies}
    config = {"model": str(args.model), "openings": [str(d) for d in args.openings], "games": args.games,
              "chunk": args.chunk, "test_every": args.test_every, "workers": args.workers, "device": args.device,
              "seed": args.seed, **settings}
    config_path = args.out / "config.json"
    if config_path.exists():
        before = json.loads(config_path.read_text())
        fixed = ("model", "games", "chunk", "test_every", "seed", "max_nodes", "c_puct", "batch", "noise",
                 "sample_plies", "max_plies")
        changed = {k for k in fixed if before.get(k) != json.loads(json.dumps(config[k]))}
        if changed:
            raise SystemExit(f"{args.out} was started with different {', '.join(sorted(changed))}; use another --out")
    config_path.write_text(json.dumps(config, indent=2))

    openings = sample_openings(args.openings, args.games, seed=args.seed)
    label = f"{args.model.parent.name}/{args.model.name}"
    numbered = list(enumerate(openings))
    chunks = [numbered[i : i + args.chunk] for i in range(0, args.games, args.chunk)]
    tasks = [(index, games, str(args.out), args.test_every, [args.seed, index], label)
             for index, games in enumerate(chunks) if not (args.out / f"train-{index:05d}.npz").exists()]
    print(json.dumps(config), f"\n{len(tasks)} of {len(chunks)} chunks to play", flush=True)

    start = time.monotonic()
    games = positions = nodes = 0
    results, endings, plies = Counter(), Counter(), []
    with ProcessPoolExecutor(max(1, min(args.workers, len(tasks))), initializer=_start_worker,
                             initargs=(str(args.model), args.device, settings)) as pool:
        futures = [pool.submit(play_chunk, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            chunk = future.result()
            with open(args.out / "games.jsonl", "a") as f:
                f.writelines(json.dumps(record) + "\n" for record in chunk["games"])
            with open(args.out / "games.pgn", "a") as f:
                f.write(chunk["pgn"])
            games += len(chunk["games"])
            positions += chunk["positions"]
            nodes += chunk["nodes"]
            elapsed = time.monotonic() - start
            left = (len(tasks) - done) / done * elapsed
            print(f"chunk {chunk['chunk']}: {len(chunk['games'])} games, {chunk['positions']:,} positions in"
                  f" {chunk['seconds']:,.0f} s  |  {done}/{len(tasks)} chunks, {games:,} games,"
                  f" {positions / elapsed:,.1f} positions/s, {nodes / elapsed:,.0f} nodes/s,"
                  f" about {left / 3600:.1f} h left", flush=True)

    # The summary covers every game in --out, including chunks played before a restart.
    with open(args.out / "games.jsonl") as f:
        records = [json.loads(line) for line in f]
    for record in records:
        results[record["result"]] += 1
        endings[record["ending"]] += 1
        plies.append(record["plies"])
    summary = {**config, "games_played": len(records), "positions": sum(r["kept"] for r in records),
               "white_wins": results["1-0"], "draws": results["1/2-1/2"], "black_wins": results["0-1"],
               "endings": dict(endings.most_common()), "mean_plies": round(float(np.mean(plies)), 1),
               "seconds_this_session": round(time.monotonic() - start, 1)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("done", json.dumps(summary))


def score(args) -> None:
    from .train import Trainer  # train.py imports little, but keep play's workers lean

    test = load_shards(shard_paths(args.data, "test"))
    if len(test["move"]) > args.positions:
        keep = np.linspace(0, len(test["move"]) - 1, args.positions).astype(np.int64)
        test = {k: v[keep] for k, v in test.items()}
    device = torch.device(args.device)
    for path in args.models:
        model, _ = load_model(path, "cpu")
        metrics = Trainer(model, device).evaluate(test)
        record = {"model": str(path), "data": [str(d) for d in args.data], **metrics}
        log = args.log or path.parent / "scores.jsonl"
        with open(log, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k != "by_move_number"}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    play_p = sub.add_parser("play", help="play games and write them as training shards")
    play_p.add_argument("model", type=Path, help="the checkpoint that plays both sides")
    play_p.add_argument("--openings", type=Path, nargs="+", required=True, help="preprocessed directories")
    play_p.add_argument("--out", type=Path, required=True)
    play_p.add_argument("--games", type=int, default=12_000)
    play_p.add_argument("--nodes", type=int, default=400, help="positions each move's search evaluates")
    play_p.add_argument("--c-puct", type=float, default=2.0)
    play_p.add_argument("--batch", type=int, default=8, help="positions each tree adds to a batch per round")
    play_p.add_argument("--width", type=int, default=64, help="games each worker plays at once")
    play_p.add_argument("--noise-alpha", type=float, default=0.3, help="Dirichlet alpha (AlphaZero's for chess)")
    play_p.add_argument("--noise-fraction", type=float, default=0.25, help="0 for no root noise")
    play_p.add_argument("--sample-plies", type=int, default=20, help="half-moves drawn from the visit shares")
    play_p.add_argument("--max-plies", type=int, default=400, help="half-moves before a game is called a draw")
    play_p.add_argument("--chunk", type=int, default=256, help="games per pair of shards")
    play_p.add_argument("--test-every", type=int, default=20, help="hold out every n-th game")
    play_p.add_argument("--workers", type=int, default=8, help="processes, each with its own copy of the network")
    play_p.add_argument("--device", default=device)
    play_p.add_argument("--seed", type=int, default=0)

    score_p = sub.add_parser("score", help="evaluate checkpoints on held-out positions, as train.py does")
    score_p.add_argument("models", type=Path, nargs="+")
    score_p.add_argument("--data", type=Path, nargs="+", required=True, help="directories with test shards")
    score_p.add_argument("--positions", type=int, default=1_000_000, help="at most this many, evenly spread")
    score_p.add_argument("--log", type=Path, help="default: scores.jsonl next to each model")
    score_p.add_argument("--device", default=device)

    args = p.parse_args()
    {"play": play, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
