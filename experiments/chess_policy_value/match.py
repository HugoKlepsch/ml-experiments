"""Play the network against Stockfish at fixed strengths and estimate its rating.

    python -m chess_policy_value.match runs/nov-10x128/model-000100M.pt --openings data/2026-11
    python -m chess_policy_value.match --watch runs/nov-10x128 --openings data/2026-11

The network plays its policy head's most likely legal move, with no search at
all. With --avoid-draws, when it is ahead by two pawns' worth of material or
more, it skips moves that stalemate, repeat an earlier position or otherwise
let the game be drawn, and plays its most likely move that doesn't (see
PolicyPlayer). Stockfish plays with UCI_LimitStrength at each of the --elos levels. Every
opening (the position after four moves of a held-out game) is played twice, once
with each colour, and the same openings are used for every checkpoint so that
checkpoints are compared on equal terms.

Results are appended to matches.jsonl next to the model (or the file --log
names), with a rating estimate: the rating that best explains the scores
against all levels at once (the maximum-likelihood fit of the Elo formula).
With --pgn every game is saved too, in a file of the same name ending in .pgn.

Read that number as a yardstick for comparing checkpoints, not as a Lichess
rating: Stockfish calibrates its UCI_Elo levels against an engine rating list,
at a longer time control than these games use. Keep the levels near the
network's own strength. Stockfish weakens itself by now and then picking a
clearly worse move at random, so far stronger levels lose more games than the
Elo formula expects and inflate the fit.

--watch scores every model-*.pt in a run directory that isn't in the log yet,
waits for train.py to write more, and stops once the run's done.json exists and
everything has been played. The games run on the CPU, so they can go on
alongside training without slowing the GPU. On a finished run, --watch with a
new --log re-scores every checkpoint, for instance against other --elos:

    python -m chess_policy_value.match --watch runs/2026-11-10x128 --openings data/2026-11 \\
        --elos 1600 1800 2000 2200 --log matches-stronger.jsonl --pgn
"""

import argparse
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from .data import load_shards, shard_paths
from .encoding import decode_board, encode_board, legal_move_indices
from .model import load_model

DEFAULT_ELOS = (1320, 1500, 1700, 1900)  # 1320 is the lowest UCI_Elo Stockfish allows


def expected_score(rating: float, opponent: float) -> float:
    return 1.0 / (1.0 + 10 ** ((opponent - rating) / 400))


def fit_rating(games: list[tuple[float, float]]) -> tuple[float, float]:
    """Maximum-likelihood rating from (opponent rating, score) pairs, and its standard error.

    The likelihood is highest where the expected total score equals the actual
    total, and the expected total only rises with the rating, so a bisection finds
    it. A clean sweep or a whitewash has no finite answer; then the result is
    pinned 800 points beyond the strongest or weakest opponent.
    """
    opponents = [g[0] for g in games]
    total = sum(g[1] for g in games)
    lo, hi = min(opponents) - 800, max(opponents) + 800
    if total <= 0:
        return lo, float("inf")
    if total >= len(games):
        return hi, float("inf")
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(expected_score(mid, o) for o in opponents) < total:
            lo = mid
        else:
            hi = mid
    rating = (lo + hi) / 2
    information = (math.log(10) / 400) ** 2 * sum(
        expected_score(rating, o) * (1 - expected_score(rating, o)) for o in opponents
    )
    return rating, 1 / math.sqrt(information)


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
AVOID_DRAWS_LEAD = 2  # material lead, in pawns, from which avoid_draws applies


def material_lead(board: chess.Board) -> int:
    """The side to move's material minus the opponent's, in pawns."""
    return sum(
        value * (len(board.pieces(piece, board.turn)) - len(board.pieces(piece, not board.turn)))
        for piece, value in PIECE_VALUES.items()
    )


def gives_up_win(board: chess.Board, move: chess.Move) -> bool:
    """Whether `move` stalemates, repeats a position from earlier in the game, or otherwise lets it be drawn."""
    board.push(move)
    try:
        return (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_repetition(2)
            or board.halfmove_clock >= 100
        )
    finally:
        board.pop()


class PolicyPlayer:
    """Plays the policy head's most likely legal move.

    With avoid_draws, a player at least AVOID_DRAWS_LEAD pawns of material ahead
    passes over moves that give up the win (gives_up_win) and plays its most
    likely move that doesn't, if there is one. The network sees no game history,
    so it can't tell that a position has occurred before; a network that has
    learned to shuffle in won positions otherwise walks into threefold
    repetition. Behind or level, it plays as without the rule, repetitions
    included.
    """

    def __init__(self, model, avoid_draws: bool = False):
        self.model = model
        self.avoid_draws = avoid_draws

    @torch.no_grad()
    def choose(self, board: chess.Board) -> chess.Move:
        squares, meta, rule50 = encode_board(board)
        policy_logits, _ = self.model(
            torch.from_numpy(squares)[None],
            torch.tensor([meta], dtype=torch.uint8),
            torch.tensor([rule50], dtype=torch.uint8),
        )
        indices, moves = legal_move_indices(board)
        logits = policy_logits[0, torch.from_numpy(indices)]
        if not (self.avoid_draws and material_lead(board) >= AVOID_DRAWS_LEAD):
            return moves[int(torch.argmax(logits))]
        order = torch.argsort(logits, descending=True).tolist()
        for i in order:
            if not gives_up_win(board, moves[i]):
                return moves[i]
        return moves[order[0]]


def game_end(board: chess.Board):
    """(winner, how it ended) once the game is over, else None; the winner is None for a draw.

    Checkmate, stalemate and insufficient material end the game. So do a
    position occurring for the third time and fifty moves without a capture or
    pawn move, but only once they have happened, as engine-testing tools call
    them. python-chess's claim_draw=True would also end the game when the side
    to move merely could repeat: Stockfish, winning, would never choose that
    move, and the first matches handed the network dozens of draws that way.
    """
    outcome = board.outcome()
    if outcome is not None:
        return outcome.winner, outcome.termination.name.lower()
    if board.is_repetition(3):
        return None, "threefold_repetition"
    if board.halfmove_clock >= 100:
        return None, "fifty_moves"
    return None


def play_game(choose_network, choose_engine, start_fen: str, network_white: bool, max_plies: int = 400):
    """Play one game; return (score for the network, the final board, how it ended)."""
    board = chess.Board(start_fen)
    for _ in range(max_plies):
        if game_end(board):
            break
        network_to_move = (board.turn == chess.WHITE) == network_white
        board.push(choose_network(board) if network_to_move else choose_engine(board))
    end = game_end(board)
    if end is None:
        return 0.5, board, "move limit"
    winner, ending = end
    if winner is None:
        return 0.5, board, ending
    return float(winner == network_white), board, ending


def game_record(model_name: str, elo: int, start_fen: str, network_white: bool, score: float,
                moves: list[str], ending: str) -> str:
    """One played game as PGN text."""
    board = chess.Board(start_fen)
    for move in moves:
        board.push_uci(move)
    game = chess.pgn.Game.from_board(board)
    engine = f"Stockfish UCI_Elo {elo}"
    game.headers["Event"] = f"{model_name} vs {engine}"
    game.headers["White"], game.headers["Black"] = (model_name, engine) if network_white else (engine, model_name)
    white_score = score if network_white else 1 - score
    game.headers["Result"] = {1.0: "1-0", 0.5: "1/2-1/2", 0.0: "0-1"}[white_score]
    game.headers["Termination"] = ending
    return str(game) + "\n\n"


def sample_openings(data_dirs, count: int, ply: int = 8, seed: int = 0) -> list[str]:
    """`count` distinct positions after `ply` half-moves of held-out games, as FENs."""
    test = load_shards(shard_paths(data_dirs, "test"))
    rows = np.flatnonzero(test["ply"] == ply)
    fens = sorted({
        decode_board(test["squares"][i], int(test["meta"][i]), int(test["rule50"][i]), ply).fen() for i in rows
    })
    if len(fens) < count:
        raise SystemExit(f"only {len(fens)} distinct openings in the test games; ask for fewer")
    rng = np.random.default_rng(seed)
    return [fens[i] for i in sorted(rng.choice(len(fens), count, replace=False))]


# One network per worker process, loaded once.
_player = None


def _start_worker(model_path: str, avoid_draws: bool) -> None:
    global _player
    torch.set_num_threads(1)
    model, _ = load_model(model_path, "cpu")
    _player = PolicyPlayer(model, avoid_draws)


def _play_task(task):
    elo, fen, network_white, movetime, stockfish = task
    # A fresh Stockfish per game, closed when the game ends. Starting one takes a
    # fraction of a second. Keeping one open for the worker's lifetime doesn't
    # work: python-chess talks to it from a non-daemon thread, and a worker
    # process waits for that thread before running any atexit cleanup, so it
    # would never exit and the pool would hang on shutdown.
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        engine.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": elo})
        limit = chess.engine.Limit(time=movetime)
        score, board, ending = play_game(_player.choose, lambda b: engine.play(b, limit).move, fen, network_white)
    return elo, fen, network_white, score, [m.uci() for m in board.move_stack], ending


def elo_range(stockfish: str) -> tuple[int, int]:
    with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
        option = engine.options["UCI_Elo"]
        return option.min, option.max


def run_matches(model_path: Path, openings: list[str], elos, stockfish: str, movetime: float, workers: int,
                pgn: Path | None = None, avoid_draws: bool = False) -> dict:
    """Play every opening with both colours at every level; with `pgn`, append the games there."""
    start = time.monotonic()
    tasks = [(elo, fen, white, movetime, stockfish) for elo in elos for fen in openings for white in (True, False)]
    per_level = {elo: {"games": 0, "wins": 0, "draws": 0, "losses": 0, "score": 0.0} for elo in elos}
    endings: dict[str, int] = {}
    plies = []
    games = []
    records = []
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(str(model_path), avoid_draws)) as pool:
        for elo, fen, white, score, moves, ending in pool.map(_play_task, tasks, chunksize=1):
            level = per_level[elo]
            level["games"] += 1
            level["score"] += score
            level["wins" if score == 1 else "draws" if score == 0.5 else "losses"] += 1
            endings[ending] = endings.get(ending, 0) + 1
            plies.append(len(moves))
            games.append((elo, score))
            if pgn:
                records.append(game_record(model_path.name, elo, fen, white, score, moves, ending))
    if pgn:
        with open(pgn, "a") as f:
            f.writelines(records)
    rating, stderr = fit_rating(games)
    _, checkpoint = load_model(model_path, "cpu")
    return {
        "model": model_path.name,
        "positions": checkpoint.get("positions"),
        "rating": round(rating),
        "rating_95": round(1.96 * stderr) if math.isfinite(stderr) else None,
        "levels": {str(e): {**v, "score": v["score"] / max(v["games"], 1)} for e, v in per_level.items()},
        "endings": endings,
        "mean_plies": round(float(np.mean(plies)), 1),
        "movetime": movetime,
        "avoid_draws": avoid_draws,
        "seconds": round(time.monotonic() - start, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", type=Path, help="a model-*.pt to play")
    p.add_argument("--watch", type=Path, help="a run directory: play each new checkpoint until the run is done")
    p.add_argument("--openings", type=Path, nargs="+", required=True, help="preprocessed directories with test shards")
    p.add_argument("--elos", type=int, nargs="+", default=list(DEFAULT_ELOS))
    p.add_argument("--games", type=int, default=100, help="games per Stockfish level (two per opening)")
    p.add_argument("--movetime", type=float, default=0.1, help="Stockfish seconds per move")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", default="matches.jsonl", help="results file, in the model's or run's directory")
    p.add_argument("--pgn", action="store_true", help="also save every game, next to the log with a .pgn suffix")
    p.add_argument("--avoid-draws", action="store_true",
                   help=f"when {AVOID_DRAWS_LEAD}+ pawns of material ahead, skip moves that let the game be drawn")
    args = p.parse_args()
    if (args.model is None) == (args.watch is None):
        p.error("give either a model file or --watch <run directory>")

    low, high = elo_range(args.stockfish)
    elos = [min(max(e, low), high) for e in args.elos]
    openings = sample_openings(args.openings, args.games // 2, seed=args.seed)
    log = (args.watch or args.model.parent) / args.log
    pgn = log.with_suffix(".pgn") if args.pgn else None

    if args.model:
        result = run_matches(args.model, openings, elos, args.stockfish, args.movetime, args.workers, pgn,
                             args.avoid_draws)
        with open(log, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps(result, indent=2))
        return

    while True:
        played = set()
        if log.exists():
            played = {json.loads(line)["model"] for line in log.read_text().splitlines() if line.strip()}
        todo = [m for m in sorted(args.watch.glob("model-*.pt")) if m.name not in played]
        if todo:
            result = run_matches(todo[0], openings, elos, args.stockfish, args.movetime, args.workers, pgn,
                                 args.avoid_draws)
            with open(log, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"{result['model']}: rating {result['rating']} ± {result['rating_95']}"
                  f"  {json.dumps({e: round(v['score'], 3) for e, v in result['levels'].items()})}", flush=True)
            continue
        if (args.watch / "done.json").exists():
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
