"""Two checkpoints play each other, both searching a fixed number of positions per move.

    python -m chess_policy_value.duel runs/2026-11-10x128-re400-search/model-0004.9M.pt \\
        runs/2026-11-10x128/model-00601.7M.pt --openings data/2026-11 --nodes 400 --games 400

The Stockfish ladder (match.py) scores the policy head alone. This scores what
the Lichess bot actually plays: the PUCT search from lichess_bot, given the same
node budget on both sides, so that a better policy shows up as a better search.
Every opening (as in match.py, from held-out games) is played twice, once with
each colour.

One line per duel is appended to --log, by default duels.jsonl next to the first
model: wins, draws and losses for the first model, its score, and the rating
difference that score implies, with a 95% interval.
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from .lichess_bot.engine import PlaySettings, choose_move
from .match import play_game, sample_openings
from .reanalyse import load_network


def elo_difference(scores: list[float]) -> tuple[float, float]:
    """(rating difference, half-width of its 95% interval) implied by per-game scores of one side."""
    n = len(scores)
    s = float(np.mean(scores))
    if s <= 0 or s >= 1:
        return (800.0 if s >= 1 else -800.0), math.inf
    elo = -400 * math.log10(1 / s - 1)
    stderr = float(np.std(scores, ddof=1)) / math.sqrt(n) if n > 1 else math.inf
    slope = 400 / (math.log(10) * s * (1 - s))  # d elo / d score
    return elo, 1.96 * stderr * slope


# Both networks per worker process, loaded once.
_networks: dict = {}
_settings: PlaySettings | None = None


def _start_worker(paths: tuple[str, str], device: str, settings: PlaySettings) -> None:
    global _settings
    torch.set_num_threads(1)
    _networks["a"], _networks["b"] = (load_network(p, device) for p in paths)
    _settings = settings


def _choose(name):
    return lambda board: choose_move(_networks[name], board, _settings, budget=1e9).move


def _play_task(task):
    fen, a_white = task
    score, board, ending = play_game(_choose("a"), _choose("b"), fen, a_white)
    return fen, a_white, score, [m.uci() for m in board.move_stack], ending


def game_record(a: str, b: str, start_fen: str, a_white: bool, score: float, moves: list[str], ending: str,
                nodes: int) -> str:
    board = chess.Board(start_fen)
    for move in moves:
        board.push_uci(move)
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = f"{a} vs {b}, {nodes} nodes a move"
    game.headers["White"], game.headers["Black"] = (a, b) if a_white else (b, a)
    white_score = score if a_white else 1 - score
    game.headers["Result"] = {1.0: "1-0", 0.5: "1/2-1/2", 0.0: "0-1"}[white_score]
    game.headers["Termination"] = ending
    return str(game) + "\n\n"


def label(path: Path) -> str:
    """runs/<run>/model-X.pt -> <run>/model-X.pt, since checkpoints of different runs share names."""
    return f"{path.parent.name}/{path.name}"


def duel(a: Path, b: Path, openings: list[str], nodes: int, workers: int, device: str,
         pgn: Path | None = None) -> dict:
    start = time.monotonic()
    settings = PlaySettings(mode="search", max_nodes=nodes, max_seconds=1e9)
    tasks = [(fen, a_white) for fen in openings for a_white in (True, False)]
    scores, endings, plies, records = [], {}, [], []
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=((str(a), str(b)), device, settings)) as pool:
        for fen, a_white, score, moves, ending in pool.map(_play_task, tasks, chunksize=1):
            scores.append(score)
            endings[ending] = endings.get(ending, 0) + 1
            plies.append(len(moves))
            if pgn:
                records.append(game_record(label(a), label(b), fen, a_white, score, moves, ending, nodes))
    if pgn:
        with open(pgn, "a") as f:
            f.writelines(records)
    elo, interval = elo_difference(scores)
    return {
        "a": label(a), "b": label(b), "nodes": nodes, "games": len(scores),
        "wins": scores.count(1.0), "draws": scores.count(0.5), "losses": scores.count(0.0),
        "score": round(float(np.mean(scores)), 4),
        "elo": round(elo), "elo_95": round(interval) if math.isfinite(interval) else None,
        "endings": endings, "mean_plies": round(float(np.mean(plies)), 1),
        "seconds": round(time.monotonic() - start, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", type=Path, help="the checkpoint being scored")
    p.add_argument("b", type=Path, help="its opponent")
    p.add_argument("--openings", type=Path, nargs="+", required=True, help="preprocessed directories with test shards")
    p.add_argument("--nodes", type=int, default=400, help="positions each side's search evaluates per move")
    p.add_argument("--games", type=int, default=400, help="games in all (two per opening)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", type=Path, help="default: duels.jsonl next to the first model")
    p.add_argument("--pgn", action="store_true", help="also save every game, next to the log with a .pgn suffix")
    args = p.parse_args()

    log = args.log or args.a.parent / "duels.jsonl"
    openings = sample_openings(args.openings, args.games // 2, seed=args.seed)
    result = duel(args.a, args.b, openings, args.nodes, args.workers, args.device,
                  log.with_suffix(".pgn") if args.pgn else None)
    with open(log, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
