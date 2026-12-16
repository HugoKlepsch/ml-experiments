"""Reanalyse: search stored positions again, and keep what the search chose as training targets.

    python -m chess_policy_value.reanalyse probe runs/2026-11-10x128/model-00601.7M.pt \\
        --data data/2026-11 --positions 2000 --nodes 100 400 1600
    python -m chess_policy_value.reanalyse run runs/2026-11-10x128/model-00601.7M.pt \\
        --data data/2026-11 --out data/2026-11-10x128-re400 --nodes 400

The network learned to copy the move a human played. Here the bot's PUCT search
(lichess_bot/search.py) looks at stored positions again, --nodes positions deep
each, and the share of its visits that each move got becomes a new policy
target: what the network plays after thinking, rather than what a human played.
Training on those shares (train.py --target search) teaches the policy head to
see in one look what the search finds. That is the step AlphaZero repeats in a
loop; re-running the search over games already played is what DeepMind's MuZero
called reanalyse. The games here are human ones, so no new games are needed.

probe checks whether a node count is worth it before a long run: on held-out
positions, how often the search's choice differs from the policy's, how often
each agrees with the human's move and, if Stockfish is installed, how often
each agrees with Stockfish's. It appends one line per node count to --log.

run samples positions evenly from every training and held-out shard and writes,
for each kept position, the shard's own fields plus

    target_moves   uint16[16]   the most-visited moves, as move indices like `move`
    target_shares  float16[16]  their share of the root's visits (0 for padding)
    search_value   float16      the search's value of the position for the side to
                                move, win minus loss, in [-1, 1]

to a shard of the same name in --out, so --out serves as train.py --data. Shards
already in --out are skipped, so running it again resumes. Positions with one
legal move teach nothing and are left out.

Searching one tree at a time would send the GPU a handful of positions per call,
so a worker grows --width trees together and evaluates all their waiting
positions in one batch. Each tree is searched exactly as search() would search
it alone; only the batching across trees differs.
"""

import argparse
import itertools
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from .data import load_shards, shard_paths
from .encoding import decode_board, encode_board, encode_move
from .lichess_bot.engine import Evaluation, Network
from .lichess_bot.search import _PENDING, Node, Tree, _backup, _select, _undo, outcome
from .model import load_model
from .preprocess import FIELDS

TOP_MOVES = 16
TARGET_FIELDS = {
    "target_moves": (np.uint16, (TOP_MOVES,)),
    "target_shares": (np.float16, (TOP_MOVES,)),
    "search_value": (np.float16, ()),
}


class HalfPrecisionNetwork(Network):
    """Network, evaluated in float16 on a CUDA device: two to three times the positions per second."""

    def evaluate_encoded(self, encoded, black, moves) -> list[Evaluation]:
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
            return super().evaluate_encoded(encoded, black, moves)


def load_network(model_path, device: str) -> Network:
    model, _ = load_model(model_path, device)
    return HalfPrecisionNetwork(model, device)


class _Search:
    """One tree: search.py's search() loop, split into gather and apply so trees can share a batch."""

    def __init__(self, board: chess.Board, root_eval: Evaluation, max_nodes: int, c_puct: float, batch: int,
                 fpu_reduction: float, root_priors: np.ndarray | None = None):
        self.board = board.copy()
        self.root_eval = root_eval
        priors = root_eval.priors if root_priors is None else root_priors
        self.root = Node(root_eval.moves, priors, root_eval.value)
        self.max_nodes, self.c_puct, self.batch, self.fpu_reduction = max_nodes, c_puct, batch, fpu_reduction
        self.nodes, self.depth = 1, 0
        self.pending: list = []

    @property
    def done(self) -> bool:
        return self.nodes >= self.max_nodes

    def gather(self) -> list[tuple]:
        """Select this round's positions to evaluate; return them as (encoded, black to move, legal moves)."""
        board, pending = self.board, []
        for _ in range(max(1, min(self.batch, self.max_nodes - self.nodes))):
            path: list[tuple[Node, int]] = []
            node = self.root
            while True:
                i = _select(node, self.c_puct, self.fpu_reduction)
                node.visits[i] += 1
                node.value_sum[i] -= 1  # virtual loss
                path.append((node, i))
                board.push(node.moves[i])
                child = node.children[i]
                if child is None or child is _PENDING or child.terminal:
                    break
                node = child
            self.depth = max(self.depth, len(path))

            collided = child is _PENDING
            if collided:
                _undo(path)
            elif child is None:
                moves, ended = outcome(board)
                if ended is None:
                    node.children[i] = _PENDING
                    pending.append((path, encode_board(board), board.turn == chess.BLACK, moves))
                else:
                    node.children[i] = Node.ended(ended)
                    _backup(path, ended)
                    self.nodes += 1
            else:  # a finished position, reached again
                _backup(path, child.value)
                self.nodes += 1
            for _ in path:
                board.pop()
            if collided:
                break
        self.pending = pending
        return [(encoded, black, moves) for _, encoded, black, moves in pending]

    def apply(self, evals: list[Evaluation]) -> None:
        for (path, _, _, moves), ev in zip(self.pending, evals):
            parent, i = path[-1]
            parent.children[i] = Node(moves, ev.priors, ev.value)
            _backup(path, ev.value)
        self.nodes += len(self.pending)
        self.pending = []

    def tree(self) -> Tree:
        return Tree(self.root.visits.copy(), self.root.value_sum.copy(), self.nodes, self.depth)


def _evaluate(network, requests: list[tuple]) -> list[Evaluation]:
    if not requests:
        return []
    encoded, black, moves = zip(*requests)
    return network.evaluate_encoded(list(encoded), list(black), list(moves))


def search_many(network, boards: list[chess.Board], max_nodes: int, c_puct: float = 2.0, batch: int = 8,
                fpu_reduction: float = 0.3, width: int = 64, noise: tuple[float, float] | None = None,
                rng: np.random.Generator | None = None) -> list[tuple[Evaluation, Tree]]:
    """Search every board (none of them over) as search() would, `width` trees at a time.

    Returns each board's root evaluation (the network's own view, before any
    search) and its Tree, in the order of `boards`. With `noise` = (alpha,
    fraction), each root's priors are mixed with Dirichlet(alpha) noise in that
    fraction, as AlphaZero's self-play does so that the search also tries moves
    the policy dismisses; the returned root evaluation keeps the network's own.
    """
    results: list = [None] * len(boards)
    queue = iter(range(len(boards)))
    active: dict[int, _Search] = {}
    while True:
        new = list(itertools.islice(queue, width - len(active)))
        roots = _evaluate(network, [(encode_board(boards[i]), boards[i].turn == chess.BLACK,
                                     list(boards[i].legal_moves)) for i in new])
        for i, root in zip(new, roots):
            priors = None
            if noise is not None:
                alpha, fraction = noise
                priors = (1 - fraction) * root.priors + fraction * rng.dirichlet(np.full(len(root.priors), alpha))
            active[i] = _Search(boards[i], root, max_nodes, c_puct, batch, fpu_reduction, priors)
        if not active:
            return results
        requests, counts = [], []
        for search in active.values():
            if not search.done:
                got = search.gather()
                requests.extend(got)
                counts.append((search, len(got)))
        evals = _evaluate(network, requests)
        start = 0
        for search, n in counts:
            search.apply(evals[start : start + n])
            start += n
        for i in [i for i, search in active.items() if search.done]:
            search = active.pop(i)
            results[i] = (search.root_eval, search.tree())


def search_choice(tree: Tree) -> int:
    """The root move the bot would play after this search: most visits, then the best value."""
    q = np.divide(tree.value_sum, tree.visits, out=np.full(len(tree.visits), -2.0), where=tree.visits > 0)
    return int(np.lexsort((-q, -tree.visits))[0])


def targets(moves: list[chess.Move], tree: Tree, black: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """(target_moves, target_shares, search_value) for one searched position."""
    visits = tree.visits
    order = np.argsort(-visits, kind="stable")[:TOP_MOVES]
    order = order[visits[order] > 0]
    target_moves = np.zeros(TOP_MOVES, dtype=np.uint16)
    target_shares = np.zeros(TOP_MOVES, dtype=np.float16)
    target_moves[: len(order)] = [encode_move(moves[i], black) for i in order]
    target_shares[: len(order)] = visits[order] / visits.sum()
    return target_moves, target_shares, float(tree.value_sum.sum() / visits.sum())


def searchable(board: chess.Board) -> bool:
    """Not over, and with a choice to make."""
    moves, ended = outcome(board)
    return ended is None and len(moves) > 1


def board_at(arrays: dict[str, np.ndarray], row: int) -> chess.Board:
    return decode_board(arrays["squares"][row], int(arrays["meta"][row]), int(arrays["rule50"][row]),
                        int(arrays["ply"][row]))


# run: one network per worker process, loaded once.
_network = None
_search_settings: dict = {}


def _start_worker(model_path: str, device: str, settings: dict) -> None:
    global _network, _search_settings
    torch.set_num_threads(1)
    _network = load_network(model_path, device)
    _search_settings = settings


def reanalyse_shard(task) -> dict:
    """Search a sample of one shard's positions and write them, with their targets, to `out`."""
    source, out, count, seed = task
    start = time.monotonic()
    with np.load(source) as z:
        arrays = {k: z[k] for k in FIELDS}
    n = len(arrays["move"])
    rows = np.sort(np.random.default_rng(seed).choice(n, min(count, n), replace=False))
    boards, kept = [], []
    for row in rows:
        board = board_at(arrays, int(row))
        if searchable(board):
            boards.append(board)
            kept.append(int(row))
    results = search_many(_network, boards, **_search_settings)

    kept = np.array(kept, dtype=np.int64)
    written = {k: v[kept] for k, v in arrays.items()}
    written.update({k: np.zeros((len(kept), *shape), dtype=dtype) for k, (dtype, shape) in TARGET_FIELDS.items()})
    nodes = 0
    for j, (board, (root, tree)) in enumerate(zip(boards, results)):
        written["target_moves"][j], written["target_shares"][j], written["search_value"][j] = \
            targets(root.moves, tree, board.turn == chess.BLACK)
        nodes += tree.nodes
    out = Path(out)
    partial = out.with_name(f"partial-{out.name}")  # not matched by shard_paths()'s <split>-*.npz
    with open(partial, "wb") as f:
        np.savez(f, **written)
    os.replace(partial, out)
    return {"shard": out.name, "positions": len(kept), "nodes": nodes, "seconds": time.monotonic() - start}


def run(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for split, total in (("test", args.test_positions), ("train", args.train_positions)):
        paths = shard_paths(args.data, split)
        if len({p.name for p in paths}) != len(paths):
            raise SystemExit("shard names repeat across --data directories; reanalyse one directory at a time")
        per_shard = math.ceil(total / max(1, len(paths)))
        for index, path in enumerate(paths):
            if per_shard and not (args.out / path.name).exists():
                tasks.append((str(path), str(args.out / path.name), per_shard, [args.seed, index, split == "test"]))
    settings = {"max_nodes": args.nodes, "c_puct": args.c_puct, "batch": args.batch, "width": args.width}
    config = {"model": str(args.model), "data": [str(d) for d in args.data], "train_positions": args.train_positions,
              "test_positions": args.test_positions, "workers": args.workers, "device": args.device,
              "seed": args.seed, **settings}
    config_path = args.out / "config.json"
    if config_path.exists():
        before = json.loads(config_path.read_text())
        changed = {k for k in ("model", "max_nodes", "c_puct", "batch") if before.get(k) != config[k]}
        if changed:
            raise SystemExit(f"{args.out} was started with different {', '.join(sorted(changed))}; use another --out")
    config_path.write_text(json.dumps(config, indent=2))
    print(json.dumps(config), f"\n{len(tasks)} shards to do", flush=True)

    start = time.monotonic()
    positions = nodes = 0
    with ProcessPoolExecutor(args.workers, initializer=_start_worker,
                             initargs=(str(args.model), args.device, settings)) as pool:
        futures = [pool.submit(reanalyse_shard, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            positions += result["positions"]
            nodes += result["nodes"]
            elapsed = time.monotonic() - start
            rate = positions / elapsed
            left = (len(tasks) - done) / done * elapsed
            print(f"{result['shard']}: {result['positions']:,} positions in {result['seconds']:,.0f} s"
                  f"  |  {done}/{len(tasks)} shards, {positions:,} positions, {rate:,.1f}/s,"
                  f" {nodes / elapsed:,.0f} nodes/s, about {left / 3600:.1f} h left", flush=True)
    summary = {"positions": positions, "nodes": nodes, "seconds": round(time.monotonic() - start, 1)}
    (args.out / "summary.json").write_text(json.dumps({**config, **summary}, indent=2))
    print("done", json.dumps(summary))


def stockfish_moves(boards: list[chess.Board], stockfish: str, depth: int, workers: int) -> list[chess.Move]:
    """Stockfish's move in each position at a fixed depth, one engine per thread."""
    chunks = [list(range(w, len(boards), workers)) for w in range(workers)]

    def play(chunk):
        with chess.engine.SimpleEngine.popen_uci(stockfish) as engine:
            engine.configure({"Threads": 1, "Hash": 64})
            return [(i, engine.play(boards[i], chess.engine.Limit(depth=depth)).move) for i in chunk]

    moves: list = [None] * len(boards)
    with ThreadPoolExecutor(workers) as pool:
        for found in pool.map(play, chunks):
            for i, move in found:
                moves[i] = move
    return moves


def probe(args) -> None:
    test = load_shards(shard_paths(args.data, "test"))
    boards, human = [], []
    for row in np.linspace(0, len(test["move"]) - 1, 3 * args.positions).astype(np.int64):
        board = board_at(test, int(row))
        if searchable(board):
            boards.append(board)
            human.append(int(test["move"][row]))
        if len(boards) == args.positions:
            break
    black = [b.turn == chess.BLACK for b in boards]
    network = load_network(args.model, args.device)
    sf = None
    if args.stockfish:
        start = time.monotonic()
        sf = stockfish_moves(boards, args.stockfish, args.sf_depth, args.sf_workers)
        print(f"Stockfish depth {args.sf_depth} on {len(boards):,} positions: {time.monotonic() - start:.0f} s")
    log = args.log or args.model.parent / "reanalyse-probe.jsonl"

    for nodes in args.nodes:
        start = time.monotonic()
        results = search_many(network, boards, nodes, args.c_puct, args.batch, width=args.width)
        seconds = time.monotonic() - start
        policy_top, search_top, top_share, prior_of_choice = [], [], [], []
        for board, b, (root, tree) in zip(boards, black, results):
            p, s = int(np.argmax(root.priors)), search_choice(tree)
            policy_top.append(encode_move(root.moves[p], b))
            search_top.append(encode_move(root.moves[s], b))
            top_share.append(tree.visits.max() / tree.visits.sum())
            prior_of_choice.append(root.priors[s])
        policy_top, search_top, human_moves = np.array(policy_top), np.array(search_top), np.array(human)
        record = {
            "model": args.model.name, "nodes": nodes, "positions": len(boards), "c_puct": args.c_puct,
            "search_differs": round(float(np.mean(policy_top != search_top)), 4),
            "policy_matches_human": round(float(np.mean(policy_top == human_moves)), 4),
            "search_matches_human": round(float(np.mean(search_top == human_moves)), 4),
            "mean_top_share": round(float(np.mean(top_share)), 4),
            "mean_prior_of_search_choice": round(float(np.mean(prior_of_choice)), 4),
            "seconds": round(seconds, 1),
            "nodes_per_second": round(sum(t.nodes for _, t in results) / seconds),
        }
        if sf is not None:
            sf_moves = np.array([encode_move(m, b) for m, b in zip(sf, black)])
            record["sf_depth"] = args.sf_depth
            record["policy_matches_stockfish"] = round(float(np.mean(policy_top == sf_moves)), 4)
            record["search_matches_stockfish"] = round(float(np.mean(search_top == sf_moves)), 4)
        with open(log, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("probe", "run"):
        s = sub.add_parser(name)
        s.add_argument("model", type=Path, help="the checkpoint whose search makes the targets")
        s.add_argument("--data", type=Path, nargs="+", required=True, help="preprocessed directories")
        s.add_argument("--c-puct", type=float, default=2.0)
        s.add_argument("--batch", type=int, default=8, help="positions each tree adds to a batch per round")
        s.add_argument("--width", type=int, default=64, help="trees searched together")
        s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        s.add_argument("--seed", type=int, default=0)
    probe_p, run_p = sub.choices["probe"], sub.choices["run"]
    probe_p.add_argument("--nodes", type=int, nargs="+", default=[100, 400, 1600])
    probe_p.add_argument("--positions", type=int, default=2000, help="held-out positions to search")
    probe_p.add_argument("--stockfish", default=shutil.which("stockfish"), help="empty to skip Stockfish")
    probe_p.add_argument("--sf-depth", type=int, default=16)
    probe_p.add_argument("--sf-workers", type=int, default=8)
    probe_p.add_argument("--log", type=Path, help="default: reanalyse-probe.jsonl next to the model")
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument("--nodes", type=int, default=400, help="positions each search evaluates")
    run_p.add_argument("--train-positions", type=int, default=5_000_000)
    run_p.add_argument("--test-positions", type=int, default=100_000)
    run_p.add_argument("--workers", type=int, default=8, help="processes, each with its own copy of the network")
    args = p.parse_args()
    probe(args) if args.command == "probe" else run(args)


if __name__ == "__main__":
    main()
