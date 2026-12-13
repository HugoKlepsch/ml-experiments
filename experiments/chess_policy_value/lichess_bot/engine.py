"""Pick moves with a trained network: straight from the policy head, or with a search.

Two ways to play, chosen per game in the bot's settings:

- search (the default): a PUCT tree search (the AlphaZero kind, see search.py)
  that uses the policy head to decide which moves to look at and the value head
  to judge the positions it reaches. It spends what the clock allows and plays
  the move it visited most. At one second a move it beat policy-only play 39-0
  with one draw, but it isn't what the experiment's ratings measure.
- policy: one forward pass, then the policy head's most likely legal move. This
  is how match.py plays, so its Stockfish ratings describe this mode.

Either can sample instead of taking the top move for the first few plies
(`temperature`, `temperature_plies`), so that two deterministic engines don't
replay the same game every time.
"""

import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chess
import numpy as np
import torch

from ..encoding import DRAW, LOSS, WIN, encode_board, encode_move
from ..model import load_model
from .search import search


@dataclass
class Evaluation:
    """The network's view of one position, for the side to move."""
    moves: list[chess.Move]
    priors: np.ndarray  # policy probabilities over `moves`, summing to 1
    wdl: np.ndarray  # win, draw, loss probabilities

    @property
    def value(self) -> float:
        """Win minus loss, in [-1, 1]."""
        return float(self.wdl[WIN] - self.wdl[LOSS])


def expected_score(wdl) -> float:
    """Win + half a draw: the score the value head expects for the side to move."""
    return float(wdl[WIN] + wdl[DRAW] / 2)


class Network:
    """A loaded checkpoint that evaluates batches of positions. Safe to share between threads."""

    def __init__(self, model: torch.nn.Module, device: str = "cpu"):
        self.model = model
        self.device = device

    @torch.no_grad()
    def evaluate_encoded(self, encoded: list[tuple], black: list[bool],
                         moves: list[list[chess.Move]]) -> list[Evaluation]:
        """Evaluate positions given as encode_board() output, with their side to move and legal moves."""
        squares = torch.from_numpy(np.stack([e[0] for e in encoded])).to(self.device)
        meta = torch.tensor([e[1] for e in encoded], dtype=torch.uint8, device=self.device)
        rule50 = torch.tensor([e[2] for e in encoded], dtype=torch.uint8, device=self.device)
        policy_logits, value_logits = self.model(squares, meta, rule50)
        policy_logits = policy_logits.float().cpu().numpy()
        wdl = torch.softmax(value_logits.float(), dim=1).cpu().numpy()
        out = []
        for i, legal in enumerate(moves):
            indices = np.fromiter((encode_move(m, black[i]) for m in legal), dtype=np.int64, count=len(legal))
            logits = policy_logits[i, indices]
            priors = np.exp(logits - logits.max())
            out.append(Evaluation(legal, priors / priors.sum(), wdl[i]))
        return out

    def evaluate(self, board: chess.Board) -> Evaluation:
        """Evaluate one position that isn't over."""
        return self.evaluate_encoded([encode_board(board)], [board.turn == chess.BLACK], [list(board.legal_moves)])[0]


@dataclass
class PlaySettings:
    """How to choose a move. The bot snapshots these at the start of each game."""
    mode: str = "search"  # "search" or "policy"
    max_nodes: int = 4000  # search: positions evaluated per move, at most
    max_seconds: float = 10.0  # search: thinking time per move, at most
    c_puct: float = 2.0  # search: how much the policy's preferences outweigh the values found so far
    batch: int = 8  # search: positions per forward pass
    temperature: float = 0.0  # 0 = always the top move
    temperature_plies: int = 0  # sample, at `temperature`, only while the game is shorter than this

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Choice:
    move: chess.Move
    san: str
    wdl: list[float]  # the network's view of the position before the move, for the side to move
    expected_score: float  # for the side to move: the search's value of its move if it searched
    seconds: float
    nodes: int
    depth: int
    top: list[dict] = field(default_factory=list)  # leading candidates: san, prior, and with search share, q

    def to_json(self) -> dict:
        return {"uci": self.move.uci(), "san": self.san, "wdl": [round(x, 4) for x in self.wdl],
                "expected_score": round(self.expected_score, 4), "seconds": round(self.seconds, 3),
                "nodes": self.nodes, "depth": self.depth, "top": self.top}


def move_budget(remaining_ms: int | None, increment_ms: int, max_seconds: float,
                moves_to_go: int = 30, overhead: float = 0.3) -> float:
    """Seconds to think about one move, given our clock.

    About 1/30 of what's left plus most of the increment, never more than
    max_seconds or a fifth of the clock, less a margin for the round trip to
    Lichess. With under ~2 s left, nothing: play the policy move at once.
    `remaining_ms` is None when there's no clock to watch (correspondence).
    """
    if remaining_ms is None:
        return max_seconds
    remaining = remaining_ms / 1000
    if remaining < 2 + overhead:
        return 0.0
    budget = remaining / moves_to_go + 0.8 * increment_ms / 1000 - overhead
    return max(0.0, min(budget, max_seconds, remaining / 5))


def _pick(weights: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Sample an index with probability proportional to weights ** (1 / temperature)."""
    logw = np.log(np.maximum(weights, 1e-12)) / temperature
    p = np.exp(logw - logw.max())
    return int(rng.choice(len(p), p=p / p.sum()))


def choose_move(network: Network, board: chess.Board, settings: PlaySettings, budget: float,
                rng: np.random.Generator | None = None) -> Choice:
    """The move to play in `board` (which must not be over), and how it was chosen."""
    start = time.monotonic()
    sample = settings.temperature > 0 and len(board.move_stack) < settings.temperature_plies
    root = network.evaluate(board)

    if settings.mode == "search" and budget > 0.05 and len(root.moves) > 1:
        tree = search(network, board, root, max_nodes=settings.max_nodes, deadline=start + budget,
                      c_puct=settings.c_puct, batch=settings.batch)
        visits = tree.visits.astype(np.float64)
        q = np.divide(tree.value_sum, tree.visits, out=np.full(len(visits), np.nan), where=tree.visits > 0)
        order = np.lexsort((-np.nan_to_num(q, nan=-2.0), -visits))  # most visits, then best value
        best = _pick(visits + 1e-9, settings.temperature, rng or np.random.default_rng()) if sample else int(order[0])
        share = visits / visits.sum()
        expected = (q[best] + 1) / 2 if not np.isnan(q[best]) else expected_score(root.wdl)
        nodes, depth = tree.nodes, tree.depth
        top = [{"san": board.san(root.moves[i]), "prior": round(float(root.priors[i]), 4),
                "share": round(float(share[i]), 4), "q": None if np.isnan(q[i]) else round(float(q[i]), 3)}
               for i in order[:5]]
    else:
        best = _pick(root.priors, settings.temperature, rng or np.random.default_rng()) if sample \
            else int(np.argmax(root.priors))
        expected = expected_score(root.wdl)
        nodes, depth = 1, 0
        top = [{"san": board.san(root.moves[i]), "prior": round(float(root.priors[i]), 4)}
               for i in np.argsort(-root.priors)[:5]]

    move = root.moves[best]
    return Choice(move, board.san(move), [float(x) for x in root.wdl], float(expected),
                  time.monotonic() - start, nodes, depth, top)


# Checkpoints

_POSITIONS = re.compile(r"model-(\d+(?:\.\d+)?)M\.pt$")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        text = path.read_text()
    except OSError:
        return rows
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # blank, or being written right now
    return rows


def find_checkpoints(runs: Path, extra: list[Path] = ()) -> list[dict]:
    """Every model-*.pt one level under `runs`, plus `extra` files, with what's known about each.

    The id is the path relative to `runs` (absolute for a file elsewhere).
    Beside each checkpoint, eval.jsonl gives its held-out move-match accuracy
    and the match logs its Stockfish ratings, keyed by log: "ladder" for
    matches-ladder.jsonl or matches.jsonl, the rest by name (matches-x.jsonl
    is "x"). A run's matches-ladder.jsonl replaces its matches.jsonl outright:
    it was written to re-score one whose ratings came out wrong, as
    2026-11-10x128's did (draws claimed before they happened), so no rating in
    the old file stands, even for a checkpoint the new one leaves out.
    """
    found = []
    by_dir: dict[Path, tuple[dict, dict]] = {}
    paths = sorted(runs.glob("*/model-*.pt")) if runs.is_dir() else []
    for path in [*paths, *extra]:
        if not path.is_file():
            continue
        run = path.parent
        if run not in by_dir:
            accuracy = {r["model"]: r.get("policy_accuracy") for r in _read_jsonl(run / "eval.jsonl") if "model" in r}
            ratings: dict[str, dict] = {}
            logs = sorted(run.glob("matches*.jsonl"))
            if run / "matches-ladder.jsonl" in logs:
                logs = [log for log in logs if log.name != "matches.jsonl"]
            for log in logs:
                key = "ladder" if log.stem in ("matches", "matches-ladder") else log.stem.removeprefix("matches-")
                for r in _read_jsonl(log):
                    if "model" in r and "rating" in r:
                        ratings.setdefault(r["model"], {})[key] = [r["rating"], r.get("rating_95")]
            by_dir[run] = (accuracy, ratings)
        accuracy, ratings = by_dir[run]
        match = _POSITIONS.search(path.name)
        try:
            ident = str(path.relative_to(runs))
        except ValueError:
            ident = str(path.resolve())
        found.append({
            "id": ident,
            "run": run.name,
            "name": path.name,
            "positions_m": float(match.group(1)) if match else None,
            "accuracy": accuracy.get(path.name),
            "ratings": ratings.get(path.name, {}),
            "mtime": path.stat().st_mtime,
        })
    return found


def devices() -> list[dict]:
    """Where the network can run here. Asking doesn't start CUDA, so it holds no GPU memory."""
    found = [{"id": "cpu", "name": f"CPU ({os.cpu_count()} threads)"}]
    if torch.cuda.is_available():
        found.append({"id": "cuda", "name": "GPU (CUDA)"})
    return found


def think(models: "ModelCache", ident: str, device: str, threads: int, board: chess.Board,
          settings: PlaySettings, budget: float, rng: np.random.Generator) -> Choice:
    """choose_move() with the checkpoint on `device` and `threads` CPU threads, for a worker thread.

    The thread count is set on every call because each thread keeps its own.
    """
    torch.set_num_threads(threads)
    return choose_move(models.get(ident, device), board, settings, budget, rng)


class ModelCache:
    """Loads checkpoints on demand, per device, and keeps the last few in memory (~50 MB each)."""

    def __init__(self, runs: Path, keep: int = 4):
        self.runs = runs
        self.keep = keep
        self._loaded: OrderedDict[tuple[str, str], Network] = OrderedDict()
        self._lock = threading.Lock()

    def path(self, ident: str) -> Path:
        path = Path(ident)
        return path if path.is_absolute() else self.runs / path

    def get(self, ident: str, device: str = "cpu") -> Network:
        key = (ident, device)
        with self._lock:
            if key in self._loaded:
                self._loaded.move_to_end(key)
                return self._loaded[key]
        model, _ = load_model(self.path(ident), device)
        network = Network(model, device)
        with self._lock:
            self._loaded[key] = network
            while len(self._loaded) > self.keep:
                self._loaded.popitem(last=False)
        return network

    def loaded(self) -> list[str]:
        with self._lock:
            return [f"{ident} on {device}" for ident, device in self._loaded]
