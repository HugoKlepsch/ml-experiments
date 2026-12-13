"""PUCT search: the policy head says where to look, the value head says how it went.

    select    from the root, keep taking the move with the highest
              Q + c_puct * P * sqrt(N_parent + 1) / (1 + N)
              until reaching a position that hasn't been evaluated yet
    evaluate  run the network on it (a batch of such positions at a time)
    backup    add its value to every move on the way down, flipping the sign
              at each ply, since what's good for one side is bad for the other

Q is a move's average value so far, P its policy probability and N how often
it's been visited. A move not yet visited counts as the parent's own value less
a small reduction (first-play urgency), so the search follows likely moves
deeper rather than trying every move once. Finished positions (mate, stalemate,
insufficient material, threefold repetition, fifty moves) are scored by the
rules, not the network.

To fill a batch, every selection counts as a loss until its real value arrives
(a virtual loss), which steers the next selection somewhere else.
"""

import math
import time
from dataclasses import dataclass

import chess
import numpy as np

from ..encoding import encode_board


class Node:
    __slots__ = ("moves", "priors", "value", "visits", "value_sum", "children", "terminal")

    def __init__(self, moves: list[chess.Move], priors: np.ndarray, value: float, terminal: bool = False):
        self.moves = moves
        self.priors = priors
        self.value = value  # for the side to move here, in [-1, 1]
        self.visits = np.zeros(len(moves), dtype=np.int64)
        self.value_sum = np.zeros(len(moves), dtype=np.float64)  # per move, for the side to move here
        self.children: list = [None] * len(moves)
        self.terminal = terminal

    @classmethod
    def ended(cls, value: float) -> "Node":
        return cls([], np.zeros(0), value, terminal=True)


_PENDING = object()  # a child whose evaluation is waiting in the current batch


@dataclass
class Tree:
    """What the search learned about the root's moves."""
    visits: np.ndarray
    value_sum: np.ndarray  # for the side to move at the root
    nodes: int
    depth: int


def outcome(board: chess.Board) -> tuple[list[chess.Move], float | None]:
    """The legal moves, and the value for the side to move if the game is over (else None)."""
    moves = list(board.legal_moves)
    if not moves:
        return moves, (-1.0 if board.is_check() else 0.0)
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3):
        return moves, 0.0
    return moves, None


def _select(node: Node, c_puct: float, fpu_reduction: float) -> int:
    visits = node.visits
    visited = visits > 0
    fpu = node.value - fpu_reduction * math.sqrt(float(node.priors[visited].sum()))
    q = np.where(visited, node.value_sum / np.maximum(visits, 1), fpu)
    u = c_puct * node.priors * math.sqrt(int(visits.sum()) + 1) / (1 + visits)
    return int(np.argmax(q + u))


def _backup(path: list[tuple[Node, int]], leaf_value: float) -> None:
    """`leaf_value` is for the side to move at the end of `path`."""
    v = -leaf_value
    for node, i in reversed(path):
        node.value_sum[i] += 1 + v  # take back the virtual loss, add the real value
        v = -v


def _undo(path: list[tuple[Node, int]]) -> None:
    for node, i in path:
        node.visits[i] -= 1
        node.value_sum[i] += 1


def search(network, board: chess.Board, root_eval, max_nodes: int, deadline: float,
           c_puct: float = 2.0, batch: int = 8, fpu_reduction: float = 0.3) -> Tree:
    """Search from `board` (not over) until `max_nodes` positions or the `deadline` (time.monotonic())."""
    board = board.copy()
    root = Node(root_eval.moves, root_eval.priors, root_eval.value)
    nodes, depth = 1, 0
    while nodes < max_nodes and time.monotonic() < deadline:
        pending = []  # (path, encoded position, black to move, legal moves)
        for _ in range(max(1, min(batch, max_nodes - nodes))):
            path: list[tuple[Node, int]] = []
            node = root
            while True:
                i = _select(node, c_puct, fpu_reduction)
                node.visits[i] += 1
                node.value_sum[i] -= 1  # virtual loss
                path.append((node, i))
                board.push(node.moves[i])
                child = node.children[i]
                if child is None or child is _PENDING or child.terminal:
                    break
                node = child
            depth = max(depth, len(path))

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
                    nodes += 1
            else:  # a finished position, reached again
                _backup(path, child.value)
                nodes += 1
            for _ in path:
                board.pop()
            if collided:
                break

        if pending:
            evals = network.evaluate_encoded([p[1] for p in pending], [p[2] for p in pending],
                                             [p[3] for p in pending])
            for (path, _, _, moves), ev in zip(pending, evals):
                parent, i = path[-1]
                parent.children[i] = Node(moves, ev.priors, ev.value)
                _backup(path, ev.value)
            nodes += len(pending)
    return Tree(root.visits.copy(), root.value_sum.copy(), nodes, depth)
