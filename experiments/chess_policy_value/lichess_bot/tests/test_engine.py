import json
import tempfile
import time
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

from chess_policy_value.lichess_bot.engine import (ModelCache, Network, PlaySettings, choose_move, expected_score,
                                                   find_checkpoints, move_budget)
from chess_policy_value.lichess_bot.search import outcome
from chess_policy_value.match import PolicyPlayer
from chess_policy_value.model import ChessNet, save_model

# White mates with Qxf7 (scholar's mate).
MATE_IN_ONE = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


def small_network(seed: int = 0) -> Network:
    torch.manual_seed(seed)
    return Network(ChessNet(blocks=1, channels=16).eval())


class BudgetTest(unittest.TestCase):
    def test_a_thirtieth_plus_most_of_the_increment(self):
        self.assertAlmostEqual(move_budget(300_000, 2_000, 60), 300 / 30 + 1.6 - 0.3)

    def test_capped_by_max_seconds(self):
        self.assertEqual(move_budget(3_600_000, 0, 10), 10)

    def test_never_more_than_a_fifth_of_the_clock(self):
        self.assertAlmostEqual(move_budget(5_000, 10_000, 60), 1.0)

    def test_nothing_when_nearly_out_of_time(self):
        self.assertEqual(move_budget(1_500, 0, 10), 0.0)

    def test_correspondence_uses_max_seconds(self):
        self.assertEqual(move_budget(None, 0, 7.5), 7.5)


class EvaluateTest(unittest.TestCase):
    def test_priors_cover_the_legal_moves(self):
        net = small_network()
        board = chess.Board()
        ev = net.evaluate(board)
        self.assertEqual(set(ev.moves), set(board.legal_moves))
        self.assertAlmostEqual(float(ev.priors.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(ev.wdl.sum()), 1.0, places=5)
        self.assertTrue(-1 <= ev.value <= 1)

    def test_policy_mode_plays_what_match_py_plays(self):
        net = small_network()
        player = PolicyPlayer(net.model)
        board = chess.Board()
        for _ in range(12):  # both colours: Black's positions are flipped
            choice = choose_move(net, board, PlaySettings(mode="policy"), 0)
            self.assertEqual(choice.move, player.choose(board))
            board.push(choice.move)

    def test_expected_score(self):
        self.assertAlmostEqual(expected_score([0.5, 0.3, 0.2]), 0.65)


class ChooseTest(unittest.TestCase):
    def test_search_finds_mate_the_policy_misses(self):
        net = small_network()
        board = chess.Board(MATE_IN_ONE)
        self.assertNotEqual(choose_move(net, board, PlaySettings(mode="policy"), 30).san, "Qxf7#")
        choice = choose_move(net, board, PlaySettings(mode="search", max_nodes=400), 30)
        self.assertEqual(choice.san, "Qxf7#")
        self.assertGreater(choice.expected_score, 0.99)
        self.assertLessEqual(choice.nodes, 400 + 8)

    def test_search_stops_at_the_deadline(self):
        net = small_network()
        start = time.monotonic()
        choice = choose_move(net, chess.Board(), PlaySettings(mode="search", max_nodes=10**9), 0.3)
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertIn(choice.move, chess.Board().legal_moves)
        self.assertGreater(choice.nodes, 1)

    def test_no_budget_means_policy(self):
        choice = choose_move(small_network(), chess.Board(), PlaySettings(mode="search"), 0.0)
        self.assertEqual(choice.nodes, 1)

    def test_temperature_varies_the_opening_only(self):
        net = small_network()
        rng = np.random.default_rng(0)
        settings = PlaySettings(mode="policy", temperature=1.0, temperature_plies=4)
        early = {choose_move(net, chess.Board(), settings, 0, rng).san for _ in range(30)}
        self.assertGreater(len(early), 3)
        late = chess.Board()
        for san in ["e4", "e5", "Nf3", "Nc6"]:
            late.push_san(san)
        self.assertEqual(len({choose_move(net, late, settings, 0, rng).san for _ in range(10)}), 1)

    def test_rules_end_the_game_in_search(self):
        self.assertEqual(outcome(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"))[1], -1.0)  # mated
        self.assertEqual(outcome(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"))[1], 0.0)  # stalemate
        self.assertIsNone(outcome(chess.Board())[1])


class CheckpointTest(unittest.TestCase):
    def test_finds_checkpoints_with_their_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            run = runs / "2026-11-10x128"
            run.mkdir()
            for name in ["model-00025.0M.pt", "model-00050.0M.pt"]:
                save_model(ChessNet(blocks=1, channels=8), run / name, positions=1)
            (run / "eval.jsonl").write_text(json.dumps({"model": "model-00050.0M.pt", "policy_accuracy": 0.5}) + "\n")
            (run / "matches.jsonl").write_text(json.dumps({"model": "model-00050.0M.pt", "rating": 1700, "rating_95": 50}) + "\n{\"partial")
            found = {c["name"]: c for c in find_checkpoints(runs)}
            self.assertEqual(set(found), {"model-00025.0M.pt", "model-00050.0M.pt"})
            self.assertEqual(found["model-00050.0M.pt"]["id"], "2026-11-10x128/model-00050.0M.pt")
            self.assertEqual(found["model-00050.0M.pt"]["positions_m"], 50.0)
            self.assertEqual(found["model-00050.0M.pt"]["accuracy"], 0.5)
            self.assertEqual(found["model-00050.0M.pt"]["ratings"], {"ladder": [1700, 50]})
            self.assertIsNone(found["model-00025.0M.pt"]["accuracy"])

            # A re-scored ladder replaces matches.jsonl entirely, even for checkpoints it doesn't cover.
            rows = [{"model": "model-00025.0M.pt", "rating": 1900, "rating_95": 60},
                    {"model": "model-00050.0M.pt", "rating": 1800, "rating_95": 40}]
            (run / "matches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (run / "matches-ladder.jsonl").write_text(json.dumps({"model": "model-00050.0M.pt", "rating": 1600, "rating_95": 40}) + "\n")
            (run / "matches-search.jsonl").write_text(json.dumps({"model": "model-00050.0M.pt", "rating": 2000}) + "\n")
            found = {c["name"]: c for c in find_checkpoints(runs)}
            self.assertEqual(found["model-00050.0M.pt"]["ratings"], {"ladder": [1600, 40], "search": [2000, None]})
            self.assertEqual(found["model-00025.0M.pt"]["ratings"], {})

            cache = ModelCache(runs, keep=1)
            first = cache.get("2026-11-10x128/model-00025.0M.pt")
            self.assertIs(cache.get("2026-11-10x128/model-00025.0M.pt", "cpu"), first)
            cache.get("2026-11-10x128/model-00050.0M.pt")
            self.assertEqual(cache.loaded(), ["2026-11-10x128/model-00050.0M.pt on cpu"])


if __name__ == "__main__":
    unittest.main()
