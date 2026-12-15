import math
import shutil
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn

from chess_policy_value.duel import duel, elo_difference
from chess_policy_value.model import ChessNet, save_model


class EloTest(unittest.TestCase):
    def test_even_score_is_no_difference(self):
        elo, interval = elo_difference([1, 0, 0.5, 0.5])
        self.assertAlmostEqual(elo, 0)
        self.assertTrue(math.isfinite(interval))

    def test_three_to_one_is_191_points(self):
        self.assertAlmostEqual(elo_difference([1, 1, 1, 0])[0], 400 * math.log10(3))

    def test_interval_shrinks_with_games(self):
        few = elo_difference([1, 0, 1, 0.5] * 10)[1]
        many = elo_difference([1, 0, 1, 0.5] * 100)[1]
        self.assertAlmostEqual(few / many, math.sqrt(399 / 39), places=6)

    def test_clean_sweep_is_pinned(self):
        self.assertEqual(elo_difference([1, 1])[0], 800)
        self.assertEqual(elo_difference([0, 0])[0], -800)


class DuelTest(unittest.TestCase):
    def test_each_opening_is_played_with_both_colours(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            for name, seed in (("a", 0), ("b", 1)):
                (tmp / name).mkdir()
                save_model(ChessNet(blocks=1, channels=8).eval(), tmp / name / "model-00000.0M.pt", positions=seed)
            result = duel(tmp / "a" / "model-00000.0M.pt", tmp / "b" / "model-00000.0M.pt", [chess.STARTING_FEN],
                          nodes=4, workers=1, device="cpu", pgn=tmp / "games.pgn")
            self.assertEqual((result["games"], result["wins"] + result["draws"] + result["losses"]), (2, 2))
            self.assertEqual(result["a"], "a/model-00000.0M.pt")
            with open(tmp / "games.pgn") as f:
                games = list(iter(lambda: chess.pgn.read_game(f), None))
            self.assertEqual([g.headers["White"] for g in games], ["a/model-00000.0M.pt", "b/model-00000.0M.pt"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
