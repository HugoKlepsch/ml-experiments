import math
import shutil
import tempfile
import unittest
from pathlib import Path

import chess

from chess_policy_value.match import PolicyPlayer, fit_rating, play_game, run_matches, sample_openings
from chess_policy_value.model import ChessNet, save_model
from chess_policy_value.preprocess import preprocess
from chess_policy_value.tests.test_preprocess import GOOD_MOVES, game


class RatingTest(unittest.TestCase):
    def test_even_score_means_equal_rating(self):
        rating, stderr = fit_rating([(1500, 1), (1500, 0), (1500, 0.5), (1500, 0.5)])
        self.assertAlmostEqual(rating, 1500, places=3)
        self.assertTrue(math.isfinite(stderr))

    def test_three_to_one_is_191_points(self):
        rating, _ = fit_rating([(2000, 1)] * 3 + [(2000, 0)])
        self.assertAlmostEqual(rating, 2000 + 400 * math.log10(3), places=2)

    def test_combines_levels(self):
        # 50% against both 1400 and 2200 sits halfway between them.
        rating, _ = fit_rating([(1400, 1), (1400, 0), (2200, 1), (2200, 0)])
        self.assertAlmostEqual(rating, 1800, places=2)

    def test_clean_sweep_is_pinned(self):
        self.assertEqual(fit_rating([(1500, 1), (1800, 1)])[0], 2600)
        self.assertEqual(fit_rating([(1500, 0), (1800, 0)])[0], 700)


def scripted(moves):
    it = iter(moves)
    return lambda board: board.parse_san(next(it))


class GameTest(unittest.TestCase):
    def test_network_loses_fools_mate(self):
        score, plies, ending = play_game(scripted(["f3", "g4"]), scripted(["e5", "Qh4#"]), chess.STARTING_FEN, True)
        self.assertEqual((score, plies, ending), (0.0, 4, "checkmate"))

    def test_network_wins_as_black(self):
        score, _, _ = play_game(scripted(["e5", "Qh4#"]), scripted(["f3", "g4"]), chess.STARTING_FEN, False)
        self.assertEqual(score, 1.0)

    def test_move_limit_is_a_draw(self):
        shuffle = lambda board: next(m for m in board.legal_moves if board.piece_type_at(m.from_square) == chess.KNIGHT)
        score, plies, ending = play_game(shuffle, shuffle, chess.STARTING_FEN, True, max_plies=6)
        self.assertEqual((score, plies, ending), (0.5, 6, "move limit"))

    def test_untrained_network_plays_legal_moves(self):
        player = PolicyPlayer(ChessNet(blocks=1, channels=8).eval())
        board = chess.Board()
        for _ in range(20):
            if board.is_game_over():
                break
            move = player.choose(board)
            self.assertIn(move, board.legal_moves)
            board.push(move)


@unittest.skipUnless(shutil.which("stockfish"), "stockfish not installed")
class StockfishTest(unittest.TestCase):
    def test_matches_finish_and_tally(self):
        # Workers must exit cleanly once the games are done; this used to hang there.
        tmp = Path(tempfile.mkdtemp())
        try:
            save_model(ChessNet(blocks=1, channels=8).eval(), tmp / "model-00000.0M.pt", positions=0)
            result = run_matches(tmp / "model-00000.0M.pt", [chess.STARTING_FEN], [1320, 1600],
                                 shutil.which("stockfish"), movetime=0.01, workers=2)
            self.assertEqual(sum(level["games"] for level in result["levels"].values()), 4)
            self.assertEqual(result["positions"], 0)
        finally:
            shutil.rmtree(tmp)


class OpeningsTest(unittest.TestCase):
    def test_openings_come_from_test_games_after_four_moves(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            pgn = tmp / "g.pgn"
            pgn.write_text(game(site="https://lichess.org/a") + game(site="https://lichess.org/b",
                                                                    moves=GOOD_MOVES.replace("3. Bb5", "3. Bc4")))
            preprocess(str(pgn), tmp / "out", workers=1, test_per_mille=1000)
            fens = sample_openings([tmp / "out"], 1)
            board = chess.Board(fens[0])
            self.assertEqual(board.fullmove_number, 5)
            self.assertEqual(board.turn, chess.WHITE)
            with self.assertRaises(SystemExit):
                sample_openings([tmp / "out"], 3)  # only two distinct openings exist
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
