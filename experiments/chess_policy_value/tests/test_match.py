import io
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn

import torch

from chess_policy_value.encoding import NUM_MOVES, encode_move
from chess_policy_value.match import (
    PolicyPlayer, fit_rating, game_record, material_lead, play_game, run_matches, sample_openings,
)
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
        score, board, ending = play_game(scripted(["f3", "g4"]), scripted(["e5", "Qh4#"]), chess.STARTING_FEN, True)
        self.assertEqual((score, len(board.move_stack), ending), (0.0, 4, "checkmate"))

    def test_network_wins_as_black(self):
        score, _, _ = play_game(scripted(["e5", "Qh4#"]), scripted(["f3", "g4"]), chess.STARTING_FEN, False)
        self.assertEqual(score, 1.0)

    def test_move_limit_is_a_draw(self):
        shuffle = lambda board: next(m for m in board.legal_moves if board.piece_type_at(m.from_square) == chess.KNIGHT)
        score, board, ending = play_game(shuffle, shuffle, chess.STARTING_FEN, True, max_plies=6)
        self.assertEqual((score, len(board.move_stack), ending), (0.5, 6, "move limit"))

    def test_a_repetition_one_move_away_does_not_end_the_game(self):
        # After 4. Ng1, Black could reach the start position a third time with Ng8,
        # but plays e6 instead, so the game goes on to the move limit.
        white = scripted(["Nf3", "Ng1", "Nf3", "Ng1"])
        black = scripted(["Nf6", "Ng8", "Nf6", "e6"])
        score, board, ending = play_game(white, black, chess.STARTING_FEN, True, max_plies=8)
        self.assertEqual((score, len(board.move_stack), ending), (0.5, 8, "move limit"))

    def test_a_third_occurrence_ends_the_game(self):
        white = scripted(["Nf3", "Ng1", "Nf3", "Ng1"])
        black = scripted(["Nf6", "Ng8", "Nf6", "Ng8"])
        score, board, ending = play_game(white, black, chess.STARTING_FEN, True)
        self.assertEqual((score, len(board.move_stack), ending), (0.5, 8, "threefold_repetition"))

    def test_fifty_moves_end_the_game_once_reached(self):
        start = "4k3/8/8/8/8/8/8/R3K3 w - - 99 80"  # one quiet move away
        score, board, ending = play_game(scripted(["Ra2"]), scripted([]), start, True)
        self.assertEqual((score, len(board.move_stack), ending), (0.5, 1, "fifty_moves"))

    def test_record_reads_back_as_the_game(self):
        start = chess.Board()
        start.push_san("f3")  # games start from an opening position, not the initial one
        score, board, ending = play_game(scripted(["e5", "Qh4#"]), scripted(["g4"]), start.fen(), False)
        moves = [m.uci() for m in board.move_stack]
        game = chess.pgn.read_game(io.StringIO(game_record("model-1.pt", 1500, start.fen(), False, score, moves, ending)))
        self.assertEqual(game.headers["White"], "Stockfish UCI_Elo 1500")
        self.assertEqual(game.headers["Black"], "model-1.pt")
        self.assertEqual(game.headers["Result"], "0-1")
        self.assertEqual(game.headers["Termination"], "checkmate")
        self.assertEqual(game.headers["FEN"], start.fen())
        self.assertEqual([m.uci() for m in game.mainline_moves()], moves)

    def test_record_of_a_draw_with_the_network_white(self):
        record = game_record("m.pt", 1320, chess.STARTING_FEN, True, 0.5, ["g1f3"], "threefold_repetition")
        game = chess.pgn.read_game(io.StringIO(record))
        self.assertEqual((game.headers["White"], game.headers["Result"]), ("m.pt", "1/2-1/2"))

    def test_untrained_network_plays_legal_moves(self):
        player = PolicyPlayer(ChessNet(blocks=1, channels=8).eval())
        board = chess.Board()
        for _ in range(20):
            if board.is_game_over():
                break
            move = player.choose(board)
            self.assertIn(move, board.legal_moves)
            board.push(move)



class Preferring:
    """A stand-in network whose policy ranks the given UCI moves first, in order."""

    def __init__(self, *ucis):
        self.ucis = ucis

    def __call__(self, squares, meta, rule50):
        logits = torch.zeros(1, NUM_MOVES)
        for rank, uci in enumerate(self.ucis):
            move = chess.Move.from_uci(uci)
            logits[0, encode_move(move, black_to_move=False)] = 10.0 - rank
        return logits, torch.zeros(1, 3)


def board_after(fen: str, *ucis: str) -> chess.Board:
    board = chess.Board(fen)
    for uci in ucis:
        board.push_uci(uci)
    return board


class AvoidDrawsTest(unittest.TestCase):
    QUEEN_UP = "k7/3Q4/1K6/8/8/8/8/8 w - - 0 1"  # Qc7 stalemates, Qd8 mates
    ROOK_UP = "7k/8/8/8/8/8/8/R5K1 w - - 0 1"
    LEVEL = "7k/p7/8/8/8/8/P7/6K1 w - - 0 1"

    def test_material_lead_is_from_the_movers_side(self):
        self.assertEqual(material_lead(chess.Board(self.QUEEN_UP)), 9)
        self.assertEqual(material_lead(chess.Board(self.QUEEN_UP.replace(" w ", " b "))), -9)
        self.assertEqual(material_lead(chess.Board(self.LEVEL)), 0)

    def test_skips_a_stalemate_when_ahead(self):
        board = chess.Board(self.QUEEN_UP)
        net = Preferring("d7c7", "d7d8")
        self.assertEqual(PolicyPlayer(net).choose(board).uci(), "d7c7")
        self.assertEqual(PolicyPlayer(net, avoid_draws=True).choose(board).uci(), "d7d8")

    def test_skips_a_repeated_position_when_ahead(self):
        board = board_after(self.ROOK_UP, "a1a2", "h8g8", "a2a1", "g8h8")
        net = Preferring("a1a2", "a1a7")
        self.assertEqual(PolicyPlayer(net).choose(board).uci(), "a1a2")
        self.assertEqual(PolicyPlayer(net, avoid_draws=True).choose(board).uci(), "a1a7")
        self.assertEqual(len(board.move_stack), 4)  # the board is left as it was

    def test_a_new_position_is_played_as_usual(self):
        board = chess.Board(self.ROOK_UP)
        self.assertEqual(PolicyPlayer(Preferring("a1a2"), avoid_draws=True).choose(board).uci(), "a1a2")

    def test_level_material_keeps_the_repetition(self):
        board = board_after(self.LEVEL, "g1f1", "h8g8", "f1g1", "g8h8")
        net = Preferring("g1f1", "g1h1")
        self.assertEqual(PolicyPlayer(net, avoid_draws=True).choose(board).uci(), "g1f1")


@unittest.skipUnless(shutil.which("stockfish"), "stockfish not installed")
class StockfishTest(unittest.TestCase):
    def test_matches_finish_and_tally(self):
        # Workers must exit cleanly once the games are done; this used to hang there.
        tmp = Path(tempfile.mkdtemp())
        try:
            save_model(ChessNet(blocks=1, channels=8).eval(), tmp / "model-00000.0M.pt", positions=0)
            result = run_matches(tmp / "model-00000.0M.pt", [chess.STARTING_FEN], [1320, 1600],
                                 shutil.which("stockfish"), movetime=0.01, workers=2, pgn=tmp / "games.pgn")
            self.assertEqual(sum(level["games"] for level in result["levels"].values()), 4)
            self.assertEqual(result["positions"], 0)
            with open(tmp / "games.pgn") as f:
                games = list(iter(lambda: chess.pgn.read_game(f), None))
            self.assertEqual(len(games), 4)
            mean_plies = sum(len(list(g.mainline_moves())) for g in games) / 4
            self.assertAlmostEqual(mean_plies, result["mean_plies"], delta=0.05)
            self.assertTrue(all(g.headers["Result"] in ("1-0", "0-1", "1/2-1/2") for g in games))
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
