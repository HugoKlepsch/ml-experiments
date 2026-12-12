import random
import unittest

import chess

from chess_policy_value.encoding import (
    DRAW, LOSS, NUM_MOVES, WIN, decode_board, decode_move, encode_board, encode_move, legal_move_indices,
    result_for_mover,
)


def random_positions(games=30, max_plies=120, seed=0):
    """Positions from seeded random games, with promotions and en passant along the way."""
    rng = random.Random(seed)
    for _ in range(games):
        board = chess.Board()
        for _ in range(max_plies):
            yield board.copy()
            moves = list(board.legal_moves)
            if not moves:
                break
            # Prefer pawn moves now and then so games reach promotions and en passant.
            pawn_moves = [m for m in moves if board.piece_type_at(m.from_square) == chess.PAWN]
            board.push(rng.choice(pawn_moves if pawn_moves and rng.random() < 0.5 else moves))


class BoardTest(unittest.TestCase):
    def test_round_trip_through_the_stored_form(self):
        for board in random_positions():
            squares, meta, rule50 = encode_board(board)
            self.assertEqual(decode_board(squares, meta, rule50, board.ply()).fen(), board.fen())

    def test_colours_are_seen_from_the_side_to_move(self):
        # A position and its mirror image (flipped, colours swapped) look the same to the network.
        for board in random_positions(games=5):
            a, b = encode_board(board), encode_board(board.mirror())
            self.assertEqual(a[0].tolist(), b[0].tolist())
            self.assertEqual(a[1:], b[1:])

    def test_start_position(self):
        squares, meta, rule50 = encode_board(chess.Board())
        self.assertEqual(squares[chess.E1], 6)  # my king
        self.assertEqual(squares[chess.E8], 12)  # their king
        self.assertEqual(squares[chess.A2], 1)  # my pawn
        self.assertEqual(meta, 0b1111)  # all four castling rights, no en passant
        self.assertEqual(rule50, 0)

    def test_en_passant_only_when_it_can_be_played(self):
        board = chess.Board()
        board.push_san("e4")
        self.assertEqual(encode_board(board)[1] >> 4, 0)  # no black pawn can take on e3
        board = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
        board.push_san("e4")
        self.assertEqual(encode_board(board)[1] >> 4, chess.FILE_NAMES.index("e") + 1)


class MoveTest(unittest.TestCase):
    def test_every_legal_move_round_trips_to_a_distinct_index(self):
        for board in random_positions():
            indices, moves = legal_move_indices(board)
            self.assertEqual(len(set(indices.tolist())), len(moves))
            for index, move in zip(indices.tolist(), moves):
                self.assertTrue(0 <= index < NUM_MOVES)
                self.assertEqual(decode_move(index, board), move)

    def test_mirrored_moves_share_an_index(self):
        self.assertEqual(
            encode_move(chess.Move.from_uci("e2e4"), black_to_move=False),
            encode_move(chess.Move.from_uci("e7e5"), black_to_move=True),
        )

    def test_promotions(self):
        board = chess.Board("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        queen = chess.Move.from_uci("a7a8q")
        self.assertLess(encode_move(queen, False), 4096)  # queen promotion is a plain from-to move
        for uci in ("a7a8n", "a7b8r", "a7b8b"):
            move = chess.Move.from_uci(uci)
            index = encode_move(move, False)
            self.assertGreaterEqual(index, 4096)
            self.assertEqual(decode_move(index, board), move)


class ResultTest(unittest.TestCase):
    def test_result_for_each_side(self):
        self.assertEqual(result_for_mover("1-0", black_to_move=False), WIN)
        self.assertEqual(result_for_mover("1-0", black_to_move=True), LOSS)
        self.assertEqual(result_for_mover("0-1", black_to_move=True), WIN)
        self.assertEqual(result_for_mover("1/2-1/2", black_to_move=False), DRAW)


if __name__ == "__main__":
    unittest.main()
