"""Turn chess positions and moves into small integer arrays, and back.

Every position is stored from the point of view of the side to move. When Black
is to move, the board is flipped top to bottom and the colours are swapped, so
the network always sees "my pieces" moving up the board. It never has to learn
the game twice, once for each colour.

A stored position is:

    squares  uint8[64]  0 = empty, 1-6 = my pawn..king, 7-12 = their pawn..king,
                        indexed like python-chess squares (0 = a1, 63 = h8)
                        after the flip
    meta     uint8      bits 0-3 castling rights (my O-O, my O-O-O, their O-O,
                        their O-O-O); bits 4-7 en passant file + 1, or 0 if none
    rule50   uint8      half-moves since the last capture or pawn move (capped)

A move is one index into a fixed list of NUM_MOVES moves: from-square x
to-square (queen promotions included), followed by 72 underpromotions.
"""

import chess
import numpy as np

NUM_PIECE_CODES = 13  # empty + 6 piece types x 2 sides
NUM_MOVES = 64 * 64 + 8 * 3 * 3  # 4168
UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)

# Value-head classes, from the point of view of the side to move.
WIN, DRAW, LOSS = 0, 1, 2
# A position with no game result (e.g. chessbench.py's): PyTorch's cross-entropy
# skips targets of -100 by default, so the value loss ignores these rows.
NO_RESULT = -100


def _flip(square: int, black: bool) -> int:
    return square ^ 56 if black else square


def encode_board(board: chess.Board) -> tuple[np.ndarray, int, int]:
    """Return (squares, meta, rule50) for the side to move."""
    squares = np.zeros(64, dtype=np.uint8)
    meta, rule50 = encode_board_into(board, squares)
    return squares, meta, rule50


def encode_board_into(board: chess.Board, squares: np.ndarray) -> tuple[int, int]:
    """Fill a zeroed uint8[64] with the side-to-move view; return (meta, rule50).

    Writes into a row of a larger array so preprocessing doesn't allocate one
    small array per position.
    """
    me = board.turn
    black = me == chess.BLACK
    for color, offset in ((me, 0), (not me, 6)):
        for piece_type in range(1, 7):
            code = piece_type + offset
            for square in chess.scan_forward(board.pieces_mask(piece_type, color)):
                squares[_flip(square, black)] = code

    meta = (
        board.has_kingside_castling_rights(me)
        | board.has_queenside_castling_rights(me) << 1
        | board.has_kingside_castling_rights(not me) << 2
        | board.has_queenside_castling_rights(not me) << 3
    )
    if board.ep_square is not None and board.has_legal_en_passant():
        meta |= (chess.square_file(board.ep_square) + 1) << 4
    return meta, min(board.halfmove_clock, 255)


def decode_board(squares: np.ndarray, meta: int, rule50: int, ply: int) -> chess.Board:
    """Rebuild a python-chess board from a stored position.

    The stored view doesn't say which colour is to move, so `ply` (half-moves
    played from the standard start) supplies it: White moves on even plies.
    """
    black = ply % 2 == 1
    me, them = (chess.BLACK, chess.WHITE) if black else (chess.WHITE, chess.BLACK)
    board = chess.Board(None)
    for stored, code in enumerate(squares):
        code = int(code)
        if code:
            color = me if code <= 6 else them
            piece_type = code if code <= 6 else code - 6
            board.set_piece_at(_flip(stored, black), chess.Piece(piece_type, color))
    board.turn = me

    rooks = 0
    for bit, color, side in ((0, me, "k"), (1, me, "q"), (2, them, "k"), (3, them, "q")):
        if meta >> bit & 1:
            back = chess.BB_RANK_1 if color == chess.WHITE else chess.BB_RANK_8
            corner = chess.BB_FILE_H if side == "k" else chess.BB_FILE_A
            rooks |= back & corner
    board.castling_rights = rooks

    ep_file = (meta >> 4) - 1
    if ep_file >= 0:
        board.ep_square = chess.square(ep_file, 5 if me == chess.WHITE else 2)
    board.halfmove_clock = int(rule50)
    board.fullmove_number = ply // 2 + 1
    return board


def encode_move(move: chess.Move, black_to_move: bool) -> int:
    """Index of `move` in the move list, from the mover's point of view."""
    f = _flip(move.from_square, black_to_move)
    t = _flip(move.to_square, black_to_move)
    if move.promotion and move.promotion != chess.QUEEN:
        direction = chess.square_file(t) - chess.square_file(f) + 1  # 0 left, 1 straight, 2 right
        piece = UNDERPROMOTIONS.index(move.promotion)
        return 4096 + (chess.square_file(f) * 3 + direction) * 3 + piece
    return f * 64 + t


def decode_move(index: int, board: chess.Board) -> chess.Move:
    """The move an index stands for in `board` (not checked for legality)."""
    black = board.turn == chess.BLACK
    if index < 4096:
        f, t = divmod(index, 64)
        promotion = None
        if chess.square_rank(t) == 7 and chess.square_rank(f) == 6:
            piece = board.piece_at(_flip(f, black))
            if piece is not None and piece.piece_type == chess.PAWN:
                promotion = chess.QUEEN
        return chess.Move(_flip(f, black), _flip(t, black), promotion)
    i = index - 4096
    piece = UNDERPROMOTIONS[i % 3]
    i //= 3
    direction, file = i % 3, i // 3
    f = chess.square(file, 6)
    t = chess.square(file + direction - 1, 7)
    return chess.Move(_flip(f, black), _flip(t, black), piece)


def legal_move_indices(board: chess.Board) -> tuple[np.ndarray, list[chess.Move]]:
    """Indices of every legal move, and the moves themselves, in the same order."""
    black = board.turn == chess.BLACK
    moves = list(board.legal_moves)
    return np.array([encode_move(m, black) for m in moves], dtype=np.int64), moves


def result_for_mover(result: str, black_to_move: bool) -> int:
    """WIN, DRAW or LOSS for the side to move, given a PGN result string."""
    if result == "1/2-1/2":
        return DRAW
    white_won = result == "1-0"
    return WIN if white_won != black_to_move else LOSS
