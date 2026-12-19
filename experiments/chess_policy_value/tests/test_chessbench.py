import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import chess
import numpy as np
import torch

from chess_policy_value import chessbench, recompress
from chess_policy_value.data import load_shards, shard_paths
from chess_policy_value.encoding import NO_RESULT, decode_board, decode_move, encode_board, encode_move
from chess_policy_value.model import ChessNet
from chess_policy_value.preprocess import FIELDS
from chess_policy_value.train import Trainer, losses

# (FEN, Stockfish's move) records, one of them illegal.
RECORDS = [
    (chess.STARTING_FEN, "e2e4"),
    ("r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R b KQkq - 4 8", "e8g8"),  # Black castles
    ("8/1P6/8/8/8/2k5/8/K7 w - - 0 61", "b7b8n"),                                  # underpromotion
    ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"),      # en passant
    (chess.STARTING_FEN, "e2e5"),                                                 # illegal
    ("8/8/8/8/8/2k5/1p6/K7 b - - 3 70", "b2b1q"),                                 # Black promotes
]


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def write_bag(path: Path, records) -> None:
    """A .bag file as ChessBench writes them: records, their end offsets, the index's start."""
    data, ends = bytearray(), []
    for fen, move in records:
        data += varint(len(fen)) + fen.encode() + move.encode()
        ends.append(len(data))
    index_start = len(data)
    data += struct.pack(f"<{len(ends)}q", *ends) + struct.pack("<Q", index_start)
    path.write_bytes(bytes(data))


class ChessBenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.bag = self.dir / "bc.bag"
        write_bag(self.bag, RECORDS)

    def tearDown(self):
        self.tmp.cleanup()

    def convert(self, *args):
        with mock.patch.object(sys, "argv", ["chessbench", str(self.bag), str(self.dir / "out"), *args]):
            chessbench.main()
        return shard_paths(self.dir / "out", args[args.index("--split") + 1])

    def test_rows_match_our_encoding(self):
        paths = self.convert("--split", "train", "--workers", "1")
        rows = load_shards(paths)
        legal = [(i, fen, uci) for i, (fen, uci) in enumerate(RECORDS) if uci != "e2e5"]
        self.assertEqual(len(rows["move"]), len(legal))
        for j, (index, fen, uci) in enumerate(legal):
            board = chess.Board(fen)
            black = board.turn == chess.BLACK
            squares, meta, rule50 = encode_board(board)
            np.testing.assert_array_equal(rows["squares"][j], squares)
            self.assertEqual((rows["meta"][j], rows["rule50"][j]), (meta, rule50))
            self.assertEqual(rows["move"][j], encode_move(chess.Move.from_uci(uci), black))
            self.assertEqual(rows["game"][j], index)
            self.assertEqual(rows["result"][j], NO_RESULT)
            self.assertEqual(rows["elo"][j], 0)
            back = decode_board(rows["squares"][j], int(rows["meta"][j]), int(rows["rule50"][j]), int(rows["ply"][j]))
            self.assertEqual(back.fen(), board.fen())
            self.assertEqual(decode_move(int(rows["move"][j]), back).uci(), uci)

    def test_shards_are_compressed_and_resume(self):
        paths = self.convert("--split", "train", "--shard-size", "2", "--workers", "2")
        self.assertEqual([p.name for p in paths], ["train-00000.npz", "train-00001.npz", "train-00002.npz"])
        self.assertTrue(all(recompress.is_compressed(p) for p in paths))
        self.assertEqual(sum(len(np.load(p)["move"]) for p in paths), 5)
        mtimes = [p.stat().st_mtime_ns for p in paths]
        self.convert("--split", "train", "--shard-size", "2", "--workers", "2")
        self.assertEqual([p.stat().st_mtime_ns for p in paths], mtimes)

    def test_limit(self):
        paths = self.convert("--split", "test", "--limit", "3", "--workers", "1")
        self.assertEqual(len(load_shards(paths)["move"]), 3)


class RecompressTest(unittest.TestCase):
    def test_rewrites_uncompressed_shards_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(0)
            arrays = {k: rng.integers(0, 50, (100, *shape)).astype(dtype) for k, (dtype, shape) in FIELDS.items()}
            path = Path(tmp) / "train-00000.npz"
            np.savez(path, **arrays)
            self.assertFalse(recompress.is_compressed(path))
            before, after = recompress.recompress(path)
            self.assertTrue(recompress.is_compressed(path))
            self.assertLess(after, before)
            with np.load(path) as z:
                for k, v in arrays.items():
                    self.assertEqual(z[k].dtype, v.dtype)
                    np.testing.assert_array_equal(z[k], v)
            self.assertEqual(recompress.recompress(path), (after, after))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["train-00000.npz"])


class NoResultTest(unittest.TestCase):
    def batch(self, result):
        g = torch.Generator().manual_seed(0)
        return {
            "squares": torch.randint(0, 13, (4, 64), generator=g).to(torch.uint8),
            "meta": torch.zeros(4, dtype=torch.uint8),
            "rule50": torch.zeros(4, dtype=torch.uint8),
            "move": torch.randint(0, 4096, (4,), generator=g),
            "result": torch.tensor(result, dtype=torch.int8),
        }

    def test_value_loss_skips_positions_without_a_result(self):
        model = ChessNet(blocks=1, channels=8).eval()
        with torch.no_grad():
            _, value_loss, _, _ = losses(model, self.batch([NO_RESULT, 0, NO_RESULT, 2]))
        self.assertEqual(value_loss[0].item(), 0)
        self.assertEqual(value_loss[2].item(), 0)
        self.assertGreater(value_loss[1].item(), 0)

    def test_policy_only_training_leaves_the_value_head_alone(self):
        model = ChessNet(blocks=1, channels=8)
        # Parameters only: batch norm's running statistics follow the trunk, as they should.
        value_before = {k: v.detach().clone() for k, v in model.value.named_parameters()}
        policy_before = {k: v.detach().clone() for k, v in model.policy.named_parameters()}
        trainer = Trainer(model, torch.device("cpu"), lr=1e-2, value_weight=0)
        for _ in range(3):
            trainer.step(self.batch([NO_RESULT] * 4), 1e-2)
        for k, v in model.value.named_parameters():
            torch.testing.assert_close(v, value_before[k], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(v, policy_before[k]) for k, v in model.policy.named_parameters()))


if __name__ == "__main__":
    unittest.main()
