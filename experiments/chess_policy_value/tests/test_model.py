import shutil
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

from chess_policy_value.bench import random_batches
from chess_policy_value.encoding import NUM_MOVES, encode_board
from chess_policy_value.model import NUM_PLANES, ChessNet, load_model, save_model, to_planes
from chess_policy_value.train import PHASES, Trainer, learning_rate, to_device


def planes_for(fen):
    squares, meta, rule50 = encode_board(chess.Board(fen))
    return to_planes(torch.from_numpy(squares)[None], torch.tensor([meta]), torch.tensor([rule50]))[0]


class PlanesTest(unittest.TestCase):
    def test_start_position(self):
        planes = planes_for(chess.STARTING_FEN)
        self.assertEqual(planes.shape, (NUM_PLANES, 8, 8))
        self.assertEqual(planes[0].sum(), 8)  # my pawns
        self.assertEqual(planes[0, 1].sum(), 8)  # all on the second rank
        self.assertEqual(planes[11, 7, 4], 1)  # their king on e8
        self.assertTrue(torch.all(planes[12:16] == 1))  # every castling right
        self.assertEqual(planes[16].sum(), 0)  # no en passant
        self.assertTrue(torch.all(planes[18] == 1))

    def test_en_passant_square(self):
        # White just played e2-e4 and Black's d4 pawn can take: Black to move sees the
        # target flipped onto its own sixth rank, e-file.
        planes = planes_for("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1")
        self.assertEqual(planes[16].sum(), 1)
        self.assertEqual(planes[16, 5, 4], 1)


class ModelTest(unittest.TestCase):
    def test_output_shapes(self):
        model = ChessNet(blocks=1, channels=8)
        batch = to_device(next(random_batches(3)), torch.device("cpu"))
        policy, value = model(batch["squares"], batch["meta"], batch["rule50"])
        self.assertEqual(policy.shape, (3, NUM_MOVES))
        self.assertEqual(value.shape, (3, 3))

    def test_training_fits_a_fixed_batch(self):
        torch.manual_seed(0)
        trainer = Trainer(ChessNet(blocks=1, channels=16), torch.device("cpu"), lr=3e-3)
        batch = to_device(next(random_batches(32)), torch.device("cpu"))
        first = trainer.step(batch, 3e-3)[0].item()
        for _ in range(60):
            last = trainer.step(batch, 3e-3)[0].item()
        self.assertLess(last, first / 2)

    def test_evaluate_breaks_down_by_move_number(self):
        trainer = Trainer(ChessNet(blocks=1, channels=8), torch.device("cpu"))
        arrays = next(random_batches(50))
        arrays["ply"] = np.arange(0, 150, 3, dtype=np.uint16)
        metrics = trainer.evaluate(arrays, batch_size=16)
        self.assertEqual(metrics["scored"], 50)
        self.assertEqual(list(metrics["by_move_number"]), [p[0] for p in PHASES])
        self.assertEqual(sum(m["scored"] for m in metrics["by_move_number"].values()), 50)
        self.assertEqual(metrics["by_move_number"]["1-10"]["scored"], 7)  # plies 0, 3, ..., 18

    def test_learning_rate_schedule(self):
        self.assertAlmostEqual(learning_rate(0, 1000, 1.0, 100), 0.01)
        self.assertAlmostEqual(learning_rate(99, 1000, 1.0, 100), 1.0)
        self.assertAlmostEqual(learning_rate(1000, 1000, 1.0, 100), 0.0)

    def test_save_and_load(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            model = ChessNet(blocks=1, channels=8).eval()
            save_model(model, tmp / "m.pt", positions=123)
            loaded, checkpoint = load_model(tmp / "m.pt")
            self.assertEqual(checkpoint["positions"], 123)
            batch = to_device(next(random_batches(2)), torch.device("cpu"))
            args = (batch["squares"], batch["meta"], batch["rule50"])
            self.assertTrue(torch.allclose(model(*args)[0], loaded(*args)[0]))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
