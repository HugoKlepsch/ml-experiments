import argparse
import json
import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import chess
import numpy as np

from chess_policy_value import train
from chess_policy_value.data import load_shards, shard_paths
from chess_policy_value.encoding import decode_move
from chess_policy_value.lichess_bot.engine import Evaluation
from chess_policy_value.lichess_bot.search import search
from chess_policy_value.model import ChessNet, save_model
from chess_policy_value.preprocess import preprocess
from chess_policy_value.reanalyse import TOP_MOVES, board_at, run, search_choice, search_many, targets
from chess_policy_value.tests.test_preprocess import game


class HashNetwork:
    """A stand-in network whose output depends only on the position, whatever batch it arrives in."""

    def evaluate_encoded(self, encoded, black, moves):
        out = []
        for (squares, meta, rule50), legal in zip(encoded, moves):
            rng = np.random.default_rng(zlib.crc32(squares.tobytes() + bytes([meta, rule50])))
            out.append(Evaluation(legal, rng.dirichlet(np.full(len(legal), 0.5)), rng.dirichlet(np.ones(3))))
        return out

    def evaluate(self, board):
        from chess_policy_value.encoding import encode_board
        return self.evaluate_encoded([encode_board(board)], [board.turn == chess.BLACK], [list(board.legal_moves)])[0]


def positions():
    boards = [chess.Board(), chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 2 4")]
    board = chess.Board()
    for san in ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3"]:
        board.push_san(san)
    boards.append(board)  # Black to move
    boards.append(chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"))  # Rd8 mates
    return boards


class SearchManyTest(unittest.TestCase):
    def test_each_tree_is_searched_as_search_would_alone(self):
        network = HashNetwork()
        boards = positions()
        for batch in (1, 8):
            alone = [search(network, b, network.evaluate(b), max_nodes=120, deadline=float("inf"), batch=batch)
                     for b in boards]
            together = search_many(network, boards, max_nodes=120, batch=batch, width=3)
            for board, expected, (root, tree) in zip(boards, alone, together):
                self.assertEqual(root.moves, list(board.legal_moves))
                np.testing.assert_array_equal(tree.visits, expected.visits)
                np.testing.assert_allclose(tree.value_sum, expected.value_sum)
                self.assertEqual((tree.nodes, tree.depth), (expected.nodes, expected.depth))

    def test_search_finds_mate_in_one(self):
        board = positions()[3]
        (root, tree), = search_many(HashNetwork(), [board], max_nodes=400)
        self.assertEqual(root.moves[search_choice(tree)], chess.Move.from_uci("d1d8"))

    def test_targets_are_the_most_visited_moves(self):
        board = positions()[2]
        (root, tree), = search_many(HashNetwork(), [board], max_nodes=300)
        moves, shares, value = targets(root.moves, tree, black=True)
        kept = int((shares > 0).sum())
        self.assertEqual(kept, min(TOP_MOVES, int((tree.visits > 0).sum())))
        self.assertTrue(np.all(np.diff(shares[:kept].astype(np.float32)) <= 0))
        self.assertLessEqual(float(shares.astype(np.float32).sum()), 1.001)
        self.assertTrue(np.all(moves[kept:] == 0))
        self.assertEqual(decode_move(int(moves[0]), board), root.moves[int(np.argmax(tree.visits))])
        self.assertTrue(all(decode_move(int(m), board) in board.legal_moves for m in moves[:kept]))
        self.assertTrue(-1 <= value <= 1)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        pgn = "".join(game(site=f"https://lichess.org/{s}") for s in "abcdef")  # 6 x 20 positions
        (self.tmp / "a.pgn").write_text(pgn)
        preprocess(str(self.tmp / "a.pgn"), self.tmp / "data", workers=1, shard_size=40, test_per_mille=0)
        preprocess(str(self.tmp / "a.pgn"), self.tmp / "held", workers=1, shard_size=40, test_per_mille=1000)
        for path in shard_paths(self.tmp / "held", "test"):
            shutil.copy(path, self.tmp / "data" / path.name)
        self.model = self.tmp / "model-00000.0M.pt"
        save_model(ChessNet(blocks=1, channels=8).eval(), self.model, positions=0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def reanalyse(self, out, **overrides):
        args = argparse.Namespace(model=self.model, data=[self.tmp / "data"], out=out, nodes=24, c_puct=2.0,
                                  batch=8, width=16, device="cpu", seed=0, train_positions=60, test_positions=30,
                                  workers=1)
        for k, v in overrides.items():
            setattr(args, k, v)
        with mock.patch("builtins.print"):
            run(args)

    def test_writes_targets_then_fine_tunes_on_them(self):
        out = self.tmp / "re"
        self.reanalyse(out)
        train_paths, test_paths = shard_paths(out, "train"), shard_paths(out, "test")
        self.assertEqual([p.name for p in train_paths], [p.name for p in shard_paths(self.tmp / "data", "train")])
        self.assertEqual(len(test_paths), len(shard_paths(self.tmp / "data", "test")))
        arrays = load_shards(train_paths)
        self.assertIn("target_moves", arrays)
        self.assertLessEqual(len(arrays["move"]), 60)
        self.assertGreater(len(arrays["move"]), 30)
        for row in range(len(arrays["move"])):
            board = board_at(arrays, row)
            shares = arrays["target_shares"][row].astype(np.float32)
            self.assertAlmostEqual(float(shares.sum()), 1.0, places=2)  # fewer than 16 moves were visited
            self.assertIn(decode_move(int(arrays["target_moves"][row][0]), board), board.legal_moves)
            self.assertIn(decode_move(int(arrays["move"][row]), board), board.legal_moves)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["positions"], len(arrays["move"]) + len(load_shards(test_paths)["move"]))

        with self.assertRaises(SystemExit):  # same --out, different search
            self.reanalyse(out, nodes=50)

        run_dir = self.tmp / "run"
        argv = ["train", "--data", str(out), "--run", str(run_dir), "--init", str(self.model), "--target", "mix",
                "--epochs", "1", "--batch", "4", "--warmup", "1", "--pool-shards", "64"]
        with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            train.main()
        done = json.loads((run_dir / "done.json").read_text())
        self.assertIn("search_accuracy", done)
        self.assertIn("search_accuracy", done["by_move_number"]["1-10"])
        config = json.loads((run_dir / "config.json").read_text())
        self.assertEqual(config["model"], {"blocks": 1, "channels": 8})

    def test_human_targets_refuse_nothing_and_search_targets_need_reanalysis(self):
        argv = ["train", "--data", str(self.tmp / "data"), "--run", str(self.tmp / "run"), "--target", "search"]
        with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"), self.assertRaises(SystemExit):
            train.main()


if __name__ == "__main__":
    unittest.main()
