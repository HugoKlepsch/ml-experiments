import argparse
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chess
import numpy as np

from chess_policy_value import train
from chess_policy_value.data import load_shards, shard_paths
from chess_policy_value.encoding import DRAW, LOSS, WIN, decode_move
from chess_policy_value.model import ChessNet, save_model
from chess_policy_value.preprocess import preprocess
from chess_policy_value.reanalyse import board_at, search_many
from chess_policy_value.selfplay import play, play_games, sample_openings, score
from chess_policy_value.tests.test_preprocess import game
from chess_policy_value.tests.test_reanalyse import HashNetwork, positions

MATE_IN_ONE = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"  # Rd8#


def settings(**overrides):
    s = {"max_nodes": 48, "c_puct": 2.0, "batch": 8, "width": 4, "noise": (0.3, 0.25), "sample_plies": 4,
         "max_plies": 30}
    s.update(overrides)
    return s


class NoiseTest(unittest.TestCase):
    def test_noise_changes_the_search_but_not_the_reported_priors(self):
        network, boards = HashNetwork(), positions()[:3]
        plain = search_many(network, boards, max_nodes=200)
        noisy = search_many(network, boards, max_nodes=200, noise=(0.3, 0.25), rng=np.random.default_rng(0))
        for (root_a, tree_a), (root_b, tree_b) in zip(plain, noisy):
            np.testing.assert_array_equal(root_a.priors, root_b.priors)
            self.assertEqual(tree_a.nodes, tree_b.nodes)
        self.assertFalse(all(np.array_equal(a[1].visits, b[1].visits) for a, b in zip(plain, noisy)))

    def test_no_noise_fraction_is_the_plain_search(self):
        network, boards = HashNetwork(), positions()[:3]
        plain = search_many(network, boards, max_nodes=100)
        zero = search_many(network, boards, max_nodes=100, noise=(0.3, 0.0), rng=np.random.default_rng(0))
        for (_, a), (_, b) in zip(plain, zero):
            np.testing.assert_array_equal(a.visits, b.visits)


class PlayGamesTest(unittest.TestCase):
    def test_a_won_game_is_scored_for_each_side_to_move(self):
        (finished,) = play_games(HashNetwork(), [(7, MATE_IN_ONE)], settings(max_nodes=400, sample_plies=0, noise=None),
                                 np.random.default_rng(0))
        self.assertEqual((finished.result, finished.ending), ("1-0", "checkmate"))
        self.assertEqual(len(finished.rows), 1)
        row = finished.rows[0]
        self.assertEqual(row["result"], WIN)  # White was to move and won
        self.assertEqual(row["game"], 7)
        self.assertNotIn("black", row)

    def test_games_end_and_every_kept_position_is_consistent(self):
        starts = [(i, b.fen()) for i, b in enumerate(positions())]
        finished = play_games(HashNetwork(), starts, settings(), np.random.default_rng(1))
        self.assertEqual(sorted(g.id for g in finished), list(range(len(starts))))
        for g in finished:
            self.assertLessEqual(g.plies, 30)
            board = chess.Board(g.start_fen)
            replay = {}
            for move in g.board.move_stack:
                replay[board.ply()] = (board.copy(), move)
                board.push(move)
            for row in g.rows:
                position, played = replay[int(row["ply"])]
                self.assertGreater(position.legal_moves.count(), 1)  # forced moves aren't kept
                self.assertEqual(decode_move(int(row["move"]), position), played)
                self.assertEqual(decode_move(int(row["target_moves"][0]), position) in position.legal_moves, True)
                shares = row["target_shares"].astype(np.float32)
                self.assertLessEqual(float(shares.sum()), 1.001)  # under 1 when more than 16 moves got visits
                if shares[-1] == 0:
                    self.assertAlmostEqual(float(shares.sum()), 1.0, places=2)
                expected = DRAW if g.result == "1/2-1/2" else \
                    (WIN if (g.result == "1-0") == (position.turn == chess.WHITE) else LOSS)
                self.assertEqual(row["result"], expected)


class PlayRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        pgn = "".join(game(site=f"https://lichess.org/{s}") for s in "abcdef")
        (self.tmp / "a.pgn").write_text(pgn)
        preprocess(str(self.tmp / "a.pgn"), self.tmp / "data", workers=1, shard_size=40, test_per_mille=0)
        self.model = self.tmp / "start" / "model-00000.0M.pt"
        self.model.parent.mkdir()
        save_model(ChessNet(blocks=1, channels=8).eval(), self.model, positions=0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def play(self, out, **overrides):
        args = argparse.Namespace(model=self.model, openings=[self.tmp / "data"], out=out, games=6, nodes=16,
                                  c_puct=2.0, batch=8, width=3, noise_alpha=0.3, noise_fraction=0.25,
                                  sample_plies=4, max_plies=24, chunk=4, test_every=3, workers=1, device="cpu",
                                  seed=0)
        for k, v in overrides.items():
            setattr(args, k, v)
        with mock.patch("builtins.print"):
            play(args)

    def test_openings_come_from_training_games_at_ply_8(self):
        fens = sample_openings([self.tmp / "data"], 5, seed=0)
        self.assertEqual(len(fens), 5)
        self.assertTrue(all(chess.Board(f).ply() == 8 for f in fens))

    def test_plays_resumes_and_fine_tunes(self):
        out = self.tmp / "games"
        self.play(out)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["games_played"], 6)
        self.assertEqual(summary["white_wins"] + summary["draws"] + summary["black_wins"], 6)
        self.assertEqual(len((out / "games.jsonl").read_text().splitlines()), 6)
        self.assertEqual((out / "games.pgn").read_text().count("[Event "), 6)
        train_rows, test_rows = load_shards(shard_paths(out, "train")), load_shards(shard_paths(out, "test"))
        self.assertEqual(len(train_rows["move"]) + len(test_rows["move"]), summary["positions"])
        self.assertEqual(set(test_rows["game"].tolist()), {0, 3})  # every third game, by id
        for row in range(len(train_rows["move"])):
            board = board_at(train_rows, row)
            self.assertIn(decode_move(int(train_rows["move"][row]), board), board.legal_moves)

        mtimes = {p: p.stat().st_mtime_ns for p in out.glob("*.npz")}
        self.play(out)  # everything is written: nothing to play again
        self.assertEqual(mtimes, {p: p.stat().st_mtime_ns for p in out.glob("*.npz")})
        with self.assertRaises(SystemExit):
            self.play(out, nodes=32)

        run_dir = self.tmp / "gen-01"
        argv = ["train", "--data", str(out), "--run", str(run_dir), "--init", str(self.model), "--target", "search",
                "--epochs", "1", "--batch", "4", "--warmup", "1", "--pool-shards", "64"]
        with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            train.main()
        done = json.loads((run_dir / "done.json").read_text())
        self.assertIn("search_accuracy", done)

        log = self.tmp / "eval.jsonl"
        with mock.patch("builtins.print"):
            score(argparse.Namespace(models=[self.model], data=[out], positions=1000, log=log, device="cpu"))
        record = json.loads(log.read_text())
        self.assertEqual(record["model"], str(self.model))
        self.assertIn("search_accuracy", record)


if __name__ == "__main__":
    unittest.main()
