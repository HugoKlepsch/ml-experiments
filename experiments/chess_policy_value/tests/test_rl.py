import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chess
import numpy as np
import torch

from chess_policy_value.encoding import DRAW, LOSS, WIN, decode_move
from chess_policy_value.model import ChessNet, load_model, save_model
from chess_policy_value.preprocess import preprocess
from chess_policy_value.rl import UpdateSettings, collect, duel, gae, legal_log_probs, main, play_games, update
from chess_policy_value.tests.test_preprocess import game
from chess_policy_value.tests.test_reanalyse import positions

CPU = torch.device("cpu")


def tiny(seed=0):
    torch.manual_seed(seed)
    return ChessNet(blocks=1, channels=8).eval()


def starts():
    """Three positions with White to move, the learner White in the first and last."""
    return [(b.fen(), i % 2 == 0) for i, b in enumerate(positions()) if b.turn == chess.WHITE][:3]


@torch.no_grad()
def policy_at(model, squares, meta, rule50, legal):
    """Log-probabilities over `legal` and the value head's win minus loss, for one stored position."""
    logits, value_logits = model(torch.from_numpy(squares)[None], torch.tensor([meta]), torch.tensor([rule50]))
    wdl = torch.softmax(value_logits[0], 0)
    return torch.log_softmax(logits[0, torch.from_numpy(legal.astype(np.int64))], 0), float(wdl[WIN] - wdl[LOSS])


def replay(g):
    """Each position of a finished game by its ply, with the move played there."""
    board, by_ply = chess.Board(g.start_fen), {}
    for move in g.board.move_stack:
        by_ply[board.ply()] = (board.copy(), move)
        board.push(move)
    return by_ply


class GaeTest(unittest.TestCase):
    def test_lambda_one_is_result_minus_forecast_and_zero_the_next_step(self):
        values = np.array([0.0, 0.5, 0.25], np.float32)
        np.testing.assert_allclose(gae(values, 1.0, 1.0), [1.0, 0.5, 0.75])
        np.testing.assert_allclose(gae(values, 1.0, 0.0), [0.5, -0.25, 0.75])
        np.testing.assert_allclose(gae(values, 1.0, 0.5), [0.5 + 0.5 * (-0.25 + 0.5 * 0.75), -0.25 + 0.5 * 0.75, 0.75])


class LegalLogProbsTest(unittest.TestCase):
    def test_a_distribution_over_the_legal_moves_only(self):
        logits = torch.randn(2, 10)
        legal = torch.tensor([[3, 7, 0], [1, 2, 5]])
        logp = legal_log_probs(logits, legal, torch.tensor([2, 3]))
        self.assertEqual(logp[0, 2].item(), float("-inf"))
        np.testing.assert_allclose(logp.exp().sum(1).numpy(), [1.0, 1.0], rtol=1e-6)
        np.testing.assert_allclose(logp[0, :2].numpy(), torch.log_softmax(logits[0, [3, 7]], 0).numpy(), rtol=1e-6)


class PlayGamesTest(unittest.TestCase):
    def check_rows(self, g, model):
        """Every kept row is a real position of the game, with the move played and the policy's view at the time."""
        by_ply = replay(g)
        for color, side in g.rows.items():
            for squares, meta, rule50, legal, action, logp, value, ply in side:
                position, played = by_ply[ply]
                self.assertEqual(position.turn, color)
                self.assertGreater(position.legal_moves.count(), 1)  # forced moves aren't kept
                self.assertEqual(len(legal), position.legal_moves.count())
                self.assertEqual(decode_move(int(legal[action]), position), played)
                expected_logp, expected_value = policy_at(model, squares, meta, rule50, legal)
                self.assertAlmostEqual(logp, float(expected_logp[action]), places=5)
                self.assertAlmostEqual(value, expected_value, places=5)

    def test_against_an_opponent_only_the_learners_positions_are_kept(self):
        learner, opponent = tiny(0), tiny(1)
        games = play_games(learner, opponent, starts(), CPU, max_plies=30, generator=torch.Generator().manual_seed(0))
        self.assertEqual(len(games), 3)
        for g in games:
            self.assertIsNotNone(g.ending)
            self.assertLessEqual(g.plies, 30)
            learner_color = chess.WHITE if g.learner_white else chess.BLACK
            self.assertEqual(g.rows[not learner_color], [])
            self.assertTrue(g.rows[learner_color])
            self.check_rows(g, learner)

    def test_playing_itself_keeps_both_sides(self):
        learner = tiny(0)
        games = play_games(learner, None, starts(), CPU, max_plies=20, generator=torch.Generator().manual_seed(0))
        for g in games:
            self.assertTrue(g.rows[chess.WHITE] and g.rows[chess.BLACK])
            self.check_rows(g, learner)

    def test_sampling_follows_the_generator(self):
        a, b, c = (play_games(tiny(), None, starts(), CPU, max_plies=10, generator=torch.Generator().manual_seed(s))
                   for s in (5, 5, 6))
        moves = [[m.uci() for g in games for m in g.board.move_stack] for games in (a, b, c)]
        self.assertEqual(moves[0], moves[1])
        self.assertNotEqual(moves[0], moves[2])


class CollectTest(unittest.TestCase):
    def test_results_and_advantages_per_side(self):
        games = play_games(tiny(), None, starts(), CPU, max_plies=16, generator=torch.Generator().manual_seed(1))
        for g in games:  # pretend White won them all
            g.winner, g.ending = chess.WHITE, "checkmate"
        arrays = collect(games, 1.0)
        self.assertEqual(len(arrays["action"]), sum(len(s) for g in games for s in g.rows.values()))
        white = arrays["ply"] % 2 == 0  # White moves on even plies
        self.assertTrue(white.any() and (~white).any())
        self.assertTrue((arrays["result"][white] == WIN).all())
        self.assertTrue((arrays["result"][~white] == LOSS).all())
        # with λ = 1 the advantage is the result minus the forecast
        np.testing.assert_allclose(arrays["advantage"], np.where(white, 1.0, -1.0) - arrays["value"], atol=1e-5)
        for g in games:
            g.winner = None
        self.assertTrue((collect(games, 1.0)["result"] == DRAW).all())


class UpdateTest(unittest.TestCase):
    def test_starts_at_the_policy_that_played_and_moves_toward_good_moves(self):
        learner, start = tiny(0), tiny(0)
        games = play_games(learner, None, starts(), CPU, max_plies=12, generator=torch.Generator().manual_seed(2))
        arrays = collect(games, 1.0)
        n = len(arrays["action"])
        arrays["advantage"] = np.where(np.arange(n) % 2 == 0, 1.0, -1.0).astype(np.float32)
        optimizer = torch.optim.Adam(learner.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        rng = np.random.default_rng(0)
        settings = UpdateSettings(epochs=1, batch=10_000)
        first = update(learner, start, optimizer, scaler, arrays, settings, CPU, rng)
        self.assertEqual(first["steps"], 1)
        self.assertAlmostEqual(first["approx_kl"], 0.0, places=6)  # no step taken before it was measured
        self.assertAlmostEqual(first["kl_to_start"], 0.0, places=6)
        self.assertAlmostEqual(first["clip_fraction"], 0.0)
        for _ in range(5):
            update(learner, start, optimizer, scaler, arrays, settings, CPU, rng)
        new_logp = np.array([
            float(policy_at(learner, arrays["squares"][i], arrays["meta"][i], arrays["rule50"][i],
                            arrays["legal"][i, : arrays["counts"][i]])[0][arrays["action"][i]])
            for i in range(n)
        ])
        change = new_logp - arrays["logp"]
        good = arrays["advantage"] > 0
        self.assertGreater(change[good].mean(), 0)
        self.assertLess(change[~good].mean(), 0)


class DuelTest(unittest.TestCase):
    def test_a_network_against_itself_scores_exactly_half(self):
        model = tiny()
        result = duel(model, model, [fen for fen, _ in starts()], CPU, max_plies=40)
        self.assertEqual(result["games"], 6)
        self.assertEqual(result["score"], 0.5)


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        pgn = "".join(game(site=f"https://lichess.org/{s}{i}") for i in range(4) for s in "abcdefgh")
        (self.tmp / "a.pgn").write_text(pgn)
        preprocess(str(self.tmp / "a.pgn"), self.tmp / "data", workers=1, shard_size=200, test_per_mille=300)
        self.model = self.tmp / "start" / "model-00000.0M.pt"
        self.model.parent.mkdir()
        save_model(tiny(), self.model, positions=0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_main(self, run, *extra):
        argv = [str(self.model), "--openings", str(self.tmp / "data"), "--run", str(run), "--games-per-iter", "4",
                "--max-plies", "16", "--batch", "64", "--pool-size", "2", "--snapshot-every", "2",
                "--checkpoint-every", "8", "--duel-games", "2", "--opening-count", "10", "--log-every", "1",
                "--device", "cpu", "--lr", "1e-3", *extra]
        with mock.patch("builtins.print"):
            main(argv)

    def test_runs_checkpoints_and_resumes(self):
        run = self.tmp / "run"
        self.run_main(run, "--games", "24")
        lines = [json.loads(line) for line in (run / "rl.jsonl").read_text().splitlines()]
        self.assertEqual([r["iteration"] for r in lines], list(range(1, 7)))
        self.assertEqual(lines[-1]["games"], 24)
        self.assertTrue(all(r["kept"] > 0 for r in lines))
        self.assertEqual(sorted(p.name for p in run.glob("model-*.pt")),
                         ["model-0000000g.pt", "model-0000008g.pt", "model-0000016g.pt", "model-0000024g.pt"])
        duels = [json.loads(line) for line in (run / "duels.jsonl").read_text().splitlines()]
        self.assertEqual([d["games_played"] for d in duels], [8, 16, 24])
        self.assertEqual(sorted(p.name for p in (run / "pool").glob("*.pt")), ["snap-000004.pt", "snap-000006.pt"])
        self.assertTrue((run / "done.json").exists())
        _, checkpoint = load_model(run / "last.pt")
        self.assertEqual((checkpoint["iteration"], checkpoint["games"], checkpoint["pool"]), (6, 24, [4, 6]))

        with self.assertRaises(SystemExit):
            self.run_main(run, "--games", "32")
        self.run_main(run, "--games", "32", "--resume")
        lines = [json.loads(line) for line in (run / "rl.jsonl").read_text().splitlines()]
        self.assertEqual([r["iteration"] for r in lines][-2:], [7, 8])
        self.assertEqual(lines[-1]["games"], 32)
        self.assertTrue((run / "model-0000032g.pt").exists())


if __name__ == "__main__":
    unittest.main()
