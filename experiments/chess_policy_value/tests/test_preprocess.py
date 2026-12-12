import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from chess_policy_value.data import BatchStream, count_rows, load_shards, shard_paths
from chess_policy_value.encoding import LOSS, WIN, decode_move
from chess_policy_value.preprocess import GameFilter, estimated_seconds, preprocess, read_games, san_tokens

GOOD_MOVES = (
    "1. e4 { [%eval 0.2] [%clk 0:05:00] } 1... e5 { [%clk 0:05:00] } 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 "
    "5. O-O Be7 6. Re1 b5 7. Bb3 d6?! 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 1-0"
)


def game(white_elo=2100, black_elo=2050, time_control="300+0", termination="Normal", result="1-0",
         moves=GOOD_MOVES, site="https://lichess.org/abcd1234", extra=""):
    return (
        f'[Event "Rated Blitz game"]\n[Site "{site}"]\n[Result "{result}"]\n'
        f'[WhiteElo "{white_elo}"]\n[BlackElo "{black_elo}"]\n[TimeControl "{time_control}"]\n'
        f'[Termination "{termination}"]\n{extra}\n{moves}\n\n'
    )


PGN = "".join([
    game(site="https://lichess.org/good0001"),
    game(white_elo=1500, site="https://lichess.org/weak0001"),  # too weak
    game(time_control="60+0", site="https://lichess.org/bull0001"),  # bullet
    game(termination="Time forfeit", site="https://lichess.org/time0001"),
    game(extra='[WhiteTitle "BOT"]\n', site="https://lichess.org/bott0001"),
    game(moves="1. e4 e5 2. Ke3 1-0", site="https://lichess.org/bad00001"),  # Ke3 is illegal: dropped
    game(result="0-1", moves="1. f3 e5 2. g4 Qh4# 0-1", site="https://lichess.org/fool0001"),
    game(time_control="-", moves="1. d4 d5 2. c4 1/2-1/2", result="1/2-1/2", site="https://lichess.org/corr0001"),
])


class FilterTest(unittest.TestCase):
    def test_estimated_seconds(self):
        self.assertEqual(estimated_seconds("180+0"), 180)
        self.assertEqual(estimated_seconds("120+1"), 160)
        self.assertEqual(estimated_seconds("-"), float("inf"))

    def test_filter(self):
        accepted = [GameFilter().accepts(h) for h, _ in read_games(PGN.encode().splitlines(keepends=True))]
        self.assertEqual(accepted, [True, False, False, False, False, True, True, True])

    def test_time_forfeits_can_be_kept(self):
        f = GameFilter(terminations=("Normal", "Time forfeit"))
        headers = [h for h, _ in read_games(PGN.encode().splitlines(keepends=True))]
        self.assertTrue(f.accepts(headers[3]))

    def test_san_tokens(self):
        self.assertEqual(
            san_tokens("1. e4 { [%clk 0:03:00] } 1... e5 2. Nf3?! $1 Nc6!? 3. O-O+ 1-0"),
            ["e4", "e5", "Nf3", "Nc6", "O-O+"],
        )


class PreprocessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pgn = self.tmp / "games.pgn"
        self.pgn.write_text(PGN)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_preprocess(self, source, out, **kwargs):
        return preprocess(str(source), self.tmp / out, workers=2, shard_size=7, **kwargs)

    def test_counts_and_shards(self):
        summary = self.run_preprocess(self.pgn, "out", test_per_mille=0)
        self.assertEqual(summary["games_seen"], 8)
        self.assertEqual(summary["games_accepted"], 4)
        self.assertEqual(summary["games_encoded"], 3)
        self.assertEqual(summary["games_failed"], 1)
        self.assertEqual(summary["train_positions"], 20 + 4 + 3)
        self.assertEqual(summary["test_positions"], 0)
        paths = shard_paths(self.tmp / "out", "train")
        self.assertEqual(len(paths), 4)  # 27 rows in shards of 7
        self.assertEqual(count_rows(paths), 27)
        self.assertEqual(json.loads((self.tmp / "out" / "summary.json").read_text())["games_encoded"], 3)

    def test_rows_replay_the_games(self):
        self.run_preprocess(self.pgn, "out", test_per_mille=1000)  # everything held out
        rows = load_shards(shard_paths(self.tmp / "out", "test"))
        for game in np.unique(rows["game"]):
            mine = np.flatnonzero(rows["game"] == game)
            mine = mine[np.argsort(rows["ply"][mine])]
            board = chess.Board()
            for i in mine:
                self.assertEqual(rows["ply"][i], board.ply())
                move = decode_move(int(rows["move"][i]), board)
                self.assertIn(move, board.legal_moves)
                board.push(move)
        # Fool's mate (the only 4-move game): Black won, so White's positions are losses.
        fool_game = [g for g in np.unique(rows["game"]) if (rows["game"] == g).sum() == 4][0]
        mine = rows["game"] == fool_game
        self.assertEqual(rows["result"][mine & (rows["ply"] % 2 == 0)].tolist(), [LOSS, LOSS])
        self.assertEqual(rows["result"][mine & (rows["ply"] % 2 == 1)].tolist(), [WIN, WIN])

    def test_split_keeps_games_whole(self):
        self.run_preprocess(self.pgn, "out", test_per_mille=500)
        train = load_shards(shard_paths(self.tmp / "out", "train")) if shard_paths(self.tmp / "out", "train") else None
        test = load_shards(shard_paths(self.tmp / "out", "test")) if shard_paths(self.tmp / "out", "test") else None
        if train is not None and test is not None:
            self.assertFalse(set(train["game"].tolist()) & set(test["game"].tolist()))

    def test_refuses_to_mix_with_old_shards(self):
        self.run_preprocess(self.pgn, "out")
        with self.assertRaises(SystemExit):
            self.run_preprocess(self.pgn, "out")

    @unittest.skipUnless(shutil.which("zstd"), "zstd not installed")
    def test_reads_zstd(self):
        subprocess.run(["zstd", "-q", str(self.pgn)], check=True)
        summary = self.run_preprocess(f"{self.pgn}.zst", "out", test_per_mille=0)
        self.assertEqual(summary["train_positions"], 27)

    def test_batches_cover_the_shards(self):
        self.run_preprocess(self.pgn, "out", test_per_mille=0)
        stream = iter(BatchStream(shard_paths(self.tmp / "out", "train"), batch_size=5, pool_shards=2))
        batch = next(stream)
        self.assertEqual(batch["squares"].shape, (5, 64))
        self.assertEqual(batch["move"].shape, (5,))


if __name__ == "__main__":
    unittest.main()
