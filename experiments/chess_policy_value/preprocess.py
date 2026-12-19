"""Turn a Lichess PGN dump into training shards.

    python -m chess_policy_value.preprocess data/lichess_db_standard_rated_2026-11.pgn.zst \\
        --out data/2026-11

Reads a .pgn.zst (through `zstd -dc`, which also copes with a partly downloaded
file) or a plain .pgn, keeps the games that pass the filter, replays them, and
writes one row per position: the board seen from the side to move (see
encoding.py), the move the human played there, and how the game ended for that
side. Rows go into train-NNNNN.npz and test-NNNNN.npz shards of about a million
positions each, plus summary.json with the counts.

Games are split into train and test by a hash of their Lichess id, so every
position of a game lands on the same side: splitting by position would put the
same game in both and flatter the test score.

The main process only scans headers, which is cheap; replaying the accepted
games' moves is the slow part and runs in a pool of worker processes.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import numpy as np

from .encoding import encode_board_into, encode_move, result_for_mover

RESULTS = ("1-0", "0-1", "1/2-1/2")
WANTED_HEADERS = {
    b"Site", b"Result", b"WhiteElo", b"BlackElo", b"TimeControl", b"Termination",
    b"WhiteTitle", b"BlackTitle", b"FEN", b"SetUp", b"Variant",
}
FIELDS = {
    "squares": (np.uint8, (64,)),
    "meta": (np.uint8, ()),
    "rule50": (np.uint8, ()),
    "move": (np.uint16, ()),
    "result": (np.int8, ()),
    "ply": (np.uint16, ()),
    "elo": (np.uint16, ()),
    "game": (np.uint32, ()),
}



def write_shard(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Save a shard's arrays, compressed, so readers never see a half-written one.

    Compression takes a shard from 77 to about 9 bytes a position: rows of one
    game sit together and differ by a move. np.load reads both kinds.
    """
    partial = path.with_name(f"partial-{path.name}")  # not matched by shard_paths()'s <split>-*.npz
    with open(partial, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(partial, path)


@dataclass(frozen=True)
class GameFilter:
    """Which games to learn from.

    min_rating: both players at least this (Lichess Glicko-2 ratings).
    min_seconds: estimated game length, base + 40 x increment, at least this.
        Lichess calls a game blitz from 180 s, rapid from 480 s, classical from
        1500 s. Correspondence games have no clock and always pass.
    terminations: "Normal" is a result on the board (mate, resignation, agreed
        draw...). Time forfeits are left out by default, since their result says
        who ran out of time rather than who stood better, which would muddy
        the value head's labels.
    """

    min_rating: int = 2000
    min_seconds: int = 180
    terminations: tuple[str, ...] = ("Normal",)

    def accepts(self, headers: dict[str, str]) -> bool:
        if headers.get("Result") not in RESULTS:
            return False
        if headers.get("Termination") not in self.terminations:
            return False
        if "FEN" in headers or headers.get("SetUp") == "1":
            return False
        if headers.get("Variant", "Standard") != "Standard":
            return False
        if headers.get("WhiteTitle") == "BOT" or headers.get("BlackTitle") == "BOT":
            return False
        try:
            if min(int(headers["WhiteElo"]), int(headers["BlackElo"])) < self.min_rating:
                return False
        except (KeyError, ValueError):
            return False
        return estimated_seconds(headers.get("TimeControl", "")) >= self.min_seconds


def estimated_seconds(time_control: str) -> float:
    """Lichess's estimate of a game's length: base + 40 x increment."""
    if time_control == "-":
        return float("inf")
    base, _, increment = time_control.partition("+")
    try:
        return int(base) + 40 * int(increment or 0)
    except ValueError:
        return 0


def is_test_game(site: str, test_per_mille: int) -> bool:
    game_id = site.rsplit("/", 1)[-1]
    return zlib.crc32(game_id.encode()) % 1000 < test_per_mille


def read_games(lines):
    """Yield (headers, movetext) per game from PGN lines (bytes).

    Only the headers in WANTED_HEADERS are kept, decoded to str.
    """
    headers: dict[str, str] = {}
    moves: list[bytes] = []
    for line in lines:
        if line[:1] == b"[":
            if moves:
                yield headers, b" ".join(moves)
                headers, moves = {}, []
            space = line.find(b" ")
            key = line[1:space]
            if key in WANTED_HEADERS:
                headers[key.decode()] = line[space + 2 : line.rfind(b'"')].decode()
        else:
            line = line.strip()
            if line:
                moves.append(line)
    if headers or moves:
        yield headers, b" ".join(moves)


_COMMENT = re.compile(r"\{[^}]*\}")
_MOVE_NUMBER = re.compile(r"\d+\.(?:\.\.)?")


def san_tokens(movetext: str) -> list[str]:
    """The SAN moves in a movetext, without numbers, comments, NAGs or result."""
    text = _MOVE_NUMBER.sub(" ", _COMMENT.sub(" ", movetext))
    return [t.rstrip("?!") for t in text.split() if t not in RESULTS and not t.startswith("$")]


def encode_games(batch):
    """Replay a batch of games; return their positions as arrays.

    batch: list of (game_index, is_test, result, white_elo, black_elo, movetext).
    Returns (arrays, is_test per row, games encoded, games that failed to parse).
    """
    parsed = [(g, t, r, we, be, san_tokens(mt.decode())) for g, t, r, we, be, mt in batch]
    total = sum(len(p[-1]) for p in parsed)
    out = {k: np.zeros((total, *shape), dtype=dtype) for k, (dtype, shape) in FIELDS.items()}
    is_test = np.zeros(total, dtype=bool)
    n = encoded = failed = 0
    for game, test, result, white_elo, black_elo, tokens in parsed:
        start = n
        board = chess.Board()
        try:
            for ply, token in enumerate(tokens):
                move = board.parse_san(token)
                black = board.turn == chess.BLACK
                out["meta"][n], out["rule50"][n] = encode_board_into(board, out["squares"][n])
                out["move"][n] = encode_move(move, black)
                out["result"][n] = result_for_mover(result, black)
                out["ply"][n] = ply
                out["elo"][n] = black_elo if black else white_elo
                out["game"][n] = game
                is_test[n] = test
                n += 1
                board.push(move)
        except ValueError:
            out["squares"][start:n] = 0
            n = start
            failed += 1
            continue
        encoded += 1
    return {k: v[:n] for k, v in out.items()}, is_test[:n], encoded, failed


class ShardWriter:
    """Buffers rows and writes them out as <prefix>-NNNNN.npz of `shard_size` rows."""

    def __init__(self, out_dir: Path, prefix: str, shard_size: int):
        self.out_dir, self.prefix, self.shard_size = out_dir, prefix, shard_size
        self.buffer: list[dict[str, np.ndarray]] = []
        self.buffered = 0
        self.shards = 0
        self.rows = 0

    def add(self, arrays: dict[str, np.ndarray]) -> None:
        count = len(arrays["move"])
        if count == 0:
            return
        self.buffer.append(arrays)
        self.buffered += count
        while self.buffered >= self.shard_size:
            joined = self._join()
            self._write({k: v[: self.shard_size] for k, v in joined.items()})
            rest = {k: v[self.shard_size :] for k, v in joined.items()}
            self.buffer, self.buffered = [rest], len(rest["move"])

    def close(self) -> None:
        if self.buffered:
            self._write(self._join())
            self.buffer, self.buffered = [], 0

    def _join(self) -> dict[str, np.ndarray]:
        return {k: np.concatenate([b[k] for b in self.buffer]) for k in FIELDS}

    def _write(self, arrays: dict[str, np.ndarray]) -> None:
        write_shard(self.out_dir / f"{self.prefix}-{self.shards:05d}.npz", arrays)
        self.shards += 1
        self.rows += len(arrays["move"])


@contextmanager
def open_lines(source: str):
    """Binary lines of a .pgn.zst (via zstd), a .pgn, or '-' for stdin."""
    if source == "-":
        yield sys.stdin.buffer
        return
    if not source.endswith(".zst"):
        with open(source, "rb") as f:
            yield f
        return
    proc = subprocess.Popen(
        ["zstd", "-dc", "--", source], stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 20
    )
    try:
        yield proc.stdout
    finally:
        if proc.poll() is None:
            proc.kill()  # stopped early (--max-games)
        proc.wait()
        err = proc.stderr.read().decode(errors="replace").strip().splitlines()
        proc.stdout.close()
        proc.stderr.close()
        if proc.returncode not in (0, -9):
            last = err[-1] if err else ""
            print(f"zstd exited with {proc.returncode} (truncated download?): {last}", file=sys.stderr)


def preprocess(
    source: str,
    out_dir: Path,
    game_filter: GameFilter = GameFilter(),
    workers: int = max(1, (os.cpu_count() or 2) - 1),
    shard_size: int = 1_000_000,
    test_per_mille: int = 10,
    max_games: int = 0,
    batch_games: int = 200,
    log_every: float = 30.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("*.npz")):
        raise SystemExit(f"{out_dir} already has shards; use a fresh directory")
    writers = {False: ShardWriter(out_dir, "train", shard_size), True: ShardWriter(out_dir, "test", shard_size)}
    stats: Counter = Counter()
    start = last_log = time.monotonic()

    def collect(futures):
        for future in futures:
            arrays, is_test, encoded, failed = future.result()
            stats["games_encoded"] += encoded
            stats["games_failed"] += failed
            for test in (False, True):
                writers[test].add({k: v[is_test == test] for k, v in arrays.items()})

    with open_lines(source) as lines, ProcessPoolExecutor(workers) as pool:
        pending: set = set()
        batch: list = []
        for headers, movetext in read_games(lines):
            if max_games and stats["games_seen"] >= max_games:
                break
            stats["games_seen"] += 1
            if not game_filter.accepts(headers):
                continue
            test = is_test_game(headers.get("Site", ""), test_per_mille)
            batch.append((
                stats["games_accepted"], test, headers["Result"],
                int(headers["WhiteElo"]), int(headers["BlackElo"]), movetext,
            ))
            stats["games_accepted"] += 1
            if len(batch) >= batch_games:
                pending.add(pool.submit(encode_games, batch))
                batch = []
                if len(pending) >= 4 * workers:  # don't read ahead of the workers without bound
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    collect(done)
            now = time.monotonic()
            if now - last_log >= log_every:
                last_log = now
                rows = writers[False].rows + writers[True].rows
                print(
                    f"{now - start:7.0f}s  seen {stats['games_seen']:,}  accepted {stats['games_accepted']:,}"
                    f"  ({stats['games_seen'] / (now - start):,.0f} games/s scanned)  positions written {rows:,}",
                    file=sys.stderr, flush=True,
                )
        if batch:
            pending.add(pool.submit(encode_games, batch))
        collect(wait(pending).done)

    for writer in writers.values():
        writer.close()
    seconds = time.monotonic() - start
    summary = {
        "source": str(source),
        "filter": asdict(game_filter),
        "test_per_mille": test_per_mille,
        **stats,
        "train_positions": writers[False].rows,
        "test_positions": writers[True].rows,
        "train_shards": writers[False].shards,
        "test_shards": writers[True].shards,
        "seconds": round(seconds, 1),
        "games_scanned_per_second": round(stats["games_seen"] / seconds),
        "games_encoded_per_second": round(stats["games_encoded"] / seconds),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help=".pgn.zst, .pgn, or - for PGN on stdin")
    p.add_argument("--out", type=Path, required=True, help="directory for the shards (must not have any yet)")
    p.add_argument("--min-rating", type=int, default=GameFilter.min_rating)
    p.add_argument("--min-seconds", type=int, default=GameFilter.min_seconds)
    p.add_argument("--keep-time-forfeits", action="store_true", help="also keep games lost on time")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--shard-size", type=int, default=1_000_000)
    p.add_argument("--test-per-mille", type=int, default=10, help="games per thousand held out for testing")
    p.add_argument("--max-games", type=int, default=0, help="stop after scanning this many games (0 = all)")
    args = p.parse_args()
    game_filter = GameFilter(
        args.min_rating, args.min_seconds, ("Normal", "Time forfeit") if args.keep_time_forfeits else ("Normal",)
    )
    summary = preprocess(
        args.source, args.out, game_filter, args.workers, args.shard_size, args.test_per_mille, args.max_games
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
