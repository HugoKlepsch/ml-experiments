"""Turn DeepMind's ChessBench best-move data into our shards.

ChessBench (github.com/google-deepmind/searchless_chess, data under CC BY 4.0)
takes positions from Lichess games of February 2023 and labels each with
Stockfish 16's choice at 50 ms a move. Its behavioral_cloning_data.bag has one
record per position, (FEN, best move in UCI): 528M positions in training, 62,560
in test. This writes them as preprocess.py's shards, Stockfish's move in `move`,
so train.py learns Stockfish's moves the way it learns a human's:

    python -m chess_policy_value.chessbench data/chessbench/train-bc/behavioral_cloning_data.bag \\
        data/chessbench-bc --split train --workers 10
    python -m chess_policy_value.chessbench data/chessbench/test/behavioral_cloning_data.bag \\
        data/chessbench-bc --split test

The records have no game result, so `result` is NO_RESULT, which the value loss
skips: train on them with --value-weight 0. `elo` is 0 (unknown), `ply` comes
from the FEN's move number, and `game` is the record's index in the file. The
records are already shuffled, so neighbouring rows come from different games.

A .bag file is the records back to back, then each record's end offset as a
little-endian int64, then the offset where that index starts. A record is
Beam's tuple coding of (FEN, move): the FEN after its length as a varint, then
the move's bytes up to the record's end.

Each shard is written once and skipped on a later run, so an interrupted
conversion carries on where it stopped. --limit converts only the first records.
"""

import argparse
import json
import mmap
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess
import numpy as np

from .encoding import NO_RESULT, encode_board_into, encode_move
from .preprocess import FIELDS, write_shard


def record_ends(m) -> np.ndarray:
    """Each record's end offset, from the index at the end of a .bag file."""
    (index_start,) = struct.unpack("<Q", m[-8:])
    return np.frombuffer(m[index_start:-8], dtype="<i8")


def parse_record(record: bytes) -> tuple[str, str]:
    """(FEN, UCI move) from one best-move record."""
    length = shift = i = 0
    while True:  # the FEN's length, a varint
        byte = record[i]
        i += 1
        length |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            break
    return record[i : i + length].decode(), record[i + length :].decode()


def convert(records) -> tuple[dict[str, np.ndarray], int]:
    """Shard arrays for (index, FEN, UCI move) records, and how many were skipped as unreadable or illegal."""
    records = list(records)
    arrays = {k: np.zeros((len(records), *shape), dtype=dtype) for k, (dtype, shape) in FIELDS.items()}
    kept = 0
    for index, fen, uci in records:
        try:
            board = chess.Board(fen)
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if not board.is_legal(move):
            continue
        black = board.turn == chess.BLACK
        arrays["meta"][kept], arrays["rule50"][kept] = encode_board_into(board, arrays["squares"][kept])
        arrays["move"][kept] = encode_move(move, black)
        arrays["ply"][kept] = min(2 * (board.fullmove_number - 1) + black, 65535)
        arrays["game"][kept] = index
        kept += 1
    arrays["result"][:] = NO_RESULT
    return {k: v[:kept] for k, v in arrays.items()}, len(records) - kept


def convert_range(bag: str, first: int, last: int, out: str) -> dict:
    """Convert records [first, last) of a .bag file into the shard `out`."""
    start = time.monotonic()
    with open(bag, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        ends = record_ends(m)
        begin = int(ends[first - 1]) if first else 0

        def records():
            offset = begin
            for index in range(first, last):
                end = int(ends[index])
                yield (index, *parse_record(m[offset:end]))
                offset = end

        arrays, skipped = convert(records())
    write_shard(Path(out), arrays)
    return {"shard": Path(out).name, "positions": len(arrays["move"]), "skipped": skipped,
            "seconds": round(time.monotonic() - start, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bag", type=Path, help="a ChessBench behavioral_cloning_data.bag")
    p.add_argument("out", type=Path, help="output directory")
    p.add_argument("--split", choices=("train", "test"), required=True, help="shard name prefix")
    p.add_argument("--shard-size", type=int, default=1_000_000)
    p.add_argument("--limit", type=int, help="convert only the first this many records")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    with open(args.bag, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        total = len(record_ends(m))
    if args.limit is not None:
        total = min(total, args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for n, first in enumerate(range(0, total, args.shard_size)):
        out = args.out / f"{args.split}-{n:05d}.npz"
        if not out.exists():
            tasks.append((str(args.bag), first, min(first + args.shard_size, total), str(out)))
    shards = -(-total // args.shard_size)
    print(f"{total:,} records in {shards} shards, {len(tasks)} to write", flush=True)

    start, positions, skipped = time.monotonic(), 0, 0
    with ProcessPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(convert_range, *t) for t in tasks]):
            done = future.result()
            positions += done["positions"]
            skipped += done["skipped"]
            print(json.dumps({**done, "rate": round(positions / (time.monotonic() - start))}), flush=True)
    print(json.dumps({"records": total, "shards": shards, "written": len(tasks), "positions": positions,
                      "skipped": skipped, "seconds": round(time.monotonic() - start)}), flush=True)


if __name__ == "__main__":
    main()
