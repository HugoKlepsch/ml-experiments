"""Rewrite uncompressed shards compressed, in place.

preprocess.py, reanalyse.py and selfplay.py used to write shards uncompressed,
77 bytes a position for preprocess.py's; compressed they take about 9. This
rewrites every <split>-NNNNN.npz in the given directories that isn't compressed
yet, checks the new file reads back the same arrays, then swaps it in:

    python -m chess_policy_value.recompress data/2026-11 --workers 4

Shards already compressed are skipped, so it can run again safely.
"""

import argparse
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def is_compressed(path: Path) -> bool:
    with zipfile.ZipFile(path) as z:
        return all(info.compress_type != zipfile.ZIP_STORED for info in z.infolist())


def recompress(path: Path) -> tuple[int, int]:
    """Compress one shard; return its size before and after (equal if it was already compressed)."""
    before = path.stat().st_size
    if is_compressed(path):
        return before, before
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    partial = path.with_name(f"partial-{path.name}")
    with open(partial, "wb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(partial) as z:
        same = set(z.files) == set(arrays) and all(
            z[k].dtype == v.dtype and np.array_equal(z[k], v) for k, v in arrays.items())
    if not same:
        partial.unlink()
        raise RuntimeError(f"{path}: the compressed copy doesn't match; left the original as it was")
    os.replace(partial, path)
    return before, path.stat().st_size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", type=Path, nargs="+", help="directories of shards")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = sorted(p for d in args.dirs for p in d.glob("*-[0-9][0-9][0-9][0-9][0-9].npz")
                   if not p.name.startswith("partial-"))
    start, before, after = time.monotonic(), 0, 0
    with ProcessPoolExecutor(args.workers) as pool:
        for path, (b, a) in zip(paths, pool.map(recompress, paths)):
            before += b
            after += a
    print(json.dumps({"shards": len(paths), "bytes_before": before, "bytes_after": after,
                      "seconds": round(time.monotonic() - start)}))


if __name__ == "__main__":
    main()
