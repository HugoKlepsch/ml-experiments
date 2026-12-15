"""Read preprocessed shards and serve shuffled batches."""

from pathlib import Path

import numpy as np

from .preprocess import FIELDS


def shard_paths(data_dirs, split: str) -> list[Path]:
    """Every <split>-NNNNN.npz in the given directories, in a stable order."""
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [data_dirs]
    return sorted(p for d in data_dirs for p in Path(d).glob(f"{split}-*.npz"))


def load_shards(paths) -> dict[str, np.ndarray]:
    """Every field the shards have in common: preprocess.py's FIELDS, plus reanalyse.py's targets if all have them."""
    parts = []
    for path in paths:
        with np.load(path) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        raise ValueError("no shards to load")
    fields = [k for k in parts[0] if all(k in p for p in parts)]
    missing = set(FIELDS) - set(fields)
    if missing:
        raise ValueError(f"shards lack {sorted(missing)}")
    return {k: np.concatenate([p[k] for p in parts]) for k in fields}


def count_rows(paths) -> int:
    total = 0
    for path in paths:
        with np.load(path) as z:
            total += len(z["move"])
    return total


class BatchStream:
    """Endless shuffled batches drawn from many shards.

    Holding every shard in memory stops working past a few months of data, so
    this loads `pool_shards` shards at a time, shuffles their rows together and
    serves them as batches, then moves on to the next group. Every pass visits
    the shards in a new random order. A shard holds the positions of about ten
    thousand whole games, so a pool of 8 mixes positions from roughly a hundred
    thousand games, and neighbouring rows of one game rarely share a batch.
    """

    def __init__(self, paths, batch_size: int, pool_shards: int = 8, seed: int = 0):
        if not paths:
            raise ValueError("no shards to read")
        self.paths = list(paths)
        self.batch_size = batch_size
        self.pool_shards = pool_shards
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        while True:
            order = self.rng.permutation(len(self.paths))
            for i in range(0, len(order), self.pool_shards):
                arrays = load_shards([self.paths[j] for j in order[i : i + self.pool_shards]])
                n = len(arrays["move"])
                perm = self.rng.permutation(n)
                for s in range(0, n - self.batch_size + 1, self.batch_size):
                    idx = np.sort(perm[s : s + self.batch_size])  # sorted gathers read memory in order
                    yield {k: v[idx] for k, v in arrays.items()}
