"""Measure training throughput on this machine, to size runs before starting them.

    python -m chess_policy_value.bench --batch 512 1024 2048
    python -m chess_policy_value.bench --batch 1024 --data data/2026-11   # with real shards

Without --data it trains on random positions, which measures the GPU alone.
With --data the batches come from the shards through the same BatchStream the
real run uses, so loading costs show up too.
"""

import argparse
import time

import numpy as np
import torch

from .data import BatchStream, shard_paths
from .encoding import NUM_MOVES
from .model import ChessNet, count_parameters
from .train import Trainer, to_device


def random_batches(batch_size: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    while True:
        yield {
            "squares": rng.integers(0, 13, (batch_size, 64), dtype=np.uint8),
            "meta": rng.integers(0, 256, batch_size, dtype=np.uint8),
            "rule50": rng.integers(0, 100, batch_size, dtype=np.uint8),
            "move": rng.integers(0, NUM_MOVES, batch_size, dtype=np.uint16),
            "result": rng.integers(0, 3, batch_size, dtype=np.int8),
        }


def measure(trainer: Trainer, batches, steps: int, warmup: int) -> float:
    """Training positions per second over `steps` steps, after `warmup` untimed ones."""
    sync = torch.cuda.synchronize if trainer.device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        trainer.step(to_device(next(batches), trainer.device), 1e-3)
    sync()
    start = time.monotonic()
    count = 0
    for _ in range(steps):
        batch = next(batches)
        trainer.step(to_device(batch, trainer.device), 1e-3)
        count += len(batch["move"])
    sync()
    return count / (time.monotonic() - start)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, nargs="+", default=[1024])
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--data", nargs="+", help="preprocessed directories to read real batches from")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"device {torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}, "
          f"{args.blocks} blocks x {args.channels} channels, compile={args.compile}")
    for batch_size in args.batch:
        model = ChessNet(args.blocks, args.channels)
        trainer = Trainer(model, device, compile=args.compile)
        if args.data:
            batches = iter(BatchStream(shard_paths(args.data, "train"), batch_size))
        else:
            batches = random_batches(batch_size)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rate = measure(trainer, batches, args.steps, args.warmup)
        memory = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(f"batch {batch_size:5d}: {rate:9,.0f} positions/s  ({rate * 3600 / 1e6:,.1f}M/hour)"
              f"  peak memory {memory:.2f} GiB  parameters {count_parameters(model) / 1e6:.1f}M", flush=True)


if __name__ == "__main__":
    main()
