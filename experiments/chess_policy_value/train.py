"""Train the policy + value network on preprocessed human games.

    python -m chess_policy_value.train --data data/2026-11 --run runs/nov-10x128 --epochs 2

Both heads learn by classification. The policy head is scored with cross-entropy
against the move the human played; the value head with cross-entropy against
how the game ended for the side to move (win, draw or loss). The loss is their
sum.

Every --eval-every positions it scores the held-out games, writes a line to
eval.jsonl, and saves the weights as model-NNNNN.NM.pt (millions of positions
seen) for match.py to play against Stockfish. It also keeps last.pt, with the
optimizer state, so --resume can carry on after an interruption. Training
progress goes to train.jsonl every --log-every steps.

The held-out metrics are also broken down by move number, which is the test of
whether the network gets worse once games leave well-trodden openings.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import BatchStream, count_rows, load_shards, shard_paths
from .model import ChessNet, count_parameters, save_model

# Move-number buckets for the held-out breakdown, as (name, first ply, last ply + 1).
PHASES = [("1-10", 0, 20), ("11-20", 20, 40), ("21-30", 40, 60), ("31-40", 60, 80), ("41-60", 80, 120), ("61+", 120, 1 << 16)]


def to_device(batch: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    # torch supports few operations on uint16, so widen those columns first.
    return {
        k: torch.from_numpy(v.astype(np.int32) if v.dtype == np.uint16 else v).to(device, non_blocking=True)
        for k, v in batch.items()
    }


def losses(model, batch):
    """(policy loss, value loss, policy logits, value logits) for one batch, per position."""
    policy_logits, value_logits = model(batch["squares"], batch["meta"], batch["rule50"])
    policy_loss = F.cross_entropy(policy_logits.float(), batch["move"].long(), reduction="none")
    value_loss = F.cross_entropy(value_logits.float(), batch["result"].long(), reduction="none")
    return policy_loss, value_loss, policy_logits, value_logits


def learning_rate(step: int, total_steps: int, peak: float, warmup: int) -> float:
    """Linear warm-up, then cosine decay to zero at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, model: ChessNet, device, lr=1e-3, weight_decay=1e-2, value_weight=1.0, compile=False):
        self.model = model.to(device)
        self.device = device
        self.amp = device.type == "cuda"
        self.forward_model = torch.compile(self.model) if compile else self.model
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.value_weight = value_weight
        self.peak_lr = lr

    def step(self, batch: dict[str, torch.Tensor], lr: float):
        """One optimizer step; returns summed (policy loss, value loss, correct moves) as tensors."""
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.model.train()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            policy_loss, value_loss, policy_logits, _ = losses(self.forward_model, batch)
            loss = policy_loss.mean() + self.value_weight * value_loss.mean()
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        correct = (policy_logits.argmax(1) == batch["move"].long()).float().sum()
        return policy_loss.detach().sum(), value_loss.detach().sum(), correct

    @torch.no_grad()
    def evaluate(self, arrays: dict[str, np.ndarray], batch_size: int = 4096) -> dict:
        """Held-out losses and accuracies, overall and by move number."""
        self.model.eval()
        n = len(arrays["move"])
        sums = {k: np.zeros(len(PHASES)) for k in ("count", "policy_loss", "policy_correct", "value_loss", "value_correct")}
        phase_of_ply = np.searchsorted([p[2] for p in PHASES], arrays["ply"], side="right")
        for start in range(0, n, batch_size):
            batch = to_device({k: v[start : start + batch_size] for k, v in arrays.items()}, self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                policy_loss, value_loss, policy_logits, value_logits = losses(self.forward_model, batch)
            per_position = {
                "count": np.ones(len(policy_loss)),
                "policy_loss": policy_loss.cpu().numpy(),
                "policy_correct": (policy_logits.argmax(1) == batch["move"].long()).cpu().numpy(),
                "value_loss": value_loss.cpu().numpy(),
                "value_correct": (value_logits.argmax(1) == batch["result"].long()).cpu().numpy(),
            }
            phases = phase_of_ply[start : start + batch_size]
            for k, v in per_position.items():
                sums[k] += np.bincount(phases, weights=v.astype(np.float64), minlength=len(PHASES))
        total = {k: v.sum() for k, v in sums.items()}

        def summarize(s):
            c = max(s["count"], 1)
            return {
                "scored": int(s["count"]),
                "policy_loss": round(s["policy_loss"] / c, 4),
                "policy_accuracy": round(s["policy_correct"] / c, 4),
                "value_loss": round(s["value_loss"] / c, 4),
                "value_accuracy": round(s["value_correct"] / c, 4),
            }

        result = summarize(total)
        result["by_move_number"] = {
            name: summarize({k: v[i] for k, v in sums.items()}) for i, (name, _, _) in enumerate(PHASES)
        }
        return result

    def state(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict()}

    def load_state(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, nargs="+", required=True, help="preprocessed directories (one per month)")
    p.add_argument("--run", type=Path, required=True, help="output directory for logs and checkpoints")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=2000, help="warm-up steps")
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=25_000_000, help="positions between evaluations")
    p.add_argument("--eval-positions", type=int, default=1_000_000, help="held-out positions to score")
    p.add_argument("--log-every", type=int, default=500, help="steps between train.jsonl lines")
    p.add_argument("--pool-shards", type=int, default=8)
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--resume", action="store_true", help="carry on from <run>/last.pt")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    args.run.mkdir(parents=True, exist_ok=True)
    last_path = args.run / "last.pt"
    if last_path.exists() and not args.resume:
        raise SystemExit(f"{args.run} already has a run in it; pass --resume or pick another --run")

    train_paths = shard_paths(args.data, "train")
    test_paths = shard_paths(args.data, "test")
    train_rows = count_rows(train_paths)
    test = load_shards(test_paths)
    if len(test["move"]) > args.eval_positions:  # a fixed, evenly spread subset
        keep = np.linspace(0, len(test["move"]) - 1, args.eval_positions).astype(np.int64)
        test = {k: v[keep] for k, v in test.items()}
    total_steps = math.ceil(args.epochs * train_rows / args.batch)

    model = ChessNet(args.blocks, args.channels)
    trainer = Trainer(model, device, args.lr, args.weight_decay, args.value_weight, args.compile)
    step = positions = 0
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["state_dict"])
        trainer.load_state(state)
        step, positions = state["step"], state["positions"]
        print(f"resuming at step {step:,} ({positions:,} positions)")

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data": [str(d) for d in args.data],
        "parameters": count_parameters(model),
        "train_positions": train_rows,
        "test_positions_scored": len(test["move"]),
        "total_steps": total_steps,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    (args.run / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))

    def checkpoint(metrics: dict | None = None):
        tag = f"{positions / 1e6:07.1f}M"
        save_model(model, args.run / f"model-{tag}.pt", step=step, positions=positions)
        save_model(model, last_path, step=step, positions=positions, **trainer.state())
        if metrics is not None:
            append_jsonl(args.run / "eval.jsonl", {"step": step, "positions": positions, "model": f"model-{tag}.pt", **metrics})

    stream = iter(BatchStream(train_paths, args.batch, args.pool_shards, seed=args.seed + step))
    sums = torch.zeros(3, device=device)
    window_start, window_positions = time.monotonic(), 0
    next_eval = (positions // args.eval_every + 1) * args.eval_every
    while step < total_steps:
        batch = to_device(next(stream), device)
        lr = learning_rate(step, total_steps, args.lr, args.warmup)
        sums += torch.stack(trainer.step(batch, lr))
        step += 1
        positions += args.batch
        window_positions += args.batch

        if step % args.log_every == 0:
            policy_loss, value_loss, correct = (sums / window_positions).tolist()
            elapsed = time.monotonic() - window_start
            append_jsonl(args.run / "train.jsonl", {
                "step": step, "positions": positions, "epoch": round(positions / train_rows, 4), "lr": lr,
                "policy_loss": round(policy_loss, 4), "value_loss": round(value_loss, 4),
                "policy_accuracy": round(correct, 4), "positions_per_second": round(window_positions / elapsed),
            })
            print(f"step {step:,}/{total_steps:,}  epoch {positions / train_rows:.3f}  policy {policy_loss:.3f}"
                  f"  value {value_loss:.3f}  acc {correct:.3f}  {window_positions / elapsed:,.0f} pos/s", flush=True)
            sums.zero_()
            window_start, window_positions = time.monotonic(), 0

        if positions >= next_eval:
            next_eval += args.eval_every
            metrics = trainer.evaluate(test)
            checkpoint(metrics)
            print(f"eval at {positions:,}: {json.dumps({k: v for k, v in metrics.items() if k != 'by_move_number'})}", flush=True)
            window_start, window_positions = time.monotonic(), 0
            sums.zero_()

    metrics = trainer.evaluate(test)
    checkpoint(metrics)
    (args.run / "done.json").write_text(json.dumps({"step": step, "positions": positions, **metrics}, indent=2))
    print("done", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
