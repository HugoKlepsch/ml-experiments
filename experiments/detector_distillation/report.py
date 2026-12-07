"""Summarise saved student runs: one line per run, then each config averaged over its seeds.

    python -m detector_distillation.report              everything under runs/
    python -m detector_distillation.report gt teacher   only runs whose name starts with one of these

Columns are mAP50 on VOC2007 test against each answer key (see
detector_distillation.train.build_eval_sets): `gt` VOC's labels, `patched` VOC's labels with
the objects VOC never labelled ignored, `teacher` the teacher's own detections.

Seeds are the noise floor. Two configs whose seed ranges overlap have not been
separated, however different their means look.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from detector_distillation.train import RUNS

KEYS = (("gt", "gt"), ("gt_patched", "patched"), ("teacher", "teacher"))


def load_runs(root=RUNS, prefixes=()) -> list[dict]:
    runs = []
    for path in sorted(root.glob("*/metrics.json")):
        run = json.loads(path.read_text())
        if prefixes and not run["name"].startswith(tuple(prefixes)):
            continue
        runs.append(run)
    return runs


def _config_key(run) -> tuple:
    cfg = run["config"]
    threshold = cfg["threshold"] if cfg["labels"] == "teacher" else None
    return cfg["labels"], threshold, cfg["subset"] or run["train_images"], cfg["epochs"]


def _map50(run, key) -> float:
    return run["final"].get(key, {}).get("map50", float("nan"))


def _cell(values) -> str:
    values = [v for v in values if v == v]  # drop nan: runs scored before a key existed
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.fmean(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def report(runs) -> str:
    head = " ".join(f"{label:>8s}" for _, label in KEYS)
    lines = [f"{'run':24s} {'images':>6s} {'boxes':>6s} {'ep':>4s} {head} {'min':>5s}"]
    for run in runs:
        scores = " ".join(f"{_map50(run, key):8.3f}" for key, _ in KEYS)
        lines.append(f"{run['name']:24s} {run['train_images']:6d} {run['train_objects']:6d} "
                     f"{run['config']['epochs']:4d} {scores} {run['seconds'] / 60:5.0f}")

    groups = defaultdict(list)
    for run in runs:
        groups[_config_key(run)].append(run)
    head = " ".join(f"{label:24s}" for _, label in KEYS)
    lines += ["", "mAP50 by config, over seeds: mean [min, max]",
              f"{'labels':8s} {'thr':>4s} {'images':>6s} {'ep':>4s} {'seeds':>5s}  {head}"]
    for (labels, threshold, images, epochs), group in sorted(groups.items(), key=str):
        thr = "" if threshold is None else f"{threshold:g}"
        cells = " ".join(f"{_cell([_map50(r, key) for r in group]):24s}" for key, _ in KEYS)
        lines.append(f"{labels:8s} {thr:>4s} {images:6d} {epochs:4d} {len(group):5d}  {cells}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("prefixes", nargs="*")
    args = parser.parse_args(argv)
    runs = load_runs(prefixes=args.prefixes)
    print(report(runs) if runs else f"no runs under {RUNS}")


if __name__ == "__main__":
    main()
