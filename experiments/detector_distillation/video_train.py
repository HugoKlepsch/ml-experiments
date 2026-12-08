"""Train a YOLO26s student on the teacher-labelled video frames, from random weights or from COCO.

The student is Ultralytics' YOLO26 at size s (9.5M parameters) trained at
1280, so 720p frames go in at full resolution (padded to 1280x736 at
inference). People here are about 46 px tall; squashed to the VOC student's
320x320 they would be some 20x5 px, too small for any detector, so resolution
matters more than a bigger network. YOLO26's finest feature map is stride 8,
which still puts a typical person across about 6x2 cells.

    --init scratch   random weights: everything the student knows came through the teacher
    --init coco      Ultralytics' COCO-pretrained weights, new 5-class head: what training from scratch costs

Training uses Ultralytics' own recipe: mosaic and scale augmentation, SGD or
MuSGD as it chooses, gradient accumulation to an effective batch of 64, and a
validation pass on the val frames after each epoch that picks best.pt. The
val and test frames are scored against the teacher's labels there; how
right either student is, rather than how well it copies the teacher, comes
from video_score.py and the hand-checked frames.

    python -m detector_distillation.video_train --init scratch --epochs 150
    python -m detector_distillation.video_train --init coco --epochs 150

Runs land in runs/video-<init>-e<epochs>/ (weights/best.pt, results.csv, plots).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from detector_distillation import video

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
WEIGHTS = video.DATA.parent / "weights"
MODEL = "yolo26s"

DEFAULTS = {
    "init": "scratch",
    "epochs": 150,
    "imgsz": 1280,
    "batch": 4,          # per step, accumulated to 64; 8 runs out of memory at 1280 on the 2080
    "workers": 8,
    "seed": 0,
    "cache": False,      # "disk" writes ~2.8 MB of .npy per frame next to the images
    "device": 0,
    "fraction": 1.0,     # train on this share of the training frames (for quick timing runs)
    "close_mosaic": 10,  # turn mosaic off for the last N epochs, Ultralytics' default
}


def default_name(cfg) -> str:
    name = f"video-{cfg['init']}-e{cfg['epochs']}"
    if cfg["fraction"] < 1:
        name += f"-f{cfg['fraction']:g}"
    if cfg["seed"]:
        name += f"-s{cfg['seed']}"
    return name


def train(*, name=None, data=None, **params) -> Path:
    unknown = sorted(set(params) - set(DEFAULTS))
    if unknown:
        raise TypeError(f"unknown parameters {unknown}; expected some of {sorted(DEFAULTS)}")
    cfg = {**DEFAULTS, **params}
    if cfg["init"] not in ("scratch", "coco"):
        raise ValueError(f"init must be 'scratch' or 'coco', not {cfg['init']!r}")
    data = Path(data or video.DATA / "yolo" / "data.yaml")
    if not data.exists():
        raise FileNotFoundError(f"{data} missing; run `python -m detector_distillation.video_label --dataset`")
    name = name or default_name(cfg)

    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # no usage analytics
    # Ultralytics downloads into the working directory: the COCO weights here,
    # and a yolo26n.pt for its mixed-precision self-check either way. Keep both
    # in data/weights rather than wherever this was started.
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    os.chdir(WEIGHTS)
    # A .yaml builds the architecture with random weights; a .pt loads COCO's,
    # and training swaps its 80-class head for a fresh 5-class one.
    model = YOLO(f"{MODEL}.yaml" if cfg["init"] == "scratch" else f"{MODEL}.pt")
    model.train(data=str(data), project=str(RUNS), name=name, exist_ok=False,
                pretrained=cfg["init"] == "coco", epochs=cfg["epochs"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], workers=cfg["workers"], seed=cfg["seed"], cache=cfg["cache"],
                device=cfg["device"], fraction=cfg["fraction"], close_mosaic=cfg["close_mosaic"],
                patience=0,  # no early stopping: every run gets its full schedule
                deterministic=False, plots=True)
    out = Path(model.trainer.save_dir)  # Ultralytics appends -2, -3... rather than reuse a name
    name = out.name
    (out / "config.json").write_text(json.dumps({"name": name, "model": MODEL, "data": str(data), **cfg},
                                                indent=2) + "\n")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--init", choices=("scratch", "coco"), default=DEFAULTS["init"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    parser.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    parser.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--cache", choices=("disk", "ram"), default=None)
    parser.add_argument("--fraction", type=float, default=DEFAULTS["fraction"])
    parser.add_argument("--close-mosaic", type=int, default=DEFAULTS["close_mosaic"])
    parser.add_argument("--name")
    parser.add_argument("--data")
    args = vars(parser.parse_args(argv))
    args["cache"] = args["cache"] or False
    out = train(name=args.pop("name"), data=args.pop("data"), **args)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
