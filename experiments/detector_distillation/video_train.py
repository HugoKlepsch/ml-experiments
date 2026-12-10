"""Train a YOLO26s student on the teacher-labelled video frames, from random weights or from COCO.

The student is Ultralytics' YOLO26 at size s (about 10M parameters) trained
at 1280, so 720p frames go in at full resolution (padded to 1280x736 at
inference). People here are about 46 px tall; squashed to the VOC student's
320x320 they would be some 20x5 px, too small for any detector, so resolution
matters more than a bigger network.

    --model yolo26s      finest grid stride 8: a typical person spans about 6x2 cells
    --model yolo26s-p2   adds a stride-4 grid (12x5 cells, as the teacher sees it) for the smallest people

    --init scratch   random weights: everything the student knows came through the teacher
    --init coco      Ultralytics' COCO-pretrained weights, new head: what training from scratch costs
                     (yolo26s only: there is no COCO checkpoint for the P2 variant)

    --top 2          learn the teacher's two most common classes, person and car (the default);
                     the first students learned five (--top 5)

Training uses Ultralytics' own recipe: mosaic and scale augmentation, SGD or
MuSGD as it chooses, gradient accumulation to an effective batch of 64, and a
validation pass on the val frames after each epoch that picks best.pt. The
val and test frames are scored against the teacher's labels there; how
right either student is, rather than how well it copies the teacher, comes
from video_score.py and the hand-checked frames.

    python -m detector_distillation.video_train --init scratch
    python -m detector_distillation.video_train --model yolo26s-p2 --init scratch

Runs land in runs/video-<model>-<init>-top<k>-e<epochs>/ (weights/best.pt,
results.csv, plots), e.g. runs/video-s-p2-scratch-top2-e75/. The first two
runs predate that naming: video-scratch-e150 and video-coco-e150 are yolo26s
with the top 5 classes.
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
MODELS = {"yolo26s": "s", "yolo26s-p2": "s-p2"}  # Ultralytics model name -> short name in run names

DEFAULTS = {
    "model": "yolo26s",
    "init": "scratch",
    "top": 2,            # the teacher's k most common classes, from video_label --dataset --top k
    "epochs": 75,        # 150-epoch runs peaked by epoch 72 on val and then overfit
    "imgsz": 1280,
    # Frames per step, accumulated to 64. At 1280 on the 2080, yolo26s fits 4
    # (the first two runs used 4) but yolo26s-p2 only 2, so both use 2 to compare like with like.
    "batch": 2,
    "workers": 8,
    "seed": 0,
    "cache": False,      # "disk" writes ~2.8 MB of .npy per frame next to the images
    "device": 0,
    "fraction": 1.0,     # train on this share of the training frames (for quick timing runs)
    "close_mosaic": 10,  # turn mosaic off for the last N epochs, Ultralytics' default
}


def default_name(cfg) -> str:
    name = f"video-{MODELS[cfg['model']]}-{cfg['init']}-top{cfg['top']}-e{cfg['epochs']}"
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
    if cfg["model"] not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, not {cfg['model']!r}")
    if cfg["init"] == "coco" and cfg["model"] != "yolo26s":
        raise ValueError(f"no COCO-pretrained checkpoint exists for {cfg['model']}; use --init scratch")
    data = Path(data or video.DATA / f"yolo-top{cfg['top']}" / "data.yaml")
    if not data.exists():
        raise FileNotFoundError(f"{data} missing; run `python -m detector_distillation.video_label --dataset "
                                f"--top {cfg['top']}`")
    name = name or default_name(cfg)

    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # no usage analytics
    # Ultralytics downloads into the working directory: the COCO weights here,
    # and a yolo26n.pt for its mixed-precision self-check either way. Keep both
    # in data/weights rather than wherever this was started.
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    os.chdir(WEIGHTS)
    # A .yaml builds the architecture with random weights; a .pt loads COCO's,
    # and training swaps its 80-class head for a fresh one with the dataset's classes.
    model = YOLO(f"{cfg['model']}.yaml" if cfg["init"] == "scratch" else f"{cfg['model']}.pt")
    model.train(data=str(data), project=str(RUNS), name=name, exist_ok=False,
                pretrained=cfg["init"] == "coco", epochs=cfg["epochs"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], workers=cfg["workers"], seed=cfg["seed"], cache=cfg["cache"],
                device=cfg["device"], fraction=cfg["fraction"], close_mosaic=cfg["close_mosaic"],
                patience=0,  # no early stopping: every run gets its full schedule
                deterministic=False, plots=True)
    out = Path(model.trainer.save_dir)  # Ultralytics appends -2, -3... rather than reuse a name
    name = out.name
    (out / "config.json").write_text(json.dumps({"name": name, "data": str(data), **cfg},
                                                indent=2) + "\n")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULTS["model"])
    parser.add_argument("--init", choices=("scratch", "coco"), default=DEFAULTS["init"])
    parser.add_argument("--top", type=int, default=DEFAULTS["top"], help="train on the dataset of the top k classes")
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
