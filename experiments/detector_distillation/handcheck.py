"""Hand-checked test frames: the one human judgement on the video data.

Everything else on the video side is labelled by the teacher, so scoring a
student against the teacher's test labels only says how well it copies the
teacher. To say how right it is, and to compare teachers fairly, some frames
need labels a person has checked.

`--prepare` picks frames spread evenly through each video's test block (10 per
video by default), copies them to data/video/handcheck/, and writes
prefill.json with the teacher's boxes at score >= 0.3 in the student's classes.
The low threshold is deliberate: deleting a wrong box is quicker than drawing
a missed one, so it is better to be shown too much than too little. Open
web/handcheck.html, choose that folder, and correct each frame: delete wrong
boxes, draw missed ones, fix classes, and mark a frame reviewed when done. Export
writes handcheck.json, which goes back into the same folder.

Two escape hatches keep crowds tractable:

    difficult   a real object too ambiguous to insist on (a person on a billboard,
                a head in a crowd); detections on it count as neither hit nor miss
    region      an area not worth boxing one by one (a dense crowd); detections
                mostly inside it are dropped before scoring

Pre-filling from one teacher biases the hand labels toward its box extents,
which matters little at IoU 0.5 and more at 0.75+; mAP50 is the number to
trust when comparing teacher variants on these frames.

    python -m detector_distillation.handcheck --prepare      then copy data/video/handcheck/ to wherever you label
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from detector_distillation import video

HANDCHECK = video.DATA / "handcheck"
PER_VIDEO = 10
PREFILL_THRESHOLD = 0.3


def pick(records, per_video=PER_VIDEO) -> list[dict]:
    """`per_video` frames from each video, evenly spaced across that video's records, first and last included."""
    out = []
    for name in dict.fromkeys(r["video"] for r in records):
        mine = [r for r in records if r["video"] == name]
        idx = np.unique(np.linspace(0, len(mine) - 1, min(per_video, len(mine))).round().astype(int))
        out.extend(mine[i] for i in idx)
    return out


def prepare(out=HANDCHECK, per_video=PER_VIDEO, threshold=PREFILL_THRESHOLD, variant="s1", top=None,
            data=video.DATA) -> Path:
    from PIL import Image

    from detector_distillation.video_label import NUM_CLASSES, coco_categories, dataset_dir, load_dets, to_targets

    summary = json.loads((dataset_dir(top or NUM_CLASSES, data) / "classes.json").read_text())
    classes = summary["classes"]
    chosen = pick(video.load_split("test", data), per_video)
    dets = load_dets(variant, data)
    targets = to_targets({r["id"]: dets[r["id"]] for r in chosen}, coco_categories(), classes, threshold)

    out = Path(out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for r in chosen:
        src = Path(r["path"])
        shutil.copy2(src, out / "frames" / src.name)
        width, height = Image.open(src).size
        t = targets[r["id"]]
        frames.append({
            "id": r["id"], "file": f"frames/{src.name}", "video": r["video"], "t": r["t"],
            "width": width, "height": height, "reviewed": False, "regions": [],
            "boxes": [{"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                       "cls": c, "difficult": False}
                      for (x1, y1, x2, y2), c in zip(t["boxes"].tolist(), t["labels"].tolist())],
        })
    prefill = {"classes": classes, "source": f"teacher {variant} at score >= {threshold}", "frames": frames}
    (out / "prefill.json").write_text(json.dumps(prefill, indent=1) + "\n")
    return out


def load(path=HANDCHECK / "handcheck.json", classes=None) -> tuple[dict, dict]:
    """Reviewed frames as answer keys for metrics.evaluate, plus their ignore regions.

    gts      {id: {"boxes" [M, 4], "labels" [M] 1-based, "difficult" [M]}}
    regions  {id: [R, 4]}

    Frames not marked reviewed are left out: an unfinished frame would charge
    every detector for objects nobody had labelled yet.
    """
    doc = json.loads(Path(path).read_text())
    if classes is not None and list(doc["classes"]) != list(classes):
        raise ValueError(f"hand-checked classes {doc['classes']} differ from the student's {list(classes)}")
    gts, regions = {}, {}
    for f in doc["frames"]:
        if not f.get("reviewed"):
            continue
        boxes = f["boxes"]
        gts[f["id"]] = {
            "boxes": torch.tensor([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in boxes],
                                  dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([b["cls"] + 1 for b in boxes], dtype=torch.int64),
            "difficult": torch.tensor([bool(b.get("difficult")) for b in boxes], dtype=torch.bool),
        }
        regions[f["id"]] = torch.tensor([[g["x1"], g["y1"], g["x2"], g["y2"]] for g in f.get("regions", [])],
                                        dtype=torch.float32).reshape(-1, 4)
    return gts, regions


def drop_in_regions(preds, regions, cover=0.5) -> dict:
    """Each image's detections minus those with at least `cover` of their area inside one ignore region."""
    out = {}
    for image_id, p in preds.items():
        r = regions.get(image_id)
        if r is None or len(r) == 0 or len(p["boxes"]) == 0:
            out[image_id] = p
            continue
        b = p["boxes"]
        x1 = torch.maximum(b[:, None, 0], r[None, :, 0])
        y1 = torch.maximum(b[:, None, 1], r[None, :, 1])
        x2 = torch.minimum(b[:, None, 2], r[None, :, 2])
        y2 = torch.minimum(b[:, None, 3], r[None, :, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).clamp(min=1e-6)
        keep = (inter / area[:, None]).max(dim=1).values < cover
        out[image_id] = {k: v[keep] for k, v in p.items()}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--per-video", type=int, default=PER_VIDEO)
    parser.add_argument("--threshold", type=float, default=PREFILL_THRESHOLD)
    parser.add_argument("--data", default=str(video.DATA))
    args = parser.parse_args(argv)
    if args.prepare:
        out = prepare(Path(args.data) / "handcheck", args.per_video, args.threshold, data=args.data)
        doc = json.loads((out / "prefill.json").read_text())
        n = sum(len(f["boxes"]) for f in doc["frames"])
        print(f"{len(doc['frames'])} frames, {n} pre-filled boxes ({doc['source']}) -> {out}")
    path = Path(args.data) / "handcheck" / "handcheck.json"
    if path.exists():
        gts, regions = load(path)
        boxes = sum(len(g["labels"]) for g in gts.values())
        hard = sum(int(g["difficult"].sum()) for g in gts.values())
        print(f"{path}: {len(gts)} reviewed frames, {boxes} boxes ({hard} difficult), "
              f"{sum(len(r) for r in regions.values())} ignore regions")


if __name__ == "__main__":
    main()
