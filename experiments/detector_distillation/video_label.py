"""Label the video frames with the teacher, then turn its labels into a YOLO dataset.

The teacher is the same COCO-trained Faster R-CNN v2 as on VOC, but here it
keeps all of its COCO classes: nothing maps them onto a fixed list, and which
classes the student learns is decided afterwards, from what the teacher
actually saw: the k classes it detects most often in the training frames
(`top_classes`). The first students learned the top five; handbag, truck and
traffic light had too few distinct examples to learn, so later ones learn the
top two, person and car.

Why this teacher and not a newer YOLO: on ten Times Square frames, Faster
R-CNN found 629 people at score >= 0.5, YOLO26x 67 at its native 1280 and 300
with the frame upscaled to 1920, and crops of the disagreements showed most of
Faster R-CNN's extra people were real. The people are small (median ~46 px
tall), and Faster R-CNN looks at a stride-4 feature map (P2) where YOLO's finest
is stride 8. COCO mAP (46.7 against 57.5) did not predict this.

The cache keeps every detection down to 0.05, as on VOC, so the training
threshold is a choice made later. `--scale` enlarges frames before detection
(torchvision resizes to 800 on the short side, capped at 1333 on the long, so
a 1280x720 frame is seen at 1333x750 by default) and `--hflip` adds a mirrored
pass merged by NMS; both are for comparing teachers on the hand-checked frames.

    python -m detector_distillation.video_label                 label every frame (~20 min on a 2080)
    python -m detector_distillation.video_label --dataset       then write the YOLO dataset of the top 2 classes
    python -m detector_distillation.video_label --dataset --top 5    the first students' five classes
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

from detector_distillation import video

TEACHER = "fasterrcnn_resnet50_fpn_v2"
THRESHOLD = 0.5  # teacher score at or above which a detection becomes a training label
NUM_CLASSES = 2  # the first students learned 5


def variant_name(scale=1.0, hflip=False) -> str:
    return f"s{scale:g}" + ("-flip" if hflip else "")


def dataset_dir(k=NUM_CLASSES, data=video.DATA) -> Path:
    """Where the YOLO dataset of the top k classes lives: one per class count, so runs on each stay reproducible."""
    return Path(data) / f"yolo-top{k}"


def cache_path(name, variant="s1", data=video.DATA) -> Path:
    return Path(data) / "teacher" / variant / f"{name}.pt"


def coco_categories() -> list[str]:
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights

    return list(FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"])


def build_teacher(min_score=0.05, scale=1.0):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    # 300 per frame, not torchvision's 100: a festival crowd can hold more people than that.
    return fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                      box_score_thresh=min_score, box_detections_per_img=300,
                                      min_size=round(800 * scale), max_size=round(1333 * scale)).eval()


def merge_flipped(out, flipped, width, iou=0.5) -> dict:
    """Detections on a frame and on its mirror image, the mirror's boxes flipped back, deduplicated per class."""
    from torchvision.ops import batched_nms

    fb = flipped["boxes"].clone()
    fb[:, 0], fb[:, 2] = width - flipped["boxes"][:, 2], width - flipped["boxes"][:, 0]
    boxes = torch.cat([out["boxes"], fb])
    scores = torch.cat([out["scores"], flipped["scores"]])
    labels = torch.cat([out["labels"], flipped["labels"]])
    keep = batched_nms(boxes, scores, labels, iou)  # sorted by score, highest first
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}


@torch.no_grad()
def label(records, *, scale=1.0, hflip=False, batch=4, workers=8, device="cuda", min_score=0.05,
          quiet=False) -> dict:
    """Teacher detections for every frame: {id: {"boxes", "scores", "labels"}}, labels as COCO category indices.

    fp32 throughout, for the reason teacher.label gives: this pass runs once and
    every label downstream inherits its boxes.
    """
    from torch.utils.data import DataLoader

    from detector_distillation.teacher import ImageSet, _collate, raise_open_file_limit

    raise_open_file_limit()
    model = build_teacher(min_score, scale).to(device)
    loader = DataLoader(ImageSet(records), batch_size=batch, num_workers=workers,
                        collate_fn=_collate, pin_memory=device != "cpu")
    dets, start = {}, time.time()
    for step, (ids, images) in enumerate(loader):
        images = [im.to(device, non_blocking=True).float().div_(255) for im in images]
        outputs = model(images)
        if hflip:
            mirrored = model([im.flip(-1) for im in images])
            outputs = [merge_flipped(o, m, im.shape[-1]) for o, m, im in zip(outputs, mirrored, images)]
        for image_id, out in zip(ids, outputs):
            dets[image_id] = {k: out[k].cpu() for k in ("boxes", "scores", "labels")}
        if not quiet and (step + 1) % 100 == 0:
            rate = len(dets) / (time.time() - start)
            print(f"  {len(dets)}/{len(records)} frames  {rate:.1f}/s  "
                  f"eta {(len(records) - len(dets)) / rate / 60:.1f} min", flush=True)
    return dets


def load_dets(variant="s1", data=video.DATA, videos=None) -> dict:
    """Every cached detection of one teacher variant, over all (or the given) videos."""
    dets = {}
    for name in videos or video.VIDEOS:
        path = cache_path(name, variant, data)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `python -m detector_distillation.video_label`")
        dets.update(torch.load(path)["dets"])
    return dets


def top_classes(dets, categories, threshold=THRESHOLD, k=NUM_CLASSES) -> list[tuple[str, int]]:
    """The k COCO classes with the most detections at or above `threshold`, most first; ties by name."""
    counts = Counter()
    for d in dets.values():
        for label in d["labels"][d["scores"] >= threshold].tolist():
            counts[categories[label]] += 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def to_targets(dets, categories, classes, threshold=THRESHOLD) -> dict:
    """Hard labels in the student's classes: {id: {"boxes", "labels"}}, labels 0..len(classes)-1."""
    index = {name: i for i, name in enumerate(classes)}
    lut = torch.tensor([index.get(name, -1) for name in categories])
    out = {}
    for image_id, d in dets.items():
        labels = lut[d["labels"]]
        keep = (d["scores"] >= threshold) & (labels >= 0)
        out[image_id] = {"boxes": d["boxes"][keep], "labels": labels[keep]}
    return out


def yolo_lines(boxes, labels, width, height) -> list[str]:
    """YOLO label lines: "class cx cy w h", normalised to 0..1, boxes clipped to the frame."""
    lines = []
    for (x1, y1, x2, y2), c in zip(boxes.tolist(), labels.tolist()):
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def write_dataset(out=None, variant="s1", threshold=THRESHOLD, k=NUM_CLASSES, data=video.DATA) -> dict:
    """The YOLO dataset ultralytics trains on: images/<split> (symlinks to the frames), labels/<split>, data.yaml.

    Classes are chosen from the training frames only, so nothing about the
    test frames shapes what the student is asked to learn.
    """
    from PIL import Image

    rows = video.records(data)
    dets = load_dets(variant, data)
    categories = coco_categories()
    train_ids = {r["id"] for r in rows if r["split"] == "train"}
    ranked = top_classes({i: d for i, d in dets.items() if i in train_ids}, categories, threshold, k)
    classes = [name for name, _ in ranked]
    targets = to_targets(dets, categories, classes, threshold)

    out = Path(out) if out else dataset_dir(k, data)
    counts = {s: Counter() for s in video.SPLITS}
    for split in video.SPLITS:
        for sub in ("images", "labels"):
            d = out / sub / split
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()
    for r in rows:
        src = Path(r["path"])
        width, height = Image.open(src).size
        t = targets[r["id"]]
        os.symlink(src, out / "images" / r["split"] / src.name)
        lines = yolo_lines(t["boxes"], t["labels"], width, height)
        (out / "labels" / r["split"] / f"{src.stem}.txt").write_text("".join(f"{l}\n" for l in lines))
        counts[r["split"]].update(classes[c] for c in t["labels"].tolist())

    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    (out / "data.yaml").write_text(f"# written by detector_distillation.video_label; teacher {TEACHER} "
                                   f"({variant}), labels at score >= {threshold}\n"
                                   f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"names:\n{names}\n")
    summary = {"teacher": TEACHER, "variant": variant, "threshold": threshold, "classes": classes,
               "train_ranking": ranked,
               "frames": {s: sum(r["split"] == s for r in rows) for s in video.SPLITS},
               "boxes": {s: dict(counts[s]) for s in video.SPLITS}}
    (out / "classes.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos", nargs="*", choices=sorted(video.VIDEOS), help="default: all")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--hflip", action="store_true")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--force", action="store_true", help="relabel even if cached")
    parser.add_argument("--dataset", action="store_true", help="write the YOLO dataset from the cache")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--top", type=int, default=NUM_CLASSES, help="how many of the teacher's classes to keep")
    parser.add_argument("--data", default=str(video.DATA))
    args = parser.parse_args(argv)

    variant = variant_name(args.scale, args.hflip)
    categories = None
    for name in args.videos or video.VIDEOS:
        path = cache_path(name, variant, args.data)
        if path.exists() and not args.force:
            print(f"{name}: cached at {path}")
            continue
        # Every frame, gaps included: labelling is cheap and the cache should not depend on the split rule.
        frames = [{"id": p.stem, "path": str(p)} for p in sorted(video.frames_dir(name, args.data).glob("*.jpg"))]
        print(f"{name}: labelling {len(frames)} frames with {TEACHER} ({variant})", flush=True)
        start = time.time()
        dets = label(frames, scale=args.scale, hflip=args.hflip, batch=args.batch, workers=args.workers,
                     device=args.device, min_score=args.min_score)
        path.parent.mkdir(parents=True, exist_ok=True)
        categories = categories or coco_categories()
        torch.save({"teacher": TEACHER, "variant": variant, "min_score": args.min_score,
                    "categories": categories, "dets": dets}, path)
        print(f"{name}: {len(dets)} frames in {(time.time() - start) / 60:.1f} min -> {path}", flush=True)

    if args.dataset:
        summary = write_dataset(variant=variant, threshold=args.threshold, k=args.top, data=args.data)
        print(f"top {args.top} classes in the training frames at score >= {args.threshold}:")
        for name, n in summary["train_ranking"]:
            print(f"  {name:16s} {n:7d}")
        for split in video.SPLITS:
            print(f"{split:5s}: {summary['frames'][split]:5d} frames, "
                  + ", ".join(f"{summary['boxes'][split].get(c, 0)} {c}" for c in summary["classes"]))
        print(f"-> {dataset_dir(args.top, args.data) / 'data.yaml'}")


if __name__ == "__main__":
    main()
