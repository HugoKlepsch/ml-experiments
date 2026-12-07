"""Pascal VOC for detection: the 20 classes, the two standard splits, annotations as tensors.

    trainval   VOC2007 trainval + VOC2012 trainval   16,551 images   (the "07+12" pool)
    test       VOC2007 test                           4,952 images   (real labels, never trained on)

Boxes are converted from VOC's 1-based inclusive pixel indices to the 0-based
continuous corners torchvision models predict (x1 = xmin - 1, x2 = xmax), so the
ground truth, the teacher and the student all share one coordinate system.

Objects marked `difficult` are kept and flagged rather than dropped. The metric
ignores them, as the VOC devkit does; training uses them, since they are real
objects and the teacher will label many of them anyway.

    python -m detector_distillation.voc --download     fetch VOC (~2.8 GB, md5-checked) and build the caches
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent  # this experiment's directory
DATA = ROOT / "data"

CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
)
# torchvision detectors reserve label 0 for background, so VOC class i is label i + 1.
NUM_CLASSES = len(CLASSES) + 1

# Every VOC class exists in COCO, under these names (torchvision's COCO category list).
COCO_TO_VOC = {
    "airplane": "aeroplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat",
    "bottle": "bottle", "bus": "bus", "car": "car", "cat": "cat", "chair": "chair",
    "cow": "cow", "dining table": "diningtable", "dog": "dog", "horse": "horse",
    "motorcycle": "motorbike", "person": "person", "potted plant": "pottedplant",
    "sheep": "sheep", "couch": "sofa", "train": "train", "tv": "tvmonitor",
}

SPLITS = {
    "trainval": (("2007", "trainval"), ("2012", "trainval")),
    "test": (("2007", "test"),),
}


def devkit(data=DATA) -> Path:
    return Path(data) / "voc" / "VOCdevkit"


def parse_annotation(source) -> dict:
    """One VOC XML annotation (a path, or the XML text itself) as tensors."""
    if isinstance(source, Path) or not str(source).lstrip().startswith("<"):
        root = ET.parse(source).getroot()
    else:
        root = ET.fromstring(source)

    size = root.find("size")
    boxes, labels, difficult = [], [], []
    for obj in root.iter("object"):
        name = obj.findtext("name").strip()
        bb = obj.find("bndbox")
        boxes.append([
            float(bb.findtext("xmin")) - 1.0,
            float(bb.findtext("ymin")) - 1.0,
            float(bb.findtext("xmax")),
            float(bb.findtext("ymax")),
        ])
        labels.append(CLASSES.index(name) + 1)
        difficult.append((obj.findtext("difficult") or "0").strip() == "1")

    return {
        "width": int(size.findtext("width")),
        "height": int(size.findtext("height")),
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "difficult": torch.tensor(difficult, dtype=torch.bool),
    }


def load_split(split, data=DATA) -> list[dict]:
    """Every image in a split: id, image path, size, boxes, labels, difficult.

    Ids are "<year>/<voc id>", since VOC2007 and VOC2012 ids are separate
    namespaces. Parsing ~21k XML files takes a few seconds, so the result is
    cached next to the data; paths are stored relative to the devkit and
    resolved here, so the cache survives moving the repo.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
    kit = devkit(data)
    cache = Path(data) / "voc" / f"{split}.pt"

    if cache.exists():
        records = torch.load(cache)
    else:
        records = []
        for year, image_set in SPLITS[split]:
            base = kit / f"VOC{year}"
            listing = base / "ImageSets" / "Main" / f"{image_set}.txt"
            if not listing.exists():
                raise FileNotFoundError(f"{listing} missing; run `python -m detector_distillation.voc --download`")
            for voc_id in listing.read_text().split():
                record = parse_annotation(base / "Annotations" / f"{voc_id}.xml")
                record["id"] = f"{year}/{voc_id}"
                record["file"] = f"VOC{year}/JPEGImages/{voc_id}.jpg"
                records.append(record)
        torch.save(records, cache)

    for record in records:
        record["path"] = str(kit / record["file"])
    return records


def gt_targets(records) -> dict:
    """Real labels in the {id: {"boxes", "labels", "difficult"}} form the trainer and metric take."""
    return {
        r["id"]: {"boxes": r["boxes"], "labels": r["labels"], "difficult": r["difficult"]}
        for r in records
    }


def download(data=DATA):
    """Fetch the VOC tarballs (torchvision checks their md5s) and extract them.

    torchvision re-extracts on every call, even when the tarball is already
    there, so a year/split whose image list already exists is skipped.
    """
    from torchvision.datasets import VOCDetection

    for pairs in SPLITS.values():
        for year, image_set in pairs:
            listing = devkit(data) / f"VOC{year}" / "ImageSets" / "Main" / f"{image_set}.txt"
            if listing.exists():
                continue
            VOCDetection(str(Path(data) / "voc"), year=year, image_set=image_set, download=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true", help="fetch VOC if missing")
    parser.add_argument("--data", default=str(DATA))
    args = parser.parse_args(argv)
    if args.download:
        download(args.data)
    for split in SPLITS:
        records = load_split(split, args.data)
        objects = sum(len(r["labels"]) for r in records)
        hard = sum(int(r["difficult"].sum()) for r in records)
        print(f"{split:9s} {len(records):6d} images  {objects:6d} objects  ({hard} difficult)")


if __name__ == "__main__":
    main()
