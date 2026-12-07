"""Run the teacher detector over VOC, cache everything it says, and score it.

The teacher is torchvision's Faster R-CNN v2 (ResNet-50 FPN), trained on COCO.
It has never seen a VOC label, but all 20 VOC classes are COCO classes, so its
output maps straight onto VOC; detections of the other 60 COCO classes are
dropped.

The cache keeps every detection down to a low score (0.05) with its raw score,
not just the confident ones. Thresholds, ignore bands and soft targets are then
choices made at training time, without rerunning the teacher.

    python -m detector_distillation.teacher trainval test     label both splits (~20 min on a 2080)

Scoring the teacher on VOC2007 test gives the ceiling for the student: the
student learns from the teacher's labels, so it should not expect to beat it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from detector_distillation import voc
from detector_distillation.metrics import evaluate, label_quality

TEACHER = "fasterrcnn_resnet50_fpn_v2"


def coco_to_voc_lut(categories) -> torch.Tensor:
    """Map the teacher's COCO label indices to VOC labels; 0 means "not a VOC class"."""
    lut = torch.zeros(len(categories), dtype=torch.int64)
    for index, name in enumerate(categories):
        if name in voc.COCO_TO_VOC:
            lut[index] = voc.CLASSES.index(voc.COCO_TO_VOC[name]) + 1
    found = int((lut > 0).sum())
    if found != len(voc.CLASSES):
        raise RuntimeError(f"only {found} of {len(voc.CLASSES)} VOC classes found in the teacher's categories")
    return lut


def build_teacher(min_score=0.05):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    # Keep 300 per image before dropping non-VOC classes, then 100 after, so a
    # crowd of non-VOC detections cannot push VOC ones out of the top 100.
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=min_score,
                                       box_detections_per_img=300)
    return model.eval(), coco_to_voc_lut(weights.meta["categories"])


class ImageSet(Dataset):
    """Decoded uint8 images by record, for inference.

    Holds only ids and paths. Since Python 3.14, DataLoader workers start by
    forkserver and receive the dataset pickled; every tensor in it would travel
    as its own shared-memory file descriptor, and 20k records' worth of those
    exhausts the open-file limit.
    """

    def __init__(self, records):
        self.items = [(r["id"], r["path"]) for r in records]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from torchvision.io import ImageReadMode, decode_image, read_file

        image_id, path = self.items[i]
        return image_id, decode_image(read_file(path), mode=ImageReadMode.RGB)


def _collate(batch):
    ids, images = zip(*batch)
    return list(ids), list(images)


def raise_open_file_limit(want=65536):
    """Lift the soft open-file limit toward the hard one.

    Worker processes hand each tensor in a batch back over its own file
    descriptor, and a soft limit of 1024 is common; a few prefetched batches of
    variable-size images get uncomfortably close. Raising a soft limit up to
    the hard one needs no privileges.
    """
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ImportError, ValueError, OSError):
        pass


@torch.no_grad()
def label(records, *, batch=2, workers=8, device="cuda", min_score=0.05, max_dets=100,
          amp=False, quiet=False) -> dict:
    """Teacher detections for every record: {id: {"boxes", "scores", "labels"}} in VOC labels.

    fp32 by default. Under autocast torchvision decodes boxes in fp16, which at
    ~1000px costs up to half a pixel; harmless at IoU 0.5, but this pass runs
    once and everything downstream inherits it, so it is not worth the speed.
    """
    raise_open_file_limit()
    model, lut = build_teacher(min_score)
    model.to(device)
    lut = lut.to(device)
    loader = DataLoader(ImageSet(records), batch_size=batch, num_workers=workers,
                        collate_fn=_collate, pin_memory=device != "cpu")

    dets, start = {}, time.time()
    for step, (ids, images) in enumerate(loader):
        images = [im.to(device, non_blocking=True).float().div_(255) for im in images]
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16,
                            enabled=amp and device != "cpu"):
            outputs = model(images)
        for image_id, out in zip(ids, outputs):
            labels = lut[out["labels"]]
            keep = torch.nonzero(labels > 0).squeeze(1)[:max_dets]  # outputs are score-sorted
            dets[image_id] = {
                "boxes": out["boxes"][keep].float().cpu(),
                "scores": out["scores"][keep].float().cpu(),
                "labels": labels[keep].cpu(),
            }
        if not quiet and (step + 1) % 100 == 0:
            done = len(dets)
            rate = done / (time.time() - start)
            print(f"  {done}/{len(records)} images  {rate:.1f} img/s  "
                  f"eta {(len(records) - done) / rate / 60:.1f} min", flush=True)
    return dets


def teacher_targets(dets, threshold) -> dict:
    """Hard pseudo-labels: the teacher's detections at or above `threshold`, as training targets."""
    out = {}
    for image_id, d in dets.items():
        keep = d["scores"] >= threshold
        out[image_id] = {"boxes": d["boxes"][keep], "labels": d["labels"][keep]}
    return out


def patch_unlabelled(gts, dets, threshold=0.9, max_iou=0.1) -> dict:
    """Real labels, plus the objects the teacher is sure of and VOC never labelled, marked difficult.

    VOC's annotators skipped plenty of real objects: background people, chairs
    cut off at the frame, a bottle in someone's hand. A detector that finds one
    is charged a false positive against the plain labels. Here, any teacher
    box scoring at least `threshold` that overlaps no labelled box of any class
    (IoU below `max_iou` with all of them) joins the labels as `difficult`, so
    finding it costs nothing and missing it costs nothing either.

    Both students are scored against the same patched labels, so it is fair
    between them; what it changes is how much each is penalised for finding
    things VOC left out.
    """
    from torchvision.ops import box_iou

    out = {}
    for image_id, gt in gts.items():
        d = dets.get(image_id)
        difficult = gt.get("difficult")
        if difficult is None:
            difficult = torch.zeros(len(gt["labels"]), dtype=torch.bool)
        boxes = labels = None
        if d is not None:
            keep = d["scores"] >= threshold
            boxes, labels = d["boxes"][keep], d["labels"][keep]
            if len(boxes) and len(gt["boxes"]):
                alone = box_iou(boxes, gt["boxes"]).max(dim=1).values < max_iou
                boxes, labels = boxes[alone], labels[alone]
        if boxes is None or len(boxes) == 0:
            out[image_id] = {"boxes": gt["boxes"], "labels": gt["labels"], "difficult": difficult}
            continue
        out[image_id] = {
            "boxes": torch.cat([gt["boxes"], boxes]),
            "labels": torch.cat([gt["labels"], labels]),
            "difficult": torch.cat([difficult, torch.ones(len(boxes), dtype=torch.bool)]),
        }
    return out


def cache_path(split, data=voc.DATA) -> Path:
    return Path(data) / "teacher" / f"{split}.pt"


def load_dets(split, data=voc.DATA) -> dict:
    path = cache_path(split, data)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m detector_distillation.teacher {split}`")
    return torch.load(path)["dets"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("splits", nargs="+", choices=sorted(voc.SPLITS))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--amp", action="store_true", help="fp16 autocast: faster, boxes ~0.5px coarser")
    parser.add_argument("--data", default=str(voc.DATA))
    parser.add_argument("--force", action="store_true", help="relabel even if cached")
    args = parser.parse_args(argv)

    for split in args.splits:
        records = voc.load_split(split, args.data)
        path = cache_path(split, args.data)
        if path.exists() and not args.force:
            print(f"{split}: cached at {path}")
            dets = load_dets(split, args.data)
        else:
            print(f"{split}: labelling {len(records)} images with {TEACHER}")
            start = time.time()
            dets = label(records, batch=args.batch, workers=args.workers, device=args.device,
                         min_score=args.min_score, amp=args.amp)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"teacher": TEACHER, "min_score": args.min_score, "dets": dets}, path)
            print(f"{split}: {len(dets)} images in {(time.time() - start) / 60:.1f} min -> {path}")

        real = sum(int((~r["difficult"]).sum()) for r in records)
        print(f"{split}: hard labels vs the real ones ({real} real boxes not marked difficult, IoU 0.5)")
        print(f"  {'threshold':>9s} {'boxes':>7s} {'precision':>9s} {'recall':>7s}")
        for row in label_quality(dets, voc.gt_targets(records)):
            print(f"  {row['threshold']:9.2f} {row['boxes']:7d} {row['precision']:9.3f} {row['recall']:7.3f}")

        if split == "test":
            metrics = evaluate(dets, voc.gt_targets(records))
            metrics["teacher"] = TEACHER
            print(f"teacher on VOC2007 test: mAP50 {metrics['map50']:.3f}  "
                  f"mAP50:95 {metrics['map']:.3f}")
            for name, ap in zip(voc.CLASSES, metrics["ap50"]):
                print(f"  {name:12s} {ap:.3f}")
            out = path.with_name("test_metrics.json")
            out.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
