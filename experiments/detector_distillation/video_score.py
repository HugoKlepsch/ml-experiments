"""Score video students, and the teacher against itself, on the held-out frames.

Answer keys:

    teacher     the teacher's own labels on every test frame (score >= 0.5): does it copy the teacher?
    handcheck   hand-checked test frames (handcheck.py), if any were reviewed: is it right?

Students learn different class sets: the first two the teacher's top five,
later ones only person and car. AP is computed class by class, so a class's
AP does not depend on which other classes a model has, and every run is also
summarised on the classes all of them share (SHARED) to compare across them.

Beyond AP, for each student and class:

    - the best-F1 score threshold, with precision and recall there
    - recall by box height: small objects are where a coarse grid loses
    - recall by the teacher's own score for each label: labels just over the
      0.5 cut-off are close to coin flips, for the teacher itself as well
    - how many of the student's false positives the teacher also saw, below 0.5
    - AP50 per video: Times Square's test views were seen in training, the
      walks' test streets were not

The yardstick is the same teacher run on mirror-image frames and scored
against its own labels: no student can be expected to agree with the teacher
more than the teacher agrees with itself. Its detections are cached in
data/video/teacher/mirrored-test.pt. Speed is the mean forward time per frame
on this GPU at batch 1 in fp16, for each student and for the teacher.

    python -m detector_distillation.video_score                    every runs/video-* student
    python -m detector_distillation.video_score video-scratch-e150 just these

Writes runs/video-scores.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from detector_distillation import handcheck, video
from detector_distillation.metrics import evaluate
from detector_distillation.video_label import THRESHOLD, build_teacher, coco_categories, load_dets

RUNS = Path(__file__).resolve().parent / "runs"
TEACHER_VARIANTS = ((1.0, False), (1.0, True), (1.5, False), (1.5, True))
MAX_DETS = 300  # crowds: torchvision's and VOC's 100 would cut real people
SHARED = ("person", "car")  # the classes every video student learns
HEIGHTS = ((0, 32), (32, 64), (64, 128), (128, math.inf))  # box height in pixels
TEACHER_SCORES = ((0.5, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, math.inf))
FLOOR = 0.05  # lowest score considered when choosing a student's operating point


def keyed(dets, categories, classes, lo=THRESHOLD, hi=math.inf) -> dict:
    """Teacher detections with lo <= score < hi in `classes`: {id: {"boxes", "scores", "labels" 1-based}}."""
    index = {name: i for i, name in enumerate(classes)}
    lut = torch.tensor([index.get(name, -1) for name in categories])
    out = {}
    for image_id, d in dets.items():
        labels = lut[d["labels"]]
        keep = (labels >= 0) & (d["scores"] >= lo) & (d["scores"] < hi)
        out[image_id] = {"boxes": d["boxes"][keep], "scores": d["scores"][keep], "labels": labels[keep] + 1}
    return out


def teacher_preds(dets, categories, classes) -> dict:
    """Teacher detections in `classes`, every score kept so AP sees the whole ranking."""
    return keyed(dets, categories, classes, lo=-math.inf)


def yolo_preds(weights, records, *, imgsz=1280, device=0) -> tuple[dict, float, list[str]]:
    """A student's detections on `records` at conf 0.001 (a full ranking for AP), its ms per frame, its classes.

    One frame per call. Handed a list, Ultralytics loads every image into a
    single batch: the 1,915 test frames asked for 5 GB of GPU memory at once.
    Batch 1 is also the speed worth reporting, a frame as it arrives.
    """
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    model = YOLO(str(weights))
    classes = [model.names[i] for i in range(len(model.names))]
    preds, ms = {}, []
    for r in records:
        (res,) = model.predict(r["path"], imgsz=imgsz, conf=0.001, max_det=MAX_DETS, quantize=16, device=device,
                               verbose=False)
        b = res.boxes
        preds[r["id"]] = {"boxes": b.xyxy.cpu().float(), "scores": b.conf.cpu().float(),
                          "labels": b.cls.cpu().long() + 1}
        ms.append(res.speed["inference"])
    warm = ms[10:] or ms  # the first frames include CUDA warm-up
    return preds, sum(warm) / len(warm), classes


@torch.no_grad()
def teacher_ms(records, *, n=110, device="cuda") -> float:
    """The teacher's ms per frame, timed as Ultralytics times the students.

    The frame is already decoded and on the GPU. The forward pass runs in fp16
    (autocast) and includes torchvision's own resize and box decoding. Frames
    are spread across the test set, and the first 10 are warm-up.
    """
    from torchvision.io import decode_image

    model = build_teacher().to(device)
    ms = []
    for r in records[::max(1, len(records) // n)][:n]:
        image = decode_image(r["path"]).to(device).float().div_(255)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            model([image])
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - start) * 1000)
    warm = ms[10:] or ms
    return sum(warm) / len(warm)


@torch.no_grad()
def mirrored_teacher(records, cache, *, device="cuda") -> dict:
    """The teacher on left-right mirrored frames, boxes flipped back, all COCO classes; cached."""
    if cache.exists():
        return torch.load(cache)
    from torch.utils.data import DataLoader

    from detector_distillation.teacher import ImageSet, _collate, raise_open_file_limit

    raise_open_file_limit()
    model = build_teacher().to(device)
    out = {}
    for ids, images in DataLoader(ImageSet(records), batch_size=4, num_workers=8, collate_fn=_collate):
        images = [im.to(device).float().div_(255).flip(-1) for im in images]
        for image_id, im, o in zip(ids, images, model(images)):
            b, width = o["boxes"].cpu(), im.shape[-1]
            flipped = b.clone()
            flipped[:, 0], flipped[:, 2] = width - b[:, 2], width - b[:, 0]
            out[image_id] = {"boxes": flipped, "scores": o["scores"].cpu(), "labels": o["labels"].cpu()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def score(preds, gts, classes, regions=None) -> dict:
    if regions:
        preds = handcheck.drop_in_regions(preds, regions)
    preds = {i: p for i, p in preds.items() if i in gts}
    m = evaluate(preds, gts, num_classes=len(classes), max_dets=MAX_DETS)
    m["ap50"] = dict(zip(classes, m["ap50"]))
    m["ap"] = dict(zip(classes, m["ap"]))
    return m


def greedy(pred, gt, cls) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """VOC greedy matching at IoU 0.5 for one class, highest score first, of predictions scoring >= FLOOR.

    Greedy matching in score order is prefix-consistent: the matches among
    predictions scoring >= t are exactly those this one pass finds among them.
    So one pass serves every threshold. A label counts as found at t when the
    prediction that took it scores >= t.

    Returns the predictions' scores (descending), whether each matched, the
    score of the prediction that took each label (-1 if none), and the
    unmatched predictions' boxes.
    """
    from torchvision.ops import box_iou

    mine = (pred["labels"] == cls) & (pred["scores"] >= FLOOR)
    order = torch.argsort(pred["scores"][mine], descending=True, stable=True)
    scores, boxes = pred["scores"][mine][order].numpy(), pred["boxes"][mine][order]
    gt_boxes = gt["boxes"][gt["labels"] == cls]
    hit = np.zeros(len(scores), bool)
    taken_by = np.full(len(gt_boxes), -1.0)
    if len(scores) and len(gt_boxes):
        iou = box_iou(boxes, gt_boxes).numpy()
        free = np.ones(len(gt_boxes), bool)
        for k in range(len(scores)):
            row = np.where(free, iou[k], -1.0)
            j = int(row.argmax())
            if row[j] >= 0.5:
                free[j], hit[k], taken_by[j] = False, True, scores[k]
    return scores, hit, taken_by, boxes[torch.from_numpy(~hit)]


def bucket_recall(found, values, edges) -> dict:
    """Share of labels found, by which [lo, hi) bucket of `values` they fall in."""
    out = {}
    for lo, hi in edges:
        inside = (values >= lo) & (values < hi)
        out[f"{lo:g}-{hi:g}"] = {"labels": int(inside.sum()),
                                 "recall": float(found[inside].mean()) if inside.any() else None}
    return out


def operating_point(preds, key, below, cls) -> dict:
    """A model's best-F1 threshold for one class, and where its hits and misses fall there.

    key    the answer key, with the teacher's score for each label
    below  what the teacher saw in this class under the label threshold, to
           check the model's false positives against
    """
    from torchvision.ops import box_iou

    scores, hits, taken, heights, label_scores, fp_scores, fp_seen = [], [], [], [], [], [], []
    for image_id, k in key.items():
        s, hit, taken_by, missed = greedy(preds[image_id], k, cls)
        mine = k["labels"] == cls
        scores.append(s)
        hits.append(hit)
        taken.append(taken_by)
        heights.append((k["boxes"][mine, 3] - k["boxes"][mine, 1]).numpy())
        label_scores.append(k["scores"][mine].numpy())
        seen = below[image_id]["boxes"][below[image_id]["labels"] == cls]
        fp_scores.append(s[~hit])
        fp_seen.append((box_iou(missed, seen).max(1).values >= 0.5).numpy() if len(missed) and len(seen)
                       else np.zeros(len(missed), bool))
    scores, hits, taken = np.concatenate(scores), np.concatenate(hits), np.concatenate(taken)
    heights, label_scores = np.concatenate(heights), np.concatenate(label_scores)
    fp_scores, fp_seen = np.concatenate(fp_scores), np.concatenate(fp_seen)
    n_labels = len(taken)

    def f1(t):
        return 2 * (hits & (scores >= t)).sum() / max(1, (scores >= t).sum() + n_labels)

    t = max((round(float(t), 2) for t in np.arange(FLOOR, 0.96, 0.05)), key=f1)
    tp, n_pred = int((hits & (scores >= t)).sum()), int((scores >= t).sum())
    found = taken >= t
    fp = fp_scores >= t
    return {
        "threshold": t, "f1": float(f1(t)), "labels": n_labels,
        "precision": tp / max(1, n_pred), "recall": tp / max(1, n_labels),
        "recall_by_height": bucket_recall(found, heights, HEIGHTS),
        "recall_by_teacher_score": bucket_recall(found, label_scores, TEACHER_SCORES),
        "false_positives": int(fp.sum()),
        "fp_teacher_saw_below_threshold": float(fp_seen[fp].mean()) if fp.any() else None,
    }


def assess(name, preds, classes, dets, categories, records) -> dict:
    """Every agreement measure of one model against the teacher's labels, in the model's own classes."""
    key = keyed(dets, categories, classes)
    below = keyed(dets, categories, classes, lo=0.05, hi=THRESHOLD)
    gts = {i: {"boxes": k["boxes"], "labels": k["labels"]} for i, k in key.items()}
    row = {"name": name, "classes": list(classes), "teacher": score(preds, gts, classes)}
    shared = [c for c in SHARED if c in classes]
    row["shared"] = {"classes": shared,
                     "map50": float(np.mean([row["teacher"]["ap50"][c] for c in shared])),
                     "map": float(np.mean([row["teacher"]["ap"][c] for c in shared]))}
    row["by_video"] = {}
    for v in video.VIDEOS:
        ids = [r["id"] for r in records if r["video"] == v]
        row["by_video"][v] = score({i: preds[i] for i in ids}, {i: gts[i] for i in ids}, classes)["ap50"]
    row["per_class"] = {c: operating_point(preds, key, below, i) for i, c in enumerate(classes, start=1)}
    return row


def print_report(rows):
    def num(x, width=7, digits=3):
        return f"{'-':>{width}s}" if x is None or x != x else f"{x:{width}.{digits}f}"

    print(f"\nAgainst the teacher's labels on the test frames; {'+'.join(SHARED)} is what every run shares.")
    print(f"{'':30s}{'+'.join(SHARED) + ' mAP50':>17s}{'50:95':>7s}{'own mAP50':>11s}{'classes':>8s}"
          f"{'ms/frame':>10s}{'person <32px':>14s}")
    for row in rows:
        own = row.get("teacher")
        small = row.get("per_class", {}).get("person", {}).get("recall_by_height", {}).get("0-32", {})
        print(f"{row['name']:30s}{num(row['shared']['map50'] if own else None, 17)}"
              f"{num(row['shared']['map'] if own else None)}{num(own['map50'] if own else None, 11)}"
              f"{len(row['classes']) if own else '':>8}{num(row.get('ms_per_frame'), 10, 1)}"
              f"{num(small.get('recall'), 14)}")

    scored = [r for r in rows if "teacher" in r]
    classes = list(dict.fromkeys(c for r in scored for c in r["classes"]))
    print("\nAP50 per class")
    print(f"{'':30s}" + "".join(f"{c[:12]:>13s}" for c in classes))
    for row in scored:
        print(f"{row['name']:30s}" + "".join(num(row["teacher"]["ap50"].get(c), 13) for c in classes))

    print("\nperson AP50 per video")
    print(f"{'':30s}" + "".join(f"{v:>13s}" for v in video.VIDEOS))
    for row in scored:
        print(f"{row['name']:30s}" + "".join(num(row["by_video"][v].get("person"), 13) for v in video.VIDEOS))

    for title, field in (("height (px)", "recall_by_height"), ("teacher's score", "recall_by_teacher_score")):
        print(f"\nperson recall at each model's best-F1 threshold, by the label's {title}")
        buckets = scored[0]["per_class"]["person"][field]
        print(f"{'':30s}" + "".join(f"{k:>12s}" for k in buckets) + f"{'threshold':>11s}")
        for row in scored:
            pc = row["per_class"]["person"]
            print(f"{row['name']:30s}" + "".join(num(b["recall"], 12) for b in pc[field].values())
                  + f"{pc['threshold']:11.2f}")
    counts = scored[0]["per_class"]["person"]
    print("labels per bucket: " + ", ".join(f"{k} {v['labels']}" for k, v in counts["recall_by_height"].items())
          + " | " + ", ".join(f"{k} {v['labels']}" for k, v in counts["recall_by_teacher_score"].items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", help="run names under runs/ (default: every video-* run with weights)")
    parser.add_argument("--no-teacher-variants", action="store_true")
    parser.add_argument("--data", default=str(video.DATA))
    args = parser.parse_args(argv)

    data = Path(args.data)
    categories = coco_categories()
    test = video.load_split("test", data)
    dets = load_dets("s1", data)
    dets = {r["id"]: dets[r["id"]] for r in test}

    rows = []
    names = args.runs or sorted(p.parent.parent.name for p in RUNS.glob("video-*/weights/best.pt"))
    for name in names:
        preds, ms, classes = yolo_preds(RUNS / name / "weights" / "best.pt", test)
        rows.append({**assess(name, preds, classes, dets, categories, test), "ms_per_frame": ms})
        print(f"scored {name}", flush=True)

    # The teacher against itself, on every class any student learned.
    union = list(dict.fromkeys([*SHARED, *(c for r in rows for c in r["classes"])]))
    mirrored = mirrored_teacher(test, data / "teacher" / "mirrored-test.pt")
    rows.append(assess("teacher, mirrored frames", teacher_preds(mirrored, categories, union), union, dets,
                       categories, test))
    rows.append({"name": "teacher", "classes": union, "ms_per_frame": teacher_ms(test)})

    # Hand-checked frames, for the runs whose classes they were labelled in.
    hc_path = data / "handcheck" / "handcheck.json"
    hc_classes = json.loads(hc_path.read_text())["classes"] if hc_path.exists() else None
    gts, regions = handcheck.load(hc_path, hc_classes) if hc_path.exists() else ({}, {})
    if gts:
        for row in rows[:len(names)]:
            if row["classes"] == hc_classes:
                preds, _, _ = yolo_preds(RUNS / row["name"] / "weights" / "best.pt",
                                         [r for r in test if r["id"] in gts])
                row["handcheck"] = score(preds, gts, hc_classes, regions)
        if not args.no_teacher_variants:
            from detector_distillation.video_label import label, variant_name

            frames = [r for r in test if r["id"] in gts]
            for scale, hflip in TEACHER_VARIANTS:
                variant = label(frames, scale=scale, hflip=hflip, quiet=True)
                rows.append({"name": f"teacher {variant_name(scale, hflip)}", "classes": hc_classes,
                             "handcheck": score(teacher_preds(variant, categories, hc_classes), gts, hc_classes,
                                                regions)})
        print("\nhand-checked frames (mAP50): " + ", ".join(f"{r['name']} {r['handcheck']['map50']:.3f}"
                                                         for r in rows if "handcheck" in r))
    else:
        print("no reviewed hand-checked frames: scoring against the teacher's labels only")

    print_report(rows)
    out = RUNS / "video-scores.json"
    out.write_text(json.dumps({"shared": SHARED, "frames": len(test), "rows": rows}, indent=1) + "\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
