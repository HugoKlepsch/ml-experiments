"""Mean average precision for detection, with the Pascal VOC matching rules.

For each class, every detection across the test set is ranked by score. Walking
an image's detections from most to least confident, each one is matched to the
same-class ground-truth box it overlaps most:

    IoU below the threshold                       false positive
    that box is `difficult`                       ignored (neither TP nor FP)
    that box was already claimed by a better one  false positive (a duplicate)
    otherwise                                     true positive, and the box is claimed

AP is the area under the interpolated precision/recall curve (the all-point
version the VOC devkit has used since 2010), and mAP is its mean over classes.
`map50` is the standard VOC number. `map` averages IoU thresholds 0.50:0.95 the
way COCO does, but keeps the VOC matching rules above, so it is close to, not
identical with, a COCO mAP.

Both sides are plain dicts keyed by image id:

    preds  {id: {"boxes": [N, 4] xyxy, "scores": [N], "labels": [N]}}
    gts    {id: {"boxes": [M, 4] xyxy, "labels": [M], "difficult": [M] (optional)}}

An image in `gts` with no entry in `preds` simply has no detections. A
prediction for an image that is not in `gts` is an error: it almost always
means the two sides were keyed differently, and silently dropping it would
report a number for the wrong test set.
"""

from __future__ import annotations

import numpy as np
import torch
from torchvision.ops import box_iou

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def average_precision(scores, outcomes, n_pos) -> float:
    """All-point interpolated AP from per-detection outcomes (1 TP, 0 FP, -1 ignored)."""
    if n_pos == 0:
        return float("nan")
    scores = np.asarray(scores, dtype=np.float64)
    outcomes = np.asarray(outcomes)
    keep = outcomes >= 0
    scores, tp = scores[keep], outcomes[keep].astype(np.float64)
    if len(tp) == 0:
        return 0.0

    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    recall = ctp / n_pos
    precision = ctp / np.maximum(ctp + cfp, np.finfo(np.float64).eps)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def _match_image(pred, gt, thresholds):
    """Outcomes [N, T] for one image's detections, already sorted by score."""
    n, t = len(pred["scores"]), len(thresholds)
    outcomes = np.zeros((n, t), dtype=np.int8)
    g_boxes = gt["boxes"]
    if n == 0 or len(g_boxes) == 0:
        return outcomes

    iou = box_iou(pred["boxes"].float(), g_boxes.float()).numpy()
    same = pred["labels"].numpy()[:, None] == gt["labels"].numpy()[None, :]
    iou = np.where(same, iou, -1.0)
    best = iou.argmax(axis=1)
    best_iou = iou[np.arange(n), best]

    difficult = gt.get("difficult")
    difficult = np.zeros(len(g_boxes), bool) if difficult is None else difficult.numpy()
    claimed = np.zeros((len(g_boxes), t), dtype=bool)

    for k in np.nonzero(best_iou >= thresholds[0])[0]:  # in score order
        j = best[k]
        hit = best_iou[k] >= thresholds
        if difficult[j]:
            outcomes[k, hit] = -1
            continue
        fresh = hit & ~claimed[j]
        outcomes[k, fresh] = 1
        claimed[j, fresh] = True
    return outcomes


def label_quality(dets, gts, thresholds=(0.3, 0.5, 0.7, 0.9), iou=0.5) -> list[dict]:
    """How good are the hard labels cut from `dets` at each score threshold, judged against `gts`?

    precision  share of kept boxes that land on a real object of the right class
    recall     share of real objects that some kept box lands on

    Matching follows `evaluate` at a single IoU, so a box on a `difficult`
    object counts on neither side, and a second box on an object already
    claimed is a false positive.
    """
    unknown = set(dets) - set(gts)
    if unknown:
        raise KeyError(f"{len(unknown)} labelled images are not in the ground truth")
    n_pos = sum(int((~g["difficult"]).sum()) if g.get("difficult") is not None else len(g["labels"])
                for g in gts.values())
    rows = []
    for threshold in thresholds:
        kept = tp = fp = 0
        for image_id, gt in gts.items():
            d = dets.get(image_id)
            if d is None:
                continue
            keep = torch.nonzero(d["scores"] >= threshold).squeeze(1)
            keep = keep[torch.argsort(d["scores"][keep], descending=True, stable=True)]
            sub = {k: d[k][keep] for k in ("boxes", "scores", "labels")}
            out = _match_image(sub, gt, np.asarray([iou]))[:, 0]
            kept += len(keep)
            tp += int((out == 1).sum())
            fp += int((out == 0).sum())
        rows.append({"threshold": threshold, "boxes": kept,
                     "precision": tp / max(1, tp + fp), "recall": tp / max(1, n_pos)})
    return rows


def evaluate(preds, gts, *, num_classes=20, iou_thresholds=IOU_THRESHOLDS, max_dets=100) -> dict:
    """mAP of `preds` against `gts`; labels run 1..num_classes (0 is background)."""
    unknown = set(preds) - set(gts)
    if unknown:
        raise KeyError(f"{len(unknown)} predicted images are not in the ground truth, "
                       f"e.g. {sorted(unknown)[:3]}")
    thresholds = np.asarray(iou_thresholds, dtype=np.float64)
    if 0.5 not in iou_thresholds:
        raise ValueError("iou_thresholds must include 0.5")
    i50 = list(iou_thresholds).index(0.5)

    n_pos = np.zeros(num_classes + 1, dtype=np.int64)
    scores = [[] for _ in range(num_classes + 1)]
    outcomes = [[] for _ in range(num_classes + 1)]

    for image_id, gt in gts.items():
        labels = gt["labels"]
        difficult = gt.get("difficult")
        counted = labels if difficult is None else labels[~difficult]
        n_pos += np.bincount(counted.numpy(), minlength=num_classes + 1)[: num_classes + 1]

        pred = preds.get(image_id)
        if pred is None or len(pred["scores"]) == 0:
            continue
        order = torch.argsort(pred["scores"], descending=True, stable=True)[:max_dets]
        pred = {k: pred[k][order] for k in ("boxes", "scores", "labels")}
        result = _match_image(pred, gt, thresholds)
        p_labels = pred["labels"].numpy()
        p_scores = pred["scores"].float().numpy()
        for c in np.unique(p_labels):
            mask = p_labels == c
            scores[c].append(p_scores[mask])
            outcomes[c].append(result[mask])

    ap = np.full((num_classes, len(thresholds)), np.nan)
    for c in range(1, num_classes + 1):
        cs = np.concatenate(scores[c]) if scores[c] else np.zeros(0)
        co = np.concatenate(outcomes[c]) if outcomes[c] else np.zeros((0, len(thresholds)))
        for t in range(len(thresholds)):
            ap[c - 1, t] = average_precision(cs, co[:, t], n_pos[c])

    return {
        "map50": float(np.nanmean(ap[:, i50])),
        "map": float(np.nanmean(ap)),
        "ap50": [float(x) for x in ap[:, i50]],
        # Per class, averaged over the IoU thresholds; NaN for a class with no ground truth (its whole row is NaN).
        "ap": [float(x) for x in ap.mean(axis=1)],
        "images": len(gts),
        "objects": int(n_pos.sum()),
    }
