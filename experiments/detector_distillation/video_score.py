"""Score video students, and teacher variants, on the held-out frames.

Two answer keys, as on VOC one counted and one explained:

    handcheck   the hand-checked test frames (handcheck.py): is it right?
    teacher     the teacher's own labels on every test frame (score >= 0.5): does it copy the teacher?

Students are scored on both. Teacher variants (bigger input, mirrored pass) are
scored on the hand-checked frames only, where they are run on the spot; that
is how to tell whether a different teacher would have given better labels.
Speed is each student's mean forward time per frame on this GPU, batch 1, fp16.

    python -m detector_distillation.video_score                       every runs/video-* student
    python -m detector_distillation.video_score video-scratch-e150    just these

Writes runs/video-scores.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from detector_distillation import handcheck, video
from detector_distillation.metrics import evaluate
from detector_distillation.video_label import THRESHOLD, coco_categories, load_dets, to_targets

RUNS = Path(__file__).resolve().parent / "runs"
TEACHER_VARIANTS = ((1.0, False), (1.0, True), (1.5, False), (1.5, True))
MAX_DETS = 300  # crowds: torchvision's and VOC's 100 would cut real people


def one_based(targets) -> dict:
    return {i: {**t, "labels": t["labels"] + 1} for i, t in targets.items()}


def teacher_preds(dets, categories, classes) -> dict:
    """Teacher detections in the student's classes, every score kept so AP sees the whole ranking."""
    index = {name: i for i, name in enumerate(classes)}
    lut = torch.tensor([index.get(name, -1) for name in categories])
    out = {}
    for image_id, d in dets.items():
        labels = lut[d["labels"]]
        keep = labels >= 0
        out[image_id] = {"boxes": d["boxes"][keep], "scores": d["scores"][keep], "labels": labels[keep] + 1}
    return out


def yolo_preds(weights, records, classes, *, imgsz=1280, device=0) -> tuple[dict, float]:
    """A student's detections on `records` at conf 0.001 (a full ranking for AP), and its ms per frame."""
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    model = YOLO(str(weights))
    names = [model.names[i] for i in range(len(model.names))]
    if names != list(classes):
        raise ValueError(f"{weights} predicts {names}, not the dataset's {list(classes)}")
    preds, ms = {}, []
    for r, res in zip(records, model.predict([r["path"] for r in records], stream=True, imgsz=imgsz,
                                              conf=0.001, max_det=MAX_DETS, half=True, device=device,
                                              verbose=False)):
        b = res.boxes
        preds[r["id"]] = {"boxes": b.xyxy.cpu().float(), "scores": b.conf.cpu().float(),
                          "labels": b.cls.cpu().long() + 1}
        ms.append(res.speed["inference"])
    warm = ms[10:] or ms  # the first frames include CUDA warm-up
    return preds, sum(warm) / len(warm)


def score(preds, gts, classes, regions=None) -> dict:
    if regions:
        preds = handcheck.drop_in_regions(preds, regions)
    preds = {i: p for i, p in preds.items() if i in gts}
    m = evaluate(preds, gts, num_classes=len(classes), max_dets=MAX_DETS)
    m["ap50"] = dict(zip(classes, m["ap50"]))
    return m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", help="run names under runs/ (default: every video-* run with weights)")
    parser.add_argument("--no-teacher-variants", action="store_true")
    parser.add_argument("--data", default=str(video.DATA))
    args = parser.parse_args(argv)

    data = Path(args.data)
    classes = json.loads((data / "yolo" / "classes.json").read_text())["classes"]
    categories = coco_categories()
    test = video.load_split("test", data)
    dets = load_dets("s1", data)
    keys = {}  # name -> (answer key, ignore regions)
    hc_path = data / "handcheck" / "handcheck.json"
    gts, regions = handcheck.load(hc_path, classes) if hc_path.exists() else ({}, {})
    if gts:
        keys["handcheck"] = (gts, regions)
    else:
        print("no reviewed hand-checked frames yet: scoring against the teacher's labels only")
    keys["teacher"] = (one_based(to_targets({r["id"]: dets[r["id"]] for r in test}, categories, classes,
                                            THRESHOLD)), None)

    rows = []
    names = args.runs or sorted(p.parent.parent.name for p in RUNS.glob("video-*/weights/best.pt"))
    for name in names:
        weights = RUNS / name / "weights" / "best.pt"
        preds, ms = yolo_preds(weights, test, classes)
        row = {"name": name, "ms_per_frame": ms}
        for key, (gts, regions) in keys.items():
            row[key] = score(preds, gts, classes, regions)
        rows.append(row)

    if "handcheck" in keys and not args.no_teacher_variants:
        from detector_distillation.video_label import label, variant_name

        gts, regions = keys["handcheck"]
        frames = [r for r in test if r["id"] in gts]
        for scale, hflip in TEACHER_VARIANTS:
            dets = label(frames, scale=scale, hflip=hflip, quiet=True)
            rows.append({"name": f"teacher {variant_name(scale, hflip)}",
                         "handcheck": score(teacher_preds(dets, categories, classes), gts, classes, regions)})

    print(f"\n{'':24s}" + "".join(f"{k + ' mAP50':>18s}{'50:95':>7s}" for k in keys) + f"{'ms/frame':>10s}")
    for row in rows:
        cells = "".join(f"{row[k]['map50']:18.3f}{row[k]['map']:7.3f}" if k in row else f"{'':25s}" for k in keys)
        ms = f"{row['ms_per_frame']:10.1f}" if "ms_per_frame" in row else ""
        print(f"{row['name']:24s}{cells}{ms}")
    for key in keys:
        print(f"\nAP50 per class vs {key}")
        print(f"{'':24s}" + "".join(f"{c[:12]:>13s}" for c in classes))
        for row in rows:
            if key in row:
                print(f"{row['name']:24s}" + "".join(f"{row[key]['ap50'][c]:13.3f}" for c in classes))
    out = RUNS / "video-scores.json"
    out.write_text(json.dumps({"classes": classes, "keys": {k: len(v[0]) for k, v in keys.items()},
                               "rows": rows}, indent=2) + "\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
