"""Train an SSDLite student on VOC, from real labels or from the teacher's.

The student is torchvision's SSDLite320 with a MobileNetV3-Large backbone: about
4.0M parameters at 320x320, against the teacher's 43.7M at ~800px. Its backbone
starts from ImageNet weights and its detection head from scratch, so everything
it knows about boxes and VOC classes comes from the labels it trains on.

    python -m detector_distillation.train --labels gt                       real VOC labels
    python -m detector_distillation.train --labels teacher                  teacher detections scoring >= 0.5
    python -m detector_distillation.train --labels teacher --threshold 0.3 --subset 1650 --seed 1

Every run is scored on VOC2007 test against three answer keys (build_eval_sets):
the real labels (is it right?), the real labels with the objects VOC forgot to
label set aside (is it right, not counting VOC's omissions?), and the teacher's
own test-set detections at 0.5 (does it agree with the teacher?). A student can
agree closely with the teacher and still be wrong wherever the teacher is, which
is why the first number is the one that counts and the last only explains it.

`--subset N` trains on N images drawn from trainval by `--seed`. The draw does
not depend on the label source, so a gt run and a teacher run with the same
seed and N see exactly the same images.

Runs are saved to runs/<name>/: the weights, and a metrics.json with the
config, the per-epoch history and the final scores.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from detector_distillation import voc
from detector_distillation.metrics import evaluate
from detector_distillation.teacher import (ImageSet, _collate, load_dets, patch_unlabelled, raise_open_file_limit,
                            teacher_targets)

RUNS = voc.ROOT / "runs"
IMAGE_SIZE = 320
AGREEMENT_THRESHOLD = 0.5  # teacher test detections at this score are the "agreement" ground truth

DEFAULTS = {
    "labels": "teacher",        # "gt" or "teacher"
    "threshold": 0.5,           # teacher score cut-off for hard labels
    "subset": None,             # train on this many trainval images (None: all 16,551)
    "seed": 0,
    "epochs": 60,
    "batch": 64,
    "lr": 0.05,                 # torchvision's SSDLite recipe (0.15 at batch 192), scaled linearly
    "weight_decay": 4e-5,
    "warmup_epochs": 1,
    "workers": 8,               # ~2,900 img/s on a 7700X; more workers measured slower
    "device": "cuda",
    "amp": True,
    "eval_every": 10,
    "pretrained_backbone": True,
}


class TrainSet(Dataset):
    """Images with their targets, augmented the way torchvision's SSDLite recipe does.

    Random IoU crop and horizontal flip, then a resize to 320x320 here rather
    than in the model, so workers ship small fixed-size uint8 tensors. An image
    with no targets (common under a high teacher threshold) skips the crop,
    which needs boxes to aim at, and trains as pure background.

    Targets are held as numpy arrays, not tensors, for the reason ImageSet
    holds only paths: tensors would reach forkserver workers one file
    descriptor each.
    """

    def __init__(self, records, targets, size=IMAGE_SIZE, augment=True):
        import torchvision.transforms.v2 as T

        missing = [r["id"] for r in records if r["id"] not in targets]
        if missing:
            raise KeyError(f"{len(missing)} images have no targets, e.g. {missing[:3]}")
        self.items = [
            (r["path"], targets[r["id"]]["boxes"].numpy(), targets[r["id"]]["labels"].numpy())
            for r in records
        ]
        flip = T.RandomHorizontalFlip() if augment else T.Identity()
        finish = [T.Resize((size, size), antialias=True), T.SanitizeBoundingBoxes()]
        self.augment = T.Compose([T.RandomIoUCrop(), flip, *finish]) if augment else None
        self.plain = T.Compose([flip, *finish])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from torchvision import tv_tensors
        from torchvision.io import ImageReadMode, decode_image, read_file

        path, boxes, labels = self.items[i]
        image = tv_tensors.Image(decode_image(read_file(path), mode=ImageReadMode.RGB))
        boxes = tv_tensors.BoundingBoxes(torch.from_numpy(boxes.reshape(-1, 4)), format="XYXY",
                                         canvas_size=tuple(image.shape[-2:]))
        transform = self.augment if self.augment is not None and len(boxes) else self.plain
        image, out = transform(image, {"boxes": boxes, "labels": torch.from_numpy(labels)})
        return image.as_subclass(torch.Tensor), {
            "boxes": out["boxes"].as_subclass(torch.Tensor),
            "labels": out["labels"],
        }


def _stack(batch):
    """Pack a batch into four tensors: images, all boxes, all labels, boxes per image.

    One small tensor pair per image would cross from the worker process as ~130
    file descriptors per batch; with a dozen workers prefetching, that blows
    through a 1024 open-file limit. `_unpack` splits them again on the GPU.
    """
    images, targets = zip(*batch)
    counts = torch.tensor([len(t["labels"]) for t in targets], dtype=torch.int64)
    boxes = torch.cat([t["boxes"].reshape(-1, 4) for t in targets])
    labels = torch.cat([t["labels"] for t in targets])
    return torch.stack(images), boxes, labels, counts


def _unpack(boxes, labels, counts):
    sizes = counts.tolist()
    return [{"boxes": b, "labels": l} for b, l in zip(boxes.split(sizes), labels.split(sizes))]


def build_student(pretrained_backbone=True):
    """SSDLite320 for the 20 VOC classes plus background.

    The flag changes the architecture, not only the starting weights: without a
    pretrained backbone torchvision builds MobileNetV3's "reduced tail" (half
    the channels in the last stage), so weights only load into a model built
    with the same flag.
    """
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    backbone = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    return ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=backbone,
                                         num_classes=voc.NUM_CLASSES)


@torch.no_grad()
def predict(model, records, *, batch=32, workers=8, device="cuda", max_dets=100) -> dict:
    """Student detections at full resolution. fp32, so boxes are not decoded in fp16."""
    was_training = model.training
    model.eval()
    loader = DataLoader(ImageSet(records), batch_size=batch, num_workers=workers,
                        collate_fn=_collate, pin_memory=device != "cpu")
    preds = {}
    for ids, images in loader:
        images = [im.to(device, non_blocking=True).float().div_(255) for im in images]
        for image_id, out in zip(ids, model(images)):
            preds[image_id] = {
                "boxes": out["boxes"][:max_dets].float().cpu(),
                "scores": out["scores"][:max_dets].float().cpu(),
                "labels": out["labels"][:max_dets].cpu(),
            }
    model.train(was_training)
    return preds


def score(model, test_records, eval_sets, *, workers, device) -> dict:
    preds = predict(model, test_records, workers=workers, device=device)
    return {name: evaluate(preds, gts) for name, gts in eval_sets.items()}


def train_student(train_records, train_targets, *, test_records=None, eval_sets=None,
                  epochs, batch, lr, weight_decay, warmup_epochs, workers, device, amp,
                  eval_every, seed, pretrained_backbone, quiet=False) -> dict:
    """Train one student. Returns the model, per-epoch history and final scores."""
    raise_open_file_limit()
    random.seed(seed)
    torch.manual_seed(seed)
    model = build_student(pretrained_backbone).to(device)

    loader = DataLoader(
        TrainSet(train_records, train_targets), batch_size=batch, shuffle=True, drop_last=True,
        num_workers=workers, collate_fn=_stack, pin_memory=device != "cpu",
        persistent_workers=workers > 0, generator=torch.Generator().manual_seed(seed),
    )
    steps_per_epoch = len(loader)
    if steps_per_epoch == 0:
        raise ValueError(f"{len(train_records)} images is less than one batch of {batch}")
    total = epochs * steps_per_epoch
    warmup = max(1, int(warmup_epochs * steps_per_epoch))

    def schedule(step):  # linear warmup, then cosine to zero
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    device_type = torch.device(device).type
    use_amp = amp and device_type == "cuda"
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp)

    history, final = [], {}
    start = time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_start, running, seen = time.time(), 0.0, 0
        for images, boxes, labels, counts in loader:
            images = images.to(device, non_blocking=True).float().div_(255)
            targets = _unpack(boxes.to(device, non_blocking=True),
                              labels.to(device, non_blocking=True), counts)
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
                losses = model(list(images), targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}: "
                                         f"{ {k: float(v) for k, v in losses.items()} }")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.detach()) * len(images)
            seen += len(images)

        row = {"epoch": epoch, "loss": running / seen, "lr": optimizer.param_groups[0]["lr"],
               "seconds": time.time() - epoch_start}
        if eval_sets and (epoch % eval_every == 0 or epoch == epochs):
            final = score(model, test_records, eval_sets, workers=workers, device=device)
            for name, metrics in final.items():
                row[f"map50_{name}"] = metrics["map50"]
                row[f"map_{name}"] = metrics["map"]
        history.append(row)
        if not quiet:
            extra = "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith("map"))
            print(f"epoch {epoch:3d}/{epochs}  loss {row['loss']:.3f}  "
                  f"{row['seconds']:.0f}s  {extra}", flush=True)

    # The last epoch is always scored, so `final` already holds the trained model's scores.
    return {"model": model, "history": history, "final": final, "seconds": time.time() - start}


def build_eval_sets(test_records, data=voc.DATA, quiet=False) -> dict:
    """The answer keys every student is scored against on VOC2007 test.

    gt          VOC's own labels: the number that counts
    gt_patched  VOC's labels, plus the teacher's confident finds VOC never
                labelled, as ignored boxes (see teacher.patch_unlabelled)
    teacher     the teacher's own detections at 0.5: agreement, not accuracy
    """
    sets = {"gt": voc.gt_targets(test_records)}
    try:
        dets = load_dets("test", data)
    except FileNotFoundError:
        if not quiet:
            print("no teacher test labels; scoring against real labels only")
        return sets
    sets["gt_patched"] = patch_unlabelled(sets["gt"], dets)
    sets["teacher"] = teacher_targets(dets, AGREEMENT_THRESHOLD)
    return sets


def default_name(cfg) -> str:
    parts = [cfg["labels"]]
    if cfg["labels"] == "teacher":
        parts.append(f"t{cfg['threshold']:g}")
    if cfg["subset"]:
        parts.append(f"n{cfg['subset']}")
    parts.append(f"s{cfg['seed']}")
    return "-".join(parts)


def run(*, name=None, save=True, data=voc.DATA, quiet=False, **params) -> dict:
    """Train a student on VOC trainval and score it on VOC2007 test."""
    unknown = sorted(set(params) - set(DEFAULTS))
    if unknown:
        # A typo silently falling back to the default would make a sweep measure noise.
        raise TypeError(f"unknown parameters {unknown}; expected some of {sorted(DEFAULTS)}")
    cfg = {**DEFAULTS, **params}
    if cfg["labels"] not in ("gt", "teacher"):
        raise ValueError(f"labels must be 'gt' or 'teacher', not {cfg['labels']!r}")

    records = voc.load_split("trainval", data)
    if cfg["subset"]:
        records = random.Random(cfg["seed"]).sample(records, cfg["subset"])
    if cfg["labels"] == "gt":
        targets = voc.gt_targets(records)
    else:
        dets = load_dets("trainval", data)
        targets = teacher_targets({r["id"]: dets[r["id"]] for r in records}, cfg["threshold"])

    test_records = voc.load_split("test", data)
    eval_sets = build_eval_sets(test_records, data, quiet=quiet)

    name = name or default_name(cfg)
    objects = sum(len(t["labels"]) for t in targets.values())
    if not quiet:
        print(f"{name}: {len(records)} images, {objects} {cfg['labels']} boxes, "
              f"{cfg['epochs']} epochs on {cfg['device']}", flush=True)

    train_params = {k: v for k, v in cfg.items() if k not in ("labels", "threshold", "subset")}
    result = train_student(records, targets, test_records=test_records, eval_sets=eval_sets,
                           quiet=quiet, **train_params)

    summary = {
        "name": name,
        "config": cfg,
        "train_images": len(records),
        "train_objects": objects,
        "seconds": result["seconds"],
        "final": result["final"],
        "history": result["history"],
    }
    if save:
        out = RUNS / name
        out.mkdir(parents=True, exist_ok=True)
        torch.save(result["model"].state_dict(), out / "model.pt")
        (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        summary["path"] = str(out)
    if not quiet:
        for set_name, metrics in result["final"].items():
            print(f"final vs {set_name:7s}  mAP50 {metrics['map50']:.3f}  mAP50:95 {metrics['map']:.3f}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", choices=("gt", "teacher"), default=DEFAULTS["labels"])
    parser.add_argument("--threshold", type=float, default=DEFAULTS["threshold"])
    parser.add_argument("--subset", type=int, default=DEFAULTS["subset"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument("--warmup-epochs", type=float, default=DEFAULTS["warmup_epochs"])
    parser.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    parser.add_argument("--device", default=DEFAULTS["device"])
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--eval-every", type=int, default=DEFAULTS["eval_every"])
    parser.add_argument("--name")
    parser.add_argument("--data", default=str(voc.DATA))
    args = vars(parser.parse_args(argv))
    run(name=args.pop("name"), data=args.pop("data"), **args)


if __name__ == "__main__":
    main()
