"""Export a trained student to ONNX for the browser demo (web/index.html).

    python -m detector_distillation.export gt-s0                 -> runs/gt-s0/student.onnx
    python -m detector_distillation.export teacher-t0.5-s0 --out somewhere.onnx

The exported graph takes one 320x320 RGB image scaled to [0, 1], shape
[1, 3, 320, 320], and returns, for each of SSDLite's 3,234 anchors:

    boxes   [1, 3234, 4]    decoded x1, y1, x2, y2 in 320x320 input pixels
    scores  [1, 3234, 20]   softmax class probabilities, background dropped

Thresholding and non-maximum suppression stay out of the graph and happen in
the page: NMS is the part of torchvision's detector ONNX exports least
reliably, and a few lines of JavaScript do it fine. Needs `pip install onnx`
(and `onnxruntime` for the --check that compares it against torch).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from detector_distillation import voc
from detector_distillation.train import IMAGE_SIZE, RUNS, build_student


class Exportable(nn.Module):
    """The student without torchvision's dynamic pre/post-processing."""

    def __init__(self, model):
        super().__init__()
        from torchvision.models.detection.image_list import ImageList

        self.backbone, self.head, self.box_coder = model.backbone, model.head, model.box_coder
        t = model.transform
        self.register_buffer("mean", torch.tensor(t.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(t.image_std).view(1, 3, 1, 1))
        # Anchors depend only on the input size, which is fixed: compute them once.
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
            features = list(self.backbone(dummy).values())
            anchors = model.anchor_generator(ImageList(dummy, [(IMAGE_SIZE, IMAGE_SIZE)]), features)[0]
        self.register_buffer("anchors", anchors)

    def forward(self, image):
        x = (image - self.mean) / self.std
        out = self.head(list(self.backbone(x).values()))
        boxes = self.box_coder.decode_single(out["bbox_regression"][0], self.anchors)
        boxes = boxes.clamp(0, IMAGE_SIZE).unsqueeze(0)
        scores = torch.softmax(out["cls_logits"], dim=-1)[..., 1:]
        return boxes, scores


def load_student(name) -> nn.Module:
    run_dir = RUNS / name
    config = json.loads((run_dir / "metrics.json").read_text())["config"]
    model = build_student(config["pretrained_backbone"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval()


def export(name, out=None, check=True) -> Path:
    model = load_student(name)
    wrapped = Exportable(model).eval()
    out = Path(out) if out else RUNS / name / "student.onnx"
    dummy = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(wrapped, (dummy,), str(out), input_names=["image"],
                      output_names=["boxes", "scores"], opset_version=17, dynamo=False)
    if check:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        got = session.run(None, {"image": dummy.numpy()})
        with torch.no_grad():
            want = wrapped(dummy)
        for g, w, label in zip(got, want, ("boxes", "scores")):
            err = float(np.abs(g - w.numpy()).max())
            print(f"  {label}: max |onnx - torch| = {err:.2e}")
            if err > 1e-2:
                raise RuntimeError(f"ONNX {label} disagree with torch by {err}")
    print(f"{name} -> {out} ({out.stat().st_size / 1e6:.1f} MB); classes: {', '.join(voc.CLASSES)}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", help="a run under runs/")
    parser.add_argument("--out")
    parser.add_argument("--no-check", dest="check", action="store_false")
    args = parser.parse_args(argv)
    export(args.name, args.out, args.check)


if __name__ == "__main__":
    main()
