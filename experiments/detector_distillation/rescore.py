"""Re-score saved students against the current answer keys.

    python -m detector_distillation.rescore                 every run under runs/
    python -m detector_distillation.rescore gt-s0 gt-s1     just these

Loads each run's weights, predicts VOC2007 test once, scores that against every
answer key `detector_distillation.train.build_eval_sets` builds, and rewrites the run's
"final" scores. The training history is left as it was. Use it after adding an
answer key, so older runs stay comparable with newer ones.
"""

from __future__ import annotations

import argparse
import json

import torch

from detector_distillation import voc
from detector_distillation.train import RUNS, build_eval_sets, build_student, score


def rescore(names=(), *, data=voc.DATA, device="cuda", workers=8, quiet=False) -> list[str]:
    test_records = voc.load_split("test", data)
    eval_sets = build_eval_sets(test_records, data, quiet=quiet)
    done = []
    for path in sorted(RUNS.glob("*/metrics.json")):
        run = json.loads(path.read_text())
        if names and run["name"] not in names:
            continue
        # Same architecture as training, which the backbone flag changes (see build_student).
        model = build_student(run["config"]["pretrained_backbone"])
        model.load_state_dict(torch.load(path.parent / "model.pt", map_location="cpu"))
        model.to(device)
        run["final"] = score(model, test_records, eval_sets, workers=workers, device=device)
        path.write_text(json.dumps(run, indent=2) + "\n")
        done.append(run["name"])
        if not quiet:
            scores = "  ".join(f"{k} {v['map50']:.3f}" for k, v in run["final"].items())
            print(f"{run['name']:24s} mAP50  {scores}", flush=True)
    missing = sorted(set(names) - set(done))
    if missing:
        raise SystemExit(f"no saved run named {missing}")
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data", default=str(voc.DATA))
    args = parser.parse_args(argv)
    rescore(args.names, data=args.data, device=args.device, workers=args.workers)


if __name__ == "__main__":
    main()
