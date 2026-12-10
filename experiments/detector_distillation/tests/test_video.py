"""Tests for the video side: time splits, teacher-to-YOLO plumbing, hand-checked labels.

Nothing here needs a video, a GPU or ultralytics.
"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from detector_distillation import handcheck, video, video_label, video_score, video_train

HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
needs_torchvision = unittest.skipUnless(HAS_TORCHVISION, "needs torchvision")


def dets(boxes, scores, labels):
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor(scores, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)}


class TestSplits(unittest.TestCase):
    def test_blocks_in_time_order_with_gaps(self):
        n = 1000
        splits = [video.split_of(k, n) for k in range(n)]
        self.assertEqual(splits[:750], ["train"] * 750)
        self.assertEqual(splits[750:780], [None] * 30)
        self.assertEqual(splits[780:800], ["val"] * 20)
        self.assertEqual(splits[800:830], [None] * 30)
        self.assertEqual(splits[830:], ["test"] * 170)

    def test_no_test_frame_within_the_gap_of_training(self):
        for n in (200, 2040, 5844):
            last_train = max(k for k in range(n) if video.split_of(k, n) == "train")
            first_test = min(k for k in range(n) if video.split_of(k, n) == "test")
            self.assertGreaterEqual(first_test - last_train, video.GAP_SECONDS * video.FPS)

    def _frames(self, root, name, n):
        d = video.frames_dir(name, root)
        d.mkdir(parents=True)
        for k in range(n):
            (d / f"{name}-{k:05d}.jpg").touch()

    def test_records_carry_time_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._frames(tmp, "nycnight", 1000)
            rows = video.records(tmp, ["nycnight"])
            self.assertEqual(rows[0]["id"], "nycnight-00000")
            self.assertEqual(rows[-1]["t"], 999.0)
            self.assertEqual(len(rows), 1000 - 2 * video.GAP_SECONDS)
            self.assertEqual({r["split"] for r in video.load_split("val", tmp, ["nycnight"])}, {"val"})

    def test_a_missing_frame_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._frames(tmp, "nycnight", 50)
            (video.frames_dir("nycnight", tmp) / "nycnight-00010.jpg").unlink()
            with self.assertRaises(ValueError):
                video.records(tmp, ["nycnight"])

    def test_unknown_split_is_rejected(self):
        with self.assertRaises(ValueError):
            video.load_split("trainval")


class TestLabels(unittest.TestCase):
    categories = ["__background__", "person", "bicycle", "car", "handbag"]

    def test_top_classes_count_at_threshold_and_break_ties_by_name(self):
        d = {"a": dets([[0, 0, 1, 1]] * 6, [0.9, 0.9, 0.9, 0.4, 0.9, 0.9], [1, 1, 1, 1, 3, 2])}
        self.assertEqual(video_label.top_classes(d, self.categories, 0.5, k=2), [("person", 3), ("bicycle", 1)])

    def test_targets_keep_only_chosen_classes_above_threshold(self):
        d = {"a": dets([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3], [3, 3, 4, 4]],
                       [0.9, 0.5, 0.49, 0.9], [3, 1, 1, 4])}
        t = video_label.to_targets(d, self.categories, ["person", "car"], 0.5)["a"]
        self.assertEqual(t["labels"].tolist(), [1, 0])  # car is class 1, person class 0; handbag dropped
        self.assertEqual(t["boxes"].tolist(), [[0, 0, 1, 1], [1, 1, 2, 2]])

    def test_yolo_lines_normalise_and_clip(self):
        lines = video_label.yolo_lines(torch.tensor([[100., 50., 300., 250.], [-20., 0., 20., 40.],
                                                     [500., 500., 500., 600.]]),
                                       torch.tensor([2, 0, 1]), 1000, 500)
        self.assertEqual(lines[0], "2 0.200000 0.300000 0.200000 0.400000")
        self.assertEqual(lines[1], "0 0.010000 0.040000 0.020000 0.080000")  # clipped at x = 0
        self.assertEqual(len(lines), 2)  # the zero-width box is dropped

    @needs_torchvision
    def test_mirrored_detections_flip_back_and_merge(self):
        out = dets([[10, 10, 30, 50]], [0.8], [1])
        # The same person seen in the mirrored 100-px-wide frame, slightly more confident, plus one more.
        mirrored = dets([[70, 10, 90, 50], [0, 0, 10, 10]], [0.9, 0.6], [1, 1])
        merged = video_label.merge_flipped(out, mirrored, 100)
        self.assertEqual(merged["boxes"].tolist(), [[10, 10, 30, 50], [90, 0, 100, 10]])
        self.assertEqual([round(s, 2) for s in merged["scores"].tolist()], [0.9, 0.6])

    def test_variant_names(self):
        self.assertEqual(video_label.variant_name(), "s1")
        self.assertEqual(video_label.variant_name(1.5, True), "s1.5-flip")


class TestHandcheck(unittest.TestCase):
    def test_pick_spreads_frames_per_video(self):
        rows = [{"id": f"a-{k}", "video": "a"} for k in range(100)] + [{"id": f"b-{k}", "video": "b"} for k in range(3)]
        chosen = handcheck.pick(rows, per_video=5)
        self.assertEqual([r["id"] for r in chosen], ["a-0", "a-25", "a-50", "a-74", "a-99", "b-0", "b-1", "b-2"])

    def test_load_keeps_reviewed_frames_only(self):
        doc = {"classes": ["person", "car"], "frames": [
            {"id": "f1", "reviewed": True, "regions": [{"x1": 0, "y1": 0, "x2": 50, "y2": 50}],
             "boxes": [{"x1": 1, "y1": 2, "x2": 3, "y2": 4, "cls": 1, "difficult": False},
                       {"x1": 5, "y1": 6, "x2": 7, "y2": 8, "cls": 0, "difficult": True}]},
            {"id": "f2", "reviewed": False, "regions": [], "boxes": []},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "handcheck.json"
            path.write_text(json.dumps(doc))
            gts, regions = handcheck.load(path, ["person", "car"])
            self.assertEqual(list(gts), ["f1"])
            self.assertEqual(gts["f1"]["labels"].tolist(), [2, 1])  # 1-based for metrics.evaluate
            self.assertEqual(gts["f1"]["difficult"].tolist(), [False, True])
            self.assertEqual(regions["f1"].tolist(), [[0, 0, 50, 50]])
            with self.assertRaises(ValueError):
                handcheck.load(path, ["person", "bus"])

    def test_detections_mostly_inside_a_region_are_dropped(self):
        preds = {"f": dets([[10, 10, 20, 20], [45, 10, 65, 20], [35, 10, 55, 20], [80, 80, 90, 90]],
                           [0.9, 0.8, 0.7, 0.6], [1, 1, 1, 1])}
        regions = {"f": torch.tensor([[0., 0., 50., 50.]])}
        kept = handcheck.drop_in_regions(preds, regions)["f"]
        # inside, 25% inside, 75% inside, outside
        self.assertEqual(kept["scores"].tolist(), [0.800000011920929, 0.6000000238418579])


class TestTrainConfig(unittest.TestCase):
    def test_default_names(self):
        cfg = dict(video_train.DEFAULTS)
        self.assertEqual(video_train.default_name(cfg), "video-s-scratch-top2-e75")
        self.assertEqual(video_train.default_name({**cfg, "model": "yolo26s-p2"}), "video-s-p2-scratch-top2-e75")
        self.assertEqual(video_train.default_name({**cfg, "init": "coco", "top": 5, "fraction": 0.1, "seed": 2}),
                         "video-s-coco-top5-e75-f0.1-s2")

    def test_bad_parameters_are_rejected_before_any_work(self):
        with self.assertRaises(TypeError):
            video_train.train(epoch=10)
        with self.assertRaises(ValueError):
            video_train.train(init="imagenet")
        with self.assertRaises(ValueError):
            video_train.train(model="yolo26m")
        with self.assertRaises(ValueError):  # no COCO checkpoint has a stride-4 head
            video_train.train(model="yolo26s-p2", init="coco")

    def test_each_class_count_has_its_own_dataset(self):
        self.assertEqual(video_label.dataset_dir(2, "/d"), Path("/d/yolo-top2"))
        self.assertEqual(video_label.dataset_dir(5, "/d"), Path("/d/yolo-top5"))


class FakeYOLO:
    """Stands in for ultralytics.YOLO: one box per frame, and a record of what predict was given."""

    names = {0: "person", 1: "car"}

    def __init__(self, weights):
        self.calls = []
        FakeYOLO.last = self

    def predict(self, source, **kwargs):
        self.calls.append(source)
        boxes = types.SimpleNamespace(xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]), conf=torch.tensor([0.9]),
                                      cls=torch.tensor([1.0]))
        return [types.SimpleNamespace(boxes=boxes, speed={"inference": float(len(self.calls))})]


class TestStudentPredictions(unittest.TestCase):
    def setUp(self):
        fake = types.SimpleNamespace(YOLO=FakeYOLO, settings=types.SimpleNamespace(update=lambda d: None))
        patcher = mock.patch.dict(sys.modules, {"ultralytics": fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.records = [{"id": f"v-{k:05d}", "path": f"/frames/v-{k:05d}.jpg"} for k in range(12)]

    def test_frames_go_in_one_at_a_time(self):
        # A list would be loaded as one batch: the whole test set at once on the GPU.
        preds, _, _ = video_score.yolo_preds("best.pt", self.records)
        self.assertEqual(FakeYOLO.last.calls, [r["path"] for r in self.records])
        self.assertEqual(list(preds), [r["id"] for r in self.records])
        self.assertEqual(preds["v-00000"]["labels"].tolist(), [2])  # 1-based for the metrics

    def test_speed_skips_the_warm_up_frames(self):
        _, ms, _ = video_score.yolo_preds("best.pt", self.records)
        self.assertEqual(ms, (11 + 12) / 2)  # frames 11 and 12 only

    def test_classes_come_from_the_model(self):
        _, _, classes = video_score.yolo_preds("best.pt", self.records)
        self.assertEqual(classes, ["person", "car"])


def boxes_at(*xs, h=40):
    """Boxes 10 px wide and h tall, side by side at the given x positions."""
    return torch.tensor([[x, 0.0, x + 10.0, float(h)] for x in xs]).reshape(-1, 4)


class TestScoring(unittest.TestCase):
    def test_teacher_key_keeps_a_score_band_in_the_student_classes(self):
        categories = ["__background__", "person", "bicycle", "car"]
        d = {"f": {"boxes": boxes_at(0, 20, 40, 60), "scores": torch.tensor([0.9, 0.55, 0.3, 0.7]),
                   "labels": torch.tensor([1, 1, 1, 2])}}
        key = video_score.keyed(d, categories, ["person", "car"])
        self.assertEqual(key["f"]["labels"].tolist(), [1, 1])  # bicycle dropped, person at 0.3 below the cut
        below = video_score.keyed(d, categories, ["person", "car"], lo=0.05, hi=0.5)
        self.assertEqual(below["f"]["scores"].tolist(), [0.30000001192092896])

    def test_greedy_matching_serves_every_threshold(self):
        gt = {"boxes": boxes_at(0, 20), "labels": torch.tensor([1, 1])}
        pred = {"boxes": boxes_at(20, 0, 100, 1), "scores": torch.tensor([0.9, 0.6, 0.8, 0.3]),
                "labels": torch.tensor([1, 1, 1, 1])}
        scores, hit, taken_by, unmatched = video_score.greedy(pred, gt, 1)
        self.assertEqual(scores.tolist(), [0.8999999761581421, 0.800000011920929, 0.6000000238418579,
                                           0.30000001192092896])
        self.assertEqual(hit.tolist(), [True, False, True, False])  # x=100 hits nothing; x=1 finds x=0 taken
        self.assertEqual(taken_by.round(2).tolist(), [0.6, 0.9])
        self.assertEqual(len(unmatched), 2)

    def test_operating_point_splits_recall_by_height_and_teacher_score(self):
        # Labels: a small borderline one (missed) and two tall confident ones (found). Predictions: the two
        # tall ones at 0.9 and 0.7, and between them a false positive at 0.8 where the teacher saw 0.4.
        key = {"f": {"boxes": torch.cat([boxes_at(0, h=20), boxes_at(20, 40, h=100)]),
                     "scores": torch.tensor([0.55, 0.97, 0.97]), "labels": torch.tensor([1, 1, 1])}}
        below = {"f": {"boxes": boxes_at(200), "scores": torch.tensor([0.4]), "labels": torch.tensor([1])}}
        preds = {"f": {"boxes": torch.cat([boxes_at(20, h=100), boxes_at(200), boxes_at(40, h=100)]),
                       "scores": torch.tensor([0.9, 0.8, 0.7]), "labels": torch.tensor([1, 1, 1])}}
        op = video_score.operating_point(preds, key, below, 1)
        # Best F1 keeps all three predictions: 2 hits of 3 labels beats 1 hit with or without the false one.
        self.assertLessEqual(op["threshold"], 0.7)
        self.assertAlmostEqual(op["recall"], 2 / 3)
        self.assertAlmostEqual(op["precision"], 2 / 3)
        self.assertEqual(op["recall_by_height"]["0-32"], {"labels": 1, "recall": 0.0})
        self.assertEqual(op["recall_by_height"]["64-128"], {"labels": 2, "recall": 1.0})
        self.assertEqual(op["recall_by_teacher_score"]["0.5-0.6"]["recall"], 0.0)
        self.assertEqual(op["recall_by_teacher_score"]["0.95-inf"]["recall"], 1.0)
        self.assertEqual(op["false_positives"], 1)
        self.assertEqual(op["fp_teacher_saw_below_threshold"], 1.0)

    def test_metrics_report_ap_per_class(self):
        from detector_distillation.metrics import evaluate

        gts = {"f": {"boxes": boxes_at(0, 20), "labels": torch.tensor([1, 2])}}
        preds = {"f": {"boxes": boxes_at(0, 20), "scores": torch.tensor([0.9, 0.8]), "labels": torch.tensor([1, 1])}}
        m = evaluate(preds, gts, num_classes=3)
        self.assertEqual(m["ap"][0], 1.0)  # class 1 found exactly at every IoU
        self.assertEqual(m["ap"][1], 0.0)  # class 2 never predicted
        self.assertTrue(m["ap"][2] != m["ap"][2])  # class 3 has no labels: NaN


if __name__ == "__main__":
    unittest.main()
