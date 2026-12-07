"""Tests for the detection package: the metric's arithmetic, VOC parsing, the
teacher-to-target plumbing, and a tiny training run on synthetic images.

Nothing here needs VOC on disk or a GPU. The training run checks that the
pieces fit together, not that anything learns.
"""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import torch

HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
needs_torchvision = unittest.skipUnless(HAS_TORCHVISION, "needs torchvision")


def box(*xyxy):
    return torch.tensor([xyxy], dtype=torch.float32)


def dets(boxes, scores, labels):
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor(scores, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)}


def gt(boxes, labels, difficult=None):
    out = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
           "labels": torch.tensor(labels, dtype=torch.int64)}
    if difficult is not None:
        out["difficult"] = torch.tensor(difficult, dtype=torch.bool)
    return out


@needs_torchvision
class TestAveragePrecision(unittest.TestCase):
    def setUp(self):
        from detector_distillation.metrics import average_precision
        self.ap = average_precision

    def test_all_hits_is_one(self):
        self.assertAlmostEqual(self.ap([0.9, 0.8], [1, 1], 2), 1.0)

    def test_false_positive_ranked_first_halves_precision(self):
        self.assertAlmostEqual(self.ap([0.9, 0.8], [0, 1], 1), 0.5)

    def test_false_positive_ranked_last_costs_nothing(self):
        # Interpolated precision at full recall is reached before the FP.
        self.assertAlmostEqual(self.ap([0.9, 0.8], [1, 0], 1), 1.0)

    def test_missed_objects_cap_recall(self):
        self.assertAlmostEqual(self.ap([0.9], [1], 2), 0.5)

    def test_ignored_detections_are_neither_hit_nor_miss(self):
        self.assertAlmostEqual(self.ap([0.9, 0.8], [-1, 1], 1), 1.0)

    def test_no_positives_is_nan_not_zero(self):
        # A class absent from the test set must drop out of the mean, not drag it down.
        self.assertTrue(math.isnan(self.ap([0.9], [0], 0)))


@needs_torchvision
class TestEvaluate(unittest.TestCase):
    def setUp(self):
        from detector_distillation.metrics import evaluate
        self.evaluate = evaluate

    def test_perfect_predictions(self):
        gts = {"a": gt([[0, 0, 10, 10]], [1]), "b": gt([[5, 5, 20, 30]], [2])}
        preds = {"a": dets([[0, 0, 10, 10]], [0.9], [1]), "b": dets([[5, 5, 20, 30]], [0.7], [2])}
        result = self.evaluate(preds, gts, num_classes=2)
        self.assertAlmostEqual(result["map50"], 1.0)
        self.assertAlmostEqual(result["map"], 1.0)
        self.assertEqual(result["objects"], 2)

    def test_wrong_class_is_a_miss(self):
        gts = {"a": gt([[0, 0, 10, 10]], [1])}
        preds = {"a": dets([[0, 0, 10, 10]], [0.9], [2])}
        self.assertAlmostEqual(self.evaluate(preds, gts, num_classes=2)["map50"], 0.0)

    def test_duplicates_are_false_positives(self):
        from detector_distillation.metrics import IOU_THRESHOLDS, _match_image
        import numpy as np
        out = _match_image(dets([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], [1, 1]),
                           gt([[0, 0, 10, 10]], [1]), np.asarray(IOU_THRESHOLDS))
        self.assertTrue((out[0] == 1).all())
        self.assertTrue((out[1] == 0).all())

    def test_difficult_objects_are_ignored(self):
        # Counted as a false positive this would make AP 0.5; ignored, it is 1.0.
        gts = {"a": gt([[0, 0, 10, 10], [50, 50, 60, 60]], [1, 1], difficult=[True, False])}
        preds = {"a": dets([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.8], [1, 1])}
        result = self.evaluate(preds, gts, num_classes=1)
        self.assertAlmostEqual(result["map50"], 1.0)
        self.assertEqual(result["objects"], 1)

    def test_map_averages_iou_thresholds(self):
        # IoU 0.62 clears 0.50, 0.55 and 0.60: three of ten thresholds.
        gts = {"a": gt([[0, 0, 10, 10]], [1])}
        preds = {"a": dets([[0, 0, 10, 6.2]], [0.9], [1])}
        result = self.evaluate(preds, gts, num_classes=1)
        self.assertAlmostEqual(result["map50"], 1.0)
        self.assertAlmostEqual(result["map"], 0.3)

    def test_an_image_without_predictions_is_all_misses(self):
        gts = {"a": gt([[0, 0, 10, 10]], [1]), "b": gt([[0, 0, 10, 10]], [1])}
        preds = {"a": dets([[0, 0, 10, 10]], [0.9], [1])}
        self.assertAlmostEqual(self.evaluate(preds, gts, num_classes=1)["map50"], 0.5)

    def test_label_quality_by_threshold(self):
        from detector_distillation.metrics import label_quality
        # One real object found at 0.9, a spurious box at 0.6, a second real object missed.
        gts = {"a": gt([[0, 0, 10, 10], [50, 50, 60, 60]], [1, 1])}
        teacher = {"a": dets([[0, 0, 10, 10], [80, 80, 90, 90]], [0.9, 0.6], [1, 1])}
        low, high = label_quality(teacher, gts, thresholds=(0.5, 0.7))
        self.assertEqual((low["boxes"], low["precision"], low["recall"]), (2, 0.5, 0.5))
        self.assertEqual((high["boxes"], high["precision"], high["recall"]), (1, 1.0, 0.5))

    def test_predictions_for_unknown_images_are_an_error(self):
        gts = {"a": gt([[0, 0, 10, 10]], [1])}
        preds = {"2007/a": dets([[0, 0, 10, 10]], [0.9], [1])}
        with self.assertRaises(KeyError):
            self.evaluate(preds, gts, num_classes=1)

    def test_max_dets_keeps_the_most_confident(self):
        gts = {"a": gt([[0, 0, 10, 10]], [1])}
        preds = {"a": dets([[50, 50, 60, 60], [0, 0, 10, 10]], [0.1, 0.9], [1, 1])}
        self.assertAlmostEqual(self.evaluate(preds, gts, num_classes=1, max_dets=1)["map50"], 1.0)


@needs_torchvision
class TestVoc(unittest.TestCase):
    XML = """<annotation>
      <size><width>500</width><height>375</height><depth>3</depth></size>
      <object><name>dog</name><difficult>0</difficult>
        <bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>20</ymax></bndbox></object>
      <object><name>person</name><difficult>1</difficult>
        <bndbox><xmin>100.5</xmin><ymin>50</ymin><xmax>200</xmax><ymax>375</ymax></bndbox></object>
    </annotation>"""

    def test_parse_converts_to_zero_based_continuous_corners(self):
        from detector_distillation import voc
        record = voc.parse_annotation(self.XML)
        self.assertEqual((record["width"], record["height"]), (500, 375))
        self.assertEqual(record["boxes"].tolist(), [[0.0, 0.0, 10.0, 20.0], [99.5, 49.0, 200.0, 375.0]])
        self.assertEqual(record["labels"].tolist(),
                         [voc.CLASSES.index("dog") + 1, voc.CLASSES.index("person") + 1])
        self.assertEqual(record["difficult"].tolist(), [False, True])

    def test_every_voc_class_maps_from_the_teachers_categories(self):
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights
        from detector_distillation import voc
        from detector_distillation.teacher import coco_to_voc_lut
        categories = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]
        lut = coco_to_voc_lut(categories)
        self.assertEqual(sorted(lut[lut > 0].tolist()), list(range(1, 21)))
        self.assertEqual(int(lut[categories.index("couch")]), voc.CLASSES.index("sofa") + 1)
        self.assertEqual(int(lut[categories.index("giraffe")]), 0)

    def test_unknown_split_is_rejected(self):
        from detector_distillation import voc
        with self.assertRaises(ValueError):
            voc.load_split("train", data="/nonexistent")


@needs_torchvision
class TestTargets(unittest.TestCase):
    def test_teacher_threshold_is_inclusive(self):
        from detector_distillation.teacher import teacher_targets
        out = teacher_targets({"a": dets([[0, 0, 1, 1]] * 3, [0.9, 0.5, 0.49], [1, 2, 3])}, 0.5)
        self.assertEqual(out["a"]["labels"].tolist(), [1, 2])
        self.assertEqual(out["a"]["boxes"].shape, (2, 4))

    def test_patch_adds_only_confident_unlabelled_objects_as_difficult(self):
        from detector_distillation.metrics import evaluate
        from detector_distillation.teacher import patch_unlabelled
        gts = {"a": gt([[0, 0, 10, 10]], [1], difficult=[False])}
        teacher = {"a": dets([[1, 1, 10, 10], [50, 50, 60, 60], [80, 80, 90, 90]],
                             [0.95, 0.95, 0.5], [1, 1, 1])}
        patched = patch_unlabelled(gts, teacher, threshold=0.9)["a"]
        # The box on the labelled object and the unconfident one are not added.
        self.assertEqual(patched["boxes"].tolist(), [[0, 0, 10, 10], [50, 50, 60, 60]])
        self.assertEqual(patched["labels"].tolist(), [1, 1])
        self.assertEqual(patched["difficult"].tolist(), [False, True])

        # A student that ranks the unlabelled object first is charged a false
        # positive against the plain labels, and nothing against the patched ones.
        student = {"a": dets([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.8], [1, 1])}
        plain = evaluate(student, gts, num_classes=1)
        fair = evaluate(student, {"a": patched}, num_classes=1)
        self.assertAlmostEqual(plain["map50"], 0.5)
        self.assertAlmostEqual(fair["map50"], 1.0)
        self.assertEqual(fair["objects"], 1)

    def test_default_run_names(self):
        from detector_distillation.train import DEFAULTS, default_name
        self.assertEqual(default_name({**DEFAULTS, "labels": "gt"}), "gt-s0")
        self.assertEqual(default_name({**DEFAULTS, "threshold": 0.3, "subset": 1650, "seed": 2}),
                         "teacher-t0.3-n1650-s2")

    def test_report_groups_seeds(self):
        from detector_distillation.report import report
        from detector_distillation.train import DEFAULTS

        def fake(name, seed, map50):
            final = {"gt": {"map50": map50, "map": map50 / 2}, "teacher": {"map50": map50 + 0.1}}
            return {"name": name, "config": {**DEFAULTS, "seed": seed}, "train_images": 100,
                    "train_objects": 250, "seconds": 120.0, "final": final}

        text = report([fake("teacher-t0.5-s0", 0, 0.5), fake("teacher-t0.5-s1", 1, 0.6)])
        self.assertIn("teacher-t0.5-s1", text)
        self.assertIn("0.550 [0.500, 0.600]", text)

    def test_unknown_parameters_are_rejected_before_any_work(self):
        from detector_distillation.train import run
        with self.assertRaises(TypeError) as caught:
            run(epochz=1, data="/nonexistent")
        self.assertIn("epochz", str(caught.exception))


@needs_torchvision
class TestTraining(unittest.TestCase):
    """Synthetic images: a bright rectangle (class 1) on noise, plus one empty image."""

    @classmethod
    def setUpClass(cls):
        from torchvision.io import write_jpeg
        cls.tmp = tempfile.TemporaryDirectory()
        g = torch.Generator().manual_seed(0)
        cls.records, cls.targets = [], {}
        for i in range(5):
            h, w = 120 + 10 * i, 160
            image = torch.randint(0, 60, (3, h, w), dtype=torch.uint8, generator=g)
            boxes = torch.zeros(0, 4)
            if i < 4:
                x1, y1 = 20 + 5 * i, 30
                image[:, y1:y1 + 50, x1:x1 + 70] = 230
                boxes = box(x1, y1, x1 + 70, y1 + 50)
            path = Path(cls.tmp.name) / f"{i}.jpg"
            write_jpeg(image, str(path))
            record_id = f"synthetic/{i}"
            cls.records.append({"id": record_id, "path": str(path)})
            cls.targets[record_id] = {"boxes": boxes,
                                      "labels": torch.ones(len(boxes), dtype=torch.int64)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_trainset_yields_fixed_size_images_and_in_bounds_boxes(self):
        from detector_distillation.train import IMAGE_SIZE, TrainSet
        dataset = TrainSet(self.records, self.targets)
        for i in range(len(dataset)):
            image, target = dataset[i]
            self.assertEqual(tuple(image.shape), (3, IMAGE_SIZE, IMAGE_SIZE))
            self.assertEqual(image.dtype, torch.uint8)
            self.assertEqual(len(target["boxes"]), len(target["labels"]))
            if len(target["boxes"]):
                self.assertTrue((target["boxes"] >= 0).all())
                self.assertTrue((target["boxes"] <= IMAGE_SIZE).all())
        self.assertEqual(len(dataset[4][1]["boxes"]), 0)

    def test_datasets_hold_no_tensors(self):
        # Workers get the dataset pickled; under forkserver (Python 3.14's default)
        # each tensor costs a file descriptor, and VOC-sized sets run out.
        from detector_distillation.teacher import ImageSet
        from detector_distillation.train import TrainSet

        def tensors(obj):
            if isinstance(obj, torch.Tensor):
                return 1
            if isinstance(obj, (list, tuple)):
                return sum(tensors(x) for x in obj)
            return 0

        self.assertEqual(tensors(TrainSet(self.records, self.targets).items), 0)
        self.assertEqual(tensors(ImageSet(self.records).items), 0)

    def test_batches_pack_and_unpack_targets(self):
        from detector_distillation.train import TrainSet, _stack, _unpack
        dataset = TrainSet(self.records, self.targets, augment=False)
        items = [dataset[i] for i in (0, 4, 1)]  # an empty image in the middle
        images, boxes, labels, counts = _stack(items)
        self.assertEqual(images.shape[0], 3)
        self.assertEqual(counts.tolist(), [1, 0, 1])
        unpacked = _unpack(boxes, labels, counts)
        for (_, target), back in zip(items, unpacked):
            self.assertTrue(torch.equal(target["boxes"], back["boxes"]))
            self.assertTrue(torch.equal(target["labels"], back["labels"]))

    def test_trainset_rejects_images_without_targets(self):
        from detector_distillation.train import TrainSet
        with self.assertRaises(KeyError):
            TrainSet(self.records, {})

    def test_a_tiny_run_trains_and_scores(self):
        from detector_distillation.train import train_student
        result = train_student(
            self.records, self.targets, test_records=self.records,
            eval_sets={"gt": self.targets}, epochs=2, batch=2, lr=0.01, weight_decay=0.0,
            warmup_epochs=0.5, workers=0, device="cpu", amp=False, eval_every=1, seed=0,
            pretrained_backbone=False, quiet=True,
        )
        self.assertEqual([row["epoch"] for row in result["history"]], [1, 2])
        self.assertTrue(all(math.isfinite(row["loss"]) for row in result["history"]))
        self.assertIn("map50_gt", result["history"][-1])
        map50 = result["final"]["gt"]["map50"]
        self.assertTrue(0.0 <= map50 <= 1.0)


if __name__ == "__main__":
    unittest.main()
