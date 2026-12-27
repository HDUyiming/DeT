import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch
from detectron2.structures import Boxes, Instances
from PIL import Image

from det.cdrc import CDRC
from det.concal import ConCal
from det.config import load_config
from det.dndt import DNDT
from det.trainer import DeTTrainer

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(str(ROOT / "configs/faster_rcnn_R50_tdnd.yaml")).DET


def sample(boxes, classes, value=1, size=(16, 16)):
    return {
        "image": torch.full((3, *size), value, dtype=torch.float32),
        "instances": Instances(
            size,
            gt_boxes=Boxes(torch.tensor(boxes).reshape(-1, 4)),
            gt_classes=torch.tensor(classes, dtype=torch.long),
        ),
    }


def predictions(boxes, classes, scores):
    return Instances(
        (16, 16),
        pred_boxes=Boxes(torch.tensor(boxes).reshape(-1, 4)),
        pred_classes=torch.tensor(classes, dtype=torch.long),
        scores=torch.tensor(scores),
    )


class TestConCal(unittest.TestCase):
    def setUp(self):
        self.module = ConCal(6, CFG.CONCAL)
        self.delta = torch.full((6,), 0.8)

    def test_only_correct_localized_source_predictions_count(self):
        gt = sample([[0, 0, 8, 8]], [0])
        pred = predictions(
            [[0, 0, 8, 8], [0, 0, 8, 8], [9, 9, 15, 15]], [0, 1, 0], [0.9, 0.8, 0.99]
        )
        thresholds = self.module.update([pred], [gt])
        expected = (0.8 + 0.8 * torch.tensor([0.9, 0, 0, 0, 0, 0]).softmax(0)).clamp(0.8, 0.95)
        torch.testing.assert_close(thresholds, expected)
        self.assertEqual(self.module.confidence[1].sum().item(), 1)

    def test_recovery_uses_same_class_and_averages_coordinates(self):
        teacher = predictions([[0, 0, 8, 8], [1, 1, 9, 9]], [0, 2], [0.65, 0.9])
        student = predictions([[0, 0, 8, 8], [1, 0, 9, 8]], [1, 0], [0.99, 0.6])
        pseudo = self.module(teacher, student, self.delta)
        self.assertEqual(pseudo.gt_classes.tolist(), [0, 2])
        self.assertEqual(pseudo.gt_boxes.tensor.tolist(), [[0.5, 0, 8.5, 8], [1, 1, 9, 9]])
        self.assertEqual(teacher.pred_boxes.tensor[0, 0].item(), 0)

    def test_reject_wrong_class_low_overlap_and_score_boundaries(self):
        teacher = predictions([[0, 0, 8, 8]] * 5, [1, 0, 0, 2, 0], [0.79, 0.5, 0.8, 0.72, 0.4])
        student = predictions([[0, 0, 8, 8], [2, 0, 10, 8]], [0, 2], [0.9, 0.9])
        self.assertEqual(len(self.module(teacher, student, self.delta)), 0)

    def test_joint_distillation_uses_the_same_target_image(self):
        source = [sample([[8, 8, 16, 16]], [1])]
        target = [{"image": torch.zeros(3, 16, 16)}]
        trainer = Mock()
        trainer.concal = self.module
        trainer.teacher.inference.side_effect = [
            [predictions([[8, 8, 16, 16]], [1], [0.9])],
            [predictions([[0, 0, 8, 8]], [0], [0.65])],
        ]
        trainer.student = torch.nn.Identity()
        trainer.student.inference = Mock(return_value=[predictions([[1, 0, 9, 8]], [0], [0.7])])
        trainer.cdrc.side_effect = lambda source, labeled: labeled
        result = DeTTrainer.mixed_batches(trainer, source, target)
        self.assertIs(trainer.student.inference.call_args.args[0], target)
        self.assertIs(trainer.teacher.inference.call_args.args[0], target)
        self.assertTrue(trainer.student.training)
        self.assertEqual(result[0]["instances"].gt_boxes.tensor.tolist(), [[0.5, 0, 8.5, 8]])

    def test_empty_annotations_and_predictions(self):
        empty = predictions([], [], [])
        pred = predictions([[0, 0, 8, 8]], [0], [0.95])
        self.module.update([pred], [sample([], [])])
        self.assertTrue(torch.isfinite(self.module.thresholds()).all())
        self.assertEqual(len(self.module(empty, pred, self.delta)), 0)
        self.assertEqual(len(self.module(pred, empty, self.delta)), 1)


class TestCDRC(unittest.TestCase):
    def test_inverse_frequency_counts_both_domains(self):
        module = CDRC(2, CFG.CDRC)
        a = sample([[0, 0, 1, 1]] * 3, [0, 0, 0])
        b = sample([[0, 0, 1, 1]], [1])
        p = module.icfb([a], [b])
        self.assertEqual(module.counts.tolist(), [3, 1])
        self.assertAlmostEqual(p[1].item() / p[0].item(), 81.0)

    def test_bidirectional_mixing_does_not_mutate_inputs(self):
        module = CDRC(1, CFG.CDRC)
        a = sample([[1, 1, 4, 4]], [0], 30)
        b = sample([[9, 9, 12, 12]], [0], 90)
        d2n, n2d = module([a], [b])
        self.assertEqual(d2n[0]["image"][0, 2, 2].item(), 30)
        self.assertEqual(n2d[0]["image"][0, 10, 10].item(), 90)
        self.assertEqual(len(d2n[0]["instances"]), 2)
        self.assertEqual(len(n2d[0]["instances"]), 2)
        self.assertTrue((a["image"] == 30).all() and (b["image"] == 90).all())

    def test_occluded_or_duplicate_receivers_are_protected(self):
        a = sample([[1, 1, 15, 15], [4, 4, 8, 8]], [0, 0], 1)
        b = sample([[4, 4, 8, 8]], [1], 2)
        mixed = CDRC(2, CFG.CDRC).paste(a, b, torch.ones(2))
        self.assertEqual(mixed["instances"].gt_classes.tolist(), [1])
        self.assertTrue(torch.equal(mixed["image"], b["image"]))

    def test_empty_recipient_and_unequal_sizes(self):
        a = sample([[2, 2, 7, 7]], [0], 50, (8, 8))
        b = sample([], [], 0)
        d2n, _ = CDRC(1, CFG.CDRC)([a], [b])
        self.assertEqual(d2n[0]["instances"].gt_boxes.tensor.tolist(), [[4, 4, 14, 14]])
        self.assertEqual(d2n[0]["image"][0, 12, 12].item(), 50)
        self.assertEqual(a["instances"].gt_boxes.tensor.tolist(), [[2, 2, 7, 7]])


class TestDNDT(unittest.TestCase):
    def test_flare_format_range_and_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Image.new("RGB", (32, 32))
            image.paste((255, 0, 0), (8, 8, 24, 24))
            image.save(Path(folder) / "red.png")
            transform = DNDT(folder)
            torch.manual_seed(1)
            random.seed(1)
            base = torch.zeros((3, 32, 32), dtype=torch.uint8)
            result = transform(base)
            self.assertEqual(result.shape, base.shape)
            self.assertGreater(result[2].mean(), result[0].mean())
            self.assertTrue(((result >= 0) & (result <= 255)).all())
            self.assertEqual(base.sum().item(), 0)

    def test_missing_flare_bank_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                DNDT(folder)
