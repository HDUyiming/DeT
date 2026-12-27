import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from det.checkpoint import detector_weights
from det.config import load_config
from det.data import local_batch_size
from det.datasets import SPLITS, check_data_paths, load_unlabeled


def config(name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"faster_rcnn_R50_{name}.yaml"
    return load_config(str(path))


class TestPipeline(unittest.TestCase):
    def test_table_s2(self):
        for name, classes, batch, lr, burn_in, steps in (
            ("bdd100k", 9, 10, 0.01, 50000, 100000),
            ("shift", 6, 9, 0.04, 20000, 60000),
            ("tdnd", 6, 4, 0.04, 20000, 60000),
        ):
            with self.subTest(benchmark=name):
                cfg = config(name)
                self.assertEqual(cfg.MODEL.ROI_HEADS.NUM_CLASSES, classes)
                self.assertEqual(cfg.SOLVER.IMS_PER_BATCH, batch)
                self.assertEqual(cfg.SOLVER.BASE_LR, lr)
                self.assertEqual(cfg.DET.BURN_IN, burn_in)
                self.assertEqual(cfg.SOLVER.MAX_ITER, steps)
                self.assertEqual(cfg.DET.EMA, 0.9996)
                self.assertEqual(cfg.DET.MIX_WEIGHT, 0.3)
                self.assertEqual(cfg.DET.CONCAL.IOU_THRESHOLD, 0.6)
                self.assertEqual(cfg.INPUT.MIN_SIZE_TEST, 600)

    def test_global_batch_allocation(self):
        for total in [10, 9, 4]:
            sizes = [local_batch_size(total, 3, rank) for rank in range(3)]
            self.assertEqual(sum(sizes), total)
            self.assertLessEqual(max(sizes) - min(sizes), 1)
        with self.assertRaises(ValueError):
            local_batch_size(1, 3, 0)

    def test_target_annotations_are_ignored(self):
        images = [dict(id=i, file_name=f"{i}.jpg", height=10, width=10) for i in (1, 2)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "night.json"
            path.write_text(
                json.dumps(dict(images=images, annotations=[dict(image_id=1, category_id=1)]))
            )
            records = load_unlabeled(path, root)
            self.assertEqual([row["image_id"] for row in records], [1, 2])
            self.assertTrue(all("annotations" not in row for row in records))
            path.write_text(json.dumps(dict(images=images)))
            self.assertEqual(records, load_unlabeled(path, root))

    def test_evaluation_needs_only_the_validation_split(self):
        cfg = config("tdnd")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, val, _, _, test = SPLITS["tdnd"]
            (root / val).mkdir(parents=True)
            (root / test).touch()
            with patch.dict("os.environ", {"DETECTRON2_DATASETS": directory}):
                check_data_paths(cfg, eval_only=True)
                with self.assertRaises(FileNotFoundError):
                    check_data_paths(cfg, eval_only=False)

    def test_checkpoint_stage_and_benchmark(self):
        cfg = config("tdnd")
        state = {"modelTeacher.a": torch.tensor(1), "modelStudent.a": torch.tensor(2)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            for step, expected in [(1, 2), (2, 1)]:
                torch.save(dict(model=state, iteration=step, benchmark="tdnd", burn_in=2), path)
                weights = detector_weights(cfg, path)
                self.assertEqual(weights["a"].item(), expected)
            with self.assertRaises(ValueError):
                detector_weights(config("shift"), path)
            torch.save({"model": state}, path)
            self.assertEqual(detector_weights(cfg, path)["a"].item(), 1)
            torch.save({"module.a": torch.tensor(3)}, path)
            self.assertEqual(detector_weights(cfg, path)["a"].item(), 3)
