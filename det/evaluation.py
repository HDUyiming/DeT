from pathlib import Path

import numpy as np
from detectron2.data import build_detection_test_loader
from detectron2.evaluation import COCOEvaluator, inference_on_dataset, print_csv_format
from detectron2.utils import comm


class DeTEvaluator(COCOEvaluator):
    def _derive_coco_results(self, coco_eval, iou_type, class_names=None):
        results = super()._derive_coco_results(coco_eval, iou_type, class_names)
        if coco_eval is not None and class_names:
            at_50 = np.isclose(coco_eval.params.iouThrs, 0.5)
            for index, name in enumerate(class_names):
                p = coco_eval.eval["precision"][at_50, :, index, 0, -1]
                valid = p[p > -1]
                results[f"AP50-{name}"] = float(100 * valid.mean()) if valid.size else float("nan")
            self._logger.info(
                "AP50 by class  %s",
                ", ".join(f"{name} {results['AP50-' + name]:.2f}" for name in class_names),
            )
        return results


def evaluate(cfg, model):
    name = cfg.DATASETS.TEST[0]
    loader = build_detection_test_loader(cfg, name)
    evaluator = DeTEvaluator(
        name, tasks=("bbox",), output_dir=str(Path(cfg.OUTPUT_DIR) / "inference")
    )
    results = inference_on_dataset(model, loader, evaluator)
    if comm.is_main_process():
        print_csv_format(results)
    return results
