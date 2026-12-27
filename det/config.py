from detectron2.config import CfgNode as CN
from detectron2.config import get_cfg

from .datasets import CLASS_NAMES


def load_config(filename, opts=()):
    cfg = get_cfg()
    cfg.DATASETS.TARGET = ()
    cfg.DET = CN(new_allowed=True)
    cfg.merge_from_file(filename)
    cfg.DET.set_new_allowed(False)
    benchmark = cfg.DET.BENCHMARK
    cfg.DATASETS.TRAIN = (f"{benchmark}_day_train",)
    cfg.DATASETS.TARGET = (f"{benchmark}_night_train",)
    cfg.DATASETS.TEST = (f"{benchmark}_night_val",)
    cfg.merge_from_list(opts)
    if cfg.DET.BENCHMARK != benchmark or benchmark not in CLASS_NAMES:
        raise ValueError("Select the benchmark with its own config file.")
    if cfg.MODEL.ROI_HEADS.NUM_CLASSES != len(CLASS_NAMES[benchmark]):
        raise ValueError(f"NUM_CLASSES does not match {benchmark}.")
    if not 0 <= cfg.DET.EMA < 1 or cfg.DET.BURN_IN < 0:
        raise ValueError("Expected 0 <= EMA < 1 and BURN_IN >= 0.")
    cal = cfg.DET.CONCAL
    if not (0 <= cal.MIN_SCORE <= cal.LOWER <= cal.BASE <= cal.UPPER <= 1):
        raise ValueError("Invalid ConCal score bounds.")
    if not 0 <= cal.IOU_THRESHOLD <= 1 or not 0 <= cfg.DET.CDRC.MAX_IOU <= 1:
        raise ValueError("IoU thresholds must lie in [0, 1].")
    cfg.freeze()
    return cfg
