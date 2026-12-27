import json
import os
from pathlib import Path

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances


CLASS_NAMES = {
    "bdd100k": (
        "person",
        "rider",
        "car",
        "truck",
        "bus",
        "motor",
        "bike",
        "traffic light",
        "traffic sign",
    ),
    "shift": ("pedestrian", "car", "truck", "bus", "motorcycle", "bicycle"),
    "tdnd": ("vehicle", "person", "bus", "minibus", "truck", "traffic_sign"),
}

# Paths are relative to DETECTRON2_DATASETS. The image roots match COCO file_name.
SPLITS = {
    "bdd100k": (
        "bdd100k/images/100k/train",
        "bdd100k/images/100k/val",
        "bdd100k/day2night/bdd100k_labels_daytime_coco_train.json",
        "bdd100k/day2night/bdd100k_labels_night_coco_train.json",
        "bdd100k/day2night/bdd100k_labels_night_coco_val.json",
    ),
    "shift": (
        "SHIFT/SHIFT_images_train_val",
        "SHIFT/SHIFT_images_train_val",
        "SHIFT/label/train_day.json",
        "SHIFT/label/train_night.json",
        "SHIFT/label/val_night.json",
    ),
    "tdnd": (
        "TDND/train/train/Images",
        "TDND/val/val/Images",
        "TDND/train_day.json",
        "TDND/train_night.json",
        "TDND/val_night.json",
    ),
}


def dataset_root():
    return Path(os.getenv("DETECTRON2_DATASETS", "datasets")).expanduser()


def load_unlabeled(json_file, image_root):
    # Never use target boxes, even for filtering empty images.
    with open(json_file, encoding="utf-8") as stream:
        images = json.load(stream)["images"]
    return [
        {
            "file_name": str(image_root / image["file_name"]),
            "image_id": image["id"],
            "height": image["height"],
            "width": image["width"],
        }
        for image in images
    ]


def check_data_paths(cfg, *, eval_only):
    root = dataset_root()
    train, val, source, target, test = SPLITS[cfg.DET.BENCHMARK]
    paths = [val, test] if cfg.DATASETS.TEST else []
    if not eval_only:
        paths += [train, source, cfg.DET.DNDT.FLARE_DIR]
        if cfg.SOLVER.MAX_ITER > cfg.DET.BURN_IN:
            paths.append(target)
    missing = [str(root / name) for name in paths if not (root / name).exists()]
    if missing:
        raise FileNotFoundError("Check DETECTRON2_DATASETS. Missing paths:\n" + "\n".join(missing))


def register_datasets(benchmark):
    root = dataset_root()
    train, val, source, target, test = SPLITS[benchmark]
    names = list(CLASS_NAMES[benchmark])
    for split, annotations, images in (
        ("day_train", source, train),
        ("night_val", test, val),
    ):
        name = f"{benchmark}_{split}"
        register_coco_instances(name, {}, str(root / annotations), str(root / images))
        MetadataCatalog.get(name).thing_classes = names

    DatasetCatalog.register(
        f"{benchmark}_night_train",
        lambda: load_unlabeled(root / target, root / train),
    )
