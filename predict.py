import argparse
import json
from pathlib import Path

import cv2
import torch
from detectron2.data import MetadataCatalog, detection_utils, transforms
from detectron2.utils.visualizer import Visualizer

from det.checkpoint import load_detector
from det.config import load_config
from det.datasets import CLASS_NAMES


@torch.no_grad()
def predict(cfg, weights, paths, output):
    model = load_detector(cfg, weights)
    classes = list(CLASS_NAMES[cfg.DET.BENCHMARK])
    metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0]).set(thing_classes=classes)
    resize = transforms.ResizeShortestEdge(
        [cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST, sample_style="choice"
    )
    output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        image = detection_utils.read_image(str(path), format="RGB")
        height, width = image.shape[:2]
        inputs = image[:, :, ::-1] if cfg.INPUT.FORMAT == "BGR" else image
        resized = resize.get_transform(inputs).apply_image(inputs)
        tensor = torch.as_tensor(resized.copy()).permute(2, 0, 1)
        result = model([{"image": tensor, "height": height, "width": width}])[0]
        instances = result["instances"].to("cpu")
        predictions = [
            {"class_id": label, "class_name": classes[label], "score": score, "box_xyxy": box}
            for label, score, box in zip(
                instances.pred_classes.tolist(),
                instances.scores.tolist(),
                instances.pred_boxes.tensor.tolist(),
            )
        ]
        visualizer = Visualizer(image, metadata=metadata)
        overlay = visualizer.draw_instance_predictions(instances).get_image()
        if not cv2.imwrite(str(output / path.name), overlay[:, :, ::-1]):
            raise OSError(f"Could not write image to {output / path.name}")
        (output / f"{path.name}.json").write_text(
            json.dumps(predictions, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{path.name}  {len(predictions)} detections")


def main():
    parser = argparse.ArgumentParser(description="Run DeT on a single image or a folder.")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    paths = [args.input]
    if args.input.is_dir():
        paths = sorted(
            p
            for p in args.input.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    if not paths or not paths[0].is_file():
        parser.error("No input images found.")
    if any((args.output / p.name).resolve() == p.resolve() for p in paths):
        parser.error("Choose an output folder separate from the input images.")
    cfg = load_config(
        args.config_file,
        [
            "MODEL.DEVICE",
            args.device,
            "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
            str(args.threshold),
            *args.opts,
        ],
    )
    predict(cfg, args.weights, paths, args.output)


if __name__ == "__main__":
    main()
