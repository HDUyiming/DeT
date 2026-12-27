from pathlib import Path

import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model


class DeTCheckpointer(DetectionCheckpointer):
    def __init__(self, model, cfg, **states):
        super().__init__(model, cfg.OUTPUT_DIR, **states)
        self.benchmark = cfg.DET.BENCHMARK
        self.burn_in = cfg.DET.BURN_IN

    def save(self, name, **kwargs):
        super().save(name, benchmark=self.benchmark, burn_in=self.burn_in, **kwargs)

    def _load_model(self, checkpoint):
        if (
            checkpoint.get("benchmark") != self.benchmark
            or checkpoint.get("burn_in") != self.burn_in
        ):
            raise ValueError(
                "Resume requires a DeT checkpoint with the same benchmark and burn-in."
            )
        missing = set(self.checkpointables) - checkpoint.keys()
        if missing:
            raise ValueError(f"Missing training state: {sorted(missing)}")
        self.model.load_state_dict(checkpoint.pop("model"), strict=True)


def detector_weights(cfg, weights):
    if not weights or str(weights).startswith("detectron2://"):
        raise ValueError("Evaluation and prediction require a trained .pth checkpoint.")
    path = Path(weights).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("benchmark", cfg.DET.BENCHMARK) != cfg.DET.BENCHMARK:
        raise ValueError("The checkpoint and configuration use different benchmarks.")
    state = checkpoint.get("model", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    if any(key.startswith("modelTeacher.") for key in state):
        # Keep legacy modelTeacher/modelStudent keys and use the student during burn-in.
        burn_in = checkpoint.get("burn_in", cfg.DET.BURN_IN)
        prefix = (
            "modelStudent." if checkpoint.get("iteration", burn_in) < burn_in else "modelTeacher."
        )
        state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    return state


def load_detector(cfg, weights):
    state = detector_weights(cfg, weights)
    model = build_model(cfg)
    model.load_state_dict(state, strict=True)
    return model.eval()
