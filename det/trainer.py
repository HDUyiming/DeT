import copy
import time
from contextlib import nullcontext

import torch
from torch import distributed as dist
from torch import nn
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.engine import DefaultTrainer, TrainerBase, create_ddp_model, default_writers, hooks
from detectron2.evaluation import inference_context
from detectron2.modeling import build_model
from detectron2.solver import build_lr_scheduler
from detectron2.utils import comm

from .cdrc import CDRC
from .checkpoint import DeTCheckpointer, detector_weights
from .concal import ConCal
from .data import build_loader
from .evaluation import evaluate


class DeTTrainer(TrainerBase):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.student = build_model(cfg)
        ddp_args = {"device_ids": None} if self.student.device.type == "cpu" else {}
        self.model = create_ddp_model(self.student, broadcast_buffers=False, **ddp_args)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.optimizer = DefaultTrainer.build_optimizer(cfg, self.student)
        self.scheduler = build_lr_scheduler(cfg, self.optimizer)
        classes = cfg.MODEL.ROI_HEADS.NUM_CLASSES
        self.concal = ConCal(classes, cfg.DET.CONCAL).to(self.student.device)
        self.cdrc = CDRC(classes, cfg.DET.CDRC).to(self.student.device)
        self.source = iter(build_loader(cfg, source=True))
        self.target = None

        pair = nn.ModuleDict({"modelStudent": self.student, "modelTeacher": self.teacher})
        self.checkpointer = DeTCheckpointer(
            pair,
            cfg,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            concal=self.concal,
            cdrc=self.cdrc,
        )
        self.register_hooks(self.build_hooks())

    def build_hooks(self):
        cfg = self.cfg
        result = [hooks.IterationTimer(), hooks.LRScheduler(self.optimizer, self.scheduler)]
        if comm.is_main_process():
            result.append(
                hooks.PeriodicCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD)
            )
        if cfg.DATASETS.TEST:
            result.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD, self.evaluate))
        if comm.is_main_process():
            result.append(
                hooks.PeriodicWriter(default_writers(cfg.OUTPUT_DIR, self.max_iter), period=20)
            )
        return result

    def evaluate(self):
        model = self.student if self.target is None else self.teacher
        return evaluate(self.cfg, model)

    def resume_or_load(self, resume):
        if resume:
            if not self.checkpointer.has_checkpoint():
                raise FileNotFoundError(f"No last_checkpoint in {self.cfg.OUTPUT_DIR}")
            checkpoint = self.checkpointer.load(self.checkpointer.get_checkpoint_file())
            self.start_iter = checkpoint["iteration"] + 1
            if self.start_iter >= self.max_iter:
                raise ValueError("Training has already reached SOLVER.MAX_ITER.")
        elif self.cfg.MODEL.WEIGHTS.endswith(".pth"):
            self.student.load_state_dict(
                detector_weights(self.cfg, self.cfg.MODEL.WEIGHTS), strict=True
            )
        elif self.cfg.MODEL.WEIGHTS:
            DetectionCheckpointer(self.student).load(self.cfg.MODEL.WEIGHTS)

    @torch.no_grad()
    def update_teacher(self):
        if self.iter == self.cfg.DET.BURN_IN:
            self.teacher.load_state_dict(self.student.state_dict())
            return
        decay = self.cfg.DET.EMA
        for teacher, student in zip(self.teacher.parameters(), self.student.parameters()):
            teacher.lerp_(student, 1.0 - decay)
        for teacher, student in zip(self.teacher.buffers(), self.student.buffers()):
            teacher.copy_(student)

    @torch.no_grad()
    def mixed_batches(self, source, target):
        self.update_teacher()
        # Keep predictions in the resized image frame used by the mapper and CDRC.
        source_preds = self.teacher.inference(source, do_postprocess=False)
        thresholds = self.concal.update(source_preds, source)
        teacher_preds = self.teacher.inference(target, do_postprocess=False)
        with inference_context(self.student):
            student_preds = self.student.inference(target, do_postprocess=False)
        labeled = [
            dict(item, instances=self.concal(t, s, thresholds).to("cpu"))
            for item, t, s in zip(target, teacher_preds, student_preds)
        ]
        return self.cdrc(source, labeled)

    def run_step(self):
        start = time.perf_counter()
        cfg = self.cfg.DET
        pairs = next(self.source)
        daytime = [day for day, _ in pairs]
        night_like = [night for _, night in pairs]
        if self.iter >= cfg.BURN_IN:
            if self.target is None:
                self.target = iter(build_loader(self.cfg, source=False))
            target = next(self.target)
        self.storage.put_scalar("data_time", time.perf_counter() - start)
        self.optimizer.zero_grad(set_to_none=True)

        if self.iter < cfg.BURN_IN:
            batches = [("sup", daytime + night_like, cfg.SUP_WEIGHT)]
        else:
            # Keep the original daytime views outside both mixing directions.
            d2n, n2d = self.mixed_batches(night_like, target)
            batches = [
                ("d2n", d2n, cfg.MIX_WEIGHT * cfg.CDRC.D2N_WEIGHT),
                ("n2d", daytime + n2d, cfg.MIX_WEIGHT * cfg.CDRC.N2D_WEIGHT),
            ]

        # DDP averages rank gradients. Weight by image count for uneven global batches.
        world = comm.get_world_size()
        scale = len(pairs) * world / self.cfg.SOLVER.IMS_PER_BATCH
        metrics = {}
        for idx, (name, inputs, weight) in enumerate(batches):
            sync_later = world > 1 and idx < len(batches) - 1
            with self.model.no_sync() if sync_later else nullcontext():
                losses = self.model(inputs)
                (sum(losses.values()) * weight * scale).backward()
            for key, loss in losses.items():
                metrics[f"{key}_{name}"] = loss.detach() * weight * scale

        values = torch.stack(list(metrics.values()))
        if world > 1:
            dist.all_reduce(values)
            values /= world
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Non-finite losses at iteration {self.iter}: {metrics}")
        self.storage.put_scalars(
            total_loss=values.sum().item(), **dict(zip(metrics, values.tolist()))
        )
        self.optimizer.step()
