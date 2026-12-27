import torch
from torch import distributed as dist
from torch import nn
from detectron2.structures import Boxes, Instances, pairwise_iou


class ConCal(nn.Module):
    """Pseudo Label Confirmation Calibrating, Sec. 4.4."""

    def __init__(self, num_classes, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("confidence", torch.zeros(2, num_classes, dtype=torch.float64))

    @torch.no_grad()
    def update(self, predictions, source):
        # Estimate confidence only on correctly classified, localized night-like objects.
        if len(predictions) != len(source):
            raise ValueError("Each source image must have a teacher prediction.")
        batch = torch.zeros_like(self.confidence)
        for pred, item in zip(predictions, source):
            gt = item["instances"].to(batch.device)
            if not len(gt) or not len(pred):
                continue
            iou, index = pairwise_iou(pred.pred_boxes, gt.gt_boxes).max(dim=1)
            correct = (iou >= self.cfg.IOU_THRESHOLD) & (pred.pred_classes == gt.gt_classes[index])
            labels = pred.pred_classes[correct]
            scores = pred.scores[correct].to(batch.dtype)
            batch[0].scatter_add_(0, labels, scores)
            batch[1].scatter_add_(0, labels, torch.ones_like(scores))
        if dist.is_initialized():
            dist.all_reduce(batch)
        self.confidence.add_(batch)
        return self.thresholds()

    def thresholds(self):
        sums, counts = self.confidence
        means = sums / counts.clamp_min(1)
        delta = self.cfg.BASE + self.cfg.BETA * means.softmax(dim=0)
        return delta.clamp(self.cfg.LOWER, self.cfg.UPPER).float()

    @torch.no_grad()
    def forward(self, teacher, student, thresholds):
        if teacher.image_size != student.image_size:
            raise ValueError("ConCal requires predictions in the same image coordinates.")
        scores = teacher.scores
        delta = thresholds[teacher.pred_classes]
        keep = scores > delta
        boxes = teacher.pred_boxes.tensor.clone()

        # Eqs. (14)-(15) recover discarded boxes using the best same-class student match.
        if len(student) and len(teacher):
            iou = pairwise_iou(teacher.pred_boxes, student.pred_boxes)
            same = teacher.pred_classes[:, None] == student.pred_classes[None, :]
            overlap, index = iou.masked_fill(~same, -1).max(dim=1)
            recover = (
                (scores > self.cfg.MIN_SCORE)
                & (scores < delta)
                & (overlap > self.cfg.IOU_THRESHOLD)
            )
            boxes[recover] = 0.5 * (boxes[recover] + student.pred_boxes.tensor[index[recover]])
            keep = keep | recover

        return Instances(
            teacher.image_size, gt_boxes=Boxes(boxes[keep]), gt_classes=teacher.pred_classes[keep]
        )
