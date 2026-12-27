import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from detectron2.structures import Boxes, Instances, pairwise_iou


class CDRC(nn.Module):
    """Cross-Domain Representation Compensating, Sec. 4.3."""

    def __init__(self, num_classes, cfg):
        super().__init__()
        self.alpha = cfg.ALPHA
        self.max_iou = cfg.MAX_IOU
        self.register_buffer("counts", torch.zeros(num_classes, dtype=torch.float64))

    def icfb(self, source, target):
        # Count both domains before mixing so a pasted object never counts twice.
        labels = torch.cat([item["instances"].gt_classes for item in source + target]).to(
            self.counts.device
        )
        batch = torch.zeros_like(self.counts)
        batch.scatter_add_(0, labels, torch.ones_like(labels, dtype=batch.dtype))
        if dist.is_initialized():
            dist.all_reduce(batch)
        self.counts.add_(batch)
        ratios = self.counts / self.counts.sum().clamp_min(1)
        weights = (1 - ratios).pow(self.alpha)
        if weights.numel() == 1:
            return torch.ones_like(weights)
        return weights / weights.sum()

    def paste(self, donor, receiver, probabilities):
        patch = donor["image"]
        output = receiver["image"].float().clone()
        height, width = output.shape[-2:]
        donor_h, donor_w = patch.shape[-2:]
        src = donor["instances"]
        dst = receiver["instances"]
        select = torch.rand(len(src), device=probabilities.device) < probabilities[src.gt_classes]
        boxes = src.gt_boxes[select].clone()
        classes = src.gt_classes[select]
        boxes.scale(width / donor_w, height / donor_h)
        boxes.clip((height, width))

        if len(boxes) and len(dst):
            # Treat a paste over an existing object's center as occlusion.
            centers = dst.gt_boxes.get_centers()
            inside = (centers >= boxes.tensor[:, None, :2]) & (centers < boxes.tensor[:, None, 2:])
            conflict = (pairwise_iou(boxes, dst.gt_boxes) > self.max_iou) | inside.all(dim=2)
            valid = ~conflict.any(dim=1)
            boxes, classes = boxes[valid], classes[valid]

        valid = boxes.nonempty()
        boxes, classes = boxes[valid], classes[valid]
        if len(boxes) and (donor_h, donor_w) != (height, width):
            patch = F.interpolate(
                patch[None].float(), size=(height, width), mode="bilinear", align_corners=False
            )[0]
        for box in boxes.tensor:
            x1, y1 = box[:2].floor().int().tolist()
            x2, y2 = box[2:].ceil().int().tolist()
            output[:, y1:y2, x1:x2] = patch[:, y1:y2, x1:x2]

        labels = Instances(
            (height, width),
            gt_boxes=Boxes.cat([dst.gt_boxes, boxes]),
            gt_classes=torch.cat([dst.gt_classes, classes]),
        )
        return dict(receiver, image=output, instances=labels)

    @torch.no_grad()
    def forward(self, source, target):
        if not source or len(source) != len(target):
            raise ValueError("CDRC requires equally sized, nonempty batches.")
        probabilities = self.icfb(source, target).to(source[0]["image"].device)
        # Both directions must read the original images and labels.
        d2n = [self.paste(day, night, probabilities) for day, night in zip(source, target)]
        n2d = [self.paste(night, day, probabilities) for day, night in zip(source, target)]
        return d2n, n2d
