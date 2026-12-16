# Ultralytics YOLO, AGPL-3.0 license
"""Training-time projection, task-aligned assignment and Region-focused Contrastive Loss."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from rcl import RCL, alignment_metric


class ProjectionHead(nn.Sequential):
    """Project classification features immediately before the final 1x1 conv."""

    def __init__(self, order="original"):
        super().__init__(nn.Linear(64, 512), nn.ReLU(inplace=True), nn.Linear(512, 256))
        if order not in ("original", "image"):
            raise ValueError("order must be original or image")
        self.order = order

    def forward(self, maps):
        levels = [x.flatten(2).transpose(1, 2) for x in maps]
        if self.order == "original":
            rows = torch.cat([x.flatten(0, 1) for x in levels])
        else:
            rows = torch.cat(levels, dim=1).flatten(0, 1)
        return F.normalize(super().forward(rows), dim=1)


def _ciou(gt, pred, eps=1e-7):
    """Aligned xyxy CIoU from the original utils/metrics.py."""
    b1_x1, b1_y1, b1_x2, b1_y2 = gt.chunk(4, -1)
    b2_x1, b2_y1, b2_x2, b2_y2 = pred.chunk(4, -1)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    # Intersection area
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)

    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps

    # IoU
    iou = inter / union
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(
        b2_x1
    )  # convex (smallest enclosing box) width
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)  # convex height
    c2 = cw.pow(2) + ch.pow(2) + eps  # convex diagonal squared
    rho2 = (
        (b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)
    ) / 4  # center dist**2
    v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)  # CIoU


class Assignment(NamedTuple):
    labels: torch.Tensor
    boxes: torch.Tensor
    scores: torch.Tensor
    foreground: torch.Tensor
    gt_index: torch.Tensor
    metric: torch.Tensor


class TaskAlignedAssigner(nn.Module):
    """Three-class TAA with the extra RCL score from the original detector."""

    @torch.no_grad()
    def forward(self, scores, boxes, points, labels, gt, valid):
        b, a, c = scores.shape
        g = gt.shape[1]
        if c != 3 or a == 0:
            raise ValueError("Expected three classes and at least one anchor")
        if not g:
            idx = scores.new_zeros((b, a), dtype=torch.long)
            return Assignment(
                idx + c,
                torch.zeros_like(boxes),
                torch.zeros_like(scores),
                idx.bool(),
                idx,
                scores.new_zeros((b, a, 1)),
            )
        valid = valid.reshape(b, g, 1).bool()
        labels = labels.reshape(b, g).long().masked_fill(~valid[..., 0], 0)
        batch = torch.arange(b, device=scores.device)[:, None]
        lo, hi = gt.unsqueeze(2).chunk(2, -1)
        inside = torch.cat((points - lo, hi - points), -1).amin(-1) > 1e-9
        candidates = inside & valid
        prob = scores.transpose(1, 2)[batch, labels].masked_fill(~candidates, 0)
        overlap = boxes.new_zeros((b, g, a))
        overlap[candidates] = (
            _ciou(
                gt[:, :, None].expand(-1, -1, a, -1)[candidates],
                boxes[:, None].expand(-1, g, -1, -1)[candidates],
            )
            .flatten()
            .clamp_min(0)
            .to(boxes.dtype)
        )
        quality = prob.pow(0.5) * overlap.pow(6.0)
        top = quality.topk(min(10, a), dim=-1).indices
        pos = torch.zeros_like(candidates).scatter_(-1, top, True) & candidates
        # Resolve ambiguous anchors by highest overlap, as in the detector.
        conflict = pos.sum(1, keepdim=True) > 1
        best = torch.zeros_like(pos).scatter_(1, overlap.argmax(1, keepdim=True), True)
        pos = torch.where(conflict, best, pos).float()
        fg = pos.sum(1).bool()
        idx = pos.argmax(1)
        classes = labels[batch, idx]
        target = F.one_hot(classes, c) * fg[..., None]
        quality *= pos
        peak = quality.amax(-1, keepdim=True)
        norm = (quality * (overlap * pos).amax(-1, keepdim=True) / (peak + 1e-9)).amax(
            1
        )
        return Assignment(
            classes,
            gt[batch, idx],
            target * norm[..., None],
            fg,
            idx,
            alignment_metric(prob, overlap, pos),
        )


class RCLBranch(nn.Module):
    """Register on the detector before constructing the optimizer."""

    def __init__(self, order="original"):
        super().__init__()
        self.proj_head = ProjectionHead(order)
        self.assigner = TaskAlignedAssigner()
        self.loss = RCL()

    def forward(self, maps, logits, boxes, points, labels, gt, valid):
        b, a, _ = logits.shape
        if (
            not maps
            or any(x.ndim != 4 or x.shape[:2] != (b, 64) for x in maps)
            or sum(x.size(2) * x.size(3) for x in maps) != a
        ):
            raise ValueError("Expected [B,64,H,W] maps covering all anchors")
        if boxes.shape != (b, a, 4) or points.shape != (a, 2):
            raise ValueError("Expected decoded boxes [B,A,4] and anchor points [A,2]")
        targets = self.assigner(
            logits.detach().sigmoid(), boxes, points, labels, gt, valid
        )
        if not self.training or b == 1:
            zero = maps[0][:0].sum()
            return zero, zero.detach(), targets
        features = self.proj_head(maps)
        raw, diagnostic = self.loss(
            [features], targets.labels, targets.foreground, targets.metric
        )
        return 80 * raw, 0.1 * diagnostic, targets
