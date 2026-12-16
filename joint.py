# Ultralytics YOLO, AGPL-3.0 license
"""Training-time projection, task-aligned assignment and Region-focused Contrastive Loss."""

import torch
from torch import nn
from torch.nn import functional as F

from rcl import RCL
from tal import Assignment, TaskAlignedAssigner


class ProjectionHead(nn.Sequential):
    """Project classification features immediately before the final 1x1 conv."""

    def __init__(self):
        super().__init__(nn.Linear(64, 512), nn.ReLU(inplace=True), nn.Linear(512, 256))

    def forward(self, maps):
        levels = [x.flatten(2).transpose(1, 2) for x in maps]
        rows = torch.cat([x.flatten(0, 1) for x in levels])
        return F.normalize(super().forward(rows), dim=1)


class RCLBranch(nn.Module):
    """Register on the detector before constructing the optimizer."""

    def __init__(self):
        super().__init__()
        self.proj_head = ProjectionHead()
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
