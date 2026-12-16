# Ultralytics YOLO, AGPL-3.0 license
"""YOLO11n training adapter for ultralytics==8.3.32. No site-packages edits."""

import torch
import ultralytics
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import de_parallel

from joint import ProjectionHead
from tal import TaskAlignedAssigner
from rcl import RCL


class DetectionAssignment(TaskAlignedAssigner):
    """Give Ultralytics five fields and retain RCL inputs for this batch only."""

    def forward(self, *args):
        t = super().forward(*args)
        self.inputs = (t.labels, t.foreground, t.metric)
        return t[:5]


class RCLModel(DetectionModel):
    def init_criterion(self):
        criterion = v8DetectionLoss(self)
        criterion.assigner = DetectionAssignment()
        return criterion

    def loss(self, batch, preds=None):
        if not self.training or preds is not None:
            # Validation uses the usual three detection losses.
            try:
                return super().loss(batch, preds)
            finally:
                if getattr(self, "criterion", None) is not None:
                    self.criterion.assigner.inputs = None
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        assigner = self.criterion.assigner
        head = self.model[-1]
        maps = []
        handles = []
        try:
            # Capture each pre-classifier activation without rerunning Conv/BN.
            for tower in head.cv3:
                handles.append(
                    tower[-1].register_forward_pre_hook(
                        lambda module, args: maps.append(args[0])
                    )
                )
            predictions = self(batch["img"])
            det, items = self.criterion(predictions, batch)
            size = batch["img"].size(0)
            if size == 1:
                return det, items
            if len(maps) != head.nl:
                raise RuntimeError("Expected one pre-classifier map per pyramid level")
            with torch.autocast(device_type=maps[0].device.type, enabled=False):
                features = head.proj_head([x.float() for x in maps])
                raw, _ = self.rcl([features], *assigner.inputs)
            self.rcl_value = raw.detach()
            # Preserve the source schedule with Ultralytics' batch-size reduction.
            gain = 80.0 if self.rcl_enabled else 0.0
            return det + gain * raw * size, items
        finally:
            for handle in handles:
                handle.remove()
            assigner.inputs = None


class RCLTrainer(DetectionTrainer):
    """Set start_epoch=0 on a subclass for a short smoke test only."""

    start_epoch = 51

    def get_model(self, cfg=None, weights=None, verbose=True):
        if ultralytics.__version__ != "8.3.32":
            raise RuntimeError("Install ultralytics==8.3.32 for this adapter")
        if self.data["nc"] != 3:
            raise ValueError("RCL requires three classes with IDs 0, 1, 2")
        model = RCLModel(cfg, nc=3, verbose=verbose)
        head = model.model[-1]
        if type(head) is not Detect or any(t[-1].in_channels != 64 for t in head.cv3):
            raise ValueError(
                "Use YOLO11n Detect with 64-channel classification features"
            )
        head.proj_head = ProjectionHead()
        model.rcl = RCL()
        model.rcl_enabled = False
        if weights is not None:
            model.load(weights)
        return model

    def preprocess_batch(self, batch):
        de_parallel(self.model).rcl_enabled = self.epoch >= self.start_epoch
        return super().preprocess_batch(batch)
