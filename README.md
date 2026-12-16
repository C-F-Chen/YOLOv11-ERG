# YOLOv11-ERG

# **A visual detection method for blueberries with different ripeness in a complex orchard environment**  
Chengbiao Fu, Fan Chen and Anhong Tian · Engineering Applications of Artificial Intelligence (2026) · [Paper](https://doi.org/10.1016/j.engappai.2026.114963)

This release contains the [integrated RCL training branch](joint.py) and a link to the blueberry dataset. The full detector, training pipeline and checkpoints are outside the scope of this release.

[![YOLOv11-ERG architecture](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr5_lrg.jpg)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr5_lrg.jpg)

*Figure 5 from the [paper](https://doi.org/10.1016/j.engappai.2026.114963). YOLOv11-ERG architecture.* [Open full resolution (3159 × 2813)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr5_lrg.jpg)

## Train YOLO11n with RCL

Use the [training script](train_rcl.py) or pass [RCLTrainer](rcl_trainer.py) to the standard Ultralytics Python API. No edits to the installed package are required. This trains YOLO11n + RCL. The EMA attention and GD neck shown in the paper are outside this release.

In a clean environment with matching PyTorch and torchvision builds, run the following from a terminal. The adapter targets the source project's Ultralytics version.

```bash
git clone https://github.com/C-F-Chen/YOLOv11-ERG.git
cd YOLOv11-ERG
python -m pip install ultralytics==8.3.32
python train_rcl.py --data /path/to/blueberry.yaml --model yolo11n.yaml --epochs 100 --batch 8 --device 0
```

Use a detection YAML with class IDs 0, 1 and 2 in the dataset's original order. Choose a single GPU or use `--device cpu`. To initialize from pretrained weights, replace `yolo11n.yaml` with `yolo11n.pt`. The example settings are for integration, not a full paper reproduction recipe.

For a one-epoch check with RCL active immediately, run:

```bash
python train_rcl.py --data /path/to/blueberry.yaml --epochs 1 --rcl-start 0 --batch 2 --device cpu --workers 0
```

### Python API

Keep `rcl_trainer.py`, `joint.py`, `tal.py` and `rcl.py` together on the Python import path, including when reloading checkpoints.

```python
from ultralytics import YOLO
from rcl_trainer import RCLTrainer

if __name__ == "__main__":
    model = YOLO("yolo11n.yaml")
    model.train(trainer=RCLTrainer, data="blueberry.yaml", epochs=100,
                batch=8, imgsz=640, device=0, amp=False)
```

The trainer captures the classification features, registers the projection head before optimizer construction and shares one TAA pass between detection and RCL. The original schedule activates the weighted term at zero-based epoch 51 (training epoch 52). Batches of one skip RCL. The adapter uses the standard Ultralytics batch-size reduction, keeps the three standard detection loss columns and exposes the latest raw contrastive loss as `model.trainer.model.rcl_value` during training. Validation and prediction skip the projection branch.

## Blueberry dataset

[Download from Baidu Netdisk](https://pan.baidu.com/s/18KPmKmHvQuUMLJQjQPFB_A?pwd=rnya) · Extraction code: `rnya`

YOLOv11-ERG and [DCS-YOLO](https://github.com/wap1024/DCS-YOLO#datesets) share this dataset. The link points to the original distribution. Please cite both papers below when using the dataset.

## Key findings

The paper investigates **Region-focused Contrastive Loss (RCL)** for detecting partly occluded fruit. The following qualitative observations summarize the authors' ablations and anchor analysis.

### RCL enhances EMA

On blueberries, adding RCL improved the detector with Efficient Multi-scale Attention (EMA). EMA helps distinguish fruit from the background in shallow features. RCL encourages similar representations for visible regions of fruit in the same ripeness class, even when occlusion changes which regions are visible.

[![Feature maps for the same orchard scenes with the baseline, EMA and EMA + RCL](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr11_lrg.jpg)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr11_lrg.jpg)

*Figure 11 from the [paper](https://doi.org/10.1016/j.engappai.2026.114963). Feature maps for the same orchard scenes with the baseline, EMA and EMA + RCL.* [Open full resolution (2804 × 1441)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr11_lrg.jpg)

### GD depends on the quality of its inputs

The benefit of Gather and Distribution (GD) varied with the features supplied to the neck. Our interpretation is that cross-scale fusion is more effective when those features already distinguish fruit from background and separate ripeness classes. The ablations do not establish a universal quality threshold.

[![Low- and high-level gather and distribution paths in the neck](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr7_lrg.jpg)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr7_lrg.jpg)

*Figure 7 from the [paper](https://doi.org/10.1016/j.engappai.2026.114963). Low- and high-level gather and distribution paths in the neck.* [Open full resolution (3198 × 640)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr7_lrg.jpg)

### RCL changes where sampled positives lie

We examined the distance from each sampled positive anchor point to the center of its assigned ground-truth (GT) box, considering high- and low-score positives. This measures the spatial distribution of sampled anchors. It does not measure the center error of predicted boxes.

| Dataset | Comparison | Mean center distance | Variance |
| --- | --- | --- | --- |
| Blueberries | EMA or GD alone vs. baseline | Lower | Lower |
| Blueberries | RCL alone vs. baseline | Higher | Higher |
| Blueberries | EMA + GD + RCL vs. EMA + GD | Higher | Higher |
| GWHD2021 | Adding RCL in the wheat experiment | Lower | Lower |

On blueberries, the wider spread is consistent with learning from regions farther from the fruit center. The opposite direction on GWHD2021 suggests that this spatial effect depends on the dataset. These statistics alone cannot establish why performance changed.

## Task-aligned assignment

[**tal.py**](tal.py) contains the horizontal TaskAlignedAssigner used by both training interfaces. Its defaults match the original detection loss call.

```python
from tal import TaskAlignedAssigner

assigner = TaskAlignedAssigner(topk=10, num_classes=3, alpha=0.5, beta=6.0, eps=1e-9)
targets = assigner(logits.sigmoid(), decoded_boxes, anchor_points, gt_labels, gt_boxes, valid_gt)
labels, boxes, scores, foreground, gt_index, metric = targets
```

1. `get_pos_mask` combines strictly interior anchor centers, valid GTs and top-k candidates. `select_highest_overlaps` resolves conflicting matches. Both branches use the same final mask.
2. `get_box_metrics` computes two quantities from GT-class probability p and CIoU u clamped at zero. Detection ranks by `p**alpha * u**beta`. After masking, it normalizes by the per-GT peak and scales by the best matched overlap. The resulting soft targets are in `scores`.
3. RCL uses `p * u`. After masking, `normalize_rcl` divides by each GT's maximum plus 1e-7, reduces across GTs and adds 0.5 to values at least 0.70. This sixth output, `metric`, can exceed one. The separate 0.20 sampling threshold is applied in [rcl.py](rcl.py).

The adapter passes the first five fields to Ultralytics and uses the sixth for RCL. Empty GT batches retain a zero metric of shape [B, A, 1]. Top-k is capped at the available anchor count. On CUDA allocation failure the assigner retries on CPU and returns all six fields to the original device.

## Joint training branch for custom detectors

[joint.py](joint.py) combines the projection head from `DetectWithProj`, the Task-Aligned Assigner (TAA) and the [RCL loss](rcl.py). Both files use PyTorch and should be placed in the same directory.

[![Classification features, projection, task-aligned assignment and region-focused contrastive learning](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr6_lrg.jpg)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr6_lrg.jpg)

*Figure 6 from the [paper](https://doi.org/10.1016/j.engappai.2026.114963). Classification features, projection, task-aligned assignment and region-focused contrastive learning.* [Open full resolution (3552 × 1797)](https://ars.els-cdn.com/content/image/1-s2.0-S0952197626012455-gr6_lrg.jpg)

1. **Projection.** Take the 64-channel input to the final 1×1 classification convolution at each scale. The shared projection is Linear(64, 512) → ReLU → Linear(512, 256) → L2 normalization. Gradients flow through this branch into the classification features.
2. **Assignment.** For each GT, TAA ranks anchors by class probability raised to 0.5 times nonnegative CIoU raised to 6. It selects up to ten candidates, applies the inside-box mask and resolves conflicts by overlap. The separate RCL score uses probability × nonnegative CIoU before per-GT normalization. Assignment is detached.
3. **Joint objective.** The branch returns the scaled RCL term, a detached log value and the assignment. Reuse the first five assignment fields in the detection loss. Add the RCL term once, before any outer batch scaling. The sixth field is the RCL metric.

Register `self.rcl = RCLBranch()` on the detector **before** creating the optimizer. For a YOLO11 classification head whose last layer is the class convolution, the training step can use the following pattern. Run the classification layers only once.

```python
import torch
from joint import RCLBranch

# Inside the detector, with input pyramid levels in anchor order
maps = [head[:-1](x) for head, x in zip(self.cv3, pyramid)]
cls_maps = [head[-1](x) for head, x in zip(self.cv3, maps)]
logits = torch.cat([x.flatten(2) for x in cls_maps], dim=2).transpose(1, 2)
rcl_term, rcl_log, targets = self.rcl(
    maps, logits, decoded_boxes, anchor_points, gt_labels, gt_boxes, valid_gt
)
labels, boxes, scores, fg_mask, gt_index, metric = targets
```

Use raw logits [B, A, 3], decoded xyxy boxes [B, A, 4], anchor centers [A, 2], GT class IDs and validity masks [B, G, 1], and GT xyxy boxes [B, G, 4]. All coordinates must share the same units. Skip this training branch at inference. As in the original head, a single-image batch skips projection and contributes zero RCL loss.

### Runnable CPU example

```python
import torch
from joint import RCLBranch

torch.manual_seed(7)
branch = RCLBranch()
maps = [torch.randn(2, 64, h, h, requires_grad=True) for h in (8, 4, 2)]
points = torch.rand(84, 2) * 10
boxes = torch.cat((points - 2, points + 2), 1).repeat(2, 1, 1)
logits = torch.randn(2, 84, 3)
gt = torch.tensor([[[0., 0, 6, 6], [3, 3, 9, 9], [6, 0, 10, 5]]] * 2)
labels = torch.arange(3).view(1, 3, 1).repeat(2, 1, 1)
valid = torch.ones_like(labels, dtype=torch.bool)
term, log, targets = branch(maps, logits, boxes, points, labels, gt, valid)
term.backward()
print(term.item(), log.item(), targets.foreground.sum().item())
```

## Standalone loss interface

Requires PyTorch. The module extracts the active training path from the original Ultralytics-based implementation (`SCL` with `hard=True, use_weight=True` and `SCCLoss`). The alignment calculation comes from the task-aligned assigner.

```python
from rcl import RCL, alignment_metric

criterion = RCL()
# Inside the assigner, after resolving multiple matches:
metric = alignment_metric(bbox_scores, overlaps, mask_pos)
# Pass metric out of the assigner along with target_labels and fg_mask.
raw_loss, diagnostic = criterion([features], target_labels, fg_mask, metric)
rcl_term = 80 * raw_loss
rcl_log = 0.1 * diagnostic
```

- For B images, G padded ground truths and A anchors, the three assigner inputs have shape `[B, G, A]`. Use sigmoid scores for each ground-truth class, CIoU clamped at zero, and the final assignment mask. The output is `[B, A, 1]`. Do not substitute the detector's target scores.
- Supply assigned class IDs and a boolean foreground mask of shape `[B, A]`. Each feature view has shape `[B*A, D]` with the original detector’s level-first flattening when reproducing its projection path. For two views, pass `[features, second_features]`. The module uses features as supplied.
- The score is normalized per ground truth. Values at or above 0.70 receive an additional 0.50. Foreground anchors scoring at least 0.20 are sampled with replacement in equal counts across classes 0, 1 and 2. Lower-scoring foreground anchors form group 3 with weight `1 - score`. True background anchors do not enter the loss.
- Only the weighted term is used for optimization. The detached diagnostic omits pair weighting but retains the same normalization. The example shows the original detector's gains.

The extraction replaces fixed CUDA transfers with device-aware indexing and handles empty ground truths. If fewer than two feature vectors remain across all views, it returns a differentiable zero and a detached zero. The source retains the original Ultralytics AGPL-3.0 notice.

## References

1. Chengbiao Fu, Fan Chen, Anhong Tian. [A visual detection method for blueberries with different ripeness in a complex orchard environment](https://doi.org/10.1016/j.engappai.2026.114963). Engineering Applications of Artificial Intelligence, 177 (2026), 114963.
2. Chengbiao Fu, Aiping Wang, Anhong Tian. [DCS-YOLO: A blueberry maturity detection model in complex environments](https://doi.org/10.1016/j.compag.2026.111830). Computers and Electronics in Agriculture, 248 (2026), 111830.
