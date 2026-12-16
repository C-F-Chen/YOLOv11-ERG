# YOLOv11-ERG

**A visual detection method for blueberries with different ripeness in a complex orchard environment**  
Chengbiao Fu, Fan Chen and Anhong Tian · Engineering Applications of Artificial Intelligence (2026) · [Paper](https://doi.org/10.1016/j.engappai.2026.114963)

This release contains the [RCL computation](rcl.py) and a link to the blueberry dataset. The full detector, training pipeline and checkpoints are outside the scope of this release.

## Blueberry dataset

[Download from Baidu Netdisk](https://pan.baidu.com/s/18KPmKmHvQuUMLJQjQPFB_A?pwd=rnya) · Extraction code: `rnya`

YOLOv11-ERG and [DCS-YOLO](https://github.com/wap1024/DCS-YOLO#datesets) share this dataset. The link points to the original distribution. Please cite both papers below when using the dataset.

## RCL integration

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
- Supply assigned class IDs and a boolean foreground mask of shape `[B, A]`. Each feature view has shape `[B*A, D]` in matching image and anchor order. For two views, pass `[features, second_features]`. The module uses features as supplied.
- The score is normalized per ground truth. Values at or above 0.70 receive an additional 0.50. Foreground anchors scoring at least 0.20 are sampled with replacement in equal counts across classes 0, 1 and 2. Lower-scoring foreground anchors form group 3 with weight `1 - score`. True background anchors do not enter the loss.
- Only the weighted term is used for optimization. The detached diagnostic omits pair weighting but retains the same normalization. The example shows the original detector's gains.

The extraction replaces fixed CUDA transfers with device-aware indexing and handles empty ground truths. If fewer than two feature vectors remain across all views, it returns a differentiable zero and a detached zero. The source retains the original Ultralytics AGPL-3.0 notice.

## References

1. Chengbiao Fu, Fan Chen, Anhong Tian. [A visual detection method for blueberries with different ripeness in a complex orchard environment](https://doi.org/10.1016/j.engappai.2026.114963). Engineering Applications of Artificial Intelligence, 177 (2026), 114963.
2. Chengbiao Fu, Aiping Wang, Anhong Tian. [DCS-YOLO: A blueberry maturity detection model in complex environments](https://doi.org/10.1016/j.compag.2026.111830). Computers and Electronics in Agriculture, 248 (2026), 111830.
