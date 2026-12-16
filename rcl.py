# Ultralytics YOLO, AGPL-3.0 license
"""RCL computation for YOLOv11-ERG. Extracted from utils/tal.py and utils/loss.py."""

import torch
from torch import nn


@torch.no_grad()
def alignment_metric(bbox_scores, overlaps, mask_pos):
    """Convert [B, G, A] assigner tensors to [B, A, 1] RCL scores."""
    scores = bbox_scores * overlaps
    scores *= mask_pos
    if scores.shape[1] == 0:
        return scores.new_zeros((scores.size(0), scores.size(2), 1))
    peak = scores.amax(dim=-1, keepdim=True)
    metric = (scores / (peak + 1e-7)).amax(-2).unsqueeze(-1)
    metric[metric >= 0.7] += 0.5
    return metric


class SCCLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""

    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super(SCCLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.fractor = 1

    def forward(self, feats, sfeats=None, labels=None, weights=None):
        """Return the weighted loss and detached reporting loss."""
        if sfeats is None:
            feats = feats.view(-1, 1, feats.size()[-1])
            return self.compute_loss(feats, labels, weights=weights)
        else:
            multi_view_fromto_features = torch.stack([feats, sfeats], dim=1)
            return self.compute_loss(multi_view_fromto_features, labels, weights=weights)

    def compute_loss(self, features, labels=None, mask=None, weights=None):
        device = features.device
        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)
        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)
        mask_weights = None
        if weights is not None:
            mask_weights = torch.outer(weights, weights.t()) * self.fractor
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))
        anchor_dot_contrast = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        mask = mask.repeat(anchor_count, contrast_count)
        if mask_weights is not None:
            mask_weights = mask_weights.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size * anchor_count).view(-1, 1).to(device), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        old_log_prob = log_prob.clone().detach()
        log_prob *= mask_weights if mask_weights is not None else 1.0
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-06, 1, mask_pos_pairs)
        old_mean_log_prob_pos = (mask * old_log_prob).sum(1) / mask_pos_pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs
        show_Loss = (-(self.temperature / self.base_temperature) * old_mean_log_prob_pos).view(anchor_count, batch_size).sum()
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        target_scores_sum = None
        if weights is not None:
            target_scores_sum = max(weights.sum(), 1)
        loss = loss.view(anchor_count, batch_size).sum() / (target_scores_sum if target_scores_sum is not None else 1)
        show_Loss = show_Loss / (target_scores_sum if target_scores_sum is not None else 1)
        return (loss, show_Loss.detach())


class RCL(nn.Module):
    """Original SCL training path with hard=True and use_weight=True."""

    def __init__(self):
        super().__init__()
        self.loss = SCCLoss()

    def forward(self, f, gt_labels, fg_mask, cls_align_metric):
        """Use one or two flattened feature views, each [B*A, D]."""
        if len(f) not in (1, 2):
            raise ValueError("Expected one or two feature views")
        metric = cls_align_metric.detach().reshape(-1)
        labels = gt_labels.reshape(-1)
        foreground = fg_mask.bool().reshape(-1)
        if any(x.ndim != 2 or x.shape != f[0].shape for x in f) or not (
            len(metric) == len(labels) == len(foreground) == len(f[0])
        ):
            raise ValueError("Feature views and assignment tensors must align")

        hard = metric < 0.20
        classes = [foreground & (labels == c) for c in range(3)]
        pools = [torch.where(m & ~hard)[0] for m in classes]
        count = min(map(len, pools))
        low = torch.cat([torch.where(m & hard)[0] for m in classes])
        # The original discards the background draw. Preserve its CPU RNG use.
        if len(low) < count:
            n = int((~foreground).sum())
            if n:
                torch.randint(0, n, (min(count - len(low), n),), device="cpu")

        # Draw with replacement, sharing the same indices across both views.
        groups = [
            pool[torch.randint(0, len(pool), (count,), device="cpu").to(pool.device)]
            if count else pool[:0] for pool in pools
        ]
        indices = torch.cat([*groups, low])
        if len(indices) * len(f) < 2:
            zero = sum(x[:0].sum() for x in f)
            return zero, zero.detach()

        targets = torch.cat([
            torch.full_like(group, c, dtype=torch.int)
            for c, group in enumerate([*groups, low])
        ])
        weights = torch.cat([metric[torch.cat(groups)], 1 - metric[low]])
        views = [x[indices] for x in f]
        return self.loss(*views, labels=targets, weights=weights)
