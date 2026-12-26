"""Reference solution 2.3: MixUp, CutMix, and SoftTargetCrossEntropy."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _sample_beta(alpha: float) -> float:
    if alpha <= 0.0:
        return 1.0
    dist = torch.distributions.Beta(alpha, alpha)
    return float(dist.sample().item())


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply MixUp to a batch of images and integer class labels."""
    batch_size = images.shape[0]
    lam = _sample_beta(alpha)
    perm = torch.randperm(batch_size, device=images.device)

    mixed_images = lam * images + (1.0 - lam) * images[perm]
    one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=images.dtype)
    soft_targets = lam * one_hot + (1.0 - lam) * one_hot[perm]
    return mixed_images, soft_targets, lam


def cutmix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply CutMix to a batch of images and integer class labels."""
    batch_size, _, height, width = images.shape
    lam = _sample_beta(alpha)
    perm = torch.randperm(batch_size, device=images.device)

    cut_ratio = math.sqrt(max(1.0 - lam, 0.0))
    cut_h = int(round(height * cut_ratio))
    cut_w = int(round(width * cut_ratio))

    cy = int(torch.randint(0, height, (1,)).item())
    cx = int(torch.randint(0, width, (1,)).item())

    y1 = max(cy - cut_h // 2, 0)
    y2 = min(cy + (cut_h - cut_h // 2), height)
    x1 = max(cx - cut_w // 2, 0)
    x2 = min(cx + (cut_w - cut_w // 2), width)

    mixed_images = images.clone()
    mixed_images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]

    exact_lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(height * width)
    one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=images.dtype)
    soft_targets = exact_lam * one_hot + (1.0 - exact_lam) * one_hot[perm]
    return mixed_images, soft_targets, exact_lam


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy loss accepting continuous probability distributions as targets."""

    def forward(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_targets * log_probs).sum(dim=-1).mean()
