"""Exercise 2.3: MixUp, CutMix, and SoftTargetCrossEntropy."""

from __future__ import annotations

import torch
from torch import nn


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply MixUp to a batch of images and integer class labels.

    Args:
        images: Batch of images of shape (B, C, H, W).
        targets: Integer class indices of shape (B,).
        num_classes: Total number of classes.
        alpha: Beta(alpha, alpha) distribution parameter (> 0).

    Returns:
        Tuple of (mixed_images, soft_targets, lam), where soft_targets has shape (B, num_classes)
        and each row sums to 1.0.
    """
    # TODO: Sample lam from Beta(alpha, alpha) (or 1.0 if alpha <= 0), generate random batch
    # permutation, blend images and one-hot targets using lam.
    raise NotImplementedError("Implement mixup_batch")


def cutmix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply CutMix to a batch of images and integer class labels.

    Replaces a random rectangular patch in each image with the corresponding patch from a
    shuffled batch, and adjusts `lam` to the exact unmasked area fraction:
        lam = 1 - (cut_h * cut_w) / (H * W)
    """
    # TODO: Sample lam from Beta(alpha, alpha), compute bounding box (y1, y2, x1, x2)
    # with side ratio sqrt(1 - lam), paste permuted image patch into cloned images,
    # recompute exact lam from box area, and blend one-hot targets.
    raise NotImplementedError("Implement cutmix_batch")


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy loss accepting continuous probability distributions as targets."""

    def forward(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        # TODO: Compute -sum(soft_targets * log_softmax(logits, dim=-1), dim=-1).mean()
        raise NotImplementedError("Implement SoftTargetCrossEntropy.forward")
