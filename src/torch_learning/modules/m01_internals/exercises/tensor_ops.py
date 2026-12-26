"""Exercise 1.1: Tensor memory layout, strides, unfold, and einsum."""

from __future__ import annotations

import torch


def extract_patches_unfold(
    x: torch.Tensor,
    patch_size: int,
    stride: int | None = None,
) -> torch.Tensor:
    """Extract 2D image patches using Tensor.unfold without explicit Python loops.

    Args:
        x: Input tensor of shape (B, C, H, W).
        patch_size: Height and width of each square patch.
        stride: Sliding window stride. Defaults to patch_size (non-overlapping patches).

    Returns:
        Tensor of shape (B, num_patches, C, patch_size, patch_size) where
        num_patches = num_h * num_w.
    """
    # TODO: Use x.unfold(2, ...) and x.unfold(3, ...), then permute and reshape
    # into (B, num_patches, C, patch_size, patch_size).
    raise NotImplementedError("Implement extract_patches_unfold")


def to_channels_last_and_verify(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Convert a 4D NCHW tensor to channels_last memory format and verify its layout.

    Args:
        x: Input tensor of shape (B, C, H, W).

    Returns:
        Tuple of (converted_tensor, is_channels_last_contiguous).
    """
    # TODO: Validate x.ndim == 4, convert using memory_format=torch.channels_last,
    # and check is_contiguous(memory_format=torch.channels_last).
    raise NotImplementedError("Implement to_channels_last_and_verify")


def batched_cosine_similarity(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute pairwise cosine similarity matrices for two batches of vectors via einsum.

    Args:
        a: Tensor of shape (B, N, D).
        b: Tensor of shape (B, M, D).
        eps: Small constant for numerical stability during L2 normalization.

    Returns:
        Similarity tensor of shape (B, N, M) with values in [-1, 1].
    """
    # TODO: L2-normalize `a` and `b` along the last dimension (clamping norm by eps)
    # and compute the batched dot product with torch.einsum("bnd,bmd->bnm", ...).
    raise NotImplementedError("Implement batched_cosine_similarity")
