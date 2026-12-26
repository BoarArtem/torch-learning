"""Reference solution 1.1: Tensor memory layout, strides, unfold, and einsum."""

from __future__ import annotations

import torch


def extract_patches_unfold(
    x: torch.Tensor,
    patch_size: int,
    stride: int | None = None,
) -> torch.Tensor:
    """Extract 2D image patches using Tensor.unfold without explicit Python loops."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {tuple(x.shape)}")
    step = patch_size if stride is None else stride
    # (B, C, H, W) -> (B, C, num_h, num_w, patch_size, patch_size)
    patches = x.unfold(2, patch_size, step).unfold(3, patch_size, step)
    batch_size, channels, num_h, num_w, _, _ = patches.shape
    # (B, num_h, num_w, C, patch_size, patch_size) -> (B, num_patches, C, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
    return patches.view(batch_size, num_h * num_w, channels, patch_size, patch_size)


def to_channels_last_and_verify(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Convert a 4D NCHW tensor to channels_last memory format and verify its layout."""
    if x.ndim != 4:
        raise ValueError(f"channels_last requires a 4D tensor, got {x.ndim}D")
    converted = x.contiguous(memory_format=torch.channels_last)
    is_cl = converted.is_contiguous(memory_format=torch.channels_last)
    return converted, is_cl


def batched_cosine_similarity(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute pairwise cosine similarity matrices for two batches of vectors via einsum."""
    a_norm = a / a.norm(dim=-1, keepdim=True).clamp(min=eps)
    b_norm = b / b.norm(dim=-1, keepdim=True).clamp(min=eps)
    return torch.einsum("bnd,bmd->bnm", a_norm, b_norm)
