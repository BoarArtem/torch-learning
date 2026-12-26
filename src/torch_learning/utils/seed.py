"""Reproducibility helpers for Python and PyTorch."""

from __future__ import annotations

import random

import torch


def seed_everything(seed: int = 42) -> None:
    """Seed Python's random module and PyTorch RNGs across CPU, CUDA, and MPS."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    has_mps = hasattr(torch, "mps") and hasattr(torch.backends, "mps")
    if has_mps and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
