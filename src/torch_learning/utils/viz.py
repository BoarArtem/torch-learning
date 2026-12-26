"""Lightweight visualization helpers for Jupyter notebooks and scripts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid


def make_image_grid(
    images: torch.Tensor,
    nrow: int = 8,
    normalize: bool = True,
    padding: int = 2,
) -> torch.Tensor:
    """Convert a batch of NCHW images into a single CHW grid tensor on CPU."""
    grid = make_grid(
        images.detach().cpu(),
        nrow=nrow,
        normalize=normalize,
        padding=padding,
    )
    return grid


def plot_training_curves(
    history: Mapping[str, Sequence[float]],
    title: str = "Training Curves",
    figsize: tuple[int, int] = (8, 4),
) -> plt.Figure:
    """Plot scalar training/validation metrics recorded over epochs or steps."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, values in history.items():
        ax.plot(range(1, len(values) + 1), values, marker="o", markersize=3, label=name)
    ax.set_title(title)
    ax.set_xlabel("Step / Epoch")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
