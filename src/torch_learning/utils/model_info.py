"""Model inspection, parameter counting, and device-aware benchmarking utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU kernels (CUDA or Apple Silicon MPS) before timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


@dataclass(frozen=True)
class ParameterSummary:
    """Total and trainable parameter counts for an nn.Module."""

    total: int
    trainable: int

    def __str__(self) -> str:
        return (
            f"total={self.total:,} ({self.total / 1e6:.3f}M), "
            f"trainable={self.trainable:,} ({self.trainable / 1e6:.3f}M)"
        )


def count_parameters(model: nn.Module) -> ParameterSummary:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParameterSummary(total=total, trainable=trainable)


@torch.no_grad()
def benchmark_forward(
    model: nn.Module,
    sample_input: torch.Tensor,
    warmup: int = 3,
    iters: int = 10,
) -> float:
    """Measure average forward-pass latency in milliseconds with proper device synchronization."""
    was_training = model.training
    model.eval()
    device = sample_input.device

    for _ in range(warmup):
        _ = model(sample_input)
    sync_device(device)

    start = time.perf_counter()
    for _ in range(iters):
        _ = model(sample_input)
    sync_device(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / max(iters, 1)

    if was_training:
        model.train()
    return elapsed_ms
