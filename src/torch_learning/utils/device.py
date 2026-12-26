"""Device-agnostic helpers supporting CUDA, Apple Silicon MPS, and CPU."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Select the best available torch.device (CUDA > MPS > CPU).

    Args:
        preferred: Optional explicit device string (e.g. "cpu", "mps", "cuda", "cuda:0").

    Returns:
        Resolved torch.device instance.
    """
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(
    device: torch.device,
    enabled: bool = True,
    dtype: torch.dtype | None = None,
) -> AbstractContextManager[Any]:
    """Return a safe automatic mixed precision context manager for the given device.

    Uses bfloat16 on CUDA (when supported) or CPU, and float16 on MPS / older CUDA GPUs.
    """
    if not enabled:
        return nullcontext()

    device_type = device.type
    if dtype is None:
        if device_type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif device_type == "mps":
            dtype = torch.float16
        else:
            dtype = torch.bfloat16

    return torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=True)


def to_device(data: Any, device: torch.device, non_blocking: bool = False) -> Any:
    """Recursively move tensors inside nested containers to the target device."""
    if isinstance(data, torch.Tensor):
        return data.to(device=device, non_blocking=non_blocking)
    if isinstance(data, Mapping):
        return type(data)(
            {k: to_device(v, device, non_blocking=non_blocking) for k, v in data.items()}
        )
    if isinstance(data, tuple):
        return tuple(to_device(v, device, non_blocking=non_blocking) for v in data)
    if isinstance(data, list):
        return [to_device(v, device, non_blocking=non_blocking) for v in data]
    return data
