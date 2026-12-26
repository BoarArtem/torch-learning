"""Reference solution 1.2: Custom autograd.Function and Stochastic Depth (DropPath)."""

from __future__ import annotations

import torch
from torch import nn


class CustomSiLU(torch.autograd.Function):
    """Custom SiLU (Swish) activation: f(x) = x * sigmoid(x)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        sig = torch.sigmoid(x)
        ctx.save_for_backward(x, sig)
        return x * sig

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> torch.Tensor:
        x, sig = ctx.saved_tensors
        grad_x = sig * (1.0 + x * (1.0 - sig))
        return grad_output * grad_x


def custom_silu(x: torch.Tensor) -> torch.Tensor:
    """Functional wrapper around CustomSiLU.apply."""
    return CustomSiLU.apply(x)


class DropPath(nn.Module):
    """Stochastic Depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x * random_mask / keep_prob
