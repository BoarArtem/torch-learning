"""Exercise 1.2: Custom autograd.Function and Stochastic Depth (DropPath)."""

from __future__ import annotations

import torch
from torch import nn


class CustomSiLU(torch.autograd.Function):
    """Custom SiLU (Swish) activation: f(x) = x * sigmoid(x).

    Derivative:
        f'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        # TODO: Compute sigmoid(x), save what is needed in ctx.save_for_backward,
        # and return x * sigmoid(x).
        raise NotImplementedError("Implement CustomSiLU.forward")

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> torch.Tensor:
        # TODO: Retrieve saved tensors from ctx.saved_tensors and return
        # grad_output * df/dx.
        raise NotImplementedError("Implement CustomSiLU.backward")


def custom_silu(x: torch.Tensor) -> torch.Tensor:
    """Functional wrapper around CustomSiLU.apply."""
    return CustomSiLU.apply(x)


class DropPath(nn.Module):
    """Stochastic Depth per sample (commonly used in ConvNeXt, ViT, and DiT).

    During training, drops entire residual paths per batch item with probability `drop_prob`
    and scales surviving paths by `1 / (1 - drop_prob)`.
    During evaluation (or when drop_prob == 0), acts as identity.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Return x unchanged if drop_prob == 0.0 or not self.training.
        # Otherwise sample a Bernoulli mask of shape (B, 1, 1, ...) matching x.ndim,
        # scale by 1 / (1 - drop_prob), and multiply with x.
        raise NotImplementedError("Implement DropPath.forward")
