"""Exercise 2.1: ConvNeXt building blocks (LayerNorm2d, ConvNeXtBlock, MiniConvNeXt)."""

from __future__ import annotations

import torch
from torch import nn


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm operating on 4D NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Normalize across the channel dimension (dim=1) per spatial position,
        # then apply learnable scale (weight) and shift (bias).
        raise NotImplementedError("Implement LayerNorm2d.forward")


class ConvNeXtBlock(nn.Module):
    """ConvNeXt block: 7x7 DWConv -> LayerNorm -> 4x MLP (GELU) -> LayerScale -> Residual."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        layer_scale_init_value: float = 1e-6,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        # TODO: Initialize:
        # - dwconv: Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        # - norm: nn.LayerNorm(dim, eps=1e-6)
        # - pwconv1: nn.Linear(dim, int(dim * mlp_ratio))
        # - act: nn.GELU()
        # - pwconv2: nn.Linear(int(dim * mlp_ratio), dim)
        # - gamma: nn.Parameter(layer_scale_init_value * torch.ones(dim)) if > 0 else None
        # - drop_path: DropPath(drop_path) (can reuse from m01_internals.solutions.custom_autograd)
        raise NotImplementedError("Implement ConvNeXtBlock.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Apply dwconv, permute NCHW -> NHWC, norm, pwconv1, act, pwconv2,
        # optional LayerScale gamma, permute NHWC -> NCHW, drop_path, and residual add.
        raise NotImplementedError("Implement ConvNeXtBlock.forward")


class MiniConvNeXt(nn.Module):
    """Compact ConvNeXt image classifier for small datasets (e.g. CIFAR-10, 32x32)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        dims: tuple[int, ...] = (32, 64, 128),
        depths: tuple[int, ...] = (2, 2, 2),
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        # TODO: Build patchify stem (e.g. Conv2d(in_channels, dims[0], kernel_size=2, stride=2)
        # + LayerNorm2d), stages with downsampling layers between stages, global average pool,
        # final LayerNorm, and linear classification head.
        raise NotImplementedError("Implement MiniConvNeXt.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Run stem, stages, global average pooling over (H, W), norm, and head.
        raise NotImplementedError("Implement MiniConvNeXt.forward")
