"""Reference solution 2.1: ConvNeXt building blocks."""

from __future__ import annotations

import torch
from torch import nn

from torch_learning.modules.m01_internals.solutions.custom_autograd import DropPath


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm operating on 4D NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return normalized * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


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
        hidden_dim = int(dim * mlp_ratio)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim))
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        return residual + self.drop_path(x)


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
        if len(dims) != len(depths):
            raise ValueError("dims and depths must have the same length")

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=2, stride=2),
            LayerNorm2d(dims[0]),
        )
        self.downsample_layers.append(stem)

        for i in range(len(dims) - 1):
            downsample = nn.Sequential(
                LayerNorm2d(dims[i]),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample)

        total_blocks = sum(depths)
        dp_rates = torch.linspace(0, drop_path_rate, total_blocks).tolist()
        cursor = 0

        self.stages = nn.ModuleList()
        for dim, depth in zip(dims, depths, strict=True):
            blocks = [ConvNeXtBlock(dim=dim, drop_path=dp_rates[cursor + j]) for j in range(depth)]
            cursor += depth
            self.stages.append(nn.Sequential(*blocks))

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for downsample, stage in zip(self.downsample_layers, self.stages, strict=True):
            x = downsample(x)
            x = stage(x)
        x = x.mean(dim=(-2, -1))  # Global average pooling
        x = self.norm(x)
        return self.head(x)
