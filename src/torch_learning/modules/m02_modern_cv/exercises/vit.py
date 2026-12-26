"""Exercise 2.2: Vision Transformer (ViT) from scratch with optional SDPA and attention export."""

from __future__ import annotations

import torch
from torch import nn

# Hints:
# - Use `torch.nn.functional as F` for `F.scaled_dot_product_attention`.
# - You can import `DropPath` from `torch_learning.modules.m01_internals.solutions.custom_autograd`
#   (or from `...exercises.custom_autograd` once you complete Module 01).


class PatchEmbedding(nn.Module):
    """Split image (B, C, H, W) into non-overlapping patch tokens (B, num_patches, embed_dim)."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        # TODO: Create Conv2d projection with kernel_size=patch_size and stride=patch_size.
        raise NotImplementedError("Implement PatchEmbedding.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Project (B, C, H, W) -> (B, embed_dim, H', W') -> (B, num_patches, embed_dim).
        raise NotImplementedError("Implement PatchEmbedding.forward")


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention supporting both manual attention and PyTorch SDPA."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.use_sdpa = use_sdpa
        # TODO: Create fused qkv Linear(embed_dim, 3 * embed_dim), dropout layers, and proj Linear.
        raise NotImplementedError("Implement MultiHeadSelfAttention.__init__")

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # TODO: Compute Q, K, V of shape (B, num_heads, N, head_dim).
        # If use_sdpa and not return_attn: use F.scaled_dot_product_attention.
        # Otherwise compute scaled dot-product attention manually so attn_weights (B, H, N, N)
        # can be returned when return_attn=True.
        raise NotImplementedError("Implement MultiHeadSelfAttention.forward")


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Vision Transformer encoder block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        # TODO: Build norm1, attn, drop_path1, norm2, MLP
        # (Linear -> GELU -> Dropout -> Linear -> Dropout), and drop_path2.
        raise NotImplementedError("Implement TransformerEncoderBlock.__init__")

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # TODO: Pre-LN attention residual + Pre-LN MLP residual.
        # If return_attn=True, return (out, attn_weights).
        raise NotImplementedError("Implement TransformerEncoderBlock.forward")


class MiniViT(nn.Module):
    """Compact Vision Transformer for CIFAR-10 / small image classification."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        # TODO: Initialize PatchEmbedding, learnable cls_token (1, 1, D),
        # learnable pos_embed (1, num_patches + 1, D), pos_drop, ModuleList of
        # TransformerEncoderBlock, final LayerNorm, and linear head.
        raise NotImplementedError("Implement MiniViT.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Embed patches, prepend cls_token, add pos_embed, run blocks,
        # normalize cls token output, and project to num_classes.
        raise NotImplementedError("Implement MiniViT.forward")

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run forward pass and return (logits, list_of_attention_maps_per_block)."""
        # TODO: Same as forward, collecting attention maps (B, H, N+1, N+1) from each block.
        raise NotImplementedError("Implement MiniViT.forward_with_attention")
