"""Tests for Module 02: Modern CNNs & Vision Transformers."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.conftest import load_target


def test_layernorm2d_matches_nn_layernorm() -> None:
    mod = load_target("m02_modern_cv", "convnext")
    x = torch.randn(2, 16, 8, 8)
    ln2d = mod.LayerNorm2d(16, eps=1e-6)
    ln_ref = nn.LayerNorm(16, eps=1e-6)

    y = ln2d(x)
    y_ref = ln_ref(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    assert y.shape == x.shape
    assert torch.allclose(y, y_ref, atol=1e-5)


def test_convnext_block_shape_and_grad() -> None:
    mod = load_target("m02_modern_cv", "convnext")
    block = mod.ConvNeXtBlock(dim=24, drop_path=0.1)
    x = torch.randn(2, 24, 16, 16, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_mini_convnext_forward_and_backward() -> None:
    mod = load_target("m02_modern_cv", "convnext")
    model = mod.MiniConvNeXt(in_channels=3, num_classes=10, dims=(16, 32, 64), depths=(1, 1, 1))
    x = torch.randn(4, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (4, 10)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_patch_embedding_shape() -> None:
    mod = load_target("m02_modern_cv", "vit")
    pe = mod.PatchEmbedding(img_size=32, patch_size=4, in_channels=3, embed_dim=64)
    x = torch.randn(2, 3, 32, 32)
    tokens = pe(x)
    assert pe.num_patches == 64
    assert tokens.shape == (2, 64, 64)


def test_mhsa_sdpa_matches_manual_and_returns_attn() -> None:
    mod = load_target("m02_modern_cv", "vit")
    mhsa = mod.MultiHeadSelfAttention(embed_dim=64, num_heads=4, use_sdpa=True).eval()
    x = torch.randn(2, 17, 64)

    out_sdpa = mhsa(x, return_attn=False)
    out_manual, attn = mhsa(x, return_attn=True)

    assert out_sdpa.shape == (2, 17, 64)
    assert attn.shape == (2, 4, 17, 17)
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 4, 17), atol=1e-5)


def test_mini_vit_forward_and_attention_maps() -> None:
    mod = load_target("m02_modern_cv", "vit")
    vit = mod.MiniViT(
        img_size=32,
        patch_size=4,
        num_classes=10,
        embed_dim=64,
        depth=3,
        num_heads=4,
        drop_path_rate=0.1,
    ).eval()
    x = torch.randn(2, 3, 32, 32)

    logits = vit(x)
    logits_attn, attn_maps = vit.forward_with_attention(x)
    assert logits.shape == (2, 10)
    assert torch.allclose(logits, logits_attn, atol=1e-5)
    assert len(attn_maps) == 3
    assert attn_maps[0].shape == (2, 4, 65, 65)


def test_mixup_batch_properties() -> None:
    mod = load_target("m02_modern_cv", "augmentations")
    imgs = torch.rand(8, 3, 16, 16)
    targets = torch.randint(0, 10, (8,))
    mixed, soft_y, lam = mod.mixup_batch(imgs, targets, num_classes=10, alpha=0.4)

    assert mixed.shape == imgs.shape
    assert soft_y.shape == (8, 10)
    assert 0.0 <= lam <= 1.0
    assert torch.allclose(soft_y.sum(dim=-1), torch.ones(8), atol=1e-5)


def test_cutmix_batch_properties() -> None:
    mod = load_target("m02_modern_cv", "augmentations")
    imgs = torch.rand(8, 3, 16, 16)
    targets = torch.randint(0, 10, (8,))
    mixed, soft_y, lam = mod.cutmix_batch(imgs, targets, num_classes=10, alpha=1.0)

    assert mixed.shape == imgs.shape
    assert soft_y.shape == (8, 10)
    assert 0.0 <= lam <= 1.0
    assert torch.allclose(soft_y.sum(dim=-1), torch.ones(8), atol=1e-5)


def test_soft_target_cross_entropy_matches_standard_ce() -> None:
    mod = load_target("m02_modern_cv", "augmentations")
    logits = torch.randn(6, 5)
    targets = torch.randint(0, 5, (6,))
    one_hot = F.one_hot(targets, num_classes=5).float()

    loss_fn = mod.SoftTargetCrossEntropy()
    assert loss_fn(logits, one_hot).item() == pytest.approx(
        F.cross_entropy(logits, targets).item(), rel=1e-5
    )
