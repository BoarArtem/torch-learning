"""Tests for Module 01: PyTorch Internals & Custom Ops."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tests.conftest import load_target


def test_extract_patches_unfold_non_overlapping() -> None:
    mod = load_target("m01_internals", "tensor_ops")
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    patches = mod.extract_patches_unfold(x, patch_size=4)
    assert patches.shape == (2, 4, 3, 4, 4)
    # Top-left patch must match x[:, :, 0:4, 0:4]
    assert torch.equal(patches[:, 0], x[:, :, 0:4, 0:4])
    # Bottom-right patch must match x[:, :, 4:8, 4:8]
    assert torch.equal(patches[:, 3], x[:, :, 4:8, 4:8])


def test_extract_patches_unfold_overlapping_stride() -> None:
    mod = load_target("m01_internals", "tensor_ops")
    x = torch.randn(1, 2, 6, 6)
    patches = mod.extract_patches_unfold(x, patch_size=4, stride=2)
    assert patches.shape == (1, 4, 2, 4, 4)


def test_to_channels_last_and_verify() -> None:
    mod = load_target("m01_internals", "tensor_ops")
    x = torch.randn(2, 3, 8, 8)
    x_cl, is_cl = mod.to_channels_last_and_verify(x)
    assert is_cl is True
    assert x_cl.is_contiguous(memory_format=torch.channels_last)
    assert torch.allclose(x, x_cl)

    with pytest.raises(ValueError):
        mod.to_channels_last_and_verify(torch.randn(2, 3, 8))


def test_batched_cosine_similarity() -> None:
    mod = load_target("m01_internals", "tensor_ops")
    a = torch.randn(2, 4, 8)
    b = torch.randn(2, 5, 8)
    sim = mod.batched_cosine_similarity(a, b)
    assert sim.shape == (2, 4, 5)
    assert sim.min() >= -1.0 - 1e-5
    assert sim.max() <= 1.0 + 1e-5

    self_sim = mod.batched_cosine_similarity(a, a)
    diag = torch.diagonal(self_sim, dim1=-2, dim2=-1)
    assert torch.allclose(diag, torch.ones_like(diag), atol=1e-5)


def test_custom_silu_forward_and_gradcheck() -> None:
    mod = load_target("m01_internals", "custom_autograd")
    x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    y = mod.custom_silu(x)
    assert torch.allclose(y, F.silu(x), atol=1e-6)
    assert torch.autograd.gradcheck(mod.custom_silu, (x,), eps=1e-6, atol=1e-4)


def test_drop_path_train_and_eval() -> None:
    mod = load_target("m01_internals", "custom_autograd")
    dp = mod.DropPath(drop_prob=0.5)
    x = torch.ones(1000, 4, 4)

    dp.train()
    y_train = dp(x)
    # Expected mean should stay close to 1.0 due to 1 / (1 - p) scaling
    assert abs(y_train.mean().item() - 1.0) < 0.1
    # Each sample is either all zeros or all 2.0
    sample_means = y_train.mean(dim=(1, 2))
    assert torch.all((sample_means == 0.0) | (sample_means == 2.0))

    dp.eval()
    y_eval = dp(x)
    assert torch.equal(y_eval, x)


def test_feature_extractor_captures_and_cleans_up() -> None:
    mod = load_target("m01_internals", "hooks")
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = torch.randn(3, 4)

    with mod.FeatureExtractor(model, ["0", "2"]) as extractor:
        out = model(x)
        assert set(extractor.features.keys()) == {"0", "2"}
        assert extractor.features["0"].shape == (3, 8)
        assert torch.allclose(extractor.features["2"], out)

    # Hooks must be removed after exiting context
    assert len(model[0]._forward_hooks) == 0
    assert len(model[2]._forward_hooks) == 0

    with pytest.raises(KeyError):
        with mod.FeatureExtractor(model, ["non_existent"]):
            pass


def test_gradient_norm_monitor_records_and_cleans_up() -> None:
    mod = load_target("m01_internals", "hooks")
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = torch.randn(3, 4)

    with mod.GradientNormMonitor(model) as monitor:
        loss = model(x).pow(2).mean()
        loss.backward()
        assert len(monitor.grad_norms) == 4
        assert all(v >= 0.0 for v in monitor.grad_norms.values())
        assert any(v > 0.0 for v in monitor.grad_norms.values())

    for param in model.parameters():
        assert not param._backward_hooks


def test_cosine_warmup_scheduler_curve() -> None:
    mod = load_target("m01_internals", "trainer")
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = mod.CosineWarmupScheduler(opt, warmup_steps=5, total_steps=25, min_lr_ratio=0.1)

    lrs = []
    for _ in range(26):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    assert pytest.approx(lrs[0], rel=1e-5) == 0.2
    assert pytest.approx(lrs[4], rel=1e-5) == 1.0
    assert lrs[5] == pytest.approx(1.0, rel=1e-5)
    assert lrs[15] < lrs[5]
    assert pytest.approx(lrs[-1], rel=1e-4) == 0.1


def test_trainer_train_epoch_and_evaluate() -> None:
    mod = load_target("m01_internals", "trainer")
    xs = torch.randn(32, 8)
    ys = (xs[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(xs, ys), batch_size=8, shuffle=False)

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = mod.CosineWarmupScheduler(opt, warmup_steps=2, total_steps=10)
    cfg = mod.TrainerConfig(device=torch.device("cpu"), grad_accum_steps=2, max_grad_norm=1.0)
    trainer = mod.Trainer(model, opt, F.cross_entropy, config=cfg, scheduler=sched)

    loss1 = trainer.train_epoch(loader)
    loss2 = trainer.train_epoch(loader)
    assert loss1 > 0.0
    assert loss2 <= loss1 + 0.2

    metrics = trainer.evaluate(loader)
    assert "loss" in metrics and "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
