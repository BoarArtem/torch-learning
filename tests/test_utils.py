"""Tests for shared torch_learning.utils helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from torch_learning.utils.checkpoint import load_checkpoint, save_checkpoint
from torch_learning.utils.device import autocast_context, get_device, to_device
from torch_learning.utils.model_info import benchmark_forward, count_parameters, sync_device
from torch_learning.utils.seed import seed_everything
from torch_learning.utils.viz import make_image_grid


def test_get_device_explicit_cpu() -> None:
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_auto_returns_valid_device() -> None:
    dev = get_device()
    assert dev.type in {"cuda", "mps", "cpu"}


def test_autocast_context_disabled_and_enabled_cpu() -> None:
    x = torch.randn(4, 4)
    with autocast_context(torch.device("cpu"), enabled=False):
        y = x @ x
    assert y.dtype == torch.float32

    with autocast_context(torch.device("cpu"), enabled=True):
        z = x @ x
    assert z.shape == (4, 4)


def test_to_device_nested_containers() -> None:
    cpu = torch.device("cpu")
    payload = {
        "x": torch.zeros(2),
        "nested": [torch.ones(1), (torch.tensor([3.0]), "meta")],
    }
    moved = to_device(payload, cpu)
    assert moved["x"].device == cpu
    assert moved["nested"][0].device == cpu
    assert moved["nested"][1][0].device == cpu
    assert moved["nested"][1][1] == "meta"


def test_seed_everything_reproducibility() -> None:
    seed_everything(123)
    a = torch.randn(5)
    seed_everything(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)

    x = torch.randn(3, 4)
    model(x).sum().backward()
    opt.step()
    sched.step()

    ckpt_path = tmp_path / "nested" / "model.pt"
    save_checkpoint(ckpt_path, model, opt, sched, epoch=3, metrics={"val_loss": 0.42})

    model_new = nn.Linear(4, 2)
    opt_new = torch.optim.AdamW(model_new.parameters(), lr=1e-3)
    sched_new = torch.optim.lr_scheduler.StepLR(opt_new, step_size=1)

    meta = load_checkpoint(ckpt_path, model_new, opt_new, sched_new)
    assert meta["epoch"] == 3
    assert meta["metrics"]["val_loss"] == 0.42
    for p1, p2 in zip(model.parameters(), model_new.parameters(), strict=True):
        assert torch.allclose(p1, p2)


def test_make_image_grid_shape() -> None:
    imgs = torch.rand(8, 3, 16, 16)
    grid = make_image_grid(imgs, nrow=4, padding=2)
    assert grid.ndim == 3
    assert grid.shape[0] == 3


def test_count_parameters_and_benchmark_forward() -> None:
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    model[2].bias.requires_grad_(False)

    summary = count_parameters(model)
    assert summary.total == (8 * 16 + 16) + (16 * 4 + 4)
    assert summary.trainable == summary.total - 4
    assert "total=" in str(summary)

    x = torch.randn(4, 8)
    sync_device(x.device)
    ms = benchmark_forward(model, x, warmup=1, iters=3)
    assert ms >= 0.0
