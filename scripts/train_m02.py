"""End-to-end training script for Module 02 (MiniConvNeXt & MiniViT) using Module 01 Trainer."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from torch_learning.utils import (
    autocast_context,
    benchmark_forward,
    count_parameters,
    get_device,
    save_checkpoint,
    seed_everything,
    to_device,
)


def _load_components(use_solutions: bool):
    branch = "solutions" if use_solutions else "exercises"
    if branch == "solutions":
        from torch_learning.modules.m01_internals.solutions.trainer import (
            CosineWarmupScheduler,
            Trainer,
            TrainerConfig,
        )
        from torch_learning.modules.m02_modern_cv.solutions.augmentations import (
            SoftTargetCrossEntropy,
            cutmix_batch,
            mixup_batch,
        )
        from torch_learning.modules.m02_modern_cv.solutions.convnext import MiniConvNeXt
        from torch_learning.modules.m02_modern_cv.solutions.vit import MiniViT
    else:
        from torch_learning.modules.m01_internals.exercises.trainer import (
            CosineWarmupScheduler,
            Trainer,
            TrainerConfig,
        )
        from torch_learning.modules.m02_modern_cv.exercises.augmentations import (
            SoftTargetCrossEntropy,
            cutmix_batch,
            mixup_batch,
        )
        from torch_learning.modules.m02_modern_cv.exercises.convnext import MiniConvNeXt
        from torch_learning.modules.m02_modern_cv.exercises.vit import MiniViT

    return {
        "CosineWarmupScheduler": CosineWarmupScheduler,
        "Trainer": Trainer,
        "TrainerConfig": TrainerConfig,
        "MiniConvNeXt": MiniConvNeXt,
        "MiniViT": MiniViT,
        "mixup_batch": mixup_batch,
        "cutmix_batch": cutmix_batch,
        "SoftTargetCrossEntropy": SoftTargetCrossEntropy,
    }


def _build_dataloaders(
    dataset: str,
    batch_size: int,
    num_classes: int = 10,
) -> tuple[
    DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]]
]:
    if dataset == "synthetic":
        # Fast, offline-friendly synthetic 32x32 classification dataset with learnable class signal
        num_train, num_val = 128, 64
        train_y = torch.randint(0, num_classes, (num_train,))
        val_y = torch.randint(0, num_classes, (num_val,))
        class_means = torch.linspace(-1.0, 1.0, num_classes)
        train_x = torch.randn(num_train, 3, 32, 32) * 0.5 + class_means[train_y].view(-1, 1, 1, 1)
        val_x = torch.randn(num_val, 3, 32, 32) * 0.5 + class_means[val_y].view(-1, 1, 1, 1)
        train_ds = TensorDataset(train_x, train_y)
        val_ds = TensorDataset(val_x, val_y)
    elif dataset == "cifar10":
        from torchvision import datasets, transforms

        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        val_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        train_ds = datasets.CIFAR10(root="data", train=True, download=True, transform=train_tf)
        val_ds = datasets.CIFAR10(root="data", train=False, download=True, transform=val_tf)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def _train_epoch_with_aug(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    use_amp: bool,
    aug_fn,
    soft_ce: nn.Module,
    num_classes: int,
) -> float:
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = to_device((inputs, targets), device)
        mixed_x, soft_y, _ = aug_fn(inputs, targets, num_classes=num_classes)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, enabled=use_amp):
            logits = model(mixed_x)
            loss = soft_ce(logits, soft_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().item())
    return total_loss / max(len(loader), 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MiniConvNeXt or MiniViT (Module 02).")
    parser.add_argument("--model", choices=["convnext", "vit"], default="convnext")
    parser.add_argument("--dataset", choices=["synthetic", "cifar10"], default="synthetic")
    parser.add_argument("--aug", choices=["none", "mixup", "cutmix"], default="none")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/mps/cuda)")
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-solutions",
        action="store_true",
        help="Use reference solutions/ instead of exercises/",
    )
    parser.add_argument("--save-ckpt", type=Path, default=None, help="Optional checkpoint path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    comps = _load_components(use_solutions=args.use_solutions)

    num_classes = 10
    train_loader, val_loader = _build_dataloaders(args.dataset, args.batch_size, num_classes)

    if args.model == "convnext":
        model: nn.Module = comps["MiniConvNeXt"](num_classes=num_classes)
    else:
        model = comps["MiniViT"](num_classes=num_classes)
    model = model.to(device)

    sample = torch.randn(args.batch_size, 3, 32, 32, device=device)
    latency_ms = benchmark_forward(model, sample, warmup=2, iters=5)
    print(f"Model: {args.model} | Device: {device} | Params: {count_parameters(model)}")
    print(f"Forward latency (batch={args.batch_size}): {latency_ms:.2f} ms")

    total_steps = max(args.epochs * len(train_loader), 2)
    warmup_steps = max(total_steps // 10, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = comps["CosineWarmupScheduler"](
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=0.05
    )

    cfg = comps["TrainerConfig"](device=device, use_amp=args.amp, max_grad_norm=1.0)
    trainer = comps["Trainer"](model, optimizer, F.cross_entropy, config=cfg, scheduler=scheduler)
    soft_ce = comps["SoftTargetCrossEntropy"]()

    for epoch in range(1, args.epochs + 1):
        if args.aug == "none":
            train_loss = trainer.train_epoch(train_loader)
        else:
            aug_fn = comps["mixup_batch"] if args.aug == "mixup" else comps["cutmix_batch"]
            train_loss = _train_epoch_with_aug(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                args.amp,
                aug_fn,
                soft_ce,
                num_classes,
            )
        val_metrics = trainer.evaluate(val_loader)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.2%}"
        )

    if args.save_ckpt is not None:
        saved = save_checkpoint(args.save_ckpt, model, optimizer, scheduler, epoch=args.epochs)
        print(f"Saved checkpoint to {saved}")


if __name__ == "__main__":
    main()
