"""Reference solution 1.4: Cosine warmup scheduler and device-agnostic Trainer."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from torch_learning.utils.device import autocast_context, to_device


class CosineWarmupScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0 or total_steps <= warmup_steps:
            raise ValueError("Require 0 <= warmup_steps < total_steps")
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch
        if self.warmup_steps > 0 and step < self.warmup_steps:
            factor = (step + 1) / self.warmup_steps
        else:
            decay_steps = max(self.total_steps - self.warmup_steps, 1)
            progress = min(max((step - self.warmup_steps) / decay_steps, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            factor = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        return [base_lr * factor for base_lr in self.base_lrs]


@dataclass
class TrainerConfig:
    """Configuration for the minimal device-agnostic Trainer."""

    device: torch.device = torch.device("cpu")
    use_amp: bool = False
    grad_accum_steps: int = 1
    max_grad_norm: float | None = 1.0


class Trainer:
    """Minimal production-style training loop supporting AMP, grad accumulation, and clipping."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        config: TrainerConfig | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> None:
        self.config = config or TrainerConfig()
        self.model = model.to(self.config.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scheduler = scheduler

    def train_epoch(self, dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]]) -> float:
        """Run one training epoch and return the average unscaled batch loss."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        num_batches = len(dataloader)
        accum = max(self.config.grad_accum_steps, 1)

        for step, (inputs, targets) in enumerate(dataloader, start=1):
            inputs, targets = to_device((inputs, targets), self.config.device)

            with autocast_context(self.config.device, enabled=self.config.use_amp):
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)

            total_loss += float(loss.detach().item())
            (loss / accum).backward()

            if step % accum == 0 or step == num_batches:
                if self.config.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(
        self, dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    ) -> dict[str, float]:
        """Evaluate model on a classification dataloader, returning avg loss and accuracy."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for inputs, targets in dataloader:
            inputs, targets = to_device((inputs, targets), self.config.device)
            with autocast_context(self.config.device, enabled=self.config.use_amp):
                logits = self.model(inputs)
                loss = self.loss_fn(logits, targets)

            batch_size = targets.shape[0]
            total_loss += float(loss.detach().item()) * batch_size
            preds = logits.argmax(dim=-1)
            correct += int((preds == targets).sum().item())
            total_samples += batch_size

        denom = max(total_samples, 1)
        return {
            "loss": total_loss / denom,
            "accuracy": correct / denom,
        }
