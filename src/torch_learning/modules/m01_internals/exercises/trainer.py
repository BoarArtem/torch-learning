"""Exercise 1.4: Cosine warmup scheduler and device-agnostic Trainer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

# Hint: reuse `from torch_learning.utils.device import autocast_context, to_device`
# inside Trainer.train_epoch and Trainer.evaluate.


class CosineWarmupScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr.

    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of linear warmup steps (>= 0).
        total_steps: Total number of training steps (> warmup_steps).
        min_lr_ratio: Final LR as a fraction of base LR (default 0.0).
    """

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
        # TODO: Compute LR factor based on self.last_epoch:
        # - During warmup (step < warmup_steps): linear ramp (step + 1) / warmup_steps
        #   (or step / warmup_steps — note: at step == warmup_steps factor should be 1.0).
        #   Use: if warmup_steps > 0 and step < warmup_steps: factor = (step + 1) / warmup_steps
        # - After warmup: cosine decay from 1.0 to min_lr_ratio over (total_steps - warmup_steps).
        # Clamp progress to [0.0, 1.0].
        raise NotImplementedError("Implement CosineWarmupScheduler.get_lr")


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
        # TODO:
        # 1. Set model.train() and zero_grad(set_to_none=True).
        # 2. Loop over batches, move (x, y) to self.config.device via to_device().
        # 3. Compute logits and loss inside autocast_context(device, enabled=use_amp).
        # 4. Divide loss by grad_accum_steps and call .backward().
        # 5. Every grad_accum_steps (and on the final batch), clip grad norm if configured,
        #    step optimizer + optional scheduler, and call optimizer.zero_grad(set_to_none=True).
        # 6. Track and return average unscaled loss across all batches.
        raise NotImplementedError("Implement Trainer.train_epoch")

    @torch.no_grad()
    def evaluate(
        self, dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    ) -> dict[str, float]:
        """Evaluate model on a classification dataloader, returning avg loss and accuracy."""
        # TODO: Set model.eval(), iterate over dataloader, compute loss and top-1 accuracy.
        # Return {"loss": avg_loss, "accuracy": accuracy}.
        raise NotImplementedError("Implement Trainer.evaluate")
