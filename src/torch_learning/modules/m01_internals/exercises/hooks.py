"""Exercise 1.3: Forward and backward hooks for model introspection."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self

import torch
from torch import nn


class FeatureExtractor:
    """Context manager that captures forward activations from named submodules.

    Example:
        with FeatureExtractor(model, ["layer1", "layer2"]) as extractor:
            _ = model(x)
            feats = extractor.features  # {"layer1": Tensor, "layer2": Tensor}
    """

    def __init__(self, model: nn.Module, layer_names: Iterable[str]) -> None:
        self.model = model
        self.layer_names = list(layer_names)
        self.features: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> Self:
        # TODO: Look up modules by name via dict(self.model.named_modules()).
        # Raise KeyError if a requested layer name does not exist.
        # Register a forward hook on each requested module that stores output.detach()
        # into self.features[name], and save the RemovableHandle in self._handles.
        raise NotImplementedError("Implement FeatureExtractor.__enter__")

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        # TODO: Remove all registered hooks and clear self._handles.
        raise NotImplementedError("Implement FeatureExtractor.__exit__")


class GradientNormMonitor:
    """Context manager that records L2 gradient norms for named trainable parameters."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.grad_norms: dict[str, float] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> Self:
        # TODO: Iterate over self.model.named_parameters() where param.requires_grad is True.
        # Register a tensor hook (param.register_hook) that records float(grad.detach().norm(2))
        # into self.grad_norms[name], and store each handle in self._handles.
        raise NotImplementedError("Implement GradientNormMonitor.__enter__")

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        # TODO: Remove all registered hooks and clear self._handles.
        raise NotImplementedError("Implement GradientNormMonitor.__exit__")
