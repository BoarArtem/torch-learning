"""Reference solution 1.3: Forward and backward hooks for model introspection."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self

import torch
from torch import nn


class FeatureExtractor:
    """Context manager that captures forward activations from named submodules."""

    def __init__(self, model: nn.Module, layer_names: Iterable[str]) -> None:
        self.model = model
        self.layer_names = list(layer_names)
        self.features: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> Self:
        modules = dict(self.model.named_modules())
        self.features.clear()
        for name in self.layer_names:
            if name not in modules:
                self._cleanup()
                raise KeyError(f"Layer '{name}' not found in model")

            def _make_hook(layer_name: str):
                def _hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor):
                    self.features[layer_name] = out.detach()

                return _hook

            handle = modules[name].register_forward_hook(_make_hook(name))
            self._handles.append(handle)
        return self

    def _cleanup(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._cleanup()


class GradientNormMonitor:
    """Context manager that records L2 gradient norms for named trainable parameters."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.grad_norms: dict[str, float] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> Self:
        self.grad_norms.clear()
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            def _make_hook(param_name: str):
                def _hook(grad: torch.Tensor) -> None:
                    self.grad_norms[param_name] = float(grad.detach().norm(2).item())

                return _hook

            self._handles.append(param.register_hook(_make_hook(name)))
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
