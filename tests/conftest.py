"""Shared pytest fixtures and dynamic exercises/solutions loader."""

from __future__ import annotations

import importlib
import os
from types import ModuleType

import pytest

from torch_learning.utils.seed import seed_everything


def load_target(module_name: str, submodule_name: str) -> ModuleType:
    """Import either `exercises` (default) or `solutions` (when TEST_SOLUTIONS=1)."""
    use_solutions = os.getenv("TEST_SOLUTIONS", "0").strip().lower() in {"1", "true", "yes"}
    branch = "solutions" if use_solutions else "exercises"
    full_path = f"torch_learning.modules.{module_name}.{branch}.{submodule_name}"
    return importlib.import_module(full_path)


@pytest.fixture(autouse=True)
def _deterministic_seed() -> None:
    """Ensure deterministic RNG state before every test."""
    seed_everything(42)
