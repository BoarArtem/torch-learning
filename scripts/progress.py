"""Live progress dashboard for torch-learning exercises (`make progress`)."""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field

import pytest

ACTIVE_MODULES: list[tuple[str, str, str]] = [
    ("m01", "PyTorch Internals & Custom Ops", "tests/test_m01_internals.py"),
    ("m02", "Modern CNNs & Vision Transformers", "tests/test_m02_modern_cv.py"),
]

PLANNED_MODULES: list[tuple[str, str]] = [
    ("m03", "Dense Prediction: Segmentation & Detection"),
    ("m04", "Self-Supervised & Representation Learning"),
    ("m05", "Generative Foundations: VAE & VQ-VAE"),
    ("m06", "Diffusion Models (DDPM, DDIM & CFG)"),
    ("m07", "Flow Matching, DiT & Performance Engineering"),
]


@dataclass
class ModuleStats:
    passed: int = 0
    todo: int = 0
    failed: int = 0
    first_incomplete: str | None = None
    outcomes: list[tuple[str, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.passed + self.todo + self.failed


class _ResultCollector:
    def __init__(self) -> None:
        self.stats = ModuleStats()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when != "call":
            return
        test_name = report.nodeid.split("::")[-1]
        if report.passed:
            self.stats.passed += 1
            self.stats.outcomes.append((test_name, "PASS"))
            return

        longrepr_str = str(report.longrepr)
        if "NotImplementedError" in longrepr_str:
            self.stats.todo += 1
            self.stats.outcomes.append((test_name, "TODO"))
        else:
            self.stats.failed += 1
            self.stats.outcomes.append((test_name, "FAIL"))

        if self.stats.first_incomplete is None:
            self.stats.first_incomplete = test_name


def _progress_bar(done: int, total: int, width: int = 20) -> str:
    if total == 0:
        return "[" + "-" * width + "]"
    filled = int(round(width * done / total))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def main() -> None:
    print("\n=== torch-learning Progress Dashboard ===\n")
    next_cmd: str | None = None

    for code, title, test_path in ACTIVE_MODULES:
        collector = _ResultCollector()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pytest.main([test_path, "-q", "--tb=short", "--no-header"], plugins=[collector])

        s = collector.stats
        bar = _progress_bar(s.passed, s.total)
        status = f"{s.passed}/{s.total} passed | {s.todo} TODO" + (
            f" | {s.failed} FAIL" if s.failed else ""
        )
        print(f"  [{code}] {title}")
        print(f"        {bar}  {status}")

        if next_cmd is None and s.first_incomplete is not None:
            next_cmd = f".venv/bin/pytest {test_path} -k {s.first_incomplete} -v"

    print("\nPlanned roadmap modules:")
    for code, title in PLANNED_MODULES:
        print(f"  [{code}] {title}  (README & roadmap ready)")

    print()
    if next_cmd is not None:
        print("Next recommended step:")
        print(f"  {next_cmd}")
    else:
        print("All active exercises are solved! Ready to build Module 03.")
    print()


if __name__ == "__main__":
    main()
