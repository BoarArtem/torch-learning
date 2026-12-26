PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: help setup progress test test-utils test-m01 test-m02 test-solutions train-m02-smoke lint format check strip-notebooks lab clean

help:
	@echo "Available commands:"
	@echo "  make setup            - Create .venv and install package with dev & notebook extras"
	@echo "  make progress         - Show live progress dashboard and next recommended exercise"
	@echo "  make test             - Run pytest against your exercises/"
	@echo "  make test-utils       - Run pytest for shared utils"
	@echo "  make test-m01         - Run pytest for Module 01 (exercises)"
	@echo "  make test-m02         - Run pytest for Module 02 (exercises)"
	@echo "  make test-solutions   - Run full pytest suite against reference solutions/"
	@echo "  make train-m02-smoke  - Run fast synthetic end-to-end training for ConvNeXt & ViT"
	@echo "  make lint             - Run ruff linter and format check"
	@echo "  make format           - Format code with ruff"
	@echo "  make check            - Run lint + format check + reference solution tests"
	@echo "  make strip-notebooks  - Strip outputs from all .ipynb files before commit"
	@echo "  make lab              - Launch JupyterLab inside .venv"
	@echo "  make clean            - Remove caches and temporary artifacts"

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev,notebooks]"
	$(BIN)/python -m ipykernel install --user --name torch-learning --display-name "Python (torch-learning)"

progress:
	$(BIN)/python scripts/progress.py

test:
	$(BIN)/pytest

test-utils:
	$(BIN)/pytest tests/test_utils.py -v

test-m01:
	$(BIN)/pytest tests/test_m01_internals.py -v

test-m02:
	$(BIN)/pytest tests/test_m02_modern_cv.py -v

test-solutions:
	TEST_SOLUTIONS=1 $(BIN)/pytest -v

train-m02-smoke:
	$(BIN)/python scripts/train_m02.py --model convnext --dataset synthetic --epochs 2 --use-solutions
	$(BIN)/python scripts/train_m02.py --model vit --dataset synthetic --aug cutmix --epochs 2 --use-solutions

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

check: lint test-solutions

strip-notebooks:
	find src -name "*.ipynb" -exec $(BIN)/nbstripout {} +

lab:
	$(BIN)/jupyter lab

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
