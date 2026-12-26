# Рабочий процесс (`torch-learning`)

[← Назад на главную](../README.md) | [Шпаргалка](cheatsheet.md) | [Дневник обучения](notes.md)

## Цикл прохождения одного модуля

1. **Посмотри текущий прогресс**:
   ```bash
   make progress
   ```
   Скрипт покажет процент выполнения по каждому модулю и точную команду для следующего нерешённого упражнения.
2. **Прочитай теорию и Gotchas**: открой `README.md` нужного модуля (например, [m01_internals/README.md](../src/torch_learning/modules/m01_internals/README.md)).
3. **Решай `TODO` в `exercises/` по одному тесту (TDD)**:
   ```bash
   .venv/bin/pytest tests/test_m01_internals.py -k "custom_silu" -v
   ```
4. **Сверься с эталоном**: когда тесты позеленеют (или если застрял), сравни своё решение с `solutions/`. Проверить, что все эталонные решения работают, можно командой `make test-solutions`.
5. **Визуализируй и прогони реальный эксперимент**:
   - Открой ноутбук модуля в JupyterLab (`make lab`).
   - Для Модуля 02 прогони `scripts/train_m02.py` (сначала на `--dataset synthetic`, затем на `--dataset cifar10`).
6. **Закрепи знания**: ответь на вопросы для самопроверки в конце `README.md` модуля и добавь короткую запись в [docs/notes.md](notes.md).
7. **Зафиксируй прогресс в git**:
   ```bash
   make strip-notebooks
   make check
   git add -A && git commit -m "Complete module 01: PyTorch internals"
   ```

---

## Работа с устройствами: Apple Silicon (MPS), CUDA и CPU

Утилита `torch_learning.utils.device.get_device()` автоматически выбирает устройство в порядке `cuda` → `mps` → `cpu`.

- **Тесты**: `pytest` гоняется на `cpu` (быстрее на маленьких батчах и поддерживает `float64` для `torch.autograd.gradcheck`).
- **Обучение и замеры**: используй `get_device()`, `autocast_context(device)` и `sync_device(device)` (или `benchmark_forward`).
- **Fallback на CPU для редких MPS-операций**:
  ```bash
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/train_m02.py ...
  ```
- **Перенос в Google Colab / CUDA**: установи пакет командой `pip install -e .` — код автоматически переключится на `cuda` и `bfloat16`/`float16`.
