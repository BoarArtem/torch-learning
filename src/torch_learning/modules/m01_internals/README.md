# Модуль 01 — PyTorch Internals & Custom Ops

[← Главная](../../../../README.md) | [Следующий: Модуль 02 →](../m02_modern_cv/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

Этот модуль закладывает инженерный фундамент, который переиспользуется во всех следующих темах CV и генерации: память и `strides`, кастомный `autograd.Function`, диагностика сетей через `hooks` и чистый device-агностичный цикл обучения.

---

## Карта файлов модуля

| Файл | Что реализуешь | Точечный тест |
| :--- | :--- | :--- |
| [exercises/tensor_ops.py](exercises/tensor_ops.py) | `extract_patches_unfold`, `to_channels_last_and_verify`, `batched_cosine_similarity` | `pytest tests/test_m01_internals.py -k "unfold or channels_last or cosine"` |
| [exercises/custom_autograd.py](exercises/custom_autograd.py) | `CustomSiLU` (`autograd.Function`), `DropPath` | `pytest tests/test_m01_internals.py -k "silu or drop_path"` |
| [exercises/hooks.py](exercises/hooks.py) | `FeatureExtractor`, `GradientNormMonitor` | `pytest tests/test_m01_internals.py -k "extractor or monitor"` |
| [exercises/trainer.py](exercises/trainer.py) | `CosineWarmupScheduler`, `Trainer` | `pytest tests/test_m01_internals.py -k "scheduler or trainer"` |
| [notebooks/01_internals_and_hooks.ipynb](notebooks/01_internals_and_hooks.ipynb) | Визуализация strides, LR-кривой и норм градиентов | `make lab` |

> Все тесты модуля сразу: `make test-m01` · Эталоны для сверки: [solutions/](solutions/)

---

## Частые ошибки (Gotchas)

1. **`view` после `permute` падает с `RuntimeError`**: `unfold` и `permute` возвращают несмежный (non-contiguous) view. Перед `.view(...)` вызови `.contiguous()` (или используй `.reshape(...)`).
2. **`gradcheck` на `float32` / MPS**: численная проверка градиентов требует `torch.float64` на CPU — иначе погрешность конечных разностей превышает допуск.
3. **Замыкания в цикле при регистрации хуков**: в Python `lambda` внутри `for name in ...` захватывает *ссылку* на переменную `name`, а не её значение на итерации. Используй фабричную функцию `_make_hook(layer_name)` или аргумент по умолчанию `layer_name=name`.
4. **Утечка памяти от хуков**: если не вызвать `handle.remove()` в `__exit__`, хук будет держать в памяти ссылки на граф/тензоры при каждом следующем прогоне модели.
5. **Gradient accumulation на последнем батче**: если число батчей не кратно `grad_accum_steps`, не забудь сделать `optimizer.step()` на последнем шаге эпохи (`step == num_batches`).

---

## Вопросы для самопроверки

<details>
<summary>1. Почему <code>x.contiguous(memory_format=torch.channels_last)</code> не меняет <code>x.shape</code>?</summary>

`channels_last` меняет только **порядок расположения байтов в памяти** (т.е. `x.stride()`), оставляя логическую форму `(B, C, H, W)` прежней. Благодаря этому весь код, ожидающий `NCHW`, продолжает работать без изменений, но свёртки быстрее читают каналы одного пикселя подряд.
</details>

<details>
<summary>2. Зачем в <code>DropPath</code> делить выжившие пути на <code>1 - drop_prob</code> во время обучения?</summary>

Это inverted dropout scaling: математическое ожидание выхода $\mathbb{E}[y] = (1 - p) \cdot \frac{x}{1 - p} + p \cdot 0 = x$ остаётся неизменным, поэтому на этапе `eval()` слой может просто возвращать `x` без дополнительного масштабирования.
</details>

<details>
<summary>3. Почему <code>optimizer.zero_grad(set_to_none=True)</code> предпочтительнее <code>zero_grad()</code>?</summary>

Вместо перезаписи всех буферов градиентов нулями (лишняя запись в память) PyTorch выставляет `.grad = None`, что экономит память и немного ускоряет шаг обучения.
</details>
