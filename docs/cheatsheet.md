# Шпаргалка по PyTorch (CV & Generative)

[← Назад на главную](../README.md) | [Рабочий процесс](workflow.md) | [Дневник обучения](notes.md)

Компактный справочник по идиомам PyTorch, которые постоянно используются в Computer Vision и генеративных моделях, с прямыми ссылками на модули этого репозитория.

---

## 1. Формы тензоров и память (Модуль 01)

| Контекст | Стандартная форма | Комментарий |
| :--- | :--- | :--- |
| Изображения / CNN | `(B, C, H, W)` (`NCHW`) | Дефолт для `nn.Conv2d`, `torchvision` |
| Оптимизированные свёртки | `(B, C, H, W)` в `channels_last` | Логическая форма `NCHW`, в памяти лежит `NHWC` — быстрее на GPU/MPS |
| Токены ViT / DiT | `(B, N, D)` | `N = (H/P)*(W/P)` (+1 при `[CLS]`) |
| Multi-Head Attention | `(B, H, N, Dh)` | `H * Dh = D`; `F.scaled_dot_product_attention` ждёт именно этот порядок |

- **`view` vs `reshape`**: `view` не копирует память и падает на несмежном тензоре (после `transpose`/`permute`). Используй `.contiguous().view(...)` осознанно или `reshape(...)`, когда допустима копия.
- **`register_buffer` vs `nn.Parameter`**:
  - `nn.Parameter` — обучаемый вес (попадает в `model.parameters()` и оптимизатор).
  - `self.register_buffer("name", tensor)` — не обучается, но автоматически переносится на `.to(device)` и сохраняется в `state_dict()` (идеально для шумовых расписаний $\bar{\alpha}_t$ в DDPM и EMA-статистик).

---

## 2. Полезные `einsum` и `unfold` паттерны (Модули 01, 02, 04)

```python
# Батчевое матричное умножение / attention scores: (B, H, N, D) x (B, H, M, D) -> (B, H, N, M)
scores = torch.einsum("bhnd,bhmd->bhnm", q, k)

# Попарное косинусное сходство в батче (Модуль 01, Модуль 04 SimCLR)
sim = torch.einsum("bnd,bmd->bnm", a_norm, b_norm)

# Нарезка 2D-изображения (B, C, H, W) на патчи без циклов (Модуль 01)
patches = x.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
```

---

## 3. Autograd, градиенты и отладка (Модули 01, 05)

- **`with torch.no_grad():`** — отключает построение графа (для валидации, сэмплинга в DDPM/Flow Matching, EMA-обновления).
- **`@torch.inference_mode()`** — ещё быстрее `no_grad()`, но созданные тензоры нельзя потом использовать в autograd.
- **`.detach()`** — отрывает тензор от графа. Классический трюк Straight-Through Estimator (VQ-VAE, Модуль 05):
  ```python
  z_q = z + (z_q - z).detach()  # forward = z_q, backward = dL/dz_q передаётся напрямую в z
  ```
- **Проверка кастомного `autograd.Function`**: всегда прогоняй `torch.autograd.gradcheck(fn, (x,), eps=1e-6, atol=1e-4)` на **CPU в `torch.float64`** (MPS не поддерживает `float64`).
- **Удаление хуков**: любой `register_forward_hook` / `register_hook` держит ссылку на тензоры — всегда снимай `handle.remove()` через context manager (`FeatureExtractor`, `GradientNormMonitor` в Модуле 01).

---

## 4. Apple Silicon (MPS) vs CUDA (Утилиты)

- **Выбор устройства**: `device = get_device()` (`cuda` → `mps` → `cpu`).
- **Корректный замер времени**: операции на MPS и CUDA асинхронны! Всегда вызывай `sync_device(device)` (`torch.mps.synchronize()` / `torch.cuda.synchronize()`) до старта и после конца таймера — или используй `benchmark_forward(model, x)`.
- **Mixed Precision (`AMP`)**:
  - CUDA Ampere+: `bfloat16` (не нужен `GradScaler`).
  - Apple Silicon MPS: `float16` (через `autocast_context(device)`).
  - При `NaN` в `float16` на MPS проверь сначала в `float32` (`use_amp=False`) — особенно в `LayerNorm`, `softmax` и `exp`.
- **Fallback на CPU**: если редкая операция не реализована на MPS, запускай с `PYTORCH_ENABLE_MPS_FALLBACK=1`.

---

## 5. Чек-лист отладки обучения (когда loss не падает)

1. **Overfit 1 батч**: отключи аугментации и dropout, попробуй за 50–100 шагов довести loss на *одном* батче почти до 0. Если не падает — баг в модели, лоссе или градиентах.
2. **Проверь градиенты**: прогони 1 шаг с `GradientNormMonitor(model)` — нет ли слоёв с `0.0` (оторванный граф) или `NaN`/`1e4` (взрыв).
3. **Проверь формы и broadcasting**: частая ошибка — `loss(pred, target)` при формах `(B, 1)` и `(B,)` молча броадкастится в `(B, B)`!
4. **Проверь `model.train()` / `model.eval()`**: `DropPath`, `Dropout`, `BatchNorm` ведут себя по-разному.
5. **Проверь `optimizer.zero_grad(set_to_none=True)`**: не забыт ли перед шагом (или корректно ли вынесен в цикл gradient accumulation).
