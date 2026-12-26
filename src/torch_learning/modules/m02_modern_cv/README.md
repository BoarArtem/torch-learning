# Модуль 02 — Modern CNNs & Vision Transformers (ViT)

[← Главная](../../../../README.md) | [← Модуль 01](../m01_internals/README.md) | [Следующий: Модуль 03 →](../m03_dense_prediction/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

В этом модуле ты с нуля соберёшь два главных бэкбона современного Computer Vision — **ConvNeXt** и **Vision Transformer (ViT)**, а также батчевые аугментации (**MixUp** и **CutMix**), без которых ViT и крупные CNN быстро переобучаются.

---

## Карта файлов модуля

| Файл | Что реализуешь | Точечный тест |
| :--- | :--- | :--- |
| [exercises/convnext.py](exercises/convnext.py) | `LayerNorm2d`, `ConvNeXtBlock`, `MiniConvNeXt` | `pytest tests/test_m02_modern_cv.py -k "layernorm2d or convnext"` |
| [exercises/vit.py](exercises/vit.py) | `PatchEmbedding`, `MultiHeadSelfAttention`, `TransformerEncoderBlock`, `MiniViT` | `pytest tests/test_m02_modern_cv.py -k "patch or mhsa or vit"` |
| [exercises/augmentations.py](exercises/augmentations.py) | `mixup_batch`, `cutmix_batch`, `SoftTargetCrossEntropy` | `pytest tests/test_m02_modern_cv.py -k "mixup or cutmix or soft_target"` |
| [notebooks/02_modern_cv_viz.ipynb](notebooks/02_modern_cv_viz.ipynb) | Визуализация MixUp/CutMix, attention maps ViT и feature maps ConvNeXt | `make lab` |
| [scripts/train_m02.py](../../../../scripts/train_m02.py) | End-to-end обучение `MiniConvNeXt` / `MiniViT` (синтетика или CIFAR-10) | `make train-m02-smoke` |

> Все тесты модуля сразу: `make test-m02` · Эталоны для сверки: [solutions/](solutions/)

---

## Частые ошибки (Gotchas)

1. **`LayerNorm2d` нормирует не ту ось**: `nn.LayerNorm(C)` нормирует *последнюю* ось, а в `NCHW` каналы находятся на `dim=1`. Нормируй по `dim=1` (или переставь оси `NCHW → NHWC → NCHW`).
2. **`dropout_p` в `F.scaled_dot_product_attention`**: SDPA не знает, в каком режиме (`train`/`eval`) находится твой модуль! Передавай `dropout_p=self.attn_drop_p if self.training else 0.0`, иначе на валидации результаты будут недетерминированными и разойдутся с ручным attention.
3. **Забытый `exact_lam` в `CutMix`**: после обрезки прямоугольника по границам изображения `[0, H] × [0, W]` реальная площадь вырезанной области отличается от исходного $1 - \lambda$. Всегда пересчитывай $\lambda = 1 - \frac{(y_2 - y_1)(x_2 - x_1)}{H \cdot W}$ перед смешиванием меток!
4. **Мутация входного батча in-place**: в `cutmix_batch` обязательно делай `images.clone()` перед вставкой патча, чтобы не испортить исходный тензор.

---

## Эксперимент после прохождения тестов

Сравни скорость и точность `MiniConvNeXt` и `MiniViT` локально на MPS (или CPU):

```bash
# Быстрая проверка пайплайна на синтетике (2–3 секунды)
.venv/bin/python scripts/train_m02.py --model convnext --dataset synthetic --epochs 3
.venv/bin/python scripts/train_m02.py --model vit --dataset synthetic --aug cutmix --epochs 3

# Реальное обучение на CIFAR-10 (скачается в data/)
.venv/bin/python scripts/train_m02.py --model convnext --dataset cifar10 --aug mixup --epochs 10
```

---

## Вопросы для самопроверки

<details>
<summary>1. Почему в ConvNeXt используют <code>LayerScale</code> (умножение ветки на <code>gamma = 1e-6</code>)?</summary>

В начале обучения глубоких сетей без BatchNorm остаточные ветки могут давать слишком большой вклад и дестабилизировать градиенты. Маленькая инициализация `gamma` делает блок почти identity на старте, позволяя глубокой сети стабильно сходиться.
</details>

<details>
<summary>2. Почему в ViT для нарезки патчей используют <code>Conv2d(C, D, kernel_size=P, stride=P)</code> вместо <code>unfold + Linear</code>?</summary>

Математически это идентичные операции для неперекрывающихся патчей, но `Conv2d` оптимизирована на уровне cuDNN / MPS и не создаёт лишний промежуточный 5D-тензор.
</details>

<details>
<summary>3. В чём главное преимущество <code>F.scaled_dot_product_attention</code> перед ручным <code>softmax(Q @ K.T) @ V</code>?</summary>

SDPA автоматически выбирает FlashAttention / Memory-Efficient Attention бэкенды (где доступны), избегая материализации матрицы внимания $O(N^2)$ в памяти и ускоряя вычисления. Ручной вариант полезен, когда нужно явно достать `attn_weights` для визуализации.
</details>
