# Модуль 07 — Flow Matching, DiT & Performance Engineering

[← Главная](../../../../README.md) | [← Модуль 06](../m06_diffusion/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

> Статус: **Запланирован (каркас готов)**. Финальный модуль: объединяет `MiniViT` из Модуля 02, диффузию из Модуля 06 и инженерное профилирование.

## Цели модуля
Освоить современный стандарт генерации изображений (**Rectified Flow / Flow Matching + Diffusion Transformer**) и научиться профилировать, ускорять и экспортировать PyTorch-модели.

## Запланированные упражнения
1. **`exercises/flow_matching.py` — Conditional Flow Matching / Rectified Flow**:
   - Линейная интерполяция $x_t = (1 - t) x_0 + t x_1$ и целевое поле скоростей $u_t = x_1 - x_0$.
   - Лосс velocity prediction и ODE-сэмплеры (Euler, Midpoint / Heun) — сравнение качества с DDPM при 10–25 шагах.
2. **`exercises/dit.py` — Diffusion Transformer (DiT)**:
   - `PatchEmbedding` из Модуля 02 + `adaLN-Zero` conditioning (предсказание `shift, scale, gate` из time + class embedding с нулевой инициализацией последнего линейного слоя).
   - `unpatchify` обратно в `(B, C, H, W)`.
3. **`exercises/perf_and_export.py` — Ускорение и профилирование**:
   - Бенчмарк `channels_last`, `AMP`, `torch.compile` (с учётом `sync_device()` и отличий MPS vs CUDA/CPU).
   - Профилирование узких мест через `torch.profiler` и экспорт модели в ONNX.

## Вопросы для самопроверки

<details>
<summary>Почему траектории Flow Matching / Rectified Flow требуют меньше шагов сэмплинга, чем DDPM?</summary>

В Rectified Flow модель учится предсказывать постоянную скорость вдоль прямых отрезков между шумом $x_0$ и данными $x_1$. Более прямые траектории имеют меньшую кривизну, поэтому численный ODE-солвер (Euler / Heun) делает значительно меньшую ошибку дискретизации при крупных шагах $\Delta t$.
</details>

## Ключевые статьи
- Lipman et al., *Flow Matching for Generative Modeling* (2023)
- Liu et al., *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (2023)
- Peebles & Xie, *Scalable Diffusion Models with Transformers (DiT)* (2023)
