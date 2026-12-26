# Модуль 06 — Diffusion Models (DDPM, DDIM & CFG)

[← Главная](../../../../README.md) | [← Модуль 05](../m05_generative_basics/README.md) | [Следующий: Модуль 07 →](../m07_flow_matching_dit/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

> Статус: **Запланирован (каркас готов)**. Объединяет U-Net из Модуля 03, латентную генерацию из Модуля 05 и `register_buffer` / EMA из Модулей 01 и 04.

## Цели модуля
Собрать диффузионную модель полностью с нуля — от 2D-игрушечного распределения (где траектории денойзинга обучаются и рисуются за 10 секунд) до условной генерации изображений с Classifier-Free Guidance.

## Запланированные упражнения
1. **`exercises/schedules.py` — Шумовые расписания и прямой процесс**:
   - Linear и Cosine $\beta_t$-расписания, хранение $\alpha_t, \bar{\alpha}_t$ через `register_buffer`.
   - `q_sample(x_0, t, noise)` — зашумление за один шаг.
2. **`exercises/time_unet.py` — Time-conditioned U-Net**:
   - `SinusoidalTimeEmbedding` + MLP.
   - `ResBlock` с `AdaGN` (Adaptive GroupNorm: scale & shift от time + class embedding).
   - Self-Attention на bottleneck-уровне.
3. **`exercises/samplers.py` — DDPM, DDIM и Classifier-Free Guidance (CFG)**:
   - Обучение с $\epsilon$-prediction и EMA-весами.
   - DDPM ancestral sampler и детерминированный DDIM sampler (ускорение с 1000 до 25–50 шагов).
   - Classifier-Free Guidance: $\hat{\epsilon} = \epsilon_\text{uncond} + w (\epsilon_\text{cond} - \epsilon_\text{uncond})$.

## Прогрессия экспериментов
1. **2D Swiss Roll / Moons** (MLP, ~10 сек на CPU/MPS, наглядная визуализация траекторий).
2. **FashionMNIST / CIFAR-10** (Time-conditioned U-Net + class conditioning + CFG).

## Вопросы для самопроверки

<details>
<summary>Почему для генерации с DDIM достаточно 25–50 шагов вместо 1000 в DDPM?</summary>

DDIM формулирует немарковский процесс, сохраняющий те же маргинальные распределения $q(x_t | x_0)$, что позволяет перепрыгивать через шаги по детерминированной траектории (фактически интегрируя probability flow ODE).
</details>

## Ключевые статьи
- Ho et al., *Denoising Diffusion Probabilistic Models (DDPM)* (2020)
- Song et al., *Denoising Diffusion Implicit Models (DDIM)* (2020)
- Ho & Salimans, *Classifier-Free Diffusion Guidance* (2022)
