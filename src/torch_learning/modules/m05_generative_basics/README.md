# Модуль 05 — Generative Foundations: VAE & VQ-VAE

[← Главная](../../../../README.md) | [← Модуль 04](../m04_self_supervised/README.md) | [Следующий: Модуль 06 →](../m06_diffusion/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

> Статус: **Запланирован (каркас готов)**. Переиспользует идеи кастомных градиентов из Модуля 01 (`detach` / Straight-Through Estimator).

## Цели модуля
Освоить вероятностные латентные модели и дискретные токенизаторы изображений — прямой фундамент для Latent Diffusion (Stable Diffusion) и современных мультимодальных моделей.

## Запланированные упражнения
1. **`exercises/vae.py` — Variational Autoencoder**:
   - Reparameterization trick ($z = \mu + \sigma \odot \epsilon$).
   - ELBO loss: reconstruction loss + аналитический KL-divergence к $\mathcal{N}(0, I)$ + KL-annealing (борьба с posterior collapse).
   - Интерполяция и сэмплинг в латентном пространстве.
2. **`exercises/vq_vae.py` — Vector Quantized VAE**:
   - `VectorQuantizer`: поиск ближайшего вектора в codebook, commitment loss, codebook loss (и EMA-обновление codebook).
   - Straight-Through Estimator (`z_q = z + (z_q - z).detach()`) и метрика perplexity (насколько полно используется codebook).
3. **`exercises/gan_regularization.py` — Стабильность и метрики генерации**:
   - Hinge loss, Spectral Normalization и R1 gradient penalty (`torch.autograd.grad(..., create_graph=True)`).
   - Базовый расчёт расстояния Фреше (FID-подобная метрика на фичах компактного классификатора).

## Датасеты (локально на MPS)
- `FashionMNIST` (28×28) и `CIFAR-10` (32×32).

## Вопросы для самопроверки

<details>
<summary>Почему в VQ-VAE нужен Straight-Through Estimator?</summary>

Операция `argmin` (выбор ближайшего кода в codebook) недифференцируема и имеет нулевой градиент почти везде. Запись `z_q = z + (z_q - z).detach()` оставляет значение `z_q` на forward-проходе, но на backward-проходе передаёт градиент $\frac{\partial L}{\partial z_q}$ напрямую в выход энкодера `z`.
</details>

## Ключевые статьи
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2013)
- van den Oord et al., *Neural Discrete Representation Learning (VQ-VAE)* (2017)
