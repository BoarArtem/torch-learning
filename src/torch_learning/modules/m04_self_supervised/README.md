# Модуль 04 — Self-Supervised & Representation Learning in CV

[← Главная](../../../../README.md) | [← Модуль 03](../m03_dense_prediction/README.md) | [Следующий: Модуль 05 →](../m05_generative_basics/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

> Статус: **Запланирован (каркас готов)**. Переиспользует `batched_cosine_similarity` из Модуля 01 и `MiniViT` из Модуля 02.

## Цели модуля
Разобраться, как современные CV-модели учат сильные представления без разметки, почему в SSL возникает коллапс представлений и как его предотвращают.

## Запланированные упражнения
1. **`exercises/simclr.py` — Контрастивное обучение**:
   - Multi-view аугментации (RandomResizedCrop, ColorJitter, Grayscale, GaussianBlur).
   - `NTXentLoss` (InfoNCE) с температурой $\tau$ на базе косинусного сходства.
2. **`exercises/ema_teacher.py` — Self-Distillation (BYOL / DINO-style)**:
   - Обновление весов teacher-сети через Exponential Moving Average (EMA) с косинусным расписанием momentum (`0.996 → 1.0`).
   - Centering & sharpening логитов teacher-а для предотвращения коллапса.
3. **`exercises/mae.py` — Masked Autoencoder (MAE)**:
   - Случайное маскирование 75% патчей (`torch.argsort` / `torch.gather` с сохранением `ids_restore`).
   - Асимметричный ViT encoder (только видимые патчи) + лёгкий decoder + MSE по маскированным патчам.
4. **`exercises/linear_probe.py` — Оценка представлений**:
   - Заморозка бэкбона, linear probing и k-NN оценка на CIFAR-10 / STL-10.

## Вопросы для самопроверки

<details>
<summary>Почему MAE обучается в 3–4 раза быстрее обычного ViT того же размера?</summary>

В MAE тяжёлый энкодер обрабатывает только **25% видимых патчей** (без `[MASK]`-токенов). Поскольку сложность self-attention квадратична по длине последовательности $O(N^2)$, сокращение $N$ в 4 раза даёт кратное ускорение и экономию памяти.
</details>

## Ключевые статьи
- Chen et al., *SimCLR* (2020)
- Caron et al., *DINO* (2021)
- He et al., *Masked Autoencoders Are Scalable Vision Learners (MAE)* (2022)
