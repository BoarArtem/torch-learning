# Модуль 03 — Dense Prediction: Segmentation & Object Detection

[← Главная](../../../../README.md) | [← Модуль 02](../m02_modern_cv/README.md) | [Следующий: Модуль 04 →](../m04_self_supervised/README.md) | [Шпаргалка](../../../../docs/cheatsheet.md)

> Статус: **Запланирован (каркас готов)**. Переиспользует `FeatureExtractor` и `Trainer` из Модуля 01 и бэкбоны из Модуля 02.

## Цели модуля
Перейти от классификации всего изображения к попиксельным и локализационным задачам: семантической сегментации и детекции объектов.

## Запланированные упражнения
1. **`exercises/unet.py` — Семантическая сегментация**:
   - Encoder-Decoder U-Net с нуля (`GroupNorm` + `SiLU` + skip connections + upsampling).
   - `DiceLoss`, `FocalLoss` и комбинированный лосс для несбалансированных масок.
   - Метрики: `mean_iou` (mIoU) и `dice_score` по confusion matrix.
2. **`exercises/detection_ops.py` — Геометрия детекции**:
   - Векторизованные `box_iou`, `generalized_box_iou` (GIoU) и `complete_box_iou` (CIoU).
   - Чистый PyTorch NMS (Non-Maximum Suppression) с нуля и сверка с `torchvision.ops.nms`.
3. **`exercises/fpn_head.py` — Multi-scale и Anchor-Free детекция**:
   - Feature Pyramid Network (FPN) поверх мультимасштабных фич `MiniConvNeXt` через `FeatureExtractor`.
   - Упрощённая anchor-free detection head (в стиле FCOS: classification + centerness + bbox `l, t, r, b`).

## Датасеты (локально на MPS)
- **Сегментация**: `torchvision.datasets.OxfordIIITPet` (ресайз 128×128).
- **Детекция**: генератор синтетических сцен с геометрическими фигурами (мгновенная отладка геометрии и NMS).

## Вопросы для самопроверки (перед началом модуля)

<details>
<summary>Зачем в детекции нужен GIoU/CIoU, если обычный IoU и так измеряет перекрытие боксов?</summary>

Когда предсказанный и целевой бокс **не пересекаются**, обычный `IoU = 0` и его градиент равен нулю — модель не знает, в какую сторону двигать бокс. GIoU добавляет штраф за площадь минимального охватывающего прямоугольника, давая ненулевой градиент даже без пересечения.
</details>

## Ключевые статьи
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015)
- Lin et al., *Feature Pyramid Networks for Object Detection* (2017)
- Tian et al., *FCOS: Fully Convolutional One-Stage Object Detection* (2019)
