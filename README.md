# torch-learning

Личный учебно-инженерный репозиторий для системного углубления в **PyTorch** с фокусом на **Computer Vision и генеративные модели**: от внутренностей фреймворка (`autograd`, память, hooks, чистый training loop) до современных архитектур (ConvNeXt, ViT, U-Net, детекция, SSL, VAE/VQ-VAE, Diffusion, Flow Matching и DiT).

- **Язык**: код, идентификаторы и докстринги — на английском; конспекты, инструкции и пояснения — на русском.
- **Железо**: весь код device-агностичен (`cuda` → `mps` → `cpu`) — удобно учиться локально на Apple Silicon (MPS) и при необходимости запускать тяжёлые эксперименты в Colab / на CUDA GPU.
- **Формат**: TDD-упражнения в `exercises/` + строгие `pytest`-тесты + эталоны в `solutions/` + визуализация в Jupyter + runnable тренировочные скрипты.

---

## Быстрая навигация

| Что нужно | Куда идти / что запустить |
| :--- | :--- |
| Узнать текущий прогресс и следующий шаг | `make progress` |
| Как проходить модули и работать с MPS/CUDA | [docs/workflow.md](docs/workflow.md) |
| Шпаргалка по формам, `einsum`, `autograd`, MPS | [docs/cheatsheet.md](docs/cheatsheet.md) |
| Личные конспекты и заметки по экспериментам | [docs/notes.md](docs/notes.md) |
| Общие утилиты (`device`, `seed`, `checkpoint`, `viz`, `model_info`) | [src/torch_learning/utils/](src/torch_learning/utils/) |

---

## Карта курса (7 модулей)

```mermaid
flowchart LR
    M01["01. PyTorch Internals<br/>Strides, Autograd, Hooks, Trainer"] --> M02["02. Modern CV<br/>ConvNeXt, ViT, MixUp/CutMix"]
    M02 --> M03["03. Dense Prediction<br/>U-Net, IoU/NMS, FPN"]
    M02 --> M04["04. Self-Supervised<br/>SimCLR, DINO, MAE"]
    M02 --> M05["05. Generative Basics<br/>VAE, VQ-VAE, GAN reg"]
    M03 --> M06["06. Diffusion Models<br/>Time-UNet, DDPM, DDIM, CFG"]
    M05 --> M06
    M04 --> M07["07. Flow Matching & DiT<br/>Rectified Flow, DiT, torch.compile"]
    M06 --> M07
```

- [ ] **Модуль 01 — PyTorch Internals & Custom Ops** ([README](src/torch_learning/modules/m01_internals/README.md)) — *Готов к прохождению*  
  *`unfold`, `channels_last`, `einsum`, кастомный `autograd.Function` (`gradcheck`), `DropPath`, hooks, device-агностичный `Trainer`.*
- [ ] **Модуль 02 — Modern CNNs & Vision Transformers (ViT)** ([README](src/torch_learning/modules/m02_modern_cv/README.md)) — *Готов к прохождению*  
  *`LayerNorm2d`, ConvNeXt, Patch Embedding, MHSA (ручной + SDPA), `MiniViT`, MixUp/CutMix + скрипт обучения [train_m02.py](scripts/train_m02.py).*
- [ ] **Модуль 03 — Dense Prediction: Segmentation & Detection** ([README](src/torch_learning/modules/m03_dense_prediction/README.md)) — *План готов*  
  *U-Net, Dice/Focal Loss, mIoU, IoU/GIoU/CIoU, NMS, FPN, anchor-free detection head.*
- [ ] **Модуль 04 — Self-Supervised & Representation Learning** ([README](src/torch_learning/modules/m04_self_supervised/README.md)) — *План готов*  
  *SimCLR (NT-Xent), EMA teacher-student (DINO/BYOL), Masked Autoencoder (MAE), linear probing.*
- [ ] **Модуль 05 — Generative Foundations: VAE & VQ-VAE** ([README](src/torch_learning/modules/m05_generative_basics/README.md)) — *План готов*  
  *Reparameterization trick, ELBO, KL-annealing, VQ-VAE (codebook, straight-through estimator).*
- [ ] **Модуль 06 — Diffusion Models (DDPM, DDIM & CFG)** ([README](src/torch_learning/modules/m06_diffusion/README.md)) — *План готов*  
  *Sinusoidal time embeddings, AdaGN, Time-conditioned U-Net, DDPM/DDIM sampling, Classifier-Free Guidance.*
- [ ] **Модуль 07 — Flow Matching, DiT & Performance Engineering** ([README](src/torch_learning/modules/m07_flow_matching_dit/README.md)) — *План готов*  
  *Conditional Flow Matching / Rectified Flow, ODE solvers, Diffusion Transformer (`adaLN-Zero`), `torch.compile` и профилирование.*

---

## Быстрый старт и основные команды

```bash
make setup            # Создать .venv и установить все зависимости + Jupyter kernel
make progress         # Показать живой дашборд прогресса и следующий шаг
make test-m01         # Запустить тесты твоих упражнений Модуля 01
make test-m02         # Запустить тесты твоих упражнений Модуля 02
make test-solutions   # Проверить все эталонные решения (то же самое гоняет CI)
make train-m02-smoke  # Быстрый end-to-end прогон обучения MiniConvNeXt и MiniViT (синтетика)
make lab              # Запустить JupyterLab с ноутбуками визуализаций
make check            # Полная проверка перед git push (lint + format + solutions)
```
