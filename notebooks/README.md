# Google Colab Notebooks (`dieza-unet-v7+`)

Основной универсальный GPU-ноутбук для обучения и экспорта семейства **`dieza-unet-v7+`**:

- **[`train_colab.ipynb`](train_colab.ipynb)** — полный сквозной цикл на Google Colab (`T4` / `L4` / `A100`):
  1. **Ячейка 1 — GPU и Google Drive:** автоопределение видеокарты и точности (`T4 → FP16 + GradScaler`, `L4 / A100 → BF16`), монтирование Google Drive (`/content/drive`).
  2. **Ячейка 2 — Репозиторий и зависимости:** клонирование/обновление `https://github.com/MasterErik/dieza-omr` и установка `pip install -e ".[train,data]"`.
  3. **Ячейка 3 — Данные (NVMe SSD или smoke-синтетика):** быстрое копирование WebDataset `.tar`-шардов с Google Drive в `/content/data` (локальный NVMe SSD) **или** включение `USE_SMOKE_SYNTHETIC = True` для мгновенного прогона пайплайна без скачивания датасета.
  4. **Ячейка 4 — Обучение и авто-резюм:** выбор профиля (`v7_0_base_dropin.yaml`, `v7_5_multilabel_base.yaml`, `v7_8_multitask_large.yaml`), автоматическое подхватывание `last.pt` с Google Drive и запуск `scripts/train.py`.
  5. **Ячейка 5 — Экспорт ONNX opset 17 и паритет:** `RepConvBlock` fuse, удаление Deep Supervision, экспорт EMA `best.pt` → `dieza-v7-vision.onnx` (и `dieza-v7-text.onnx` в Фазе 3), обязательная проверка паритета `PyTorch vs onnxruntime` (`max_abs_diff < 1e-4`) и копирование `.onnx` обратно на Google Drive.
  6. **Ячейка 6 — Визуальная проверка:** генерация оверлеев сегментации и распознанных хоровых строк на валидационных кропах.

## Рекомендации по выбору GPU в Colab

| GPU | VRAM | Точность | Рекомендуемый конфиг | Примечание |
|---|---:|---|---|---|
| **T4** (Free) | 16 ГБ | `FP16` (`GradScaler`) | `v7_0_base_dropin.yaml` | Отладка, smoke-прогоны, Фаза 1 с авто-резюмом |
| **L4** (Pro) | 24 ГБ | `BF16` (нативный) | `v7_0` / `v7_5` / `v7_8` (`Base`) | Лучшее соотношение цена/скорость (`3–6 ч` на прогон) |
| **A100** (Pro+) | 40/80 ГБ | `BF16` (нативный) | `v7_8_multitask_large.yaml` (`1024²`) | Полная Multi-Task модель с текстовой головой (`2–4 ч`) |

## Структура каталогов на Google Drive

```text
/content/drive/MyDrive/dieza-unet-v7/
├── shards/
│   ├── train/   # WebDataset .tar (~500 МБ каждый)
│   └── val/
├── runs/
│   └── <experiment>/
│       ├── last.pt          # авто-резюм после обрыва сессии Colab
│       ├── best.pt          # лучший EMA-чекпоинт по 0.6*mIoU_rare + 0.4*(1-CER)
│       ├── history.jsonl
│       └── visuals/
└── exports/
    ├── dieza-v7-vision.onnx
    └── dieza-v7-text.onnx   # только для Phase 3 (text_head: true)
```

## Быстрый старт в Colab
1. Откройте `notebooks/train_colab.ipynb` в Google Colab (`Runtime → Change runtime type → GPU`).
2. Для первой проверки оставьте `USE_SMOKE_SYNTHETIC = True` в Ячейке 3 и `SMOKE_STEPS = 2`, `EPOCHS_OVERRIDE = 1` в Ячейке 4 — весь цикл от обучения до паритета ONNX пройдёт за ~1–2 минуты.
3. Для боевого обучения загрузите `.tar`-шарды в `MyDrive/dieza-unet-v7/shards/{train,val}`, установите `USE_SMOKE_SYNTHETIC = False`, `SMOKE_STEPS = None`, `EPOCHS_OVERRIDE = None` и запустите все ячейки.
