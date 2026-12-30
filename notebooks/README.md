# Google Colab Notebooks (`dieza-unet-v7+`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MasterErik/dieza-unet/blob/main/notebooks/train_colab.ipynb)

1-click Google Colab link:
**`https://colab.research.google.com/github/MasterErik/dieza-unet/blob/main/notebooks/train_colab.ipynb`**

> [!NOTE]
> Colab используется **только для smoke / пробных прогонов** свежего `main`. Основное обучение — на локальной GPU `64 ГБ` (`scripts/train_local.py`), тяжёлые прогоны — в Vertex AI на `A100` / `H100` (`scripts/vertex_submit.py`). См. [docs/TRAINING.md](../docs/TRAINING.md).

GPU-ноутбук для проверки пайплайна и экспорта семейства **`dieza-unet-v7+`** (`v7.0` → `v7.5` → `v7.8` → `v8.0`):

- **[`train_colab.ipynb`](train_colab.ipynb)** — полный сквозной цикл на Google Colab (`T4` / `L4` / `A100` / CPU fallback):
  1. **Ячейка 1 — GPU, пресеты и Google Drive:** автоопределение видеокарты (`T4`, `L4`, `A100` или CPU), вывод объёма VRAM, рекомендуемой точности (`BF16` vs `FP16`), пресетов `batch_size` / `grad_accum` и монтирование Google Drive (`/content/drive`).
  2. **Ячейка 2 — Репозиторий и зависимости:** клонирование/обновление `https://github.com/MasterErik/dieza-unet.git` и установка `-e ".[train,data]"` + `onnxconverter-common` + `requests` (проверяет `verovio`, `resvg_py`, `onnx`, `onnxruntime`, `onnxconverter_common` сразу после установки).
  3. **Ячейка 3 — Подготовка данных (`DATA_MODE`):** 3 режима подготовки WebDataset `.tar`-шардов на локальный NVMe SSD (`/content/data/shards/{train,val}`).
  4. **Ячейка 4 — Обучение и авто-резюм:** выбор любого из 4 фазовых конфигов (`v7_0_base_dropin.yaml`, `v7_5_multilabel_base.yaml`, `v7_8_multitask_large.yaml`, `v8_0_realscan_large.yaml`), применение GPU-пресета и автоматическое продолжение с `<DRIVE_RUN_DIR>/last.pt`.
  5. **Ячейка 5 — Продакшн-экспорт ONNX + FP16/INT8 + ORT Parity Gate:** запуск `scripts/export_model.py --config ... --checkpoint best.pt --out-dir ... --fp16 --int8 --benchmark --atol 1e-4` (строгий контроль паритета `max_abs_diff < 1e-4`), проверка и копирование всех `.onnx` + `export_report.json` на Google Drive.
  6. **Ячейка 6 — Визуальная валидация и метрики:** таблица и графики обучения из `history.jsonl`, отображение валидационных оверлеев (`val_epoch_*.png`) и декодированных хоровых строк (`val_epoch_*_text.json`) прямо в Colab.

## Рекомендации по выбору GPU в Colab

| GPU | VRAM | Точность | Рекомендуемый `batch_size` / `grad_accum` | Рекомендуемые конфиги | Примечание |
|---|---:|---|---|---|---|
| **T4** (Free) | 16 ГБ | `FP16` (`GradScaler`) | `2` / `8` (eff. 16) | `v7_0_base_dropin.yaml` | Smoke, пробный PDMX, Фаза 1 с авто-резюмом |
| **L4** (Pro) | 24 ГБ | `BF16` (нативный) | `8` / `2` (`Base`), `4` / `4` (`Large`) | `v7_0`, `v7_5`, `v7_8`, `v8_0` | Лучшее соотношение цена/скорость (`3–6 ч` на прогон) |
| **A100** (Pro+) | 40/80 ГБ | `BF16` (нативный) | `16` / `1` (`Base`), `8` / `2` (`Large`) | `v7_8_multitask_large.yaml`, `v8_0_realscan_large.yaml` | Полные Multi-Task и Noisy Student модели `1024²` (`2–4 ч`) |

## Режимы получения данных (`DATA_MODE` в Ячейке 3)

1. **`"drive_shards"`** — копирует заранее собранные WebDataset `.tar`-шарды из Google Drive (`MyDrive/dieza-unet-v7/shards/{train,val,test}`) на быстрый локальный NVMe SSD (`/content/data/shards`) в 4 потока. Лучший выбор для повторных запусков и переключения между фазами без пересборки датасета.
2. **`"build_pdmx_in_colab"`** — скачивает `PDMX.csv` и `mxl.tar.gz` напрямую с Zenodo (`https://zenodo.org/api/records/14648209/files/.../content`) по гигабитному каналу Colab, запускает `scripts/prepare_pdmx.py --pdmx-csv` (строгая очистка + стратификация + leak-free split) и `scripts/prepare_pdmx.py --build-shards` (рендер Verovio + `resvg-py` в Multi-Label `.tar`-шарды прямо в `/content/data/shards`).
   - Настраиваемые параметры: `BUILD_PROFILE` (`"trial"` → `MAX_SCORES_TRIAL = 1000` для первой пробы; `"full"` → `MAX_SCORES_FULL = 8000` или `None` для всех отобранных, бэкап на Drive включается автоматически), `MAX_PAGES_PER_SCORE` (по умолчанию `4`), `CYRILLIC_PROB = 0.5`, `SHARD_SIZE = 100`.
   - Стратификация манифеста: поровну по 25% `choral` / `keyboard` / `complex` / `other`; контрольные партитуры (`HOLDOUT_BLOCKLIST_PATTERNS`) принудительно уходят в `test`.
   - Опциональный бэкап: `BACKUP_SHARDS_TO_DRIVE = True` сохраняет готовые шарды, `pdmx_manifest.csv` и `build_summary.json` обратно на Google Drive для последующих сессий через `DATA_MODE = "drive_shards"`.
3. **`"smoke_synthetic"`** — за ~2 секунды генерирует компактные синтетические хоровые `.tar`-шарды (`scripts/prepare_pdmx.py --smoke-synthetic`) в `/content/data/shards/{train,val}` и автоматически включает быстрые параметры в Ячейке 4 (`1` эпоха, `2` шага, тайл `128`). Позволяет проверить весь пайплайн от чтения шардов до ONNX FP16/INT8 экспорта и ORT-паритета за ~1–2 минуты.

## Поддерживаемые конфиги (Ячейка 4)

| Конфиг | Фаза | Классы / Активация | Головы | Рекомендуемый GPU |
|---|---|---|---|---|
| `configs/v7_0_base_dropin.yaml` | Phase 1 | 24 / `softmax` | OMR | `T4` / `L4` / `A100` |
| `configs/v7_5_multilabel_base.yaml` | Phase 2 | 32 / `sigmoid` | OMR + Geom (6 ch) | `L4` / `A100` |
| `configs/v7_8_multitask_large.yaml` | Phase 3 | 32 / `sigmoid` | OMR + Geom + TextHead (CTC) | `L4` / `A100` |
| `configs/v8_0_realscan_large.yaml` | Phase 4 | 32 / `sigmoid` | OMR + Geom + TextHead (Noisy Student) | `L4` / `A100` |

## Структура каталогов на Google Drive

```text
/content/drive/MyDrive/dieza-unet-v7/
├── shards/
│   ├── train/                 # WebDataset .tar
│   ├── val/
│   ├── test/
│   ├── pdmx_manifest.csv      # при BACKUP_SHARDS_TO_DRIVE=True
│   └── build_summary.json
├── runs/
│   └── <experiment>/
│       ├── last.pt            # авто-резюм после обрыва сессии Colab
│       ├── best.pt            # лучший EMA-чекпоинт по 0.6*mIoU_rare + 0.4*(1-CER)
│       ├── history.jsonl      # история метрик по эпохам (таблица + графики в Ячейке 6)
│       └── visuals/
└── exports/
    └── <experiment>/
        ├── dieza-v7-vision.onnx
        ├── dieza-v7-vision_fp16.onnx
        ├── dieza-v7-vision_int8.onnx
        ├── dieza-v7-text.onnx          # Phase 3 / 4 (text_head: true)
        ├── dieza-v7-text_fp16.onnx
        ├── dieza-v7-text_int8.onnx
        └── export_report.json          # SHA-256, ORT parity (< 1e-4), latency benchmark
```

## Быстрый старт в Colab
1. Откройте ноутбук по 1-click ссылке: https://colab.research.google.com/github/MasterErik/dieza-unet/blob/main/notebooks/train_colab.ipynb (`Runtime → Change runtime type → GPU`).
2. Режим по умолчанию — `DATA_MODE = "build_pdmx_in_colab"` с `BUILD_PROFILE = "trial"` (1000 партитур). Для мгновенной проверки пайплайна без PDMX выберите `DATA_MODE = "smoke_synthetic"` — полный прогон (обучение → экспорт FP32/FP16/INT8 + ORT parity `< 1e-4` → графики и оверлеи) займёт ~1–2 минуты.
3. Для боевого обучения: `BUILD_PROFILE = "full"` (один раз, шарды сохраняются на Drive), затем `DATA_MODE = "drive_shards"` в последующих сессиях; укажите нужный конфиг в Ячейке 4 и запустите все ячейки.
4. Smoke- и trial-прогоны пишутся в отдельные каталоги `runs/<config>_smoke` / `runs/<config>_trial`, поэтому боевой прогон не подхватит их `last.pt`. Если пробный прогон был сделан старой версией ноутбука (прямо в `runs/<config>/`), включите `FORCE_RESTART = True` **один раз** для первого боевого запуска и затем верните `False`.
5. Разбивка этапов по трём средам (локальная GPU 64 ГБ · Vertex AI · Colab) — см. раздел 6.2 в [`docs/DIEZA_UNET_V7_PLAN.md`](../docs/DIEZA_UNET_V7_PLAN.md) и [`docs/TRAINING.md`](../docs/TRAINING.md).
