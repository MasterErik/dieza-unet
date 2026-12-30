# dieza-unet-v7+ — R&D и обучение нового поколения OMR + встроенного OCR текста

Репозиторий разработки, подготовки данных (`PDMX` + XML-инъекция кириллицы/церковнославянского), обучения на GPU (**локальная рабочая станция 64 ГБ** · **Vertex AI A100/H100** · Colab для smoke) и экспорта ONNX-моделей семейства **`dieza-unet-v7+`** для проекта `dieza-omr`.

- **Базовая рабочая модель для сравнения:** `dieza-unet-v6.onnx` (`~7.76M` пар., 24 класса, softmax, внешний Tesseract).
- **Полный архитектурный и учебный план:** [docs/DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md).
- **Как обучать (три среды):** [docs/TRAINING.md](docs/TRAINING.md).
- **Мониторинг обучения и прогноз развития модели:** [docs/MONITORING.md](docs/MONITORING.md) (инженерная спецификация) и [docs/MONITORING_THEORY.md](docs/MONITORING_THEORY.md) (справочник формул с примерами).
- **Архив отчётов Этапа 0** (почему готовые VLM `PaddleOCR-VL-1.8` и `Qwen3-VL-2B` отклонены как OMR): [docs/archive/](docs/archive/).

## Структура репозитория
- `docs/` — план ([DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md)), инструкция по трём средам обучения ([TRAINING.md](docs/TRAINING.md)), дизайн мониторинга ([MONITORING.md](docs/MONITORING.md)), справочник формул развития модели ([MONITORING_THEORY.md](docs/MONITORING_THEORY.md)), реестр проблем ([trouble.md](docs/trouble.md)) и архив отклонённых VLM-пилотов ([archive/](docs/archive/)).
- `src/dieza_unet_v7/` — код архитектуры (`models/`), пайплайна данных (`data/`), обучения (`training/`) и экспорта ONNX (`export/`).
- `configs/` — YAML-конфиги профилей (`v7.0` drop-in, `v7.5` multi-label + geom, `v7.8` multi-task с Head 3 текста).
- `notebooks/` — Colab-ноутбук (smoke / пробный прогон).
- `scripts/` — `train_local.py` (локальная GPU), `vertex_submit.py` + `vertex_entry.py` (Vertex AI), `train.py`, `export_model.py`, `prepare_pdmx.py` и др.
- `docker/vertex/` — образ и Cloud Build-конфиг для Vertex AI.
- `tests/` — юнит-тесты контрактов и контрольные партитуры (`tests/fixtures/`).
