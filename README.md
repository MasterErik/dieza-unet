# dieza-unet-v7+ — R&D и обучение нового поколения OMR + встроенного OCR текста

Репозиторий разработки, подготовки данных (`PDMX` + XML-инъекция кириллицы/церковнославянского), обучения на GPU (**локальная рабочая станция 64 ГБ** · **Vertex AI A100/H100** · Colab для smoke) и экспорта ONNX-моделей семейства **`dieza-unet-v7+`**.

- **Базовая рабочая модель для сравнения:** `dieza-unet-v6.onnx` (`~7.76M` пар., 24 класса, softmax, внешний Tesseract).
- **Полный архитектурный и учебный план:** [docs/DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md).
- **Пошаговая дорожная карта с чекбоксами по фазам:** [docs/ROADMAP.md](docs/ROADMAP.md).
- **Мониторинг обучения и прогноз развития модели:** [docs/MONITORING.md](docs/MONITORING.md).
- **Хранение данных, моделей и синхронизация с Google Drive:** [docs/STORAGE.md](docs/STORAGE.md).
- **План чистки и упрощения архитектуры (когда применять):** [docs/CLEANUP.md](docs/CLEANUP.md).
- **Отклонённые модели распознавания** (почему готовые VLM `PaddleOCR-VL-1.8` и `Qwen3-VL-2B` не подошли для OMR): [docs/archive/](docs/archive/).

## Синхронизация данных и моделей (Git + GCS / Google Drive)

Все рабочие каталоги (`data/`, `models/`, `runs/`, `checkpoints/`, `exports/`) и мелкие метаданные/логи хранятся в Git, а тяжёлые артефакты (шарды PDMX `.tar`, `manifest.csv`, `models/*.onnx`, чекпоинты `.pt`, экспорты) синхронизируются через **Google Cloud Storage (`gs://<bucket>`)** (рекомендуется для команды и Vertex AI — без лимита 15 ГБ личного Drive) или **Google Drive (`dieza-unet-v7`)** с помощью [scripts/sync_drive.py](scripts/sync_drive.py) и [configs/sync/drive_sync.yaml](configs/sync/drive_sync.yaml). Подробная раскладка хранилищ, создание SA-ключа строго на бакет и правила приватности — в [docs/STORAGE.md](docs/STORAGE.md).

```bash
# Проверить статус локальных папок и доступный бэкенд (gcs / drive-dir / rclone / gdown)
python scripts/sync_drive.py status

# GCS (основной способ для команды с JSON-ключом Service Account или ADC):
# export GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/dieza-unet/dieza-sync-sa-key.json"
python scripts/sync_drive.py pull --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7
python scripts/sync_drive.py push --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7 --dry-run
python scripts/sync_drive.py push --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7

# Или авто-выбор бэкенда (когда gcs_uri задан в configs/sync/drive_sync.yaml / DIEZA_GCS_URI или смонтирован Drive):
python scripts/sync_drive.py pull
python scripts/sync_drive.py push --groups runs
```

## Примеры запуска

### 1. Подготовка датасета PDMX и локальное обучение (GPU 64 ГБ)

Установка (`uv`, Python 3.11; PyTorch под CUDA, ROCm или XPU — см. `pytorch.org/get-started`; `onnxconverter-common` ставится отдельно, т.к. его нет в `pyproject.toml`):

```bash
uv venv --python 3.11
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/<cu124|rocm6.2|xpu>
uv pip install -e ".[train,data,dev]" onnxconverter-common
```

```bash
# Собрать шарды PDMX один раз локально на всех ядрах CPU (альтернатива: скопировать из MyDrive/dieza-unet-v7/shards/{train,val,test} в data/shards/)
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --build-pdmx --max-scores 8000 --build-only

# Запустить обучение с автоподбором профиля GPU, автодокачкой last.pt и экспортом ONNX
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --export

# Переход на следующую фазу (warm-start весов из предыдущего best.pt)
python scripts/train_local.py --config configs/v7_5_multilabel_base.yaml --init-from runs/v7_0_base_dropin-local/best.pt --export

# Dry-run: показать выбранный профиль GPU и итоговые команды без запуска
python scripts/train_local.py --config configs/v7_5_multilabel_large.yaml --dry-run
```

- Общий лаунчер [`src/dieza_unet_v7/launch.py`](src/dieza_unet_v7/launch.py) задаёт пресеты `batch_size × grad_accum` по VRAM (`16gb`–`80gb`, эффективный батч `16`), авто-резюм из `last.pt` (`--force-restart` начинает заново) и OOM back-off.
- Apple MPS не сообщает объём памяти — передайте `--profile 64gb` явно; на MPS обучение идёт в FP32 (BF16 AMP включён на CUDA/ROCm `cc ≥ 8.0` и Intel XPU).

### 2. Прямой запуск `scripts/train.py` и быстрый smoke-тест

```bash
# Быстрая синтетическая проверка всего пайплайна (без шардов PDMX)
python scripts/train.py --config configs/v7_0_base_dropin.yaml --smoke-synthetic --smoke-steps 2 --epochs 2 --tile-size 128 --out-dir runs/smoke_v7_0

# Обучение на готовых шардах с тегом изменения, реальным holdout-canary и экспортом ONNX
python scripts/train.py \
  --config configs/v7_5_multilabel_base.yaml \
  --train-dir data/shards/train \
  --val-dir data/shards/val \
  --out-dir runs/v7_5_try1 \
  --init-from runs/v7_0/best.pt \
  --holdout-scans-dir data/holdout_scans \
  --change-tag switch-sigmoid-32 \
  --change-category architecture \
  --notes "Переход на 32 класса Sigmoid" \
  --export-onnx
```

### 3. Обучение в Vertex AI (`A100` / `H100`, Spot)

Однократная подготовка GCP:
1. Проект с billing-аккаунтом, куда зачисляются кредиты AI Ultra (`developers.google.com/program/my-benefits`); включить **Vertex AI API**, **Cloud Build API**, **Artifact Registry API**.
2. Квоты GPU для custom training в регионе (по умолчанию `europe-west4`): `Custom model training Nvidia A100 GPUs per region` / `... A100 80GB ...` / `... H100 ...` и отдельно Spot-квоты (`Preemptible ...`; у нового проекта `0`).
3. Бакет в том же регионе и авторизация: `gcloud storage buckets create gs://<bucket> --location=europe-west4`, `gcloud auth login`, `gcloud config set project <project>`.

```bash
# 1) Один раз собрать образ и загрузить шарды в GCS
python scripts/vertex_submit.py build-image --project YOUR_PROJECT --region europe-west4
python scripts/vertex_submit.py upload-shards --local data/shards --bucket gs://YOUR_BUCKET

# 2) Отправить задачу обучения (Spot с авто-резюмом при перезапуске)
python scripts/vertex_submit.py submit \
  --project YOUR_PROJECT --region europe-west4 --bucket gs://YOUR_BUCKET \
  --config configs/v7_8_multitask_large.yaml --gpu a100-80 --strategy spot --export

# 3) Смотреть логи задачи
python scripts/vertex_submit.py logs --project YOUR_PROJECT --region europe-west4 --job JOB_ID
```

- `--gpu`: `a100-40` (`a2-highgpu-1g`), `a100-80` (`a2-ultragpu-1g`), `h100-80` (`a3-highgpu-1g`, обычно только со `--strategy spot` или `flex-start`).
- `--strategy`: `on-demand` (по умолчанию), `spot`, `flex-start` (ждёт свободную мощность до `--max-wait-hours`); `--dry-run` сохраняет spec в `runs/vertex/*.json` без запуска.
- Ориентировочный бюджет (on-demand + наценка Vertex; сверить в Pricing Calculator): `A100 40 ГБ` ≈ `$4/ч`, `A100 80 ГБ` ≈ `$5–6/ч`, `H100` ≈ `$11–13/ч`; Spot в 2–3× дешевле (`$100/мес` кредитов ≈ `20–25 ч` on-demand или `50+ ч` на Spot для A100 40 ГБ).

---

## Мониторинг и телеметрия

Телеметрия пишется автоматически в `runs/<run_id>/` (`run_manifest.json`, `heartbeat.json`, `steps.jsonl`, `epochs.jsonl`, `alerts.jsonl`, `tb/`) при каждом запуске `train.py` / `train_local.py` / `vertex_entry.py`. Подробная спецификация, формулы и статусы светофора — в [docs/MONITORING.md](docs/MONITORING.md).

```bash
# Опционально: установить TensorBoard (+ DVCLive через ".[monitoring-full]")
uv pip install -e ".[monitoring]"

# 1. Живые графики во время обучения
tensorboard --logdir runs

# 2. Сводка в консоли, HTML-отчёт, watchdog и бэктестинг
python scripts/monitor_report.py --runs-dir runs --registry registry --out runs/report.html
python scripts/monitor_report.py --runs-dir runs --check-watchdog --no-html
python scripts/monitor_report.py --runs-dir runs --registry registry --backtest --out runs/report.html

# 3. Зафиксировать эволюцию прогона в Git (registry/<run_id>.json, ~3–6 КБ без весов и сканов)
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --change-tag v7-0-base --register-run --export
# или вручную для готового прогона:
python scripts/monitor_report.py --record-run runs/<run_id> --registry registry --no-html

# 4. Перенос лёгкой телеметрии (tb/, *.jsonl, без .pt и canary/) между машинами через GCS или общую папку
python scripts/monitor_report.py --runs-dir runs --push-telemetry gs://YOUR_BUCKET/runs --no-html
python scripts/monitor_report.py --runs-dir runs --pull-telemetry gs://YOUR_BUCKET/runs --registry registry --out runs/report.html
```

- На новой машине после `git pull` отчёт `monitor_report.py` автоматически восстанавливает кривые, прогнозы, `--backtest`, матрицу масштабирования `2×2` и `Readiness Radar` прямо из `registry/*.json` (даже при пустой `runs/`).
- Замер ONNX-бейзлайна (`--eval-onnx-baseline`) и запись Go E2E приёмки (`--record-go-eval`) также пишутся в `registry/<run_id>.json` — см. примеры и флаги в [docs/MONITORING.md](docs/MONITORING.md).
