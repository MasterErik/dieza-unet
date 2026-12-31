# dieza-unet-v7+ — R&D и обучение нового поколения OMR + встроенного OCR текста

Репозиторий разработки, подготовки данных (`PDMX` + XML-инъекция кириллицы/церковнославянского), обучения на GPU (**локальная рабочая станция 64 ГБ** · **Vertex AI A100/H100** · Colab для smoke) и экспорта ONNX-моделей семейства **`dieza-unet-v7+`**.

- **Базовая рабочая модель для сравнения:** `dieza-unet-v6.onnx` (`~7.76M` пар., 24 класса, softmax, внешний Tesseract).
- **Полный архитектурный и учебный план:** [docs/DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md).
- **Мониторинг обучения и прогноз развития модели:** [docs/MONITORING.md](docs/MONITORING.md) (инженерная спецификация) и [docs/MONITORING_THEORY.md](docs/MONITORING_THEORY.md) (справочник формул с примерами).
- **План чистки и упрощения архитектуры (когда применять):** [docs/CLEANUP_PLAN.md](docs/CLEANUP_PLAN.md).
- **Отклонённые модели распознавания** (почему готовые VLM `PaddleOCR-VL-1.8` и `Qwen3-VL-2B` не подошли для OMR): [docs/archive/](docs/archive/).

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

## Как пользоваться мониторингом

Подробный дизайн описан в [docs/MONITORING.md](docs/MONITORING.md), математика кривых и прогнозов — в [docs/MONITORING_THEORY.md](docs/MONITORING_THEORY.md).

### Что пишется автоматически в `runs/<run_id>/`

При каждом запуске `scripts/train.py` (в том числе через `train_local.py` и `vertex_entry.py`) без дополнительных настроек создаётся канонический журнал:

- `run_manifest.json` — паспорт прогона (`run_id`, `attempt_id`, `epochs_planned`, `git_sha`, хэш конфига, отпечаток датасета, `parent_run_id`, `change_tag`, `change_category`).
- `heartbeat.json` — атомарно обновляемый пульс состояния для внешнего watchdog (`state`, `started_utc`, `last_progress_utc`, `attempt_id`, `epoch`/`global_step`/`microbatch_step`, `last_synced_ckpt_step`, `sync_consecutive_failures`, `last_sync_error`; строго скалярные метаданные без изображений и путей).
- `steps.jsonl` — телеметрия внутри эпохи каждые `--step-log-every` применённых шагов оптимизатора (`timestamp_utc`, `microbatch_step`, `global_step`, `last_synced_ckpt_step`, нормы градиентов по головам, `% clipping`, `data_wait_ratio`, VRAM, `nan_skipped`).
- `epochs.jsonl` — корпусные сырые `(TP, FP, FN)` по всем классам и `V7_TO_V6_FOLD`, `epochs_completed`/`epochs_planned`, якорные метрики (`mIoU_v6_core5`, `mIoU_v6_all23`), per-stratum IoU, `ema_vs_raw_gap`, диагностика OCR (`diacritic_acc`, `ctc_blank_ratio` без padding, `ctc_empty_pred_ratio`, `ocr_errors_top20`), canary (`uncertain_frac`, `epoch_stability_iou`) и онлайн-прогноз `forecast`.
- `alerts.jsonl` — журнал аварийных и диагностических алертов M1 (`RED_DIVERGENCE`, `NaN`/`Inf`, `SIGTERM` при вытеснении Spot VM, сбои синка; синхронизируется и восстанавливается в GCS, сбой доставки не останавливает обучение).
- `tb/` — события TensorBoard (если установлен `tensorboard`), `visuals/` и `canary/` — локальные PNG-оверлеи.

### Установка опциональных зависимостей мониторинга

```bash
uv pip install -e ".[monitoring]"       # TensorBoard
uv pip install -e ".[monitoring-full]"  # TensorBoard + DVCLive
```

### Полезные флаги мониторинга при запуске обучения

```bash
python scripts/train.py \
  --config configs/v7_8_multitask_large.yaml \
  --train-dir data/shards/train --val-dir data/shards/val --out-dir runs/v7_8_run1 \
  --change-tag head3-ocr-v1 --change-category head \
  --holdout-scans-dir data/holdout_scans \
  --raw-val-every 5 \
  --dvclive \
  --alert-webhook https://your-webhook.example/hook
```

- `--change-tag` / `--change-category` / `--notes` — подпись вехи на макро-графике развития (`baseline`, `data`, `architecture`, `loss`, `head`, `hyperparams`, `metric_formula`, `postprocess`).
- `--holdout-scans-dir` — папка с реальными хоровыми сканами для canary (`uncertain_frac`, энтропия, межэпоховая стабильность `epoch_stability_iou`).
- `--raw-val-every N` — раз в `N` эпох сравнивает raw-веса с EMA (`ema_vs_raw_gap`; `0` отключает).
- `--dvclive` — включает `DVCLiveSink` (строго числовые скаляры → `<out-dir>/dvclive/`).
- `--alert-webhook URL` / `--no-alerts` — отправка алертов на webhook (только скаляры и метаданные; сканы, пиксели и пути к защищённым файлам никогда не передаются).
- `--no-tensorboard` — отключить `TensorBoardSink`.

### 1. Живые графики в TensorBoard

```bash
tensorboard --logdir runs
```

### 2. Сводка в консоли, светофор, watchdog, бэктестинг и интерактивный HTML-отчёт

```bash
# Консольный светофор + автономный Plotly-отчёт runs/report.html (читает Git-реестр registry/)
python scripts/monitor_report.py --runs-dir runs --registry registry --out runs/report.html

# Открыть готовый отчёт сразу во вкладке Pane
python scripts/monitor_report.py --runs-dir runs --registry registry --out runs/report.html --open-in-pane

# Только консольная сводка (без генерации HTML)
python scripts/monitor_report.py --runs-dir runs --registry registry --no-html

# Внешний watchdog: проверить зависание и отставание синхронизации по heartbeat.json
python scripts/monitor_report.py --runs-dir runs --check-watchdog

# Rolling-origin бэктестинг прогноза (25% / 40% / 60% истории против наивного бейзлайна)
python scripts/monitor_report.py --runs-dir runs --backtest

# Ретроспективный пересчёт mIoU_rare по другому набору классов из сырых TP/FP/FN (в границах матрицы §3.1)
python scripts/monitor_report.py --runs-dir runs --recompute-rare-classes Sharp,Flat,Natural,Dot,Flag
```

Отчёт строит ожидаемую траекторию из [configs/monitoring/expected_trajectories.yaml](configs/monitoring/expected_trajectories.yaml), ансамблевый прогноз выхода на gate, **5-осевой Readiness Radar**, графики canary, таблицу топ-20 худших слов OCR (`GT | Pred | Edits | CER`), панель алертов и выставляет статус светофора:
- `WARMUP` — «недостаточно данных» до окончания прогрева (`t <= t_warm`, например эпохи `1..5` в 10-эпоховой `v8.0`);
- `GREEN` — прогон идёт в коридоре нормы;
- `BLUE_CHECK_LEAK` — метрика подозрительно выше прогноза (проверить утечку данных или формулу);
- `YELLOW_DIAGNOSTIC` — диагностическое предупреждение (скачок `val_loss > +25%`, высокий `ctc_blank_ratio` с подтверждением по `ctc_empty_pred_ratio`/`oracle_cer`), требует проверки;
- `YELLOW_CHECK_GATE` — рекомендательный запрос на проверку при `P_gate < 0.10` до валидации прогноза бэктестингом (`--backtest`);
- `YELLOW_PLATEAU` / `YELLOW_DOMAIN_DRIFT` — плато или расхождение синтетики и реальных сканов (canary);
- `RED_UNDERPERFORM` / `RED_DIVERGENCE` — устойчивое отставание от траектории или авария (`NaN`/`Inf` в лоссе/весах, повторные NaN-пропуски без перезаписи последнего исправного чекпоинта).

### 3. Фиксация бейзлайна ONNX (`v6`) и Go-приёмки в Git-реестре `registry/`

Сводки по релизам, ONNX-бейзлайнам и Go-приёмке хранятся в версионируемых Git-файлах **`registry/<run_id>.json`** (по одному на запуск, без конфликта с `/runs/` в `.gitignore`; `monitor_report.py` агрегирует их автоматически, а legacy `.jsonl` по-прежнему поддерживается при явном указании файла в `--registry`).

```bash
# 1) Model-level ONNX evaluation: замерить замороженный ONNX-бейзлайн на val-шардах
python scripts/monitor_report.py \
  --eval-onnx-baseline models/dieza-unet-v6.onnx \
  --val-dir data/shards/val \
  --baseline-out-dir runs/baseline_v6 \
  --registry registry

# 2) End-to-End Go MusicXML evaluation: записать Go-приёмку, разбор и provenance в registry/<run_id>.json
python scripts/monitor_report.py \
  --runs-dir runs \
  --registry registry \
  --record-go-eval \
  --run-id v7_5_try1 \
  --go-phase v7.5 \
  --sosna-score "334/449" \
  --exact-measures "42/48" \
  --probev36 "35/36" \
  --ort-max-abs-diff 4.2e-5 \
  --latency-ms 42.0 \
  --weights-sha256 "<sha256_onnx>" \
  --reference-sha256 "<sha256_ref_musicxml>" \
  --go-builder-version "omr-engine@<git_sha>" \
  --tiling-params "tile=768,overlap=128,blend=hann,dpi=300" \
  --closed-tickets T-yo,T-slur \
  --out runs/report.html
```

В записи Go E2E отдельно от сырой дроби `--sosna-score` фиксируются разбор по партиям (`P1–P3` / ритм / смещение `P4`), доля полностью верных тактов (`--exact-measures`), двухточечная верификация лиг (обе головки связи) и provenance-метаданные (`weights_sha256`, `reference_sha256`, `go_builder_version`, `tiling_params`) — это заполняет 5-ю ось `real_e2e` на Readiness Radar без смешивания с model-level ONNX-оценкой.

### 4. Сохранение эволюции модели и телеметрии между машинами

Чтобы при развёртывании на новой машине сразу видеть полную эволюцию модели (`v6 → v7.0 → v7.5a → v7.5b → v7.8 → v8.0`), используются два дополняющих слоя:

1. **Git-реестр `registry/<run_id>.json` (работает сразу после `git pull` без облака и без `runs/`):**
   Каждый значимый прогон обучения сохраняет компактную скалярную сводку + кривую по эпохам `epoch_curve` (~3–6 КБ, без весов, изображений и путей к защищённым сканам). На новой машине `monitor_report.py` автоматически восстанавливает из `registry/` траектории обучения, прогнозы, `--backtest`, матрицу масштабирования `2×2` (`N×D`), макро-таймлайн ERR и 5-осевой Readiness Radar.
   ```bash
   # Автоматическая фиксация в registry/<run_id>.json при завершении обучения:
   python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --change-tag v7-0-base --register-run --export
   # Или вручную для уже завершённого прогона:
   python scripts/monitor_report.py --record-run runs/v7_0_base_dropin-local --registry registry --no-html
   # Затем закоммитить и запушить registry/<run_id>.json в Git.
   ```
2. **Лёгкая телеметрия (`tb/` для TensorBoard, `steps.jsonl`, полные `epochs.jsonl`, `heartbeat.json`, `alerts.jsonl`) через GCS или общую папку (без `.pt`/`.onnx`/`canary/`):**
   ```bash
   # Отправить лёгкую телеметрию с обучающей машины в бакет GCS или общую папку:
   python scripts/monitor_report.py --runs-dir runs --push-telemetry gs://YOUR_BUCKET/runs --no-html

   # На новой машине подтянуть только лёгкую телеметрию и открыть TensorBoard / report.html:
   python scripts/monitor_report.py --runs-dir runs --pull-telemetry gs://YOUR_BUCKET/runs --registry registry --out runs/report.html
   tensorboard --logdir runs
   ```
