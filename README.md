# dieza-unet-v7+ — R&D и обучение нового поколения OMR + встроенного OCR текста

Репозиторий разработки, подготовки данных (`PDMX` + XML-инъекция кириллицы/церковнославянского), обучения на GPU (**локальная рабочая станция 64 ГБ** · **Vertex AI A100/H100** · Colab для smoke) и экспорта ONNX-моделей семейства **`dieza-unet-v7+`** для проекта `dieza-omr`.

- **Базовая рабочая модель для сравнения:** `dieza-unet-v6.onnx` (`~7.76M` пар., 24 класса, softmax, внешний Tesseract).
- **Полный архитектурный и учебный план:** [docs/DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md).
- **Как обучать (три среды):** [docs/TRAINING.md](docs/TRAINING.md).
- **Мониторинг обучения и прогноз развития модели:** [docs/MONITORING.md](docs/MONITORING.md) (инженерная спецификация) и [docs/MONITORING_THEORY.md](docs/MONITORING_THEORY.md) (справочник формул с примерами).
- **Отклонённые модели распознавания** (почему готовые VLM `PaddleOCR-VL-1.8` и `Qwen3-VL-2B` не подошли для OMR): [docs/archive/](docs/archive/).

## Примеры запуска

### 1. Подготовка датасета PDMX и локальное обучение (GPU 64 ГБ)

```bash
# Собрать шарды PDMX один раз локально на всех ядрах CPU
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --build-pdmx --max-scores 8000 --build-only

# Запустить обучение с автоподбором профиля GPU, автодокачкой last.pt и экспортом ONNX
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --export

# Переход на следующую фазу (warm-start весов из предыдущего best.pt)
python scripts/train_local.py --config configs/v7_5_multilabel_base.yaml --init-from runs/v7_0_base_dropin-local/best.pt --export

# Dry-run: показать выбранный профиль GPU и итоговые команды без запуска
python scripts/train_local.py --config configs/v7_5_multilabel_large.yaml --dry-run
```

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

---

## Как пользоваться мониторингом

Подробный дизайн описан в [docs/MONITORING.md](docs/MONITORING.md), математика кривых и прогнозов — в [docs/MONITORING_THEORY.md](docs/MONITORING_THEORY.md).

### Что пишется автоматически в `runs/<run_id>/`

При каждом запуске `scripts/train.py` (в том числе через `train_local.py` и `vertex_entry.py`) без дополнительных настроек создаётся канонический журнал:

- `run_manifest.json` — паспорт прогона (`git_sha`, хэш конфига, отпечаток датасета, `parent_run_id`, `change_tag`, `change_category`).
- `steps.jsonl` — телеметрия внутри эпохи каждые `--step-log-every` шагов (нормы градиентов по головам, `% clipping`, `data_wait_ratio`, VRAM, `nan_skipped`).
- `epochs.jsonl` — сырые `(TP, FP, FN)` по всем классам и `V7_TO_V6_FOLD`, якорные метрики (`mIoU_v6_core5`, `mIoU_v6_all23`), per-stratum IoU, `ema_vs_raw_gap`, диагностика OCR (`diacritic_acc`, `ctc_blank_ratio`, `ocr_errors_top20`), canary (`uncertain_frac`, `epoch_stability_iou`) и онлайн-прогноз `forecast`.
- `alerts.jsonl` — журнал алертов (`RED_*`, `YELLOW_DOMAIN_DRIFT`, `NaN`/`Inf`, `SIGTERM` при вытеснении Spot VM; синхронизируется и восстанавливается в GCS).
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

### 2. Сводка в консоли, светофор и интерактивный HTML-отчёт

```bash
# Консольный светофор + автономный Plotly-отчёт runs/report.html
python scripts/monitor_report.py --runs-dir runs --out runs/report.html

# Открыть готовый отчёт сразу во вкладке Pane
python scripts/monitor_report.py --runs-dir runs --out runs/report.html --open-in-pane

# Только консольная сводка (без генерации HTML)
python scripts/monitor_report.py --runs-dir runs --no-html

# Ретроспективный пересчёт mIoU_rare по другому набору классов из сырых TP/FP/FN (без переобучения)
python scripts/monitor_report.py --runs-dir runs --recompute-rare-classes Sharp,Flat,Natural,Dot,Flag
```

Отчёт строит ожидаемую траекторию из [configs/monitoring/expected_trajectories.yaml](configs/monitoring/expected_trajectories.yaml), ансамблевый прогноз выхода на gate, **5-осевой Readiness Radar**, графики canary, таблицу топ-20 худших слов OCR (`GT | Pred | Edits | CER`), панель алертов и выставляет статус светофора:
- `GREEN` — прогон идёт в коридоре нормы;
- `BLUE_CHECK_LEAK` — метрика подозрительно выше прогноза (проверить утечку данных или формулу);
- `YELLOW_PLATEAU` / `YELLOW_DOMAIN_DRIFT` — плато или расхождение синтетики и реальных сканов (canary);
- `RED_UNDERPERFORM` / `RED_DIVERGENCE` — низкая вероятность дойти до gate или дивергенция/NaN (кандидат на раннюю остановку).

### 3. Фиксация бейзлайна ONNX (`v6`) и Go-приёмки в `runs/registry.jsonl`

```bash
# Замерить замороженный ONNX-бейзлайн (например, dieza-unet-v6.onnx) на val-шардах
python scripts/monitor_report.py \
  --eval-onnx-baseline models/dieza-unet-v6.onnx \
  --val-dir data/shards/val \
  --baseline-out-dir runs/baseline_v6 \
  --registry runs/registry.jsonl

# Записать результаты Go-приёмки (sosna_eval, probev36, ORT-паритет, тикеты) — заполняет ось real_e2e на Readiness Radar
python scripts/monitor_report.py \
  --runs-dir runs \
  --record-go-eval \
  --run-id v7_5_try1 \
  --go-phase v7.5 \
  --sosna-score "410/449" \
  --probev36 "35/36" \
  --ort-max-abs-diff 4.2e-5 \
  --latency-ms 42.0 \
  --closed-tickets T-yo,T-slur \
  --out runs/report.html
```
