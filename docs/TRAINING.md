# Обучение `dieza-unet-v7+`: три среды

| Среда | Роль | Железо | Что запускаем | Точка входа |
|---|---|---|---|---|
| **1. Локальная рабочая станция** | **Основное обучение** | GPU с `64 ГБ` VRAM (NVIDIA CUDA / AMD ROCm / Intel XPU / Apple MPS) | сборка полного датасета PDMX на всех ядрах CPU; Фазы `v7.0`, `v7.5`; `v7.8`/`v8.0` при `batch=8 × grad_accum=2` | `scripts/train_local.py` |
| **2. Google Colab (бесплатный)** | Только smoke / пробный прогон | `T4 16 ГБ` | `smoke_synthetic` и `BUILD_PROFILE="trial"` — проверить, что пайплайн живой. Полноценное обучение на `T4` (`batch=2 × 8`, обрывы сессий) смысла не имеет | `notebooks/train_colab.ipynb` |
| **3. Vertex AI (кредиты Google AI Ultra)** | Тяжёлые прогоны | `A100 40 ГБ`, `A100 80 ГБ`, `H100 80 ГБ` (1 GPU) | `v7.8-Large` + Text Head, `v8.0` Noisy Student, полные прогоны, когда локальная карта занята | `scripts/vertex_submit.py` → `scripts/vertex_entry.py` |

Общий код всех трёх сред — [`src/dieza_unet_v7/launch.py`](../src/dieza_unet_v7/launch.py):

- **пресеты `batch_size × grad_accum` по объёму VRAM** (`16gb`, `24gb`, `40gb`, `64gb`, `80gb`); эффективный батч везде `16` — под него подобраны `lr` в `configs/*.yaml`;
- **авто-резюм** из `<run-dir>/last.pt` (повторный запуск с тем же именем продолжает обучение);
- **OOM back-off:** при нехватке памяти батч автоматически делится пополам, `grad_accum` удваивается, обучение продолжается с последнего чекпоинта;
- проверка, что `dieza_unet_v7.data` импортируется (устаревший fallback `TarShardOMRDataset` удалён — `train.py` падает fail-fast);
- перенос весов между фазами через `--init-from <best.pt>` (срез `24 → 32`, prior bias `-4.6`, сброс `ema.num_updates = 0`).

| Конфиг | `40gb` (A100 40) | `64gb` (локально) | `80gb` (A100 80 / H100) |
|---|---|---|---|
| `v7_0_base_dropin` | `16 × 1` | `16 × 1` | `16 × 1` |
| `v7_5_multilabel_base` | `16 × 1` | `16 × 1` | `16 × 1` |
| `v7_5_multilabel_large` | `8 × 2` | `8 × 2` | `16 × 1` |
| `v7_8_multitask_large` | `8 × 2` | `8 × 2` | `16 × 1` |
| `v8_0_realscan_large` | `8 × 2` | `8 × 2` | `16 × 1` |

> Пресеты — стартовая оценка. Первая эпоха покажет реальный запас памяти; переопределение — `--batch-size` / `--grad-accum`.

---

## 1. Локальная рабочая станция (64 ГБ)

Установка (Python 3.11, `uv`):

```bash
uv venv --python 3.11
# PyTorch под свою карту: CUDA (NVIDIA), ROCm (AMD, Linux) или XPU (Intel) — см. pytorch.org/get-started
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/<cu124|rocm6.2|xpu>
uv pip install -e ".[train,data,dev]" onnxconverter-common
```

Датасет — один раз, локально, без таймаутов Colab (качает `PDMX.csv` + `mxl.tar.gz` с Zenodo в `data/pdmx_raw/`, фильтрует, делит train/val/test без утечек и рендерит шарды в `data/shards/`):

```bash
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml \
    --build-pdmx --max-scores 8000 --build-only
```

Либо взять готовые шарды с Google Drive (`MyDrive/dieza-unet-v7/shards/{train,val,test}`) в `data/shards/`.

Обучение (профиль выбирается по VRAM автоматически):

```bash
python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --export     # Фаза 1
python scripts/train_local.py --config configs/v7_5_multilabel_base.yaml --export # Фаза 2
python scripts/train_local.py --config configs/v7_8_multitask_large.yaml --export # Фаза 3
python scripts/train_local.py --config configs/v7_5_multilabel_base.yaml --dry-run  # только показать профиль и команды
```

- Результаты: `runs/<config>-local/` (`last.pt`, `best.pt`, `history.jsonl`, `visuals/`, `launch_info.json`), ONNX — `runs/<config>-local/exports/`.
- Прерванный прогон продолжается той же командой; `--force-restart` начинает заново.
- Apple MPS не сообщает объём памяти — укажите `--profile 64gb` явно. На MPS обучение идёт в FP32; BF16 AMP включён для CUDA/ROCm (cc ≥ 8.0) и Intel XPU (см. `U-31`).

## 2. Google Colab — только smoke / проба

`notebooks/train_colab.ipynb`: `DATA_MODE="smoke_synthetic"` (2 мин) или `DATA_MODE="build_pdmx_in_colab"` + `BUILD_PROFILE="trial"` (1000 партитур) — проверка, что свежий `main` собирается, рендерит и экспортирует ONNX. Прогоны пишутся в `runs/<config>_smoke` / `runs/<config>_trial` и не мешают настоящим. Боевое обучение в Colab не планируется.

## 3. Vertex AI (A100 / H100)

Однократная подготовка GCP:

1. Проект с billing-аккаунтом, куда зачисляются кредиты AI Ultra (`developers.google.com/program/my-benefits`); включить **Vertex AI API**, **Cloud Build API**, **Artifact Registry API**.
2. Квота GPU для custom training в регионе (по умолчанию `europe-west4`): `Custom model training Nvidia A100 GPUs per region` / `... A100 80GB ...` / `... H100 ...` (у нового проекта `0`), отдельно — Spot-квоты (`Preemptible ...`).
3. Бакет в том же регионе: `gcloud storage buckets create gs://<bucket> --location=europe-west4`.
4. Рабочий `gcloud` (или Cloud Shell): `gcloud auth login`, `gcloud config set project <project>`.

Запуск:

```bash
# образ (Cloud Build, ~10–15 мин, один раз на изменение кода)
python scripts/vertex_submit.py build-image --project <project>

# шарды -> gs://<bucket>/shards/{train,val,test}
python scripts/vertex_submit.py upload-shards --local data/shards --bucket gs://<bucket>

# обучение: v7.8-Large на A100 80GB, Spot (дешевле, при вытеснении job перезапускается и продолжает с last.pt)
python scripts/vertex_submit.py submit --project <project> --bucket gs://<bucket> \
    --config configs/v7_8_multitask_large.yaml --gpu a100-80 --strategy spot --export

# логи
python scripts/vertex_submit.py logs --project <project> --job <JOB_ID>
```

- `--gpu`: `a100-40` (`a2-highgpu-1g`), `a100-80` (`a2-ultragpu-1g`), `h100-80` (`a3-highgpu-1g`; обычно доступен только со `--strategy spot` или `flex-start`).
- `--strategy`: `on-demand` (по умолчанию), `spot`, `flex-start` (ждёт свободную мощность до `--max-wait-hours`).
- Результаты: `gs://<bucket>/runs/<run-name>/` (`last.pt`, `best.pt`, `history.jsonl`, `exports/*.onnx`). Повторный `submit` с тем же `--run-name` продолжает обучение.
- `--dry-run` печатает spec задания (сохраняется в `runs/vertex/*.json`) и команды `gcloud` без запуска.
- Внутри job бакет смонтирован как `/gcs/<bucket>` (Cloud Storage FUSE): шарды копируются на локальный SSD VM, а чекпоинты (`last.pt`, `history.jsonl`) и ONNX-экспорты пишутся на локальный SSD (`/tmp/dieza/run`) и синхронизируются в `gs://<bucket>/runs/<run-name>/` асинхронно через `google-cloud-storage` SDK (`best.pt` обновляется серверным `copy_blob`/`rewrite`; остатки для Spot grace `< 30 с` — гонка `*.upload_stage` и прямой `SIGTERM`/`SIGINT` в `vertex_entry.py` — отслеживаются в `U-19` в [trouble.md](trouble.md)).

Бюджет (ориентировочно, on-demand + наценка Vertex; сверить в Pricing Calculator): `A100 40 ГБ` ≈ `$4/ч`, `A100 80 ГБ` ≈ `$5–6/ч`, `H100` ≈ `$11–13/ч`; Spot в 2–3 раза дешевле. `$100/мес` кредитов ≈ `20–25 ч` A100 40 ГБ on-demand или `50+ ч` на Spot.

## Приёмка модели (для всех сред)

ONNX обязан пройти паритет `PyTorch EMA vs onnxruntime` (`max_abs_diff < 1e-4`, проверяется в `scripts/export_model.py`), затем — локальная регрессия в `dieza-omr` (`sosna_eval`, `probev36`, `T-viskov`) до переноса в прод.
