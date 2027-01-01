# Хранение данных, моделей и синхронизация между машинами (`Git` · `Google Drive` · `GCS`)

**Назначение:** единая схема раскладки артефактов для двух разработчиков (`MasterErik` на Windows и `ddkolja` на macOS `M2 Max`), Google Colab и Vertex AI.  
**Конфиг синка:** [configs/sync/drive_sync.yaml](../configs/sync/drive_sync.yaml) · **Скрипт:** [scripts/sync_drive.py](../scripts/sync_drive.py) · **Мониторинг:** [MONITORING.md](MONITORING.md)

---

## 1. Принцип разделения: что где хранится

| Категория файлов | Локальный путь в репо | Где хранится | Как синхронизируется |
|---|---|---|---|
| Код, конфиги, доки, Git-реестр метрик | `src/`, `scripts/`, `configs/`, `docs/`, `registry/*.json` | **Git** (`MasterErik/dieza-unet`) | `git pull` / `git push` |
| Структура каталогов | `data/**/.gitkeep`, `models/.gitkeep`, `runs/.gitkeep`, `checkpoints/.gitkeep`, `exports/.gitkeep` | **Git** | Создаются автоматически при `git clone` |
| Мелкие метаданные данных и лёгкая телеметрия прогонов | `data/pdmx/download_report.json`, `data/pdmx/shards/build_summary.json`, `runs/**/{run_manifest,heartbeat,launch_info,export_report}.json`, `runs/**/{epochs,history,steps,alerts}.jsonl`, `runs/**/tb/events.out.tfevents.*` | **Git** *(+ опц. Drive/GCS)* | `git pull` / `git push` *(без `.pt`, `.onnx`, `.tar` и PNG)* |
| Боевые и пробные шарды PDMX (`WebDataset .tar`) | `data/shards/{train,val,test}/*.tar`, `data/pdmx/shards/{train,val,test}/*.tar` | **Google Drive** (`dieza-unet-v7/shards/`, `dieza-unet-v7/pdmx/shards/`) + **GCS** для Vertex AI | `python scripts/sync_drive.py pull` / `push` |
| Зафиксированный сплит-манифест PDMX (`~7 МБ`) | `data/pdmx/manifest.csv` | **Google Drive** (`dieza-unet-v7/pdmx/manifest.csv`) | `python scripts/sync_drive.py pull --groups pdmx_manifest` |
| Исходный архив PDMX (`~2.1 ГБ`) | `data/pdmx/raw/{PDMX.csv,mxl.tar.gz}` | **Google Drive** (`dieza-unet-v7/pdmx/raw/`) *(опц., либо Zenodo)* | `python scripts/sync_drive.py pull --groups pdmx_raw` |
| Дополнительные открытые сборники нот (исходники, `~4.1 ГБ`, 145 архивов) | — *(локально не держать)* | **GCS** `dieza-unet-v7/pdmx/extra_sources/` (список и лицензии второй части: `SOURCES_2.csv`) | Читать из GCS при сборке. Форматы `kern` / MuseScore / MEI / LilyPond / MusicXML: до сборки перевести в MusicXML, убрать повторы и произведения закрытого теста (`configs/holdout_closed.json`). Часть архивов содержит только программы или разметку без нот |
| Незаконченная сборка страниц `v7.5` (1353 из 6986 партитур) | — | **GCS** `dieza-unet-v7/pdmx/shards_v7_5_partial/` | В обучение не брать до окончания сборки |
| Веса и экспорты ONNX (`dieza-unet-v6.onnx`, `v7+`) | `models/*.onnx`, `exports/**` | **Google Drive** (`dieza-unet-v7/models/`, `dieza-unet-v7/exports/`) | `python scripts/sync_drive.py pull --groups models exports` |
| Чекпоинты обучения (`best.pt`, `last.pt`) | `runs/<run_id>/{best,last}.pt` | **Google Drive** (`dieza-unet-v7/runs/`) и/или **GCS** (`gs://<bucket>/runs/`) | `python scripts/sync_drive.py pull --groups runs` |
| Защищённые авторским правом сканы, оверлеи, секреты | `data/holdout_scans/`, `tests/fixtures/*.{pdf,png,jpg}`, `runs/**/canary/`, `runs/**/visuals/`, `runs/pseudo_v6_smoke/`, `runs/baseline_v6/*.png`, `.env*` | **Строго локально** *(никогда не попадают ни в Git, ни в Drive, ни в GCS)* | Блокируется и в [`.gitignore`](../.gitignore), и в `scripts/sync_drive.py` |

---

## 2. Структура общей папки на Google Drive

Единое имя корневой папки на всех машинах (Windows, macOS, Colab, `rclone`): **`dieza-unet-v7`**.

```text
Google Drive / dieza-unet-v7/
├── shards/
│   ├── train/                   # боевые WebDataset .tar (train-000000.tar, ...)
│   ├── val/                     # замороженный val-шард
│   └── test/
├── pdmx/
│   ├── manifest.csv             # зафиксированный сплит (6986 партитур для v7.0 → v7.5a)
│   ├── shards/{train,val,test}/ # локальные/пробные шарды PDMX
│   └── raw/                     # опционально: PDMX.csv + mxl.tar.gz (~2.1 ГБ)
├── models/
│   └── dieza-unet-v6.onnx       # бейзлайн v6 + релизные v7+ .onnx
├── exports/
│   └── <experiment>/            # dieza-v7-vision*.onnx, dieza-v7-text*.onnx, export_report.json
└── runs/
    └── <experiment>/            # best.pt, last.pt, jsonl/tb (без canary/, visuals/, сканов)
```

---

## 3. Как подтянуть или выгрузить файлы (`scripts/sync_drive.py`)

Скрипт поддерживает 4 бэкенда (`--backend auto` выбирает первый доступный в порядке `gcs → drive-dir → rclone → gdown`):

### Быстрая проверка состояния
```bash
python scripts/sync_drive.py status
```

### Вариант 1 (Рекомендуемый) — Google Cloud Storage (`gs://<bucket>`) + ключ Service Account
Решает лимит `15 ГБ` личного Google Drive напарника навсегда: квота и оплата идут с вашего GCP-проекта (кредиты AI Ultra), а шарды и чекпоинты напрямую доступны на Windows, macOS `M2 Max` и в Vertex AI.

#### Однократная настройка бакета и ключа прямого доступа (владелец GCP-проекта)
```bash
# 1. Включить API и создать закрытый бакет в регионе Vertex AI (europe-west4)
CLOUDSDK_METRICS_ENVIRONMENT="${CLOUDSDK_METRICS_ENVIRONMENT:+$CLOUDSDK_METRICS_ENVIRONMENT }gcs-skills gcs-skills/1.0 (skill:google-cloud-storage-basics)" \
gcloud services enable storage.googleapis.com --project YOUR_PROJECT --quiet

CLOUDSDK_METRICS_ENVIRONMENT="${CLOUDSDK_METRICS_ENVIRONMENT:+$CLOUDSDK_METRICS_ENVIRONMENT }gcs-skills gcs-skills/1.0 (skill:google-cloud-storage-basics)" \
gcloud storage buckets create gs://YOUR_BUCKET \
  --project=YOUR_PROJECT \
  --location=europe-west4 \
  --uniform-bucket-level-access \
  --public-access-prevention

# 2. Создать отдельный Service Account и выдать права СТРОГО на этот бакет (не на весь проект!)
gcloud iam service-accounts create dieza-sync \
  --project=YOUR_PROJECT \
  --display-name="dieza-unet shared storage sync"

CLOUDSDK_METRICS_ENVIRONMENT="${CLOUDSDK_METRICS_ENVIRONMENT:+$CLOUDSDK_METRICS_ENVIRONMENT }gcs-skills gcs-skills/1.0 (skill:google-cloud-storage-basics)" \
gcloud storage buckets add-iam-policy-binding gs://YOUR_BUCKET \
  --member="serviceAccount:dieza-sync@YOUR_PROJECT.iam.gserviceaccount.com" \
  --role="roles/storage.objectUser"

# 3. Выпустить JSON-ключ (передать напарнику ВНЕ Git — в личку/1Password; в .gitignore он заблокирован)
gcloud iam service-accounts keys create dieza-sync-sa-key.json \
  --iam-account="dieza-sync@YOUR_PROJECT.iam.gserviceaccount.com"
```

После создания впишите `gcs_uri: "gs://YOUR_BUCKET/dieza-unet-v7"` в [configs/sync/drive_sync.yaml](../configs/sync/drive_sync.yaml) (сам URI — не секрет).

#### Использование (Windows / macOS `M2 Max` / Linux)
```bash
# Установить SDK (один раз)
uv pip install -e ".[vertex]"

# Указать путь к выданному JSON-ключу (локально, вне репозитория!)
# macOS / Linux:
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/dieza-unet/dieza-sync-sa-key.json"
# Windows PowerShell:
# $env:GOOGLE_APPLICATION_CREDENTIALS = "$env:USERPROFILE\.config\dieza-unet\dieza-sync-sa-key.json"

# Подтянуть базовый набор (shards, pdmx_shards, pdmx_manifest, models, exports)
python scripts/sync_drive.py pull --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7

# Выгрузить свои шарды/модели/чекпоинты (сначала preview через --dry-run)
python scripts/sync_drive.py push --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7 --dry-run
python scripts/sync_drive.py push --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7
python scripts/sync_drive.py push --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7 --groups runs

# Можно также передать ключ явным флагом без переменной окружения:
python scripts/sync_drive.py pull --backend gcs --gcs-uri gs://YOUR_BUCKET/dieza-unet-v7 --gcs-credentials ~/.config/dieza-unet/dieza-sync-sa-key.json
```

*(Если `gcs_uri` прописан в `configs/sync/drive_sync.yaml` или в `DIEZA_GCS_URI`, флаги `--backend gcs --gcs-uri ...` можно опускать — достаточно `python scripts/sync_drive.py pull` / `push`.)*

### Вариант 2 — Google Drive for Desktop (Windows / macOS / Colab)
Если на машине стоит Google Drive for Desktop и общая папка `dieza-unet-v7` добавлена в «Мой диск» (или в «Общие диски»), скрипт находит её автоматически (можно также задать `--drive-dir` или переменную среды `DIEZA_DRIVE_DIR`):

```bash
# Подтянуть базовый набор (shards, pdmx_shards, pdmx_manifest, models, exports)
python scripts/sync_drive.py pull

# Выгрузить свои шарды и модели напарнику (сначала можно проверить с --dry-run)
python scripts/sync_drive.py push --dry-run
python scripts/sync_drive.py push

# Дополнительно подтянуть чекпоинты runs/ или исходники PDMX (2.1 ГБ)
python scripts/sync_drive.py pull --groups runs
python scripts/sync_drive.py pull --groups pdmx_raw
python scripts/sync_drive.py pull --all

# Явный путь (если Drive смонтирован нестандартно)
python scripts/sync_drive.py pull --drive-dir "G:/My Drive/dieza-unet-v7"
```

### Вариант 3 — `rclone` (без установки Drive Desktop, удобно на macOS / Linux / Windows)
Один раз настроить remote `gdrive` командой `rclone config` (тип `drive`), после чего:

```bash
python scripts/sync_drive.py pull --backend rclone --rclone-remote gdrive:dieza-unet-v7
python scripts/sync_drive.py push --backend rclone --rclone-remote gdrive:dieza-unet-v7
```

*(Можно сохранить в `DIEZA_RCLONE_REMOTE=gdrive:dieza-unet-v7`, тогда `--rclone-remote` передавать не нужно.)*

### Вариант 4 — `gdown` по ID папок Google Drive (только скачивание `pull`)
1. Создайте общую папку `dieza-unet-v7` на Google Drive и откройте доступ напарнику.
2. Впишите ID подпапок (из ссылки `https://drive.google.com/drive/folders/<FOLDER_ID>`) в секцию `gdrive_folder_ids` файла [configs/sync/drive_sync.yaml](../configs/sync/drive_sync.yaml) и закоммитьте конфиг.
3. Напарник ставит `gdown` (`uv pip install -e ".[drive]"`) и запускает:
   ```bash
   python scripts/sync_drive.py pull --backend gdown
   # или разово для одной группы:
   python scripts/sync_drive.py pull --backend gdown --groups models --folder-id <FOLDER_ID>
   ```

---

## 4. Чеклист старта на новой машине (для напарника)

```bash
git clone https://github.com/MasterErik/dieza-unet.git
cd dieza-unet
uv venv --python 3.11
# установить torch + зависимости (см. README.md)

# 1. Проверить структуру и подтянуть тяжёлые файлы (models, shards, manifest) с Google Drive
python scripts/sync_drive.py status
python scripts/sync_drive.py pull

# 2. Открыть историю метрик и TensorBoard сразу из Git + подтянутых логов
python scripts/monitor_report.py --runs-dir runs --registry registry --out runs/report.html
tensorboard --logdir runs
```

> **Инвариант приватности:** [`.gitignore`](../.gitignore) и `scripts/sync_drive.py` жёстко блокируют `canary/`, `holdout_scans/`, `real_scans/`, `cvat_hardest/`, `pseudo_v6_smoke/`, `tests/fixtures/*.{pdf,png,jpg}`, `*.pdf`, оверлеи Вискова и любые файлы секретов (`.env*`, `*token*`, `*client_secret*`). Защищённые авторским правом партитуры никогда не покидают локальную машину.
