# Система мониторинга, оценки и прогнозирования развития `dieza-unet-v7+`

**Статус:** единая спецификация, справочник формул и реализация (`v2.0`, 2026-12-31; объединяет исходную спецификацию, справочник формул и итоги ревью + перенос эволюции и телеметрии между машинами).  
**Связанные документы:** [registry/dieza-unet-v6.json](../registry/dieza-unet-v6.json) *(бейзлайн `v6`: Model-level ONNX + Go E2E)* · [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md) · [CLEANUP.md](CLEANUP.md) · [README.md](../README.md) · [trouble.md](trouble.md)

---

## Зачем нужна система и быстрая навигация

Разработка `dieza-unet-v7+` идёт поэтапно (`v6 → v7.0 → v7.5a → v7.5b → v7.8 → v8.0`) в трёх средах (локальная GPU 64 ГБ, Vertex AI `A100`/`H100` Spot, Colab smoke) силами двух разработчиков (`MasterErik` и `ddkolja`). Система решает четыре задачи: **живая диагностика обучения**, **сквозная сопоставимость при смене архитектуры и формул**, **математический прогноз траектории** и **приватность без vendor lock-in** (защищённые авторским правом партитуры никогда не покидают локальную машину).

| Вопрос | Раздел |
|---|---|
| Какие файлы и приёмники работают во время обучения? | [§1. Трёхслойная архитектура](#1-трёхслойная-архитектура-мониторинга) |
| Как пересчитывать старые прогоны и разделять ONNX vs Go E2E? | [§2. Сопоставимость, сырые счётчики и схемы файлов](#2-сопоставимость-сырые-счётчики-и-схемы-файлов) |
| Что означает симптом на графике (`NaN`, CTC, EMA, I/O)? | [§3. Каталог метрик и диагностическая матрица](#3-каталог-метрик-и-диагностическая-матрица) |
| Как прогнозируется кривая обучения и когда останавливать прогон? | [§4.1. Микро-модель: кривая внутри прогона](#41-микро-модель-кривая-обучения-внутри-прогона-эпоха-t) |
| Как сравнивать вклад правок между версиями (`ERR`, `N×D`, `Radar`)? | [§4.2. Макро-модель: эволюция между версиями](#42-макро-модель-развитие-между-изменениями-и-фазами-v6--v80) |
| Как переносить историю эволюции и TensorBoard между машинами? | [§5. Хранение, перенос между машинами и приватность](#5-хранение-перенос-между-машинами-и-приватность) |
| Какие инварианты ревью и этапы M1–M3 закрыты? | [§6. Статус внедрения и критерии готовности (M1–M3)](#6-статус-внедрения-и-критерии-готовности-m1m3) |

---

## 1. Трёхслойная архитектура мониторинга

Ядро не привязано ни к одному облачному SaaS: источником правды всегда служат локальные структурированные файлы запуска, которые синхронизируются вместе с чекпоинтами и частично фиксируются в Git-реестре `registry/`.

```text
DiezaTrainer (шаги + валидация + canary + сырые TP/FP/FN)
       │
       ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Слой 1 — Канонический журнал запуска (runs/<run_id>/)                │
│   • run_manifest.json  — паспорт прогона, git_sha, attempt_id, схема │
│   • heartbeat.json     — живой пульс: state, прогресс, синк (M1)     │
│   • steps.jsonl        — телеметрия оптимизации/железа каждые N шагов │
│   • epochs.jsonl       — сырые TP/FP/FN, якорные + фазовые метрики   │
│   • alerts.jsonl       — журнал аварийных/диагностических алертов M1 │
│   • visuals/, canary/  — локальные PNG-оверлеи и разбор ошибок OCR   │
│   (синк в gs://<bucket>/runs/<run_id>/ и/или зеркало Google Drive)   │
└──────────────────┬───────────────────────────────────┬───────────────┘
                   │                                   │
                   ▼                                   ▼
┌────────────────────────────────────┐  ┌─────────────────────────────────────┐
│ Слой 2 — Живые приёмники (Sinks)   │  │ Слой 3 — Аналитик развития          │
│ • TensorBoardSink (по умолчанию —  │  │ scripts/monitor_report.py           │
│   локально + Vertex AI TensorBoard)│  │ • читает runs/ и Git-реестр         │
│ • AlertSink (базовый слой M1:      │  │   registry/<run_id>.json (+legacy)  │
│   alerts.jsonl / webhook на аварии │  │ • фиксирует прогоны в Git-реестр    │
│   RED_DIVERGENCE, NaN, SIGTERM,    │  │   (--record-run / --register-run)   │
│   сбои синка; сбой доставки не     │  │   с компактной epoch_curve          │
│   останавливает обучение)          │  │ • синкает лёгкую телеметрию tb/ и   │
│ • DVCLiveSink (опц., лёгкие логи   │  │   *.jsonl (--push/--pull-telemetry) │
│   в Git / DVC experiments)         │  │ • пересчитывает из raw_stats в      │
│ • Aim/MLflow/W&B Sink (опц., без   │  │   границах матрицы §2.1             │
│   защищённых авторским правом PNG) │  │ • внешний watchdog (--check-watchdog│
│                                    │  │   по heartbeat.json)                │
│                                    │  │ • бэктестинг прогноза (--backtest)  │
│                                    │  │ • фитит кривые, 2×2 матрицу N×D и   │
│                                    │  │   строит автономный report.html     │
└────────────────────────────────────┘  └─────────────────────────────────────┘
```

---

## 2. Сопоставимость, сырые счётчики и схемы файлов

### 2.1. Сырые достаточные статистики (`raw_stats`), формулы и границы пересчёта

Агрегаты (`mIoU_rare`, `score`, `CER`) — производные величины. При изменении весов в `composite_checkpoint_score` или списка `RARE_TRACKED_CLASSES` старые агрегаты обесцениваются. Поэтому на каждой валидации в `epochs.jsonl` сохраняются **целочисленные сырые счётчики**:
- **OMR (на каждый класс `0..C-1`):** `tp`, `fp`, `fn` + аналогичные счётчики для **24-классовой проекции `V7_TO_V6_FOLD`**, по 4 стратам PDMX (`per_stratum`) и для зоны перекрытий (`active_fg_classes >= 2`):
  $$\text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}, \quad \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{F1} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$$
- **Geometry (Head 2):** `ep_tp, ep_fp, ep_fn`, `pair_tp, pair_fp, pair_fn`, `offset_abs_sum_px, offset_count`, `stem_up_{tp,fp,fn}`, `stem_down_{tp,fp,fn}`.
- **OCR (Head 3):** `oracle_{char_edits, total_chars, word_edits, total_words}`, `pred_box_{char_edits, total_chars, matched, pred_boxes, gt_boxes}`, `diacritic_{hits, total}`, `ctc_{blank_steps, total_steps}` *(строго без padding-кадров, по `input_lengths`)*, `ctc_{empty_preds, non_empty_targets}`:
  $$\text{CER} = \frac{\text{char\_edits}}{\text{total\_chars}}, \quad \text{WER} = \frac{\text{word\_edits}}{\text{total\_words}}, \quad \text{score} = \begin{cases} \text{mIoU}_{\text{rare}}, & \text{Head 3 выкл.} \\ 0.6 \cdot \text{mIoU}_{\text{rare}} + 0.4 \cdot (1 - \text{CER}), & \text{Head 3 вкл.} \end{cases}$$

#### Матрица возможностей ретроспективного пересчёта
Точный пересчёт из `raw_stats` возможен **только при неизменных правилах бинаризации и сопоставления**:

| Семейство метрик | Точный пересчёт из `raw_stats` | Требуется сетка порогов / сохранённые предсказания / Bridge Rule (§2.3) |
|---|---|---|
| **`OMR pixel IoU/F1`** | **Да (точно):** `IoU/P/R/F1` по классам `0..C-1`, `V7_TO_V6_FOLD`, `overlap`, `per_stratum`; смена подмножества `RARE_TRACKED_CLASSES`; смена весов `score` при прежнем пороге. | Смена состава `val`-шардов, разметки классов или способа сшивки тайлов — bridge-прогон (§2.3). |
| **`Sigmoid threshold change`** | **Нет** (для нового порога $\tau$ или per-class $\tau_c$ из одиночного набора `tp/fp/fn`). | Сетка порогов (например, $\tau \in \{0.3, 0.4, 0.5, 0.6, 0.7\}$) либо сохранённые предсказания / повторный прогон по §2.3. |
| **`Geometry endpoint/pair F1`** | **Да (точно):** `endpoint F1/P/R`, `pair F1/P/R`, `offset_mae_px = offset_abs_sum_px / offset_count`, `stem_mIoU` при прежнем радиусе и правилах матчинга. | Изменение радиуса допуска, порога пиков, правил маскирования GT или критерия пары — bridge-прогон (§2.3). |
| **`Slur matching rule change`** | **Нет** — смена правил матчинга меняет определение `TP/FP/FN`. | Проверка обеих головок связи требует координат и ID событий либо повторного прогона по §2.3. |
| **`OCR oracle CER/WER/diacritics`** | **Да (точно):** `oracle_cer`, `oracle_wer`, `diacritic_acc`, `ctc_blank_ratio`, `ctc_empty_pred_ratio`, смена `text_weight` при фиксированных GT-боксах и декодере. | Смена алфавита/нормализации строк, декодера CTC или `DIACRITIC_CHARS` — сохранённые пары `(GT, Pred)` или §2.3. |
| **`OCR pred-box detector change`** | **Нет** (меняются кандидаты боксов и сопоставления; точно пересчитываются только `box_f1` и `pred_box_cer` при прежнем детекторе). | Смена `extract_candidate_text_boxes`, порога IoU матчинга или объединения слогов — сохранённые боксы или §2.3. |

#### Единица анализа: корпусный `micro` vs per-score `macro`
- **Корпусный `micro`-агрегат (основной для валидации эпохи):** сначала суммируются целочисленные `TP, FP, FN` (и `char_edits/total_chars`, `offset_abs_sum_px/offset_count`) по **всем страницам/тайлам** валидации, и только затем один раз вычисляется `IoU`/`F1`/`CER`/`MAE`. **Запрещено усреднять готовые батчевые `F1`:** если один батч дал `1/1` (`F1 = 1.0`), а второй пропустил `99` пар (`F1 = 0.0`), среднее батчевых `F1` равно `50%`, тогда как истинный корпусный `F1 = 2 / 101 = 1.98%`.
- **Per-score `macro`-агрегат:** когда нужен равный вес каждого произведения, `(TP, FP, FN)` аккумулируются отдельно по каждому `score_id`, затем считается `F1_s` на произведение и усредняется (не смешивается с `micro`).
- **Инвариант корректности:** перестановка порядка страниц и изменение `batch_size` не меняют ни `micro`, ни `macro` агрегат.

---

### 2.2. Два контура метрик и разделение Model-level ONNX vs Go E2E

- **Якорный контур (`Anchor Suite` — инвариантен от `v6` до `v8.0`):** `mIoU_v6_core5` (`Sharp, Flat, Natural, Dot, Flag` после проекции `V7_TO_V6_FOLD`), `mIoU_v6_all23`, `canary` (3–5 реальных хоровых сканов), внешний бизнес-якорь Go E2E.
- **Фазовый контур (`Work Suite`):**
  - `v7.0`: `mIoU_v6_core5`, per-stratum IoU (`choral/keyboard/complex/other`);
  - `v7.5a`: `mIoU_v7_extra8`, `overlap_pixel_f1`, пороги Sigmoid;
  - `v7.5b`: `geom_endpoint_f1`, `geom_pair_f1`, `geom_offset_mae_px`, `geom_stem_miou`;
  - `v7.8`: `oracle_cer`, `pred_box_cer`, `box_f1`, `diacritic_acc`, `ctc_blank_ratio`, `ctc_empty_pred_ratio`;
  - `v8.0`: реальные отложенные сканы, CVAT-валидация и `domain_gap`.

#### Строгое разделение двух уровней релизной оценки
1. **Уровень 1 — Model-level ONNX evaluation (`--eval-onnx-baseline`, Python + `onnxruntime`):**
   оценка `.onnx` на замороженных `val`-шардах PDMX (`mIoU_v6_core5`, `mIoU_v6_all23`, Head 2/3), числовой паритет `PyTorch EMA vs ORT` (`max_abs_diff < 1e-4`), `int8_miou_delta`, чистая задержка `latency_ms` и `seam_diff_pct`.
2. **Уровень 2 — End-to-End Go MusicXML evaluation (`probev36`, `omr-bench`, `sosna_eval`):**
   - **`sosna_score`:** основным числом остаётся **сырая дробь** (для `v6`: `334/449` = `0.7439`); рядом отдельно фиксируются `P1–P3` (`334/334`), ритм (`25/25`) и систематическое смещение `P4` (`115` нот баса смещены на 2 полутона — открытый вопрос `brass.tuba` в эталоне).
   - **`exact_measures`:** полностью верные такты по всем станам отдельно от нотного `F1` (на Вискове `F1 = 0.992` при `42/48` точных тактов; на «Сосне» `0/25` из-за сдвига `P4`).
   - **Двухточечная верификация лиг (`slur_both_notes_f1`):** проверять **обе головки связи** (start и stop), иначе перенос начала между головками одного аккорда давал старой метрике ложный `F1 = 1.0`.
   - **Обязательные provenance-поля:** `weights_sha256`, `reference_sha256`, `go_builder_version`, `tiling_params`, `latency_ms`.

---

### 2.3. Протокол смены формулы оценки (Shadow / Bridge Rule)
1. Инкрементируется `metric_schema_version` (`1 → 2`), в `registry/<run_id>.json` фиксируется `changepoint`.
2. Если новая формула выводится из `raw_stats` (см. §2.1), `monitor_report.py` пересчитывает историю автоматически.
3. Если нет — 1–2 опорных чекпоинта $\theta_{\text{ref}}$ прогоняются по **обеим** версиям формулы и фиксируется сдвиг:
   $$\Delta_{\text{formula}} = M_{\text{new}}(\theta_{\text{ref}}) - M_{\text{old}}(\theta_{\text{ref}})$$
   Например, если после правки метрика выросла на `+0.030`, а $\Delta_{\text{formula}} = +0.028$, реальный прирост модели — `+0.002`. На макро-графике в этой точке ставится метка `Δ_formula`.

---

### 2.4. Канонические схемы файлов и строгая семантика счётчиков

Для однозначного восстановления после Spot-вытеснения, OOM и досрочного выхода фиксируется строгая семантика:
- **`run_id`** — стабильный ID логического запуска (не меняется при resume); **`attempt_id`** — порядковый номер попытки (`1, 2, ...`).
- **`timestamp_utc`** — UTC ISO-8601 во всех записях (`steps.jsonl`, `epochs.jsonl`, `heartbeat.json`, `alerts.jsonl`).
- **`microbatch_step`** — монотонный счётчик обработанных микробатчей DataLoader.
- **`global_step`** — счётчик **только реально применённых шагов оптимизатора**. При пропуске из-за `NaN`/`Inf` **`global_step` и EMA не сдвигаются**, а последний исправный чекпоинт (`last.pt`/`best.pt`) не перезаписывается.
- **`epochs_planned` vs `epochs_completed`** — при досрочном выходе (SIGTERM, early stop, авария) фиксируется фактическое `epochs_completed`.
- **`last_synced_ckpt_step`** — `global_step` последнего чекпоинта с подтверждённой выгрузкой в удалённое хранилище.

#### `run_manifest.json`
Создаётся при старте и обновляется при resume (`attempt_id`): `schema_version`, `metric_schema_version`, `run_id`, `attempt_id`, `created_at_utc`, `phase`, `profile`, `environment`, `epochs_planned`, `git_sha`, `git_dirty`, `config_path`, `config_hash`, `dataset_fingerprint`, `val_fingerprint`, `parent_run_id`, `init_mode`, `transfer_ratio`, `change_tag`, `change_category` (`baseline | data | architecture | loss | head | hyperparams | metric_formula | postprocess`), `notes`.

#### `heartbeat.json` (атомарно обновляется для внешнего `--check-watchdog`, строго скаляры)
```json
{
  "schema_version": 1, "run_id": "2026-12-30_v7_5a_base_local", "attempt_id": 2, "pid": 14820,
  "state": "train", "started_utc": "2026-12-30T13:10:00+00:00",
  "state_started_utc": "2026-12-30T14:20:00+00:00", "last_progress_utc": "2026-12-30T14:22:10+00:00",
  "epoch": 9, "global_step": 1800, "microbatch_step": 3600,
  "last_synced_ckpt_utc": "2026-12-30T14:15:02+00:00", "last_synced_ckpt_epoch": 8,
  "last_synced_ckpt_step": 1600, "last_sync_error": null, "sync_consecutive_failures": 0, "sync_ok_count": 9
}
```
Поле `state` (`init | train | validate | canary | sync_checkpoint | finished | interrupted | aborted`) позволяет внешнему watchdog отличать штатную медленную валидацию (`WARN_SLOW_VALIDATE`) от зависания (`ALERT_STALLED`), гибели процесса (`ALERT_PROCESS_DEAD`) и сбоев синхронизации (`WARN_SYNC_FAILING` / `ALERT_SYNC_STALE`).

#### `steps.jsonl` (каждые `--step-log-every` применённых шагов, по умолчанию `25`)
```json
{
  "run_id": "2026-12-30_v7_5a_base_local", "attempt_id": 1, "timestamp_utc": "2026-12-30T12:48:15Z",
  "epoch": 3, "microbatch_step": 900, "global_step": 450, "last_synced_ckpt_step": 400,
  "lr": 0.000285, "loss": 0.412, "loss_share": {"omr": 0.58, "ds": 0.14, "geom": 0.28, "text": 0.0},
  "grad_norm": {"total": 0.84, "encoder": 0.51, "omr": 0.42, "geom": 0.39, "text": 0.0},
  "grad_clip_rate": 0.12, "nan_skipped": 0, "ema_param_delta": 0.018,
  "step_time_ms": 142.5, "data_wait_ratio": 0.08, "vram_peak_gb": 19.4
}
```

#### `epochs.jsonl` (1 строка на завершённую эпоху; совместима с `history.jsonl`)
Хранит `run_id`, `attempt_id`, `timestamp_utc`, `epoch`, `epochs_planned`, `epochs_completed`, `microbatch_step`, `global_step`, `last_synced_ckpt_step`, `lr`, `elapsed_sec`, `gpu_hours_cum`, `train`, `val` (`score`, `raw_score`, `ema_vs_raw_gap`), `anchor` (`miou_v6_core5`, `miou_v6_all23`), `phase_metrics`, `raw_stats` (`per_class`, `v6_fold_per_class`, `overlap`, `geom`, `ocr`), `canary` (`mean_entropy`, `uncertain_frac`, `epoch_stability_iou`, `mean_fg_fraction`) и онлайн-поле `forecast`.

#### `registry/<run_id>.json` (Git-реестр эволюции обучения, ONNX-бейзлайнов и Go E2E)
Вместо единого `runs/registry.jsonl` (конфликтовавшего с `/runs/` в `.gitignore` и вызывавшего merge-конфликты между разработчиками) каждый прогон хранится в отдельном версионируемом файле **`registry/<run_id>.json`**. `monitor_report.py` автоматически агрегирует все `registry/*.json` (legacy `.jsonl` поддерживается при явном указании пути в `--registry`).

В `registry/<run_id>.json` поддерживаются и сливаются по `run_id` три вида записей (`entries`):
1. **`kind: "training_run"` (`--record-run` / `--register-run`):** скалярные метрики, `(num_params, num_train_samples)`, provenance, `forecast_summary` и компактная скалярная кривая по эпохам **`epoch_curve`** (~3–6 КБ для 50 эпох). На новой машине при пустой папке `runs/` `monitor_report.py` автоматически восстанавливает из `epoch_curve` графики потерь и траекторий, MAP-прогнозы, `--backtest`, матрицу масштабирования `2×2` (`N×D`), макро-таймлайн ERR и 5-осевой `Readiness Radar`.
2. **`kind: "onnx_baseline"` (`--eval-onnx-baseline`):** Model-level ONNX оценка на замороженном `val`.
3. **`kind: "go_eval"` (`--record-go-eval`):** Go E2E MusicXML оценка с разбором `sosna_score`, `exact_measures`, `slur_both_notes_f1` и provenance.

> **Инвариант приватности `registry/`:** веса, изображения, `raw_stats` по пикселям, текстовые фрагменты `ocr_errors_top20`, защищённые сканы и локальные пути файловой системы (включая `init_source_path` и `--holdout-scans-dir`) в `registry/` **никогда** не попадают.

---

## 3. Каталог метрик и диагностическая матрица

### 3.1. Четыре слоя наблюдаемости

| Слой | Периодичность | Метрики | Зачем нужны |
|---|---|---|---|
| **1. Оптимизация и железо** | Каждые 25–50 шагов | `lr`, `grad_norm_{total,encoder,omr,geom,text}`, `grad_clip_rate`, `loss_share_*`, `nan_skipped`, `ema_param_delta`, `ema_vs_raw_val_gap`, `data_wait_ratio`, `step_time_ms`, `vram_peak_gb` | Ловит конфликт голов (`v7.5b`/`v7.8`), перегретый LR, узкое место CPU на `.tar`/`zlib`, медленный `ema_decay` на коротких фазах (`v8.0`) |
| **2. Сегментация OMR** | Каждую эпоху | Per-class `P/R/IoU` (из `raw_stats`), `mIoU_v6_core5`, `mIoU_v6_all23`, `mIoU_v7_extra8`, `overlap_pixel_f1`, разбивка по 4 стратам PDMX, калибровка порогов $\tau_c^*$ | Показывает, не раздувает ли Tversky ($\alpha=0.3, \beta=0.7$) маски; разделяет хор vs клавир; калибрует `GridU32` |
| **3. Геометрия и OCR** | Каждую эпоху | `geom_endpoint_f1`, `geom_pair_f1`, `geom_offset_mae_px`, `geom_stem_miou`; `oracle_cer` vs `pred_box_cer`, `box_f1`, `ctc_blank_ratio` *(без padding)*, `ctc_empty_pred_ratio`, `diacritic_acc`, `ocr_errors_top20` | `pred_box_cer − oracle_cer` разделяет ошибки детектора боксов и Head 3; пара `ctc_blank_ratio` + `ctc_empty_pred_ratio` + `oracle_cer` отличает реальный коллапс CTC от 1-символьных слов; `diacritic_acc` контролирует `T-yo` |
| **4. Реальные сканы и прод** | Раз в 5 эпох + релиз | `canary.mean_entropy`, `canary.uncertain_frac` ($0.2 < p < 0.8$), `canary.epoch_stability_iou`, `seam_diff_pct`, `ort_max_abs_diff`, `latency_ms`, Go `sosna_eval` + `exact_measures` | Измеряет domain shift «синтетика PDMX → реальные сканы» без разметки и итоговый эффект в Go-движке |

### 3.2. Диагностическая матрица «симптом → класс → причина → действие»

Строго разделяются **авария (`RED_DIVERGENCE`)** и **диагностическое предупреждение (`YELLOW_DIAGNOSTIC`)**:

| Симптом | Класс | Вероятная причина | Действие |
|---|---|---|---|
| `NaN`/`Inf` в лоссе или весах; повторяющиеся пропуски шагов | **`RED_DIVERGENCE`** *(авария)* | Переполнение градиентов / FP16-андерфлоу (`GRN`, `LayerNorm2d`), битый таргет | Повреждённое обновление **не применяется**, `global_step` и EMA не сдвигаются, исправный `last.pt`/`best.pt` защищён. При повторении — аварийный останов с алертом. |
| Скачок `val_loss > +25%` за 2 эпохи при конечных весах | **`YELLOW_DIAGNOSTIC`** | Всплеск LR/аугментаций, выбросы, прогрев новой головы | Проверить `grad_norm_*`, `loss_share_*`, `anchor`; не убивать запуск автоматически по одиночному скачку. |
| Высокий `ctc_blank_ratio` *(без padding)* **+** рост `ctc_empty_pred_ratio` и `oracle_cer` | **`YELLOW_DIAGNOSTIC`** | Коллапс CTC в пустую строку *(одиночный `ctc_blank_ratio > 0.95` не считается коллапсом: 1 верный символ на 32 кадра даёт `31/32 = 96.875%` blank при `CER = 0`)* | Проверить `input_lengths`, `RoIAlign` в `float32`, `ctc_empty_pred_ratio` и длины строк; поднять LR Head 3 или прогреть отдельно. |
| `train_loss ↓`, `val_loss ↓`, но `canary.mean_entropy ↑` и `uncertain_frac ↑` | `YELLOW_DOMAIN_DRIFT` | Переобучение под идеальный рендер Verovio | Усилить `ScanAugmentor`, проверить ранний чекпоинт, ускорить переход к Фазе 4. |
| `grad_norm_text`/`geom > 5× grad_norm_omr` при падении `mIoU_v6_core5` | Диагностика шагов | Новая голова разрушает общий энкодер | Снизить `geom/text_loss_weight` или прогреть новую голову 2 эпохи с замороженным бэкбоном. |
| `grad_clip_rate > 0.30` устойчиво после warmup | Диагностика шагов | Завышенный LR или выбросы в offset-таргетах | Проверить `smooth_l1_beta`, снизить LR в `0.5×`. |
| `Recall ↑↑`, но `Precision ↓` и `IoU` стоит на редких классах | Диагностика OMR | Агрессивный `Tversky` ($\beta=0.7$) или некалиброванный порог `0.5` | Проверить `IoU(τ)` по сетке $\tau \in [0.3, 0.8]$, скорректировать $\alpha/\beta$. |
| `val.score(EMA)` ниже `val.raw_score` к середине фазы | Диагностика EMA | `ema_decay=0.999` слишком медленный (особенно в 10-эпоховой `v8.0`) | Снизить `ema_decay` до `0.99`–`0.995` для коротких фаз. |
| `pred_box_cer − oracle_cer > 0.03` при низком `oracle_cer` | Диагностика OCR | Проблема в детекторе боксов `Text \| TextDiacritic`, а не в Head 3 | Чинить `extract_candidate_text_boxes` и маску текста. |
| `data_wait_ratio > 0.35` на GPU | Диагностика I/O | GPU ждёт распаковки `.tar`/`zlib`/PNG на CPU | Увеличить `crops_per_page` (`2 → 4`), `num_workers` и LRU-кэш страниц. |

---

## 4. Математическая модель развития (формулы и примеры)

### 4.1. Микро-модель: кривая обучения внутри прогона (эпоха $t$)

#### 1. Кривая потерь — смещённый степенной закон
$$\hat{L}(t) = L_\infty + A \cdot (t + t_0)^{-\alpha}, \qquad L_\infty \ge 0,\; A > 0,\; \alpha \in [0.25, 0.90]$$
- $L_\infty$ — неустранимая асимптота (шум границ пикселей); $A$ — стартовый запас снижения; $t_0$ — «эффективный стартовый опыт» ($\approx 1$ с нуля, $\gg 1$ при `--init-from`).
- В двойных лог-координатах $\log(L - L_\infty)$ от $\log(t + t_0)$ здоровое обучение выглядит как прямая с наклоном $-\alpha$.

#### 2. Кривые роста метрик качества ($M(t) \in [0, 1]$ — ансамбль Domhan et al., IJCAI 2015)
1. **Перевёрнутый степенной закон (Inverse Power-Law):**
   $$\hat{M}_{\text{pow}}(t) = M_{\max} - (M_{\max} - M_0)\left(1 + \frac{t}{\tau}\right)^{-\beta}$$
2. **Кривая Вейбулла (Weibull — при $\gamma > 1$ описывает S-образный старт от `warmup + EMA`):**
   $$\hat{M}_{\text{weib}}(t) = M_{\max} - (M_{\max} - M_0)\exp\!\left(-\left(\frac{t}{\tau}\right)^{\gamma}\right)$$
3. **Кривая Хилла / Morgan-Mercer-Flodin (MMF):**
   $$\hat{M}_{\text{mmf}}(t) = \frac{M_0 K^\kappa + M_{\max} t^\kappa}{K^\kappa + t^\kappa}$$

> **Числовой пример (Weibull для `v7.0`, 40 эпох):** при $M_0 = 0.25$, $M_{\max} = 0.85$, $\tau = 10$, $\gamma = 1.15$:
> $t=5 \Rightarrow \mathbf{0.467}$; $t=10 \Rightarrow \mathbf{0.629}$ (`63.2%` пути к потолку); $t=20 \Rightarrow \mathbf{0.785}$; $t=40 \Rightarrow \mathbf{0.846}$. Если на 10-й эпохе факт `0.41` вместо `0.63`, проблема видна задолго до конца прогона.

#### 3. Поправка на `--init-from` при подключении новой головы (`v7.0 → v7.5`, `v7.5b → v7.8`)
$$\hat{M}_{\text{transfer}}(t) = \hat{M}(t) - \Delta_{\text{dip}} \cdot \frac{t}{\tau_d}\exp\!\left(1 - \frac{t}{\tau_d}\right), \qquad \Delta_{\text{dip}} \ge 0,\; \tau_d \in [1, 4]$$
Учитывает временную просадку базовых метрик в первые 2–4 эпохи из-за шумных градиентов новой головы (пик ровно в $t = \tau_d$, затем быстрое затухание) и предотвращает ложные красные алерты.

#### 4. Трёхстадийный алгоритм онлайн-прогноза (Empirical Bayes / MAP Ensemble)
1. **Прогрев (`WARMUP`, $t \le t_{\text{warm}} = \max(5, \text{warmup\_epochs} + 3)$):** используется априорная кривая из `expected_trajectories.yaml`, статус принудительно `WARMUP` («недостаточно данных») без вердикта early stop. В короткой 10-эпоховой `v8.0` (`warmup = 1`) порог 40% наступает на 4-й эпохе, но адаптивный прогноз открывается только с **6-й эпохи**.
2. **Адаптивный прогноз ($t > t_{\text{warm}}$):** каждая из 3 моделей $m \in \{\text{pow}, \text{weib}, \text{mmf}\}$ фитится с MAP-регуляризацией ($\lambda_{\text{prior}} \propto 1/t$, `scipy.optimize.least_squares`):
   $$\min_{\theta_m} \sum_{i=1}^{t} w_i \big(M_{\text{fact}}(i) - \hat{M}_m(i; \theta_m)\big)^2 + \lambda_{\text{prior}}(t) \left(\frac{M_{\max} - M_{\max}^{\text{prior}}}{\sigma_{M}^{\text{prior}}}\right)^2$$
   Веса $p_m \propto \exp(-\text{RMSE}_m^2 / (2 s^2))$; итоговый прогноз и полная дисперсия (шум факта + расхождение моделей между собой):
   $$\hat{M}_{\text{ens}}(T_{\text{end}}) = \sum_m p_m \hat{M}_m(T_{\text{end}}), \qquad \sigma_{\text{ens}}^2 = \sum_m p_m \Big(\sigma_{\text{res},m}^2 + \big(\hat{M}_m(T_{\text{end}}) - \hat{M}_{\text{ens}}(T_{\text{end}})\big)^2\Big)$$
3. **Калибровка и rolling-origin бэктестинг (`--backtest`):** на скрытых продолжениях завершённых запусков строятся прогнозы по первым **`25%`**, **`40%`** и **`60%`** истории в сравнении с наивным бейзлайном (последняя точка); измеряются **false-stop rate**, **покрытие 95%-интервала** и **сэкономленные GPU-часы**. До прохождения этой проверки порог $P_{\text{gate}} < 0.10$ работает строго в рекомендательном режиме **`YELLOW_CHECK_GATE`**.

#### 5. Индикаторы сверки и «светофор здоровья»
- **Trajectory Z-score:** $z(t) = \dfrac{M_{\text{fact}}(t) - \hat{M}_{\text{plan}}(t)}{\sigma(t)}$
- **Gate Reach Probability:** $P_{\text{gate}}(t) = 1 - \Phi\!\left(\dfrac{M_{\text{gate}} - \hat{M}_{\text{ens}}(T_{\text{end}})}{\sigma_{\text{ens}}}\right)$  
  *(Пример: гейт `0.78`, прогноз на 16-й эпохе `0.73 ± 0.025` $\Rightarrow (0.78 - 0.73)/0.025 = +2.0 \Rightarrow P_{\text{gate}} \approx 2.3\%$.)*
- **ROI / Marginal Velocity:** $v(t) = \dfrac{\bar{M}(t) - \bar{M}(t - w)}{H_{\text{gpu}}(t) - H_{\text{gpu}}(t - w)},\; w = 5$ эпох
- **Обобщение, доменный дрейф и EMA:** $G_{\text{gen}}(t) = L_{\text{val}}(t) - L_{\text{train}}(t)$, $\text{DomainDrift}(t) = \mathbf{1}[\Delta_5 L_{\text{val}} < 0 \land \Delta_5 H_{\text{canary}} > +0.01]$, $\delta_{\text{EMA}} = \|\theta_{\text{ema}} - \theta_{\text{raw}}\|_2 / (\|\theta_{\text{ema}}\|_2 + 10^{-12})$.

| Статус | Условие | Действие |
|---|---|---|
| `WARMUP` | $t \le t_{\text{warm}}$ (`max(5, warmup + 3)`) | «Недостаточно данных»; только априорный коридор, без early stop |
| `GREEN` | $t > t_{\text{warm}}$, $\|z(t)\| \le 1.5$ и $P_{\text{gate}} \ge 0.50$ | Модель идёт в коридоре плана |
| `BLUE_CHECK_LEAK` | $z(t) > +2.0$ устойчиво $\ge 3$ эпох | Проверить отсутствие утечки `train/val` или бага в таргетах |
| `YELLOW_DIAGNOSTIC` | Рост `val_loss > +25%` за 2 эпохи **или** подтверждённый коллапс CTC | Диагностическое предупреждение (не авария) — проверить §3.2 |
| `YELLOW_CHECK_GATE` | $P_{\text{gate}} < 0.10$ при $t \ge 0.4\,T_{\text{end}}$ и $t > t_{\text{warm}}$ *(advisory)* | Запрос на ручную проверку траектории без автоостановки |
| `YELLOW_PLATEAU` | $v(t) < v_{\min}$ два окна подряд при $t > 0.5\,T_{\text{end}}$ | Выход на полку — можно останавливать и экспортировать `best.pt` |
| `YELLOW_DOMAIN_DRIFT` | `DomainDrift(t) == 1` два раза подряд | Переобучение под Verovio — проверить `canary/` и аугментации |
| `RED_UNDERPERFORM` | $z(t) < -1.5$ три эпохи подряд (или $P_{\text{gate}} < 0.10$ в `strict`-режиме) | Кандидат на early stop, разбор по §3.2 |
| `RED_DIVERGENCE` | `NaN`/`Inf` в лоссе/весах или repeated NaN abort | Авария: шаг не применяется (`global_step`/EMA не сдвигаются), чекпоинт защищён, останов с диагностикой |

---

### 4.2. Макро-модель: развитие между изменениями и фазами (`v6 → v8.0`)

#### 1. Бюджет сокращения остаточной ошибки (`ERR`) и аддитивная логит-шкала
Для остаточной ошибки $E = 1 - M$ (для OCR $E = \text{CER}$):
$$E_k^{\text{plan}} = E_{\text{floor}} + (E_0 - E_{\text{floor}}) \prod_{i=1}^{k} \big(1 - r_i^{\text{plan}}\big), \qquad r_i^{\text{fact}} = \frac{E_{k-1} - E_k}{E_{k-1} - E_{\text{floor}}}$$
Эквивалентная аддитивная форма для графика Waterfall:
$$\text{logit}(M) = \ln\frac{M}{1 - M}, \qquad \text{logit}(M_k) = \text{logit}(M_0) + \sum_{i=1}^{k} \Delta_i + \varepsilon_k, \qquad M_k = \frac{1}{1 + e^{-\text{logit}(M_k)}}$$

> **Числовой пример (`E_floor = 0.05`, старт `M_0 = 0.65 ⇒ E_0 = 0.35`, запас `0.30`):**
> 1) `v7.0` ($r_1 = 0.30$) $\Rightarrow E_1 = 0.260, M_1 = \mathbf{0.740}$ (`+0.090`);
> 2) `v7.5` ($r_2 = 0.25$) $\Rightarrow E_2 = 0.2075, M_2 = \mathbf{0.793}$ (`+0.053`);
> 3) `v8.0` ($r_3 = 0.20$) $\Rightarrow E_3 = 0.176, M_3 = \mathbf{0.824}$ (`+0.031`).
>
> **Ограничение `ERR`:** одинаковая относительная доля снятой ошибки не означает равную трудоёмкость (`0.50 → 0.60` и `0.90 → 0.92` различаются кратно по инженерным и GPU-часам).

#### 2. Матрица масштабирования `2×2` и закон $E(N, D)$
$$E(N, D) \approx E_\infty + \frac{A}{N^{\alpha_N}} + \frac{B}{D^{\alpha_D}}$$
Поскольку в формуле **5 свободных параметров**, применяется двухступенчатый протокол:
1. **Сначала — факториальная матрица `2×2`:** `2` размера сети (`Base ~16M`, `Large ~41M`) × `2` объёма данных (`D_low`, `D_high`) с одинаковым бюджетом; считаются прямые наблюдаемые разности $\Delta_N(D)$ и $\Delta_D(N)$ (если $|\Delta_D| \gg |\Delta_N|$ — упёрлись в данные; если наоборот — в ёмкость сети).
2. **Полный 5-параметрический фит $E(N, D)$:** включается в `monitor_report.py` **только при $\ge 6$ различных клетках $(N, D)$** с вариацией по обеим осям.

#### 3. Пятиосевой индекс зрелости (`Readiness Radar`)
$$s_j = \text{clip}\!\left(\frac{M_j - M_j^{\text{base}}}{M_j^{\text{target}} - M_j^{\text{base}}},\ 0.0,\ 1.2\right), \qquad R_{\text{total}} = \sum_{j=1}^{5} w_j s_j$$

| # | Ось зрелости | Уровень и метрика $M_j$ | Вес $w_j$ | Бейзлайн `v6` | Цель `v8.0` |
|---|---|---|---:|---|---|
| 1 | **Базовый OMR (`v6-core`)** | *Model-level:* `mIoU_v6_core5` (`V7_TO_V6_FOLD`) | `0.25` | `0.4425` *(замер `v6` на `val`)* | `≥ 0.85` |
| 2 | **Перекрытия и новые классы** | *Model-level:* `0.5·mIoU_v7_extra8 + 0.5·overlap_pixel_f1` | `0.20` | `0.00` | `≥ 0.78` |
| 3 | **Геометрия лиг/штилей (Head 2)** | *Model-level:* `0.6·geom_pair_f1 + 0.4·geom_stem_miou` | `0.20` | `0.00` | `≥ 0.82` (`MAE ≤ 2.0 px`) |
| 4 | **Встроенный OCR (Head 3)** | *Model-level:* `1 − pred_box_cer` (`diacritic_acc ≥ 0.99`) | `0.15` | `0.85` *(внешний Tesseract)* | `≥ 0.98` (`CER < 2%`, `0` потерь `ё`) |
| 5 | **Реальные сканы и Go E2E** | *Go E2E:* сырой `sosna_score` + `P1–P3`/ритм/`P4`, `exact_measures`, dual-notehead slur | `0.20` | `334/449` (`0.7439`, Висков `42/48`) | `≥ 0.92`, `0` регрессий |

*(Пример на `v7.5b` до включения OCR: `s = [0.90, 0.85, 0.80, 0.00, 0.60]` $\Rightarrow R_{\text{total}} = 0.25(0.90) + 0.20(0.85) + 0.20(0.80) + 0.15(0.00) + 0.20(0.60) = \mathbf{0.675}$.)*

---

### 4.3. Априорный паспорт траекторий (`configs/monitoring/expected_trajectories.yaml`)
Хранит параметры априорных кривых (`v7.0`, `v7.5a`, `v7.5b`, `v7.8`, `v8.0`), пороги светофора и 5-осевой `Readiness Radar` (вынесен в `configs/monitoring/`, чтобы `configs/*.yaml` оставался строго каталогом пресетов обучения; ось `v6_core` откалибрована по фактическому замеру `v6` = `0.4425`). После завершения первого реального `v7.0` параметры `prior_curve` калибруются по фактическому `epochs.jsonl`.

---

## 5. Хранение, перенос между машинами и приватность

### 5.1. Раскладка хранилищ

| Тип артефактов | Где храним | Чем синхронизируем |
|---|---|---|
| Код, конфиги, `expected_trajectories.yaml`, Git-реестр **`registry/<run_id>.json`** (`training_run` + `epoch_curve`, `onnx_baseline`, `go_eval`), опц. лёгкие метрики `DVCLive` | **Git (`MasterErik/dieza-unet`)** | `git` / `dvc exp` |
| Полные шарды PDMX (`data/shards/*.tar`), чекпоинты (`last.pt`, `best.pt`), `tb/`, `epochs.jsonl` / `steps.jsonl` / `heartbeat.json` / `alerts.jsonl` | **GCS (`gs://<bucket>/...`)** *(вне Git — `/runs/` в `.gitignore`)* | `GCSCheckpointSyncer` (`launch.py`) + `--push-telemetry` / `--pull-telemetry` в `monitor_report.py` |
| Пробные и боевые шарды (`shards/`, `pdmx/`), `models/*.onnx`, готовые экспорты, чекпоинты и обмен с напарником | **Google Drive (`dieza-unet-v7`)** | [scripts/sync_drive.py](../scripts/sync_drive.py) (`drive-dir` / `rclone` / `gdown`, конфиг [configs/sync/drive_sync.yaml](../configs/sync/drive_sync.yaml), подробнее в [STORAGE.md](STORAGE.md)) + `--push/--pull-telemetry` для лёгкой телеметрии (для headless Vertex AI Drive не подходит — там используется GCS) |

### 5.2. Перенос эволюции и лёгкой телеметрии между машинами
1. **Git-реестр (`registry/<run_id>.json` — работает на любой машине сразу после `git pull` без `runs/`):**
   ```bash
   # Автоматически при завершении обучения:
   python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --change-tag v7-0-base --register-run --export
   # Или вручную для готового прогона:
   python scripts/monitor_report.py --record-run runs/<run_id> --registry registry --no-html
   # На новой машине:
   python scripts/monitor_report.py --runs-dir runs --registry registry --backtest --out runs/report.html
   ```
2. **Двусторонняя синхронизация лёгкой телеметрии (`sync_telemetry_to_remote` / `sync_telemetry_from_remote` в [`src/dieza_unet_v7/launch.py`](../src/dieza_unet_v7/launch.py)):**
   ```bash
   # Отправить с обучающей машины (GCS или локальная папка Google Drive):
   python scripts/monitor_report.py --runs-dir runs --push-telemetry gs://<bucket>/runs --no-html
   # Подтянуть на новой машине для TensorBoard и анализа raw_stats:
   python scripts/monitor_report.py --runs-dir runs --pull-telemetry gs://<bucket>/runs --no-html
   tensorboard --logdir runs
   ```
   - **Строгий allowlist (`is_lightweight_telemetry_relpath`):** переносятся **только** `run_manifest.json`, `heartbeat.json`, `epochs.jsonl`, `history.jsonl`, `steps.jsonl`, `alerts.jsonl`, `launch_info.json`, `tb/**` (`tfevents`) и `dvclive/**`.
   - **Жёсткий denylist:** `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.safetensors`, `*.tar*`, `*.zip`, `*.upload_stage.*`, `visuals/**` и защищённые сканы `canary/**` **никогда не переносятся**.

### 5.3. Базовые трекеры и правило приватности
- **По умолчанию:** `TensorBoardSink` (`runs/<run>/tb/`, оффлайн + Vertex AI TensorBoard) и `scripts/monitor_report.py` (`report.html`). Опционально — `DVCLiveSink` (`--dvclive`, пакет `.[monitoring-full]`).
- **Жёсткое правило приватности:** в `AlertSink`, `DVCLiveSink`, `heartbeat.json`, `registry/<run_id>.json` и любые внешние трекеры передаются **строго скалярные метрики и не защищённые метаданные**. Защищённые авторским правом сканы, пиксельные буферы и локальные пути из `--holdout-scans-dir` и `tests/fixtures/` остаются **строго локально**.

---

## 6. Статус внедрения и критерии готовности (M1–M3)

Все 10 инженерных замечаний независимого ревью интегрированы в код и покрыты регрессионными тестами ([test_monitoring_review_fixes.py](../tests/test_monitoring_review_fixes.py), [test_forecast_and_report.py](../tests/test_forecast_and_report.py), [test_cross_machine_monitoring.py](../tests/test_cross_machine_monitoring.py)):

1. **Этап M1 — Канонический лог, восстановление и аварийная надёжность (`[x]` закрыт):**
   - [x] **Возобновление сборки PDMX (`prepare_pdmx.py`) и обучения без потерь/дублей:** партитуры завершаются в `completed_scores.jsonl` только после записи всех их страниц в закрытый архив (проверено прерыванием сразу после первого архива и между записью архива и обновлением журнала, а также живым `--resume` `attempt_id=1→2→3`).
   - [x] **Строгие счётчики:** `epochs_completed` vs `epochs_planned`, `run_id`, `attempt_id`, `microbatch_step`, `global_step` не инкрементируется на пропущенных `NaN`/`Inf` шагах, последний исправный `last.pt`/`best.pt` защищён от перезаписи.
   - [x] **Устойчивость метрик к батчам:** корпусное `micro`-суммирование `TP/FP/FN` (плюс поддержка per-score `macro` по `score_id`); перестановка страниц и смена `batch_size` не меняют результат.
   - [x] **Аварийная наблюдаемость до потери машины:** атомарный `heartbeat.json`, `last_synced_ckpt_step`, `AlertSink` (`alerts.jsonl` + webhook, сбой доставки не останавливает обучение), внешний `--check-watchdog` (проверен вживую в состоянии `train` + `TensorBoardSink` с зеркальной синхронизацией).

2. **Этап M2 — Прогноз, бэктестинг, отчёт и перенос между машинами (`[x]` реализован):**
   - `configs/monitoring/expected_trajectories.yaml` (ось `v6_core` откалибрована на `0.4425`), `--eval-onnx-baseline` → `registry/<run_id>.json`.
   - Ретроспективный пересчёт (`--recompute-rare-classes`), `WARMUP` / `YELLOW_DIAGNOSTIC` / `YELLOW_CHECK_GATE`, rolling-origin `--backtest` (`25%/40%/60%`), факториальная матрица `2×2` (`E(N, D)` только при `>= 6` клетках), 5-осевой `Readiness Radar`, `report.html` (`--open-in-pane`).
   - Кросс-машинный перенос (`bcc902d`): `--record-run` / `--register-run` (`epoch_curve` в `registry/<run_id>.json` с авто-восстановлением без `runs/`) + `--push-telemetry` / `--pull-telemetry` для `tb/` и `*.jsonl`.

3. **Этап M3 — Расширенная диагностика OCR/Canary, DVCLive и Go E2E приёмка (`[x]` реализован):**
   - `DIACRITIC_CHARS`, `diacritic_acc`, `ctc_blank_ratio` *(без padding)* + `ctc_empty_pred_ratio`, `ocr_errors_top20`, `canary.uncertain_frac` и `canary.epoch_stability_iou`.
   - `DVCLiveSink` (`--dvclive`), импорт Go E2E приёмки `--record-go-eval` (`sosna_score` + разбор `P1–P3`/ритм/`P4`, `exact_measures`, `slur_both_notes_f1`, provenance) с заполнением 5-й оси `Readiness Radar`.
