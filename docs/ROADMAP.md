# Дорожная карта и чеклист шагов `dieza-unet-v7+`

**Обновлён:** 2026-12-31  
**Область:** задачи репозитория `dieza-unet` (данные PDMX, обучение, снятие метрик и мониторинг, чистка архитектуры `C1–C3`, экспорт и валидация ONNX).  
**Связанные документы:** [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md) · [CLEANUP.md](CLEANUP.md) · [MONITORING.md](MONITORING.md) · [trouble.md](trouble.md) · [registry/dieza-unet-v6.json](../registry/dieza-unet-v6.json)

> **Правило ведения:** отмечать `[x]` только после фактического выполнения и проверки (тестами, замером или коммитом). Текущие шаги в процессе помечены `*(в работе)*`. Каждая фаза и этап чистки завершаются парой явных шагов: **«Снятие метрик»** (с фиксацией в `registry/<run_id>.json`) → **«Анализ метрик и решение (Go/No-Go)»**.

## Сводка по фазам

| Фаза | Цель | Статус |
|---|---|---|
| **Фаза 0 (`C0`)** | Аудит кода (`U-01…U-33`), снятие метрик baseline `v6`, мониторинг | **Завершена** |
| **Фаза 1 (`v7.0-Base`)** | Базовая модель `v7.0` (`24` кл. `softmax`), экспорт ONNX, снятие метрик и A/B с `v6` | **В работе** (обучение на M2 Max) |
| **Этап `C1`** | Абляционная чистка (`C1a → C1b → C1c`), замеры и заморозка vision | Строго после `v7.0`, до `v7.5` |
| **Фаза 2a (`v7.5a`)** | Multi-Label `32` класса `Sigmoid` (без Head 2) + датасет с заголовками + метрики | Код готов, ждёт `C1` |
| **Фаза 2b (`v7.5b`)** | Подключение Head 2 (лиги, завязки, штили, `8` каналов) + метрики | Код готов, ждёт `v7.5a` |
| **Этап `C2`** | Чистка OCR/legacy (`f4_boxes`, YAML) и абляция размера `TextHead` + метрики | Строго до долгого `v7.8` |
| **Фаза 3 (`v7.8-Large`)** | Встроенный хоровой OCR (Head 3: `RoIAlign(F_4) → Transformer + CTC`) + метрики | Код готов, ждёт `C2` |
| **Этап `C3` + Фаза 4 (`v8.0`)** | Real-Scan Noisy Student (`70/30`), аудит экспорта и финальное снятие метрик | Код готов, ждёт `v7.8` |

---

## Фаза 0 (`C0`) — Подготовка данных, аудит кода, метрики baseline `v6` и мониторинг

### Код, данные и аудит ([trouble.md](trouble.md))
- [x] Исключены 26 закрытых романсов OpenScore Lieder (`configs/holdout_closed.json`), исправлен leak-free сплит без раздувания по `Misc` и цепочкам имён (`U-24`, `b5ad91d`).
- [x] Шрифты вендорены внутри пакета (`src/dieza_unet_v7/fonts/`), добавлены `font_dirs` и проверка чернил (`U-01`), валидация 2 встроенных SMuFL-шрифтов Verovio `Leipzig`/`Bravura` (`U-03`).
- [x] Исправлены SVG-таргеты: привязка лиг и `spanning` (`U-02`), смешанные `<words>+<dynamics>` (`U-27`), боксы кириллицы и `TextDiacritic` (`U-07`), заголовки/авторы `pgHead` с `header_prob=0.7` при `footer="none"` и фикс `resvg_py`/Windows mojibake (`U-28`, `96bb062`, `e22a478`).
- [x] Реализована возобновляемая сборка шардов `prepare_pdmx.py --build-shards` без потерь и дублей страниц при прерывании (`U-06`).
- [x] Расширен хоровой алфавит `CHORAL_ALPHABET` (`263 → 386` токенов: церковнославянский, европейские и греческий с фильтром шрифтов `Tinos`/`DejaVu Serif`, без валлийского `ŴŵŶŷ`).
- [x] Закрыты аудитные правки архитектуры, обучения и экспорта: `ChoralOmrDataset` и края страниц (`U-05`, `U-33`), `ScanAugmentor` (`U-04`), `LayerNorm2d`/`GRN`/DS/`FocalTverskyLoss`/`BF16`/`AxialAttentionBlock` (`U-08`, `U-09`, `U-11`, `U-29`, `U-30`, `U-31`), GCS/Spot (`U-19`, `U-26`), `INT8 QDQ` (`U-21`), Apple MPS (`eed923f`).

### Снятие метрик baseline `v6` и мониторинг ([MONITORING.md](MONITORING.md))
- [x] **Снятие метрик baseline `v6` (Model-level ONNX):** прогон `dieza-unet-v6.onnx` на замороженном `val`-шарде (`36` стр., `blend=mean`: `mIoU_v6_core5 = 0.4425`, `mIoU_v6_all23 = 0.5360`, per-stratum `choral/complex/keyboard/other`), запись в [registry/dieza-unet-v6.json](../registry/dieza-unet-v6.json) и калибровка оси `v6_core` в `configs/monitoring/expected_trajectories.yaml` (`e22a478`).
- [x] **Снятие метрик скорости (ORT CPU 1T `768²`):** `p50/p95` `v6` (`1892/1901 мс`) vs `v7.0-Base` (`3549/3586 мс`, `1.88×`) и паритет FP32 (`max_abs_diff = 8.35e-7 < 1e-4`).
- [x] Реализована и проверена система мониторинга M1–M3: канонические логи (`run_manifest.json`, `heartbeat.json`, `steps.jsonl`, `epochs.jsonl`, `alerts.jsonl`), внешний `--check-watchdog`, `TensorBoardSink` (`tb/`), `--backtest`, `report.html`.
- [x] Реализован перенос эволюции и лёгкой телеметрии между машинами: `--record-run`/`--register-run` (`epoch_curve` в `registry/<run_id>.json` с авто-восстановлением без `runs/`) + `--push-telemetry`/`--pull-telemetry` без `.pt` и `canary/` (`bcc902d`).

---

## Фаза 1 (`v7.0-Base`) — Базовая 24-классовая модель (`softmax`)

- [x] Собран первый обучающий набор PDMX (`4794 / 507 / 509` стр., манифест `6986` партитур `5768 / 620 / 598`, без заголовков).
- [x] Запущено обучение `v7.0-Base` (`configs/v7_0_base_dropin.yaml`, `40` эпох, Apple M2 Max, `batch 2×8`, старт 2026-12-31).
- [ ] *(в работе)* Дождаться завершения обучения `v7.0-Base` (40 эпох).
- [ ] Экспортировать EMA `best.pt` в `dieza-v7-vision.onnx` (`opset 17`, `RepConvBlock.fuse()`, без `ds_heads`) и пройти паритет `PyTorch EMA vs ORT FP32 < 1e-4` на боевых размерах (`768×768`, `512×768`).
- [ ] **Снятие метрик `v7.0-Base`:**
  - зафиксировать прогон в `registry/<run_id>.json` (`--record-run`), откалибровать `configs/monitoring/expected_trajectories.yaml` и проверить rolling-origin `--backtest` + `report.html`;
  - снять Model-level ONNX метрики (`--eval-onnx-baseline`: `mIoU_v6_core5`, `mIoU_v6_all23`, per-stratum IoU, `latency_ms`) и провести честное A/B сравнение `v7.0-Base` vs `dieza-unet-v6.onnx` на одинаковых `val`-страницах при `blend=mean` (`scripts/compare_models.py`), плюс отдельно сравнить `blend=hann` vs `blend=mean` в Python.
- [ ] **Анализ метрик `v7.0-Base` и решение (Go/No-Go к `C1`):**
  - разобрать `ERR` и `Δlogit` против `v6`, слабые классы (`Sharp/Flat/Natural/Dot/Flag`), просадки по стратам (`choral/complex/keyboard/other`), `overfitting_gap` и `canary` на реальных сканах;
  - сравнить `blend=hann` vs `blend=mean` и зафиксировать опорные цифры, от которых будут считаться допуски на этапе `C1`.

---

## Этап `C1` — Абляционная чистка и заморозка vision-архитектуры ([CLEANUP.md](CLEANUP.md))

> **Обязательное окно:** строго **после** снятия метрик `v7.0-Base` и строго **до** долгого обучения `v7.5-Base` / `v7.5-Large`.

- [ ] Зафиксировать до старта абляций допуски потерь по метрикам (`mIoU_rare`, `Staff/Dot/Slur`, F1 концов лиг), минимальный полезный выигрыш в мс и парные `seed`.
- [ ] **`C1a` (на `v7.0`):** отдельно сузить `d1` (`c2 → c1` + обновить `decoder.out_channels`), отдельно убрать `3×3 RepConvBlock` refine в `OMRSegmentationHead`, затем проверить комбинацию.
- [ ] **`C1b` (на `v7.0`):** отдельно проверить удаление `StripConvNeXtBlock.rep_refine`, повторного `CoordAtt` декодера (`up_f8/f4/f2`), `GRN`, глубины `bottleneck_attn` (`2→1` Base / `4→2` Large) и `mlp_ratio` (`4.0→2.0`); перепроверить сборку победителей против исходной модели.
- [ ] **`C1c` (на коротком `v7.5`):** сравнить исходную модель с финалистом `C1a+C1b` сначала при сохранённом `Geometry refine`, затем без него; подтвердить на целевом `v7.5-Large 1024²`.
- [ ] **Снятие метрик по каждой абляции `C1`:** `mIoU_rare`, поклассовые `Staff/Dot/Slur`, на `C1c` — корпусные `TP/FP/FN` концов лиг (`geom_endpoint_f1`, `geom_pair_f1`) и `overlap_pixel_f1`, профиль операторов ORT, `p50/p95` (тайл и страница) и паритет FP32 `< 1e-4`.
- [ ] **Анализ метрик после чистки `C1` и отбор топологии:**
  - сверить каждую абляцию (`C1a`, `C1b`, `C1c`) и сборку победителей против исходной модели по заранее заданным допускам качества и минимальному выигрышу в мс (с учётом парных `seed` и эффекта взаимодействия упрощений);
  - отбраковать правки, давшие просадку по `Staff/Dot/Slur` или концам лиг либо не давшие значимого ускорения по профилю ORT, и зафиксировать обоснование выбора в `docs/CLEANUP.md` и `registry/`.
- [ ] Заморозить выбранную vision-топологию в `configs/v7_5_*.yaml`, `v7_8_multitask_large.yaml`, `v8_0_realscan_large.yaml` и проверить долю перенесённых весов `--init-from` по блокам (`U-18`).

---

## Фаза 2a (`v7.5a`) — Multi-Label `32` класса `Sigmoid` (без Head 2)

- [x] Реализованы `--init-from` (`24 → 32` с prior bias init `-4.6`, `U-18`), `do_bg=False` (`U-10`), `TiledOnnxSegmenter` (`U-22`) и конфиги `configs/v7_5_multilabel_{base,large}.yaml`.
- [ ] Пересобрать шарды PDMX с заголовками и авторами (`U-28`, `header_prob=0.7`) строго по **исходному манифесту `6986` партитур (`5768 / 620 / 598`)** без пересчёта сплита (чтобы `140` произведений из `train` `v7.0` не утекли в `test`).
- [ ] Обучить `v7.5a` (`32` класса `Sigmoid`, без Head 2) и экспортировать ONNX (`FP32 max_abs_diff < 1e-4`).
- [ ] **Снятие метрик `v7.5a`:** записать прогон в `registry/<run_id>.json` (`--register-run` + `--eval-onnx-baseline`), откалибровать per-class пороги $\tau_c^*$, подтвердить `overlap_pixel_f1`, `mIoU_v7_extra8` и отсутствие регрессии по `mIoU_v6_core5`, обновить `Readiness Radar` (`report.html`).
- [ ] **Анализ метрик `v7.5a` и решение (Go/No-Go к `v7.5b`):** проверить баланс `Precision/Recall` на редких и новых классах (не раздувает ли Tversky `FP`), прирост `ERR` относительно `v7.0` и качество разделения перекрытий перед подключением Head 2.

---

## Фаза 2b (`v7.5b`) — Подключение Head 2 (геометрия лиг и штилей, `8` каналов)

- [x] Реализованы Head 2 (`U-12`, `U-13`, `U-14`), 2-канальная маска `geom_mask`, корпусный `GeometryAccumulator` и метрика F1 пары концов (`U-25`).
- [ ] Обучить `v7.5b` (`--init-from v7.5a`) и экспортировать ONNX (`FP32 max_abs_diff < 1e-4`).
- [ ] **Снятие метрик `v7.5b`:** записать прогон в `registry/<run_id>.json` (`--register-run` + `--eval-onnx-baseline`), подтвердить `geom_endpoint_f1`, `geom_pair_f1`, `geom_offset_mae_px ≤ 2.0 px`, `geom_stem_miou` и якорные `mIoU_v6_core5`/`overlap_pixel_f1`, обновить `Readiness Radar` (`report.html`).
- [ ] **Анализ метрик `v7.5b` и решение (Go/No-Go к `C2`):** проверить, не просели ли OMR-классы из-за Head 2 (`grad_norm_geom` vs `grad_norm_omr`), разобрать ошибки на коротких `tie` vs длинных `slur` и на краях тайлов.

---

## Этап `C2` — Чистка OCR и legacy-кода ([CLEANUP.md](CLEANUP.md))

> **Обязательное окно:** строго **до** долгого запуска Фазы 3 (`v7.8-Large`, `60` эпох).

- [ ] Прогнать внешний `RoIAlign` (`mode="roi"`) на всех ширинах (`48..384`), включая максимум, смешанный padding и пустую страницу без боксов, и проверить паритет `dieza-v7-text.onnx`.
- [ ] Удалить legacy-ветку встроенного `RoIAlign` (`mode="f4_boxes"` в `onnx_export.py`, `heads.py`, `train.py`) и мёртвые YAML-ключи (`text_decoder`, `upsample`).
- [ ] Проверить реальное распределение редких европейских/греческих символов и заголовков `pgHead` в валидационной выборке.
- [ ] Провести короткую абляцию размера `TextHead` (`3` слоя `d=256` vs `2` слоя `d=192`).
- [ ] **Снятие метрик абляции `C2`:** `oracle-CER`, `full-page predicted-box CER` (`U-25`), `box_f1`, `diacritic_acc` с разбивкой по языковым группам (церковнославянский, немецкий, греческий и др.) и отдельно заголовкам/авторам `pgHead`, плюс замер задержки `dieza-v7-text.onnx`.
- [ ] **Анализ метрик после чистки `C2` и выбор `TextHead`:** сравнить `3×256` vs `2×192` по всем языковым группам и заголовкам, разделить ошибки детектора боксов и декодера (`pred_box_cer − oracle_cer`), разобрать `ocr_errors_top20` и утвердить финальный конфиг `TextHead` до долгого запуска `v7.8`.

---

## Фаза 3 (`v7.8-Large`) — Встроенный хоровой OCR (Head 3)

- [x] Реализованы `DiezaUNetV7TextHead` (`roi_align` в `float32` `U-16`, экспорт `mode="roi"` `U-15`), квоты текстовых боксов и `U+FFFD` в декодерах (`U-17`), `predicted-box OCR` (`U-25`), сшивка `FP16 F_4` в Python (`U-22`).
- [ ] Обучить `v7.8-Large` (`--init-from v7.5b`, до `60` эпох) и экспортировать `dieza-v7-vision.onnx` + `dieza-v7-text.onnx` (`FP32 max_abs_diff < 1e-4`).
- [ ] **Снятие метрик `v7.8-Large`:** записать прогон в `registry/<run_id>.json` (`--register-run` + `--eval-onnx-baseline`), подтвердить `oracle-CER < 2%`, `full-page predicted-box CER < 2%` (кириллица, церковнославянский, европейские/греческий, заголовки `pgHead`), `diacritic_acc ≥ 0.99` (`0` потерь `ё`), `ctc_blank_ratio` / `ctc_empty_pred_ratio`, сохранность OMR + Head 2, обновить `Readiness Radar` (`report.html`).
- [ ] **Анализ метрик `v7.8-Large` и решение (Go/No-Go к `v8.0`):** разобрать `ocr_errors_top20`, проверить баланс градиентов всех 3 голов (`omr`/`geom`/`text`) и оценить реальный `domain_gap` по `canary` перед дообучением на сканах.

---

## Этап `C3` и Фаза 4 (`v8.0-Large`) — Реальные сканы (Noisy Student) и финальный экспорт ONNX

- [x] Реализованы `MixedSyntheticRealDataset`, `pseudo_label.py`, `self_train.py`, `scripts/import_cvat.py` (`U-20`).
- [ ] Подготовить реальные хоровые сканы (`TARGET_INTERLINE = 20 px`, строго исключить dev/test и `cvat_top_k=30`), прогнать псевдоразметку с `valid_mask.png` (`has_geom_gt=False`) и проверить выборку вручную.
- [ ] Разметить/проверить сложнейшие сканы в CVAT и импортировать через `scripts/import_cvat.py`.
- [ ] Обучить `v8.0-Large` (`--init-from v7.8`, `10` эпох, `70%` синтетика + `30%` реальные сканы, архитектура заморожена).
- [ ] **Этап `C3` (финальный аудит экспорта ONNX):** проверить на финальных EMA-весах, что `ds_heads = None`, все `RepConvBlock` свёрнуты, `ModelEMA` не попал в `.onnx`; пройти паритет `FP32 < 1e-4` по всем выходам (вкл. `f4` и OCR), проверить конечность и допуски `FP16`, прогнать калиброванный `INT8 QDQ` (`--calib-dir`).
- [ ] **Снятие финальных метрик `v8.0-Large`:**
  - записать прогон в `registry/<run_id>.json` (`--register-run` + `--eval-onnx-baseline`) для `FP32` / `FP16` / `INT8 QDQ` (`int8_miou_delta ≤ 0.5%`, `p50/p95` CPU и GPU);
  - снять метрики на отложенных реальных хоровых сканах и фото с телефона (`canary`, CVAT-валидация, снижение `domain_gap`, `0` регрессий по `mIoU_v6_core5`);
  - собрать итоговый [report.html](MONITORING.md) с полной кривой эволюции `v6 → v7.0 → v7.5a → v7.5b → v7.8 → v8.0`, матрицей `2×2` и 5-осевым `Readiness Radar`.
- [ ] **Финальный анализ метрик после `C3` / `v8.0` и решение о релизе:**
  - проверить, какие форматы квантизации (`FP32` / `FP16` / `INT8 QDQ`) проходят допуски точности и скорости (отбраковать `INT8`, если просадка `mIoU_rare > 0.5%` или нет ускорения на CPU);
  - разобрать итоговый вклад каждой фазы (`ERR`, `Δlogit`, матрица `N×D`, `Readiness Radar`) и зафиксировать релизную версию артефактов ONNX.
