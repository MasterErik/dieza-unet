# Система мониторинга, оценки и прогнозирования развития `dieza-unet-v7+`

**Статус:** дизайн-спецификация (`v1.0`, 2026-12-30)  
**Связанные документы:** [MONITORING_THEORY.md](MONITORING_THEORY.md) *(справочник формул с примерами)* · [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md) · [TRAINING.md](TRAINING.md) · [trouble.md](trouble.md)

---

## Зачем нужна эта система

Разработка `dieza-unet-v7+` идёт поэтапно (`v6 → v7.0 → v7.5a → v7.5b → v7.8 → v8.0`) в трёх средах (локальная рабочая станция 64 ГБ, Vertex AI `A100`/`H100` Spot, Colab smoke) силами двух разработчиков (`MasterErik` и `ddkolja`). На каждом шаге меняются архитектура, число классов (`24 → 32`), активация (`softmax → sigmoid`), состав голов (OMR / Geometry / OCR), аугментации и сами формулы оценки.

Система мониторинга решает **четыре задачи**:
1. **Живая диагностика обучения:** видеть не только общий `loss`, но и «здоровье двигателя» — конфликт голов, насыщение градиентов, простой GPU на DataLoader, коллапс CTC, отставание EMA и переобучение под синтетику Verovio.
2. **Сквозная сопоставимость при смене модели и формул:** не терять историю и не принимать изменение формулы скора или набора классов за реальный прирост/деградацию модели.
3. **Математическая модель развития (прогноз и сверка):** оценивать ожидаемую кривую обучения внутри прогона и ожидаемый вклад каждой правки между релизами, вовремя останавливая неудачные запуски (экономия кредитов Vertex AI).
4. **Приватность и отсутствие vendor lock-in:** единый канонический журнал на диске / в GCS / на Google Drive; защищённые авторским правом реальные партитуры никогда не отправляются во внешние облачные SaaS-трекеры.

---

## 1. Текущее состояние и пробелы (Gap Analysis)

| Компонент | Что уже есть в коде (`trainer.py`, `metrics.py`, `train.py`) | Чего не хватает |
|---|---|---|
| Лог эпох | `history.jsonl`: `train_loss*`, `val_loss*`, `miou_rare`, `cer`, `wer`, `score`, `geom_*`, `canary` | `class_ious` считается, но **не пишется** в `history.jsonl`; нет сырых `(TP, FP, FN)` для ретроспективного пересчёта |
| Лог шагов | Только `print()` в stdout каждые `log_every` батчей | Нет `steps.jsonl`: норм градиентов по головам, `% clipping`, `data_wait_ratio`, `vram_peak_gb`, `ema_param_delta`, `ctc_blank_ratio` |
| Сопоставимость | `composite_checkpoint_score` и `mIoU_rare` меняют смысл между `v7.0`, `v7.5` и `v7.8` | Нет `run_manifest.json` (`git_sha`, `metric_schema_ver`, `change_tag`), сквозного якоря `mIoU_v6_core5` и протокола смены формул |
| Прогноз и визуализация | Статические PNG раз в 5 эпох (`visuals/`, `canary/`) | Нет живого дашборда (TensorBoard / HTML), математической модели ожидаемой кривой, коридора нормы и реестра версий `v6 → v8.0` |

---

## 2. Трёхслойная архитектура мониторинга

Ядро не привязано ни к одному конкретному UI или SaaS: источником правды всегда служат локальные структурированные файлы запуска, которые синхронизируются вместе с чекпоинтами.

```text
DiezaTrainer (шаги + валидация + canary + сырые TP/FP/FN)
       │
       ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Слой 1 — Канонический журнал запуска (runs/<run_id>/)                │
│   • run_manifest.json  — паспорт прогона, git_sha, схема, parent_run │
│   • steps.jsonl        — телеметрия оптимизации/железа каждые N шагов │
│   • epochs.jsonl       — сырые TP/FP/FN, якорные + фазовые метрики   │
│   • visuals/, canary/  — PNG-оверлеи и разбор ошибок OCR             │
│   (синк в gs://<bucket>/runs/<run_id>/ и/или зеркало Google Drive)   │
└──────────────────┬───────────────────────────────────┬───────────────┘
                   │                                   │
                   ▼                                   ▼
┌────────────────────────────────────┐  ┌─────────────────────────────────────┐
│ Слой 2 — Живые приёмники (Sinks)   │  │ Слой 3 — Аналитик развития          │
│ • TensorBoardSink (по умолчанию —  │  │ scripts/monitor_report.py           │
│   локально + Vertex AI TensorBoard)│  │ • читает runs/ и registry.jsonl     │
│ • DVCLiveSink (опц., лёгкие логи   │  │ • пересчитывает прошлые прогоны по  │
│   в Git / DVC experiments)         │  │   новой формуле из raw TP/FP/FN     │
│ • Aim/MLflow/W&B Sink (опц., без   │  │ • фитит прогнозные кривые и коридор │
│   защищённых авторским правом PNG) │  │ • строит макро-таймлайн v6 → v8.0   │
│ • AlertSink (консоль / Telegram    │  │   с вехами изменений и ERR-бюджетом │
│   при RED-алерте, NaN, SIGTERM)    │  │ • генерирует автономный report.html │
└────────────────────────────────────┘  └─────────────────────────────────────┘
```

---

## 3. Сопоставимость сквозь изменения модели и формул оценки

### 3.1. Принцип достаточных статистик (Raw Sufficient Statistics)
Агрегаты (`mIoU_rare`, `score`, `CER`) — производные величины. При изменении весов в `composite_checkpoint_score` или списка `RARE_TRACKED_CLASSES` старые агрегаты обесцениваются. Поэтому на каждой валидации в `epochs.jsonl` сохраняются **целочисленные сырые счётчики**:
- **OMR (на каждый класс `0..C-1`):** `tp`, `fp`, `fn` *(из них точно восстанавливаются `intersection = tp`, `union = tp + fp + fn`, `IoU`, `Precision`, `Recall`, `F1`)* + аналогичные `tp, fp, fn` для **24-классовой проекции `V7_TO_V6_FOLD`** и отдельно для зоны перекрытий (`active_fg_classes >= 2`).
- **Geometry (Head 2):** `ep_tp, ep_fp, ep_fn`, `pair_tp, pair_fp, pair_fn`, `offset_abs_sum_px, offset_count`, `stem_up_{tp,fp,fn}`, `stem_down_{tp,fp,fn}`.
- **OCR (Head 3):** `oracle_{char_edits, total_chars, word_edits, total_words}`, `pred_box_{char_edits, total_chars, matched, pred_boxes, gt_boxes}`, `diacritic_{correct, total}`, `ctc_{blank_frames, total_frames}`.

Любая новая формула оценки ретроспективно применяется ко всей истории `epochs.jsonl` за секунду без повторного прогона чекпоинтов.

### 3.2. Два контура метрик: Anchor Suite vs Work Suite
- **Якорный контур (`Anchor Suite` — инвариантен от `v6` до `v8.0`):**
  1. `mIoU_v6_core5`: среднее IoU по 5 базовым редким классам (`Sharp, Flat, Natural, Dot, Flag`) после проекции `V7_TO_V6_FOLD` на **замороженном** `val`-наборе.
  2. `mIoU_v6_all23`: среднее IoU по всем 23 foreground-классам `v6` (без `BG`).
  3. `canary`: фиксированные 3–5 реальных хоровых сканов (`--holdout-scans-dir`).
  4. **Внешний бизнес-якорь (Go `dieza-omr`):** `sosna_eval`, `probev36`, эталонные партитуры (Висков, Архангельский, Сисаск, «You Raise Me Up») — фиксируются в `registry.jsonl` после экспорта ONNX.
- **Фазовый контур (`Work Suite` — специфичен для текущей фазы):**
  - `v7.0`: `mIoU_v6_core5`, per-stratum IoU (`choral/keyboard/complex/other`).
  - `v7.5a`: `mIoU_v7_extra8` (8 новых классов), `overlap_pixel_f1`, калибровка порогов Sigmoid.
  - `v7.5b`: `geom_endpoint_f1`, `geom_pair_f1`, `geom_offset_mae_px`, `geom_stem_miou`.
  - `v7.8`: `oracle_cer`, `pred_box_cer`, `box_f1`, `diacritic_acc`, `ctc_blank_ratio`.
  - `v8.0`: метрики на отложенных реальных сканах и CVAT-валидации + `domain_gap`.

### 3.3. Протокол смены формулы оценки (Shadow / Bridge Rule)
Когда меняется код расчёта метрик, порог матчинга или состав валидационного датасета:
1. Инкрементируется `metric_schema_version` (например, `1 → 2`) и в `registry.jsonl` записывается `changepoint` с описанием правки.
2. Если новую формулу можно точно вычислить из сохранённых `raw_stats`, `monitor_report.py` пересчитывает всю прошлую серию автоматически.
3. Если формула не выводится из старых счётчиков (например, изменился алгоритм детекции текстовых боксов или пересобрались `val`-шарды), **1–2 опорных чекпоинта** (например, последний `best.pt`) прогоняются в **bridge-режиме** по обеим версиям формулы. Фиксируется систематический сдвиг:
   $$\Delta_{\text{formula}} = M_{\text{new}}(\theta_{\text{ref}}) - M_{\text{old}}(\theta_{\text{ref}})$$
   На макро-графике в точке смены формулы рисуется разрыв / вертикальная веха с подписью `Δ_formula`, что исключает ложную интерпретацию скачка.

### 3.4. Схемы канонических файлов

#### `run_manifest.json` (создаётся при старте запуска)
```json
{
  "schema_version": 1,
  "metric_schema_version": 1,
  "run_id": "2026-12-30_v7_5a_base_local",
  "phase": "v7.5a",
  "profile": "base",
  "environment": "local_64gb",
  "git_sha": "abc1234",
  "git_dirty": false,
  "config_path": "configs/v7_5_multilabel_base.yaml",
  "config_hash": "sha256:...",
  "dataset_fingerprint": "pdmx_8000_v1_sha256:...",
  "val_fingerprint": "pdmx_val_det_v1_sha256:...",
  "parent_run_id": "2026-12-25_v7_0_base_local",
  "init_mode": "init_from",
  "transfer_ratio": 0.9977,
  "change_tag": "switch-sigmoid-32-overlap-x3",
  "change_category": "architecture",
  "notes": "Переход на 32 класса Sigmoid без Head 2 (проверка разделения перекрытий)"
}
```
Допустимые значения `change_category`: `baseline`, `data`, `architecture`, `loss`, `head`, `hyperparams`, `metric_formula`, `postprocess`.

#### `steps.jsonl` (пишется каждые `N` шагов оптимизатора, например `N = 25`)
```json
{
  "epoch": 3,
  "global_step": 450,
  "lr": 0.000285,
  "loss": 0.412,
  "loss_share": {"omr": 0.58, "ds": 0.14, "geom": 0.28, "text": 0.0},
  "grad_norm": {"total": 0.84, "encoder": 0.51, "omr": 0.42, "geom": 0.39, "text": 0.0},
  "grad_clip_rate": 0.12,
  "nan_skipped": 0,
  "ema_param_delta": 0.018,
  "step_time_ms": 142.5,
  "data_wait_ratio": 0.08,
  "vram_peak_gb": 19.4
}
```

#### `epochs.jsonl` (1 строка на эпоху — обратная совместимость с `history.jsonl`)
```json
{
  "schema_version": 1,
  "metric_schema_version": 1,
  "epoch": 9,
  "global_step": 1800,
  "lr": 0.000264,
  "elapsed_sec": 312.4,
  "gpu_hours_cum": 0.87,
  "train": {"loss": 0.341, "loss_omr": 0.210, "loss_ds": 0.052, "loss_geom": 0.079, "loss_text": 0.0},
  "val": {
    "loss": 0.368, "loss_omr": 0.228, "loss_ds": 0.055, "loss_geom": 0.085, "loss_text": 0.0,
    "score": 0.7142,
    "raw_score": 0.7088
  },
  "anchor": {
    "miou_v6_core5": 0.7681,
    "miou_v6_all23": 0.8412
  },
  "phase_metrics": {
    "miou_rare": 0.7142,
    "miou_v7_extra8": 0.6805,
    "overlap_pixel_f1": 0.6320,
    "per_stratum_miou_rare": {"choral": 0.721, "keyboard": 0.709, "complex": 0.695, "other": 0.731},
    "geom_endpoint_f1": 0.742,
    "geom_pair_f1": 0.661,
    "geom_offset_mae_px": 2.34,
    "geom_stem_miou": 0.812,
    "oracle_cer": null,
    "pred_box_cer": null,
    "diacritic_acc": null,
    "ctc_blank_ratio": null
  },
  "raw_stats": {
    "per_class": {"Sharp": {"tp": 18420, "fp": 2910, "fn": 2415}},
    "v6_fold_per_class": {"Sharp": {"tp": 18420, "fp": 2910, "fn": 2415}},
    "overlap": {"tp": 41200, "fp": 21800, "fn": 26100},
    "geom": {"ep_tp": 612, "ep_fp": 198, "ep_fn": 227, "pair_tp": 511, "pair_fp": 245, "pair_fn": 280, "offset_abs_sum_px": 2418.2, "offset_count": 1033},
    "ocr": null
  },
  "canary": {
    "num_scans": 4,
    "mean_entropy": 0.0642,
    "uncertain_frac": 0.0184,
    "epoch_stability_iou": 0.941,
    "mean_fg_fraction": 0.118
  },
  "forecast": {
    "target_metric": "miou_rare",
    "expected_now": 0.702,
    "pred_final": 0.796,
    "pred_final_std": 0.018,
    "z_score": 0.68,
    "gate_reach_prob": 0.89,
    "status": "GREEN"
  }
}
```

#### `runs/registry.jsonl` (общий журнал вех и внешних проверок)
Хранит по одной записи на каждый значимый прогон/чекпоинт/изменение: ссылки на `run_id`, `parent_run_id`, `change_tag`, итоговые `anchor`-метрики, `ort_max_abs_diff`, `int8_miou_delta`, `latency_ms` и результаты Go-приёмки (`sosna_score`, закрытые тикеты `T-*`).

---

## 4. Каталог метрик состояния модели и диагностическая матрица

### 4.1. Четыре слоя наблюдаемости

| Слой | Периодичность | Метрики | Зачем нужны |
|---|---|---|---|
| **1. Оптимизация и железо** | Каждые 25–50 шагов | `lr`, `grad_norm_{total,encoder,omr,geom,text}`, `grad_clip_rate`, `loss_share_*`, `nan_skipped`, `ema_param_delta`, `ema_vs_raw_val_gap`, `data_wait_ratio`, `step_time_ms`, `vram_peak_gb` | Ловит конфликт голов в Multi-Task (`v7.5b`/`v7.8`), перегретый LR, узкое место CPU на распаковке `.tar`/`zlib`, чрезмерный `ema_decay` на коротких фазах (`v8.0`, 10 эпох) |
| **2. Сегментация OMR** | Каждую эпоху | Per-class `Precision / Recall / IoU` (из сырых `TP/FP/FN`), `mIoU_v6_core5`, `mIoU_v6_all23`, `mIoU_v7_extra8`, **`overlap_pixel_f1`**, разбивка по 4 стратам PDMX, калибровка `ECE` и оптимальные пороги $\tau_c^*$ для Sigmoid | Показывает, не раздувает ли Tversky ($\alpha=0.3, \beta=0.7$) ложноположительные маски; разделяет качество на хоре vs клавире; подбирает per-class пороги для `GridU32` |
| **3. Геометрия и OCR** | Каждую эпоху | `geom_endpoint_f1`, `geom_pair_f1` (отдельно короткие `tie` vs длинные `slur`, центр vs край тайла), `geom_offset_mae_px`, `geom_stem_miou`; **`oracle_cer`** vs **`pred_box_cer`**, `box_f1`, **`ctc_blank_ratio`**, **`diacritic_acc`** (`ё/й/ѣ/і/ѳ/ѵ`), топ-20 худших слов (`GT vs Pred`) | `pred_box_cer − oracle_cer` точно разделяет ошибки детектора боксов и ошибки текстовой головы; `ctc_blank_ratio` мгновенно ловит коллапс CTC; `diacritic_acc` контролирует тикет `T-yo` |
| **4. Реальные сканы и прод** | Раз в 5 эпох + релиз | `canary.mean_entropy`, `canary.uncertain_frac` ($0.2 < p < 0.8$), **`canary.epoch_stability_iou`** (IoU предсказаний эпохи $t$ vs $t-5$ без разметки), `seam_diff_pct` (Ханн vs Mean), `ort_max_abs_diff`, `latency_ms`, Go `sosna_eval` | Измеряет domain shift «синтетика PDMX → реальные сканы» без ручной разметки, стабилизацию весов и финальный эффект в `dieza-omr` |

### 4.2. Диагностическая матрица «симптом → причина → действие»

| Симптом в мониторинге | Вероятная причина | Рекомендуемое действие |
|---|---|---|
| `train_loss ↓`, `val_loss ↓`, но `canary.mean_entropy ↑` и `uncertain_frac ↑` | Переобучение под идеальный рендер Verovio (domain overfitting) | Усилить `ScanAugmentor` (шум/размытие/морфология), проверить ранний чекпоинт, ускорить переход к Фазе 4 |
| `grad_norm_text` или `grad_norm_geom` в `> 5×` больше `grad_norm_omr`, при этом `mIoU_v6_core5 ↓` | Доминирование новой головы разрушает общие признаки энкодера | Уменьшить `geom_loss_weight`/`text_loss_weight` или включить 2 эпохи прогрева новой головы с замороженным бэкбоном |
| `grad_clip_rate > 0.30` устойчиво после warmup | Завышенный LR или грязные/взрывные таргеты (например, offset выбросы) | Проверить `smooth_l1_beta`, зажать LR в `0.5×`, проверить выборку батчей с максимальной нормой градиента |
| `Recall ↑↑`, но `Precision ↓` и `IoU` стоит на месте на редких классах | Слишком агрессивный `Tversky` ($\beta=0.7$) или некалиброванный порог `0.5` | Проверить кривую `IoU(τ)` по порогу `τ ∈ [0.3, 0.8]`; при необходимости скорректировать `α/β` |
| `val.score(EMA)` существенно ниже `val.raw_score` к середине фазы | `ema_decay=0.999` слишком медленный для числа шагов фазы (особенно в `v8.0` на 10 эпох) | Снизить `ema_decay` до `0.99`–`0.995` для коротких фаз дообучения |
| `ctc_blank_ratio > 0.92` после 3-й эпохи `v7.8` | Коллапс CTC в пустую строку | Проверить `input_lengths`, `RoIAlign` в `float32`, поднять LR текстовой головы или прогреть её отдельно |
| `pred_box_cer − oracle_cer > 0.03` при низком `oracle_cer` | Текстовая голова читает хорошо, проблема в фрагментации/пропусках боксов `Text \| TextDiacritic` | Чинить `extract_candidate_text_boxes` и качество маски `Text`/`TextDiacritic`, а не трансформер Head 3 |
| `data_wait_ratio > 0.35` на `A100`/`H100` или локальной 64 ГБ GPU | GPU простаивает в ожидании декодирования `.tar`/`zlib`/PNG на CPU | Увеличить `crops_per_page` (`2 → 4`), `num_workers` и размер LRU-кэша страниц |

---

## 5. Математическая модель развития модели и алгоритм сверки

> Подробное объяснение каждой формулы с расшифровкой параметров, текстовой записью и живыми числовыми примерами вынесено в отдельный пользовательский справочник: **[MONITORING_THEORY.md](MONITORING_THEORY.md)**.

Оценка траектории ведётся на **двух уровнях**: *(5.1) внутри одного обучения* и *(5.2) между изменениями и фазами релизов*.

### 5.1. Микро-модель: кривая обучения внутри прогона (эпоха $t$)

#### 1. Кривая потерь (смещённый степенной закон / Scaling Law)
$$\hat{L}(t) = L_\infty + A \cdot (t + t_0)^{-\alpha}, \qquad L_\infty \ge 0,\; A > 0,\; \alpha \in [0.25, 0.9]$$
- $L_\infty$ — неустранимая асимптота (шум данных / граничная неоднозначность пикселей);
- $t_0$ — «эффективный стартовый опыт»: при обучении с нуля $t_0 \approx 1$, при warm-start `--init-from` $t_0 \gg 1$ (кривая сразу пологая, без обвала на 1-й эпохе);
- В координатах $\log(L - L_\infty)$ от $\log(t + t_0)$ здоровое обучение выглядит как прямая с наклоном $-\alpha$.

#### 2. Кривые роста метрик качества ($M(t) \in [0, 1]$: `mIoU_rare`, `geom_pair_f1`, `1 - CER`)
По методологии байесовской экстраполяции кривых обучения (**Domhan et al., IJCAI 2015**) вместо одной жёсткой формулы используется **ансамбль из 3 монотонных насыщающихся кривых**:

1. **Перевёрнутый степенной закон (Inverse Power-Law):**
   $$\hat{M}_{\text{pow}}(t) = M_{\max} - (M_{\max} - M_0)\left(1 + \frac{t}{\tau}\right)^{-\beta}$$
2. **Кривая Вейбулла (Weibull — хорошо описывает S-образный старт от `warmup + EMA` при $\gamma > 1$):**
   $$\hat{M}_{\text{weib}}(t) = M_{\max} - (M_{\max} - M_0)\exp\!\left(-\left(\frac{t}{\tau}\right)^{\gamma}\right)$$
3. **Кривая Хилла / Morgan-Mercer-Flodin (MMF):**
   $$\hat{M}_{\text{mmf}}(t) = \frac{M_0 K^\kappa + M_{\max} t^\kappa}{K^\kappa + t^\kappa}$$

Здесь $M_0$ — стартовый уровень, $M_{\max} \in (M_0, 1]$ — асимптотический потолок архитектуры на данном датасете, $\tau$ (или $K$) — характерное время прогресса.

#### 3. Поправка на `--init-from` при подключении новой головы (`v7.0 → v7.5`, `v7.5b → v7.8`)
На первых 2–4 эпохах после добавления неинициализированной головы градиенты новой задачи часто дают временную просадку базовых метрик с последующим восстановлением:
$$\hat{M}_{\text{transfer}}(t) = \hat{M}(t) - \Delta_{\text{dip}} \cdot \frac{t}{\tau_d}\exp\!\left(1 - \frac{t}{\tau_d}\right), \qquad \Delta_{\text{dip}} \ge 0,\; \tau_d \in [1, 4]$$
Учёт этой поправки (для `anchor`-метрик в transfer-запусках) предотвращает ложные красные алерты в начале фазы.

#### 4. Трёхстадийный алгоритм онлайн-прогноза (Empirical Bayes / MAP Ensemble)
1. **Стадия прогрева ($t \le t_{\text{warm}}$, где $t_{\text{warm}} = \max(5, \text{warmup\_epochs} + 3)$):**
   Собственных точек слишком мало для устойчивого нелинейного фита. Ожидаемое значение $\hat{M}_{\text{plan}}(t)$ и ширина коридора $\sigma(t)$ берутся из **априорного паспорта фазы** (`configs/monitoring/expected_trajectories.yaml`).
2. **Стадия адаптивного прогноза ($t > t_{\text{warm}}$):**
   Для каждой из 3 моделей $m \in \{\text{pow}, \text{weib}, \text{mmf}\}$ решается ограниченная задача нелинейных наименьших квадратов с MAP-регуляризацией к априору (`scipy.optimize.least_squares`):
   $$\min_{\theta_m} \sum_{i=1}^{t} w_i \big(M_{\text{fact}}(i) - \hat{M}_m(i; \theta_m)\big)^2 + \lambda_{\text{prior}} \left(\frac{M_{\max} - M_{\max}^{\text{prior}}}{\sigma_{M}^{\text{prior}}}\right)^2$$
   где веса $w_i$ слегка выше у последних эпох (экспоненциальное забывание раннего шума), а $\lambda_{\text{prior}} \propto 1/t$ плавно затухает по мере накопления фактов.
   - Вес $p_m$ каждой модели в ансамбле пропорционален $\exp(-\text{RMSE}_m^2 / (2 s^2))$ на хвосте кривой.
   - Итоговый прогноз на финальную эпоху $T_{\text{end}}$:
     $$\hat{M}_{\text{ens}}(T_{\text{end}}) = \sum_m p_m \hat{M}_m(T_{\text{end}}), \qquad \sigma_{\text{ens}}^2 = \sum_m p_m \Big(\sigma_{\text{res},m}^2 + \big(\hat{M}_m(T_{\text{end}}) - \hat{M}_{\text{ens}}(T_{\text{end}})\big)^2\Big)$$
   - *(Опциональное расширение M3):* добавить в ансамбль предобученный трансформер **LC-PFN** (Adriaensen et al., NeurIPS 2023) для мгновенной байесовской оценки хвоста кривой без MCMC.
3. **Историческая калибровка:** после завершения первых 2–3 реальных прогонов (`trial`, `v7.0`) априорные параметры $(\tau, \beta, \gamma, M_{\max}^{\text{prior}})$ в `expected_trajectories.yaml` обновляются по фактическим `epochs.jsonl`.

#### 5. Индикаторы сверки и «светофор здоровья» прогона
На каждой эпохе $t$ считаются 4 числа:
- **Отклонение от траектории (Trajectory Z-score):**
  $$z(t) = \frac{M_{\text{fact}}(t) - \hat{M}_{\text{plan}}(t)}{\sigma(t)}$$
- **Вероятность достижения гейта фазы (`Gate Reach Probability`):**
  $$P_{\text{gate}}(t) = 1 - \Phi\!\left(\frac{M_{\text{gate}} - \hat{M}_{\text{ens}}(T_{\text{end}})}{\sigma_{\text{ens}}}\right)$$
- **Предельная отдача на GPU-час (ROI / Marginal Velocity):**
  $$v(t) = \frac{\bar{M}(t) - \bar{M}(t - w)}{H_{\text{gpu}}(t) - H_{\text{gpu}}(t - w)}, \qquad w = 5 \text{ эпох}$$
- **Обобщающий и доменный зазоры:**
  $$G_{\text{gen}}(t) = L_{\text{val}}(t) - L_{\text{train}}(t), \qquad \text{DomainDrift}(t) = \mathbf{1}\!\left[\Delta_5 L_{\text{val}} < 0 \;\land\; \Delta_5 H_{\text{canary}} > +0.01\right]$$

| Статус | Условие срабатывания | Интерпретация и действие |
|---|---|---|
| `GREEN` | $\|z(t)\| \le 1.5$ и $P_{\text{gate}} \ge 0.50$ | Модель идёт в коридоре плана |
| `BLUE_CHECK_LEAK` | $z(t) > +2.0$ устойчиво $\ge 3$ эпох | Отличный прорыв — **обязательно проверить** отсутствие утечки `train/val` или бага в таргетах |
| `YELLOW_PLATEAU` | $v(t) < v_{\min}$ два окна подряд при $t > 0.5\,T_{\text{end}}$ | Выход на полку; дальнейшие эпохи не окупают GPU-часы — можно останавливать и экспортировать `best.pt` |
| `YELLOW_DOMAIN_DRIFT` | `DomainDrift(t) == 1` два раза подряд | Переобучение под рендер Verovio; проверить визуалы `canary/`, усилить аугментации |
| `RED_UNDERPERFORM` | $z(t) < -1.5$ три эпохи подряд **или** $P_{\text{gate}} < 0.10$ при $t \ge 0.4\,T_{\text{end}}$ | Кандидат на **early stop** — остановить прогон, разобрать диагностическую матрицу (§4.2) |
| `RED_DIVERGENCE` | `NaN/Inf` в лоссе, рост `val_loss` $> 25\%$ за 2 эпохи или `ctc_blank_ratio > 0.95` после 5-й эпохи | Аварийная деградация — немедленная остановка |

---

### 5.2. Макро-модель: развитие между изменениями и фазами (`v6 → v8.0`)

На масштабе версий линейное сравнение $\Delta M$ искажает картину (переход `0.50 → 0.60` и `0.90 → 0.92` имеют одинаковую сложность — оба снимают ровно 20% остаточной ошибки).

#### 1. Бюджет сокращения остаточной ошибки (Error-Reduction Model)
Для любой метрики качества $M \in [0, 1]$ вводится остаточная ошибка $E = 1 - M$ (для OCR напрямую $E = \text{CER}$):
$$E_k^{\text{plan}} = E_{\text{floor}} + (E_0 - E_{\text{floor}}) \prod_{i=1}^{k} \big(1 - r_i^{\text{plan}}\big)$$
Фактический коэффициент полезного действия $i$-го изменения (новой архитектуры, окна Ханна, Multi-Label, Head 2, реальных сканов):
$$r_i^{\text{fact}} = \frac{E_{k-1} - E_k}{E_{k-1} - E_{\text{floor}}}$$
Эквивалентная аддитивная форма в логит-шкале (удобна для суммирования вкладов правок на графике «водопад» / Waterfall):
$$\text{logit}(M_k) = \ln\frac{M_k}{1 - M_k} = \text{logit}(M_0) + \sum_{i=1}^{k} \Delta_i^{\text{plan}} + \varepsilon_k$$

Если по итогам эксперимента $r_i^{\text{fact}} \ll r_i^{\text{plan}}$ (например, сняли `4%` ошибки вместо плановых `30%`), это прямой сигнал, что узкое место лежит в данных/таргетах или в другой компоненте, а не в изменённом блоке.

#### 2. Закон масштабирования «Размер сети ($N$) vs Объём данных ($D$)»
$$E(N, D) \approx E_\infty + \frac{A}{N^{\alpha_N}} + \frac{B}{D^{\alpha_D}}$$
По 3–4 опорным замерам (например, `trial 1k` vs `4k` vs `8k` партитур PDMX и `v7-Base ~16M` vs `v7-Large ~41M`) оценивается относительный вклад $\partial E / \partial \ln N$ против $\partial E / \partial \ln D$. Это отвечает на практический вопрос до запуска дорогих прогонов на `H100`: *сейчас мы упёрлись в ёмкость сети или в объём/разнообразие партитур?*

#### 3. Пятиосевой индекс зрелости (Readiness Radar)
Чтобы отслеживать общий вектор развития проекта независимо от смены частных формул внутри фаз, каждый релиз получает вектор из 5 нормированных координат:
$$s_j = \text{clip}\!\left(\frac{M_j - M_j^{\text{base}}}{M_j^{\text{target}} - M_j^{\text{base}}},\ 0.0,\ 1.2\right), \qquad R_{\text{total}} = \sum_{j=1}^{5} w_j s_j$$

| # | Ось зрелости | Основная метрика $M_j$ | Вес $w_j$ | Бейзлайн $M_j^{\text{base}}$ (`v6`) | Целевой порог $M_j^{\text{target}}$ (`v8.0`) |
|---|---|---|---:|---|---|
| 1 | **Базовый OMR (`v6-core`)** | `mIoU_v6_core5` (проекция `V7_TO_V6_FOLD`) | `0.25` | замер `v6` на `val` | `v6 + 0.12` (ориентир `≥ 0.85`) |
| 2 | **Перекрытия и новые классы** | `0.5·mIoU_v7_extra8 + 0.5·overlap_pixel_f1` | `0.20` | `0.00` (отсутствуют в `v6`) | `≥ 0.78` |
| 3 | **Геометрия лиг/штилей (Head 2)** | `0.6·geom_pair_f1 + 0.4·geom_stem_miou` | `0.20` | `0.00` (эвристика `curves.go`) | `≥ 0.82` (`offset_mae ≤ 2.0 px`) |
| 4 | **Встроенный OCR (Head 3)** | `1 − pred_box_cer` (с гейтом `diacritic_acc ≥ 0.99`) | `0.15` | замер внешнего Tesseract | `≥ 0.98` (`CER < 2%`, `0` потерь `ё`) |
| 5 | **Реальные сканы и Go E2E** | Сводный балл `sosna_eval` + эталоны (`probev36`) | `0.20` | `334/449` на «Сосне» (`v6`) | `≥ 92%` эталона, `0` регрессий |

*(Точные стартовые числа $M_j^{\text{base}}$ фиксируются единым замером `dieza-unet-v6.onnx` на замороженном `val`-наборе до старта Фазы 1.)*

---

### 5.3. Шаблон априорного паспорта траекторий (`configs/monitoring/expected_trajectories.yaml`)

Пример структуры, которую читает `scripts/monitor_report.py` для расчёта коридора нормы (числа ниже — стартовые инженерные ориентиры до калибровки на первом реальном прогоне `v7.0`):

```yaml
schema_version: 1
calibrated_from_runs: []  # заполняется после первых реальных прогонов

phases:
  v7.0:
    target_metric: miou_v6_core5
    total_epochs: 40
    warmup_epochs: 3
    gate_min: 0.78                 # минимум для Go/No-Go (уточнить по замеру v6 на val)
    error_reduction_plan: 0.30     # ожидание снятия ~30% остаточной ошибки относительно v6
    prior_curve:
      family: weibull
      m0: 0.25
      m_max: 0.85
      m_max_prior_std: 0.06
      tau: 10.0                    # ~63% пути к потолку к 10-й эпохе
      gamma: 1.15
    plateau_min_delta_per_5ep: 0.002

  v7.5a:
    target_metric: miou_rare
    total_epochs: 50
    warmup_epochs: 3
    gate_min: 0.74
    error_reduction_plan: 0.45     # по overlap_pixel_f1 относительно v7.0
    prior_curve:
      family: weibull_transfer
      m0: 0.35
      m_max: 0.83
      m_max_prior_std: 0.06
      tau: 12.0
      gamma: 1.10
      dip: 0.04                    # допустимая просадка anchor-метрики в начале transfer
      tau_dip: 2.5

  v7.5b:
    target_metric: geom_pair_f1
    total_epochs: 50
    warmup_epochs: 3
    gate_min: 0.78
    error_reduction_plan: 0.55     # по ошибкам лиг/завязок
    prior_curve:
      family: weibull
      m0: 0.15
      m_max: 0.86
      m_max_prior_std: 0.07
      tau: 14.0
      gamma: 1.25

  v7.8:
    target_metric: score           # 0.6 * miou_rare + 0.4 * (1 - oracle_cer)
    total_epochs: 60
    warmup_epochs: 4
    gate_min: 0.86                 # при pred_box_cer < 0.02
    error_reduction_plan: 0.65     # по OCR-ошибкам относительно Tesseract
    prior_curve:
      family: weibull_transfer
      m0: 0.45
      m_max: 0.91
      m_max_prior_std: 0.05
      tau: 16.0
      gamma: 1.20
      dip: 0.03
      tau_dip: 3.0

  v8.0:
    target_metric: score
    total_epochs: 10
    warmup_epochs: 1
    gate_min: 0.88
    error_reduction_plan: 0.35     # сокращение domain gap на отложенных реальных сканах
    prior_curve:
      family: inverse_power
      m0: 0.84
      m_max: 0.92
      m_max_prior_std: 0.04
      tau: 3.5
      beta: 0.65
```

---

## 6. Выбор инструментов, DVC / DVCLive и хранение на Google Drive vs GCS

### 6.1. DVC / DVCLive с Google Drive: возможности и ограничения

**Да, DVC и DVCLive можно использовать с Google Drive (`dvc-gdrive`), но роли нужно разделять правильно:**

1. **Как работает DVCLive:**
   DVCLive пишет **только лёгкие локальные файлы** (`dvclive/metrics.json`, `dvclive/params.yaml`, `dvclive/plots/metrics/*.tsv`, `dvclive/report.html` — обычно `< 5 МБ`) и вообще не обращается к удалённому хранилищу напрямую. Эти файлы удобнее всего хранить прямо в **Git** (или в `dvc exp push` в Git-рефах): оба разработчика (`MasterErik` и `ddkolja`) получают историю экспериментов и сравнение кривых прямо через `git` и расширение DVC в редакторе — вообще без Google Drive.
2. **Где Google Drive (`gdrive://<folder_id>`) подходит для DVC:**
   - Ручной локальный обмен между двумя разработчиками на рабочих машинах (обычный пользовательский OAuth через браузер, квота = личный Google Drive).
   - **Обязательная настройка:** создать собственный OAuth Client ID в своём GCP-проекте (`dvc remote modify gdrive gdrive_client_id ...`), иначе дефолтный общий клиент DVC быстро упирается в лимиты Google Drive API (`HTTP 403/429`).
3. **Где Google Drive НЕ подходит (критические ограничения `dvc-gdrive`):**
   - **Vertex AI и любые headless-контейнеры:** Service Account Google имеет **собственную квоту 15 ГБ** (не наследует терабайты владельца без Google Workspace Shared Drive + Domain-Wide Delegation), а пользовательский OAuth refresh token в автоматических джобах периодически протухает и требует браузерной реавторизации.
   - **Большие шарды (`25–30k` страниц PDMX) и частые чекпоинты:** Google Drive не является object storage — DVC включает `verify=True` по умолчанию (перехеширование после скачивания), нет быстрой параллельной атомарной замены объектов, а тысячи мелких PNG-файлов упираются в API rate limits.

### 6.2. Рекомендуемая раскладка хранилищ для `dieza-unet-v7+`

| Тип артефактов | Где храним | Чем синхронизируем |
|---|---|---|
| Код, конфиги, `expected_trajectories.yaml`, `runs/registry.jsonl`, лёгкие метрики `DVCLive` | **Git (`MasterErik/dieza-unet`)** | `git` / `dvc exp` |
| Полные шарды PDMX (`data/shards/*.tar`), чекпоинты (`last.pt`, `best.pt`), `tfevents`, `epochs.jsonl` / `steps.jsonl` | **GCS (`gs://<bucket>/...`)** | `GCSCheckpointSyncer` (уже в `launch.py`) + при желании `dvc-gs` (`gs://<bucket>/dvc-store`) |
| Пробные шарды (`600` стр.), готовые релизные `.onnx`, сводные HTML-отчёты (`report.html`) для быстрого просмотра вдвоём | **Google Drive (`dieza-unet-v7`)** | Общая папка Drive (или опциональный `dvc remote gdrive` только для локальных машин) |

### 6.3. Сравнение трекеров (Слой 2) и правило приватности

- **Базовый выбор (включён по умолчанию):** **`TensorBoardSink`** (`torch.utils.tensorboard.SummaryWriter` → `runs/<run>/tb/`) + **`scripts/monitor_report.py` (`report.html`)**. Работает оффлайн на Windows/Linux, нативно открывается в **Vertex AI TensorBoard**, не требует серверов и не нарушает приватность.
- **Опционально для Git-версионирования экспериментов:** **`DVCLiveSink`** (`dvclive/` в Git + `dvc-gs` для тяжёлых артефактов).
- **Опционально для живого совместного веб-UI:** **`Aim`** (self-hosted, быстрый поиск по тегам и просмотр PNG) или **`W&B` / `ClearML`**.
  > **Жёсткое правило приватности:** во внешние облачные SaaS (`W&B`, публичный ClearML и т. п.) разрешено отправлять **только скалярные метрики и визуализации синтетических страниц PDMX (CC0)**. Защищённые авторским правом сканы из `--holdout-scans-dir` и `tests/fixtures/` остаются **строго локально** (в локальном `canary/` и локальном `report.html`).

---

## 7. Дорожная карта внедрения (3 инкремента)

1. **`[x]` Этап M1 — Канонический лог и живая телеметрия (реализован до старта `v7.0`):**
   - `[x]` Вынесен модульный интерфейс [`src/dieza_unet_v7/training/monitoring.py`](../src/dieza_unet_v7/training/monitoring.py) (`MetricsLogger`, `TensorBoardSink`, `JsonlSink`).
   - `[x]` В [`metrics.py`](../src/dieza_unet_v7/training/metrics.py): добавлено накопление сырых `tp/fp/fn` по классам, проекция `V7_TO_V6_FOLD` (`mIoU_v6_core5`, `mIoU_v6_all23`), `overlap_pixel_f1`, `GeometryAccumulator` и возврат сырых счётчиков из `evaluate_geometry_predictions` / `compute_cer_wer`.
   - `[x]` В [`trainer.py`](../src/dieza_unet_v7/training/trainer.py) и [`scripts/train.py`](../scripts/train.py): запись `run_manifest.json`, `steps.jsonl` (нормы градиентов по головам, `grad_clip_rate`, `loss_share`, `data_wait_ratio`, `vram_peak_gb`, `ema_param_delta`) и расширенного `epochs.jsonl` (с сохранением обратной совместимости полей `history.jsonl`).
   - `[x]` В [`launch.py`](../src/dieza_unet_v7/launch.py) и [`scripts/vertex_entry.py`](../scripts/vertex_entry.py): `run_manifest.json`, `epochs.jsonl`, `steps.jsonl` и `tb/` включены в асинхронную синхронизацию `GCSCheckpointSyncer` и восстановление при рестарте Spot VM; в `pyproject.toml` добавлена опциональная группа `monitoring` (`tensorboard>=2.17`).
2. **`[x]` Этап M2 — Математический прогноз и аналитический отчёт (реализован до старта `v7.0` / `v7.5`):**
   - `[x]` Добавлен канонический паспорт траекторий, порогов светофора и 5-осевого радара [`configs/monitoring/expected_trajectories.yaml`](../configs/monitoring/expected_trajectories.yaml) (вынесен в `configs/monitoring/`, чтобы `configs/*.yaml` оставался строго каталогом пресетов обучения) и режим замера замороженного ONNX-бейзлайна `--eval-onnx-baseline` в [`scripts/monitor_report.py`](../scripts/monitor_report.py) с записью в `runs/registry.jsonl` *(запустить на `models/dieza-unet-v6.onnx` после рендера `val`-шардов PDMX)*.
   - `[x]` Реализованы [`src/dieza_unet_v7/training/forecast.py`](../src/dieza_unet_v7/training/forecast.py) и [`scripts/monitor_report.py`](../scripts/monitor_report.py): ретроспективный пересчёт из `raw_stats` (`--recompute-rare-classes`), MAP-ансамбль 3 кривых (Inverse Power-Law + Weibull + MMF) + Shifted Power-Law для потерь, расчёт `z_score` / `gate_reach_prob` / `roi_per_gpu_hour` / `overfitting_gap` / `domain_drift` / `Error-Reduction` / `logit` / `Scaling Law E(N, D)` / `Readiness Radar`, changepoint-таймлайн `v6 → v8.0`, консольный светофор и автономный интерактивный `report.html` (Plotly.js + статический фоллбэк + `--open-in-pane`).
   - `[x]` Добавлена сквозная per-stratum разбивка PDMX ([`scripts/prepare_pdmx.py`](../scripts/prepare_pdmx.py) → [`dataset.py`](../src/dieza_unet_v7/data/dataset.py) → [`trainer.py`](../src/dieza_unet_v7/training/trainer.py) → `TensorBoardSink`), периодический замер `ema_vs_raw_val_gap` (`--raw-val-every`), автозагрузка истории `epochs.jsonl` при Spot-resume и онлайн-поле `forecast` на каждой эпохе.
3. **`[x]` Этап M3 — Расширенная диагностика и автоматизация (реализован для `v7.8` / `v8.0`):**
   - `[x]` В [`metrics.py`](../src/dieza_unet_v7/training/metrics.py), [`forecast.py`](../src/dieza_unet_v7/training/forecast.py), [`trainer.py`](../src/dieza_unet_v7/training/trainer.py) и [`scripts/train.py`](../scripts/train.py): добавлены `DIACRITIC_CHARS`, `compute_diacritic_accuracy` (`diacritic_acc`), `compute_ctc_blank_ratio` (`ctc_blank_ratio`), `collect_worst_ocr_examples` (`ocr_errors_top20`, с сохранением сырых счётчиков `diacritic_hits/diacritic_total` и `blank_steps/total_steps` в `raw_stats.ocr` и ретроспективным пересчётом в `recompute_epoch_metrics`), а также метрики канарейки `canary.uncertain_frac` и `canary.epoch_stability_iou`; в [`scripts/monitor_report.py`](../scripts/monitor_report.py) добавлены интерактивный график Canary Real-Scan Health, карточка OCR Diagnostics & Top-20 Worst Words (`GT | Pred | Edits | CER`) и вывод `[alerts]` / `[go-eval]`.
   - `[x]` В [`monitoring.py`](../src/dieza_unet_v7/training/monitoring.py), [`trainer.py`](../src/dieza_unet_v7/training/trainer.py), [`scripts/train.py`](../scripts/train.py) и [`pyproject.toml`](../pyproject.toml): реализованы `DVCLiveSink` (`--dvclive`, опциональная группа `monitoring-full = ["tensorboard>=2.17", "dvclive>=3.0"]`) и `AlertSink` (`--alert-webhook`, `--no-alerts`, локальный журнал `alerts.jsonl` + асинхронный синк в GCS через `GCSCheckpointSyncer`, алерты на `RED_*` / `YELLOW_DOMAIN_DRIFT` / `NAN_STEP` / `NONFINITE_LOSS` / `sigterm`, строго скалярная санитизация без передачи изображений и путей holdout-сканов).
   - `[x]` В [`scripts/monitor_report.py`](../scripts/monitor_report.py): добавлен импорт итогов Go-приёмки и ONNX-паритета (`--record-go-eval`, `--run-id`, `--go-phase`, `--sosna-score`, `--probev36`, `--ort-max-abs-diff`, `--int8-miou-delta`, `--latency-ms`, `--closed-tickets`) в `runs/registry.jsonl` с автоматическим заполнением 5-й оси радара зрелости (`real_e2e`), бейджами Go-eval в HTML и строкой `[go-eval]` в консольной сводке.
