# trouble.md — реестр найденных и устранённых проблем (`dieza-unet-v7+`)

**Единственный реестр дефектов, архитектурных блокеров и инженерных рисков репозитория `MasterErik/dieza-unet`.**  
План развития модели: [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md). Мониторинг: [MONITORING.md](MONITORING.md). Проблемы внешнего Go-движка (`T-1`…`T-23`, `P0`–`P2`) ведутся отдельно.

### Правила ведения
- Префикс ID: **`U-NN`** (открытые/рабочие пункты) и **`U-FNN`** (исторические уже устранённые дефекты из коммитов до создания реестра; при закрытии новых пунктов `U-NN` сохраняет свой ID, меняет статус на `ИСПРАВЛЕНО` и переносится в раздел «Устранённые проблемы»).
- Для каждого пункта фиксируются: **где найдено**, **суть проблемы**, **как решаем / как решено**, **блокирует фазу**, **статус** (`ОТКРЫТО` / `ЧАСТИЧНО` / `ИСПРАВЛЕНО`).
- При закрытии пункта обязательно указывать коммит (или ветку до коммита) и способ проверки (pytest / ruff / живой замер / ONNX-паритет).

---

## Сводка (состояние на 2027-01-02, `main`)

> Коммиты `b5ad91d` и `96bb062` закрыли оставшиеся 12 пунктов; открыты `U-23` (ждёт сравнения `v7.0` с `v6`), `U-35`, `U-39`, частично закрыт `U-34`.  
> Базовый фикс-коммит `82ab433` закрыл `10` пунктов аудита полностью, но перекрёстный аудит + живые micro-probe выявили **`11 HIGH`**, **`12 MEDIUM`** и **`6` групп `LOW`** (включая 2 регрессии и остатки в 19 пунктах).  
> Фикс-коммит `b4da6dc` на ветке `reserch` (база `0cef427`) полностью закрыл и подтвердил проверками **`8`** пунктов (`U-02`, `U-08`, `U-09`, `U-21`, `U-22`, `U-27`, `U-29`, `U-30`) и частично закрыл подпункты в **`4`** пунктах (`U-01` `M1`, `U-15` `H3`/`M4`/`M8`/`L3 pos_embed`, `U-20` `H11`/`M12`, `U-24` `M2`). Общий прогон: `ruff check` → `All checks passed!`, `pytest` → `131 passed, 2 skipped, 61 warnings in 107.72s`.

| Группа | Открыто | Частично | Исправлено | Всего |
|---|---:|---:|---:|---:|
| Данные, SVG и PDMX | 1 | 1 | 12 | 14 |
| Архитектура и лоссы | 0 | 0 | 8 | 8 |
| Head 2 (Геометрия лиг и штилей) | 0 | 0 | 3 | 3 |
| Head 3 (Встроенный OCR) | 0 | 0 | 3 | 3 |
| Обучение, инфраструктура и Фаза 4 | 1 | 0 | 12 | 13 |
| Экспорт, квантизация и сшивка тайлов | 1 | 0 | 4 | 5 |
| Интеграция Go (внешний движок) | 1 | 0 | 0 | 1 |
| **Итого** | **4** | **1** | **42** | **47** |

### Сводка по ID

Маркеры: `[ ]` ОТКРЫТО, `[~]` ЧАСТИЧНО, `[x]` ИСПРАВЛЕНО.

**Открытые (4):**
- [ ] **U-40** *(экспорт/квантизация, C3)* — `INT8 static QDQ` (`v7.0-softscan-int8`): `int8_atol = 0.5` валит обученные модели (`max_logit_diff = 8.65`), `core5` скрывает просадку `Stem` (`−0.0255`) и `Barline` (`−0.0118`), а на Windows x86 CPU `INT8` медленнее `FP32` (`1.143×`)
- [ ] **U-39** *(данные, v7.0)* — На нечёткой печати модель принимает линию стана за `Other`, движок теряет стан
- [ ] **U-35** *(мониторинг, v7.0)* — Ложная тревога `BLUE_CHECK_LEAK` на каждой эпохе
- [ ] **U-23** *(Go Фаза 1b)* — В `go/internal/ml/segment.go:259` внешнего Go-движка `if c < 1 { c = 1 }` и пустые тайлы `+= 1` без окна сломают 2D-окно Ханна (отдельный PR во внешнем Go-репозитории)

**Частично (1):**
- [~] **U-34** *(данные, v7.0)* — На нечёткой печати (картинки 125 dpi) модель не видит точек у нот

**Устранённые полностью (42):**
- [x] **U-41** *(экспорт/квантизация)* — `quantize_onnx_int8_static` при передаче `calib_feeds` без `sample_inputs` гонял `parity` и `speed_gate` на `64×64` вместо размера тайла из `calib_feeds`
- [x] **U-38** — Обучение `v7.0` было запущено без `canary` на реальных сканах
- [x] **U-36** — Реестр записывал неоконченный прогон как законченный (`epochs_planned`)
- [x] **U-37** — Экспорт чтения текста не проверялся на самой широкой строке (`8cc9dda`)
- [x] **U-33** — Валидационные кропы без левого поля и медленный старт EMA
- [x] **U-01** — Вендоренные шрифты и `font_dirs` (`96bb062`)
- [x] **U-04** — `valid_mask` не варпился в `ScanAugmentor` (`96bb062`)
- [x] **U-06** — Resume в `prepare_pdmx.py`, `_page_cache` и квоты (`96bb062`)
- [x] **U-15** — Head 3: legacy `f4_boxes` fallback (`96bb062`)
- [x] **U-17** — Подрезка tensor-only `text_targets` и OOV в декодерах (`96bb062`)
- [x] **U-18** — Перенос весов `v7.0 → v7.5` (`96bb062`)
- [x] **U-19** — Выгрузка в GCS и остановка Spot VM (`96bb062`)
- [x] **U-20** — Фаза 4: варп `valid_mask` (`96bb062`)
- [x] **U-24** — Сверка ID `holdout_closed.json` и деление PDMX (`b5ad91d`)
- [x] **U-25** — Метрики геометрии и чтение по предсказанным боксам (`96bb062`)
- [x] **U-28** — Заголовок страницы (`pgHead`) (`96bb062`)
- [x] **U-31** — Проверка `bf16` на Intel `XPU` (`96bb062`)
- [x] **U-02** *(PDMX / v7.5, H5)* — В `_resolve_endpoint` проверка `is_spanning` перенесена до `ref_id`, добавлены лимиты дистанции `endpoint→notehead` в единицах `IL` (`6.0` / `8.0`) (`b4da6dc`)
- [x] **U-08** *(v7.0, H3)* — `LayerNorm2d` исправлен для `FP16`, сохранение FP32-подграфа norm в ONNX FP16 (`b4da6dc`)
- [x] **U-09** *(v7.0 / v7.5 / v8.0, H4/M5)* — Нормализация весов в `[B,1,H,W]` `float32` через `_normalize_weight_4d`, порог `avg >= 0.25` на `1/8` ограничен `Staff (1)` с сохранением `1 px` `Dot`/`Slur` (`b4da6dc`)
- [x] **U-21** *(v7.0 релиз, H10/M11)* — Защита `f4` `Conv` в `collect_sensitive_nodes`, реальные гейты качества/`mIoU_rare`/скорости, строгий `--calib-dir`, ненулевой exit и удаление отклонённых артефактов, явная документация dynamic `text_int8` (`b4da6dc`)
- [x] **U-22** *(v7.5 / v7.8, H9)* — Исправлен blank-tile fast-path в `TiledOnnxSegmenter`: `geom` логиты, выпуск `geom`/`f4` на полностью пустой странице и обновление `acc_f4_weight` в `deferred_blank_jobs` (`b4da6dc`)
- [x] **U-27** *(PDMX / v7.8, H6)* — Смешанные `<g class="dynam"><text>` делятся на чистые `<tspan>`-прогоны с независимым кеглем (`405 px` проза vs `720 px` SMuFL), проза идёт в `Text (22)`, SMuFL остаётся в `Dynamic (27)`, изоляция `visibility='hidden'` (`b4da6dc`)
- [x] **U-29** *(v7.0, H2)* — Внутренние вычисления `GRN` в `FP32` и сохранение оригинальных `Cast`/`FP32`-подграфов в ONNX FP16 (без клэмпа: точный FP32 `> 65504` штатно даёт `inf` в FP16) (`b4da6dc`)
- [x] **U-30** *(v7.0 / v7.5, M6)* — Прямой расчёт `tp`/`fp`/`fn` в 3D softmax `FocalTverskyLoss` в `float32` без `float64` и вычитания (`rel_err` `1.67e-2 → 1.18e-6`) (`b4da6dc`)
- [x] **U-03** *(PDMX)* — Fail-fast валидация SMuFL-шрифтов Verovio, `["Leipzig", "Bravura"]` в конфигах, `scale ∈ [75, 125]` и `spacingSystem` (`L4`: зажать `scale` до `[75, 125]` вместо `max(10, ...)`)
- [x] **U-05** *(v7.0)* — Детерминированная валидация в `ChoralOmrDataset` без `_call_counter`, `'Text'` в `RARE_CROP_CLASSES`, удалён устаревший `TarShardOMRDataset` из `scripts/train.py`
- [x] **U-07** *(PDMX / v7.8)* — Расширенная оценка ширины кириллических боксов, `TextDiacritic` по объединению `Text | Dynamic | BarNumber` без прямоугольного fallback (включая `prepare_pdmx.py`)
- [x] **U-10** *(v7.5 / v8.0)* — `do_bg=False` в Sigmoid `FocalTverskyLoss` и замена всех 3 чтений `probs[0]` в `self_train.py` на `1 - max(fg)`
- [x] **U-11** *(v7.0)* — Добавлен ONNX-opset-17-безопасный 1D relative positional bias с клампом `[-max_rel, +max_rel]` в `AxialAttentionBlock` (ORT паритет `≤ 9.537e-7`)
- [x] **U-12** *(v7.5)* — Атомарный фикс CenterNet: целочисленные пики с клампом к границам, `neg_loss.sum()` при `num_pos == 0` и `geom_head.proj.bias[0:2] = -4.6`
- [x] **U-13** *(v7.5)* — Head 2 расширен до 8 каналов, нормализация на `TARGET_INTERLINE = 20.0`, `smooth_l1_beta = 0.1` из конфига, 2-канальная `geom_mask [B, 2, H, W]`
- [x] **U-14** *(v7.5)* — Добавлен `stem_pos_weight = 15.0` и полный гейтинг `GeometryHeadLoss` по `has_geom_gt`
- [x] **U-16** *(v7.8)* — `roi_align` выполняется строго в `float32` внутри `autocast(enabled=False)`; `op_block_list=["RoiAlign"]` в FP16-конвертации
- [x] **U-26** *(CRITICAL / Vertex AI)* — Добавлен `google-cloud-storage>=2.16` (extra `vertex`) в `pyproject.toml` и `docker/vertex/Dockerfile` с build-time проверкой импорта
- [x] **U-32** *(LOW / Lint)* — Убран лишний `int(...)` вокруг `round(...)` в `src/dieza_unet_v7/training/metrics.py:646` (`ruff` `RUF046`)
- [x] **U-F01** — Противоречие в плане между `LayerNorm2d` и `StripConvNeXtBlock.fuse()` (замер ORT CPU: `2.81×–3.40×` замедление → `fuse()` удалён из плана, `5da41ee`)
- [x] **U-F02** — Падение `IoUAccumulator` на Apple MPS из-за отсутствия `float64` на устройстве (`19991a8`)
- [x] **U-F03** — Потеря ~3.8% чернил классов `24..30` при проекции `32 → 24`, неполный holdout-blocklist и перекос страт PDMX (`cfc3ce7`)
- [x] **U-F04** — CUDA OOM на T4 16 ГБ из-за one-hot `[B, H, W, C]` в `FocalTverskyLoss` и BF16 на cc `< 8.0` (`47ec571`)
- [x] **U-F05** — Расхождение колонок `PDMX.csv` (`subset:valid_mxl_pdf` vs `subset:all_valid`) (`64004c8`)
- [x] **U-F06** — Буферизация вывода без стриминга прогресса обучения/экспорта (`b1ac9a9`)

---

## Открытые проблемы

### Интеграция Go (внешний движок)

#### U-23 — Кламп `if c < 1 { c = 1 }` и пустые тайлы без окна в `go/internal/ml/segment.go`
- **Где найдено:** `go/internal/ml/segment.go:187-197, 258-261` *(внешний Go-движок)*
- **Суть проблемы:** На краях и углах страницы 2D-окно Ханна (`floor = 1e-3`) даёт суммарный вес `cnt[p] < 1.0`; кламп `if c < 1 { c = 1 }` подавляет вероятности на полях. Кроме того, пустые тайлы (`dark < 0.2%`) прибавляют `acc[0] += 1; cnt += 1` без окна и перебивают соседние непустые тайлы в зоне перекрытия.
- **Как решаем:** В Фазе 1b (отдельный PR во внешнем Go-репозитории после честного A/B-замера `v7.0` в режиме `mean`) умножать на 2D-окно Ханна **все** тайлы (включая пустые) и заменить `if c < 1 { c = 1 }` на `if c < 1e-8 { c = 1e-8 }`, проверив прирост от Ханна отдельно на **обеих** моделях (`v6` и `v7.0`).
- **Замер на `v6` (2026-12-31):** правка сделана в отдельной ветке внешнего Go-репозитория `feat/tile-hann`, включается `OMR_TILE_BLEND=hann`, по умолчанию выключена. Выключенная — вывод «Сосны» байт в байт прежний (17 из 17 проверок). Включённая — у сопрано 114 из 116 нот вместо 116 (16 из 17). Для `v6` не включать; повторить на `v7.0`.
- **Блокирует фазу:** `Фаза 1b` (Go)
- **Статус:** `ОТКРЫТО`

### Данные

#### U-39 — Линия стана распознаётся как `Other`, движок теряет стан
- **Где найдено:** реальная хоровая партитура из картинок 125 dpi, стр. 1, готовая `v7.0` (`best.pt`, 28-я эпоха), 2027-01-01.
- **Суть проблемы:** нижняя линия 4-го стана почти по всей ширине размечена как `Other (23)`, а не `Staff (1)`. Боевой движок ищет ровно пять линий, находит 11 станов вместо 12, страницы собираются в 7 партий вместо 4, верных нот `15`. На 19-й эпохе эта линия определялась верно.
- **Что проверено:** в `test`-шардах `Other` нигде не закрашивает `Staff`, разметка верна. Длинные горизонтальные линии класса `Other` есть на 241 из 509 страниц. Предположение: на размытой картинке модель путает с ними линию стана. `mIoU` на синтетике эту ошибку не показывает.
- **Как решаем:** дообучить от `best.pt` с `p_lowres = 0.35` (вместе с `U-34`); лучшую эпоху выбирать с проверкой на реальных партитурах, а не только по `mIoU` на синтетике.
- **Проверка:** на той же странице 12 станов, верных нот не меньше, чем у `v6`.
- **Замер 2027-01-02:** дообучение `v7_0_base_lowres` с 40-й эпохи. Та же партитура, верных нот: эпоха 1 — `12`, 3 — `656`, 5 — `610`, 8 — `568`, 9 — `557`; `v6` — `736`. На 8-й эпохе линии 12-го стана стр. 3 размечены как `Other` на 59–95 % ширины. `mIoU` на синтетике при этом `0.94`.
- **Вероятная причина:** длинные тонкие линии `Other` в обучающих страницах — черты-продления слогов под станом (436 линий на 66 из 400 проверенных страниц), по виду почти как линия стана.
- **Сделано в движке:** стан с линией `Other` восстанавливается (`dieza-omr`, `171e402`): на 8-й эпохе `568` → `637`, вывод `v6` не изменился. Сама разметка модели этим не исправлена.
- **Статус:** `ОТКРЫТО`

#### U-34 — На нечёткой печати модель не видит точек у нот
- **Где найдено:** реальная хоровая партитура из картинок 125 dpi, промежуточная модель `v7.0`, 12-я эпоха (2026-12-31).
- **Суть проблемы:** из 80 точек, которые находит `v6`, `v7.0` не разметила как `Dot` ни одной: 49 — фон, 31 — `Other`. В обучении не было растянутых картинок низкого разрешения.
- **Как решаем:** в `ScanAugmentor` добавлено уменьшение и обратное увеличение (`p_lowres = 0.35`, масштаб `0.4–0.8`).
- **Проверка:** `test_lowres_augmentation_softens_ink_but_keeps_labels`. Польза на модели не измерена: текущий `v7.0` учится без этой правки. Закрыть после замера на той же партитуре.
- **Замер 2027-01-02** (`v7_0_base_lowres`, движок `171e402`): лучшая на реальной партитуре 7-я эпоха — `660/746` верных нот, 10-я — `621/745`, `v6` — `736/743`. Основная потеря — точки: у 7-й эпохи точка пропала у 23 нот (у 10-й — 29, у `v6` — 3), из-за неверной длительности следующие ноты такта сдвигаются или не сходятся. `p_lowres = 0.35` точки полностью не вернул.
- **Причина найдена 2027-01-02:** на всех обучающих страницах точка ровно `10` px, на реальной партитуре — около `7` px, и линии стана толще. Проверка на 18 точках двух реальных страниц: как есть 7-я эпоха видит `5`; те же точки, перерисованные диаметром `7` px, — `13`, `8` px — `17`, `10` px — `18`; `v6` видит все `18` в любом размере.
- **Сделано:** `ScanAugmentor` перерисовывает точки другим диаметром (`p_dot_size = 0.7`, масштаб `0.55–1.15`) и утолщает линии стана на 1–2 px (`p_staff_thick = 0.4`) вместе с разметкой. Запуск `v7_0_base_dots` с 7-й эпохи; закрыть после замера.
- **Уточнение 2027-01-02 (после 2 эпох `v7_0_base_dots`, точки ещё теряются: 22 ноты):** стаккато в тех же страницах всегда 7 px (класс `Accent`, в `v7.0` это `Other`), точек стаккато почти столько же, сколько точек у нот (700 и 723 на 60 страницах). Модель различала их по размеру, поэтому печатная точка около 7 px уходила в `Other`. Теперь размер меняется у обоих видов независимо (печатный диаметр точки 5,3–9,5 px, стаккато 5,8–9,2 px), различать можно только по месту. Действует с 3-й эпохи `v7_0_base_dots`.
- **Замер 2027-01-02** (`v7_0_base_dots`, эпохи 1–9 из 10, верных нот, партитура 1): `653/746`, `640/745`, `633/749`, `646/746`, **`691/745`** (5-я), `682/744`, `683/743`, `654/747`, `663/745`; до запуска `660/746`, `v6` — `736/743`. Партитура 2 — `332/449` во всех эпохах, `v6` — `334/449`. Стало лучше, но `v6` не достигнут.
- **Статус:** `ЧАСТИЧНО`

---

### Обучение

#### U-35 — Ложная тревога `BLUE_CHECK_LEAK` на каждой эпохе
- **Где найдено:** обучение `v7.0`, эпохи 11–16 (2026-12-31), `z` от `+6.6` до `+4.3`.
- **Суть проблемы:** предупреждение говорит об утечке `train/val`, но проверка её не нашла: общих произведений 0, одинаковых страниц 0. Ожидаемая кривая в `configs/monitoring/expected_trajectories.yaml` ниже реальной.
- **Как решаем:** после 40-й эпохи откалибровать кривую `v7.0` по готовому прогону (`--backtest`). Порог тревоги не повышать, иначе пропустим настоящую утечку.
- **Блокирует фазу:** нет.
- **Статус:** `ОТКРЫТО`

### Экспорт и квантизация

#### U-40 — Гейты `INT8 static QDQ`, просадка `Stem`/`Barline` и замедление на x86 CPU
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py`, `scripts/export_model.py`; живой замер `v7.0-softscan-int8` (`exports/dieza-unet-v7.0-lowres-e07.onnx` → `exports/v7.0-softscan-int8/dieza-unet-v7.0-softscan-int8.onnx`), 2027-01-02.
- **Суть проблемы:**
  1. **Порог `int8_atol = 0.5` на сырых логитах** не связан с `U-34` или качеством сегментации: на `64` отложенных чётких синтетических тайлах `768×768` (`heldout_val_64`) `max_logit_diff = 8.6513` (`mean = 0.3478`) при `argmax`-совпадении `99.9344%` и `Δmiou_v6_core5 = −0.000381` (ранее на `v7_0_base`: `max_logit_diff = 3.81`, `ΔmIoU_rare = −0.00035`, из-за чего артефакт удалялся `path.unlink()`). Аналогично `fp16_atol = 0.05` удалил `v7_0_base` `vision_fp16` (`max_abs_diff = 0.0564`, `mean = 0.0058`, `all_finite = True`).
  2. **Гейт только по `core5` скрывает потерю тонких линий:** на `heldout_val_64` `miou_v6_core5` упал всего на `−0.000381` (`0.9581 → 0.9577`), но `miou_v6_all23` — в `6×` сильнее (`−0.002330`: `0.9588 → 0.9565`), в основном за счёт `Stem` **`−0.0255`** (`0.9729 → 0.9474`, `Recall 0.979 → 0.951`) и `Barline` **`−0.0118`** (`0.9898 → 0.9780`, `Recall 0.993 → 0.981`). Также `Other −0.0080`, `Text −0.0048`; чуть выросли `HeadWhole +0.0057`, `RestQuarter +0.0028`, `KeyFlat +0.0028`, `Dot +0.0014` (вырос `Precision`).
  3. **Скорость зависит от архитектуры CPU:** на Windows x86 CPU (`CPUExecutionProvider`, `768×768`) `v7.0-softscan-int8` **`1 745.0 мс` против `1 526.3 мс` у `FP32` (`1.143×`, на `14.3%` медленнее)**, тогда как на M2 Max ARM было ускорение `~2×` (`875 → 445 мс`).
- **Как решаем (к этапу `C3`):** при `miou_rare_checked == True` принимать решение по метрикам качества (`all_finite`, `miou_v6_all23` + допуск на `Stem`/`Barline` + `miou_v6_core5`) и `speed_gate`, оставив `max_abs_diff` диагностикой; не включать `INT8` на платформах, где он медленнее `FP32`.
- **Блокирует фазу:** `C3` / релиз `INT8` (не блокирует `v7.0` `FP32` и `C1`)
- **Статус:** `ОТКРЫТО`

## Устранённые проблемы

### Экспорт и квантизация, 2027-01-02

#### U-41 — `quantize_onnx_int8_static` при передаче `calib_feeds` гонял `parity` и `speed_gate` на `64×64`
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py:1070-1122` (2027-01-02).
- **Суть проблемы:** ветка `if calib_feeds is not None:` создавала `ShardCalibrationDataReader`, но оставляла `loaded_calib_feeds = None`. Если `sample_inputs` не был передан, `inputs` откатывался к `build_sample_inputs_for_session` (`64×64`), из-за чего на прогоне `v7.0-softscan-int8` встроенный `speed_gate` показал обманчивые `15.1 → 12.0 мс` (`0.79×`) вместо реальных `1526.3 → 1745.0 мс` (`1.143×`) на `768×768`.
- **Как решено:** при `calib_feeds is not None` сохраняется список `loaded_calib_feeds` (первые `max_calib_samples` с `np.ascontiguousarray`), который передаётся и в `ShardCalibrationDataReader`, и используется как источник `inputs` (и `eval_feeds` по умолчанию) — форма проверки совпадает с реальным размером тайлов.
- **Проверка:** `test_quantize_onnx_int8_static_uses_calib_feeds_shape` (`96×96` вместо `64×64`), `pytest tests/test_quantize.py`, `ruff check`.
- **Статус:** `ИСПРАВЛЕНО`

### Обучение и экспорт, 2026-12-31

#### U-38 — Обучение `v7.0` запущено без `canary` на реальных сканах
- **Где найдено:** команда запуска `scripts/train_local.py` на M2 Max (2026-12-31)
- **Суть проблемы:** План (Фаза 1a) требует `canary` с первого этапа, но `--holdout-scans-dir` при запуске не передан. Первые 18 эпох оценены только на синтетике; при пустом параметре код об этом не предупреждает.
- **Как решено:** Обучение перезапущено с `last.pt` на границе 18-й и 19-й эпох с `--holdout-scans-dir`: 6 реальных страниц, приведённых к `TARGET_INTERLINE = 20 px`, хранятся только локально. `canary` считает энтропию, долю неуверенных пикселей и стабильность, но не точность: точность проверяется отдельно через боевой движок.
- **Проверка:** До перезапуска `canary` прогнана на копии `best.pt` (CPU): 6 страниц, `mean_entropy = 0.0331`, `uncertain_frac = 0.0174`, около 10 с на эпоху. После 19-й эпохи `canary` записана в `epochs.jsonl` и реестр: `mean_entropy = 0.0280`, `uncertain_frac = 0.0179`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-36 — Реестр записывал неоконченный прогон как законченный
- **Суть проблемы:** `--record-run` во время обучения писал `epochs_planned` равным числу готовых эпох (15 вместо 40).
- **Как решено:** `DiezaTrainer` пишет `epochs_planned` в каждую запись `epochs.jsonl`, реестр берёт его оттуда. Для идущего `v7.0`, запущенного раньше, число 40 ставит скрипт публикации.
- **Проверка:** `test_registry_keeps_planned_epochs_of_unfinished_run`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-37 — Экспорт чтения текста не проверялся на самой широкой строке
- **Суть проблемы:** паритет проверялся на ширинах 48, 96 и 192; ширина 384 и страница без текста не проверялись.
- **Как решено:** каждый экспорт проверяет все ширины модели со смешанным заполнением (`8cc9dda`).
- **Проверка:** `test_text_onnx_matches_pytorch_on_every_width_bucket`, случайные веса.
- **Статус:** `ИСПРАВЛЕНО`


### Закрытые 2026-12-31 (`96bb062`, `b5ad91d`)

#### U-01 — Вендоренные шрифты и `font_dirs`
- **Как решено:** `L4`: шрифты перенесены в пакет (`src/dieza_unet_v7/fonts/`) и попадают в обычную установку через `package-data`; отдельная копия `assets` в Docker больше не нужна.
- **Проверка:** собранный wheel содержит все файлы `fonts/`; `test_fonts_are_inside_the_package`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-04 — `valid_mask` не варпился в `ScanAugmentor`
- **Как решено:** `H1`: `ScanAugmentor` принимает `confidence` и варпит его тем же nearest-neighbor отображением, что и маску; новые белые поля считаются уверенными (`1.0`). `L2`: тест теперь идёт на фоне `BG=1` и проверяет `*_xy`. Обратный волновой варп 1-го порядка оставлен: при амплитуде до 2,2 px погрешность по оценке меньше 0,1 px.
- **Проверка:** `test_confidence_mask_warps_together_with_labels`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-06 — Resume в `prepare_pdmx.py`, `_page_cache` и квоты
- **Как решено:** `H7` (атомарная запись, `fsync`, сверка с шардами) уже был в коде; упавшие партитуры намеренно не повторяются. `score_id` по-прежнему включает строку манифеста, поэтому resume с другим манифестом теперь останавливается с понятной ошибкой. `M3`: при одном кропе на страницу кэш выключен, при нескольких работает `PageGroupedSampler`, в воркеры кэш не передаётся. `L4`: минимум `val`/`test` = 12,5% лимита, но не больше 25, без скачка на 200/201.
- **Проверка:** `test_split_quotas_have_no_jump`, `test_page_cache_and_grouped_sampler`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-15 — Head 3: legacy `f4_boxes` fallback
- **Как решено:** `L3`: второй, дублирующий экспорт удалён из `scripts/train.py`, остался один путь через `dieza_unet_v7.export`. `TracerWarning` внутри `torchvision` возможен только в явно запрошенном режиме `f4_boxes` и на результат не влияет.
- **Проверка:** экспорт `v7.5` и `v7.8` после короткого обучения: расхождение PyTorch/ORT не больше `4.8e-6`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-17 — Подрезка tensor-only `text_targets` и OOV в декодерах
- **Как решено:** `M9`: цели и длины режутся по тем же строкам, что и боксы; при отсутствии длин — явный `ValueError`. `L3`: оба декодера дают `U+FFFD`.
- **Проверка:** `test_text_roi_cut_keeps_tensor_only_targets_aligned`, `test_out_of_alphabet_id_decodes_to_replacement_char`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-18 — Перенос весов `v7.0 → v7.5`
- **Как решено:** `.bias` головы переносится только вместе с её `.weight`. При `softmax → sigmoid` из каждой строки головы вычитается строка фона: логит становится `log(p_класса / p_фона)`. Для самого фона берётся разница со средним по классам (приближение). `vertex_entry.py` не качает `--init-from`, если восстановлен `last.pt`.
- **Проверка:** `test_softmax_heads_become_log_odds_for_sigmoid`, `test_bias_not_copied_without_its_weight`. Польза на настоящих весах не измерена: `v7.0` ещё обучается.
- **Статус:** `ИСПРАВЛЕНО`

#### U-19 — Выгрузка в GCS и остановка Spot VM
- **Как решено:** `H8` (уникальные имена `upload_stage`, одна очередь) уже был в коде. `M10`: `vertex_entry.py` сам обрабатывает `SIGTERM`/`SIGINT`; код `143` считается остановкой, а не ошибкой; у выгрузки есть таймаут; поток выгрузки — daemon и не держит процесс.
- **Проверка:** `test_stopped_training_is_not_a_failure`, `test_stalled_upload_does_not_block_exit`, `test_vertex_entry_unwinds_on_signal`. На настоящей Vertex AI не запускалось.
- **Статус:** `ИСПРАВЛЕНО`

#### U-20 — Фаза 4: варп `valid_mask`
- **Как решено:** `H1` закрыт вместе с `U-04`.
- **Проверка:** см. `U-04`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-24 — Сверка ID `holdout_closed.json` и деление PDMX
- **Как решено:** `L4`: все 26 ID синхронизированы с внешним `testsets/closed.json`. Деление (`b5ad91d`): `Misc …` не считается автором, цепочки имён больше не утягивают тысячи партитур в `test`.
- **Проверка:** на манифесте из 8544 партитур: `7262 / 684 / 598`; `test_pdmx_split_not_flooded_by_misc_buckets_or_holdout_chains`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-25 — Метрики геометрии и чтение по предсказанным боксам
- **Как решено:** `M7`: верно найденный конец лиги с неизвестной целью не считается ложным. `L3`: `pred_box_cer` и `pred_box_f1` считаются на валидации по боксам самой модели (до 64 тайлов) и пишутся в `epochs.jsonl`; F1 уже накапливался по всему корпусу.
- **Проверка:** `test_pair_f1_ignores_correct_endpoint_with_masked_target`, `test_validation_reads_text_from_predicted_boxes`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-28 — Заголовок страницы (`pgHead`)
- **Как решено:** Название и автор печатаются на первой странице с вероятностью `header_prob = 0.7`; у каждой строки свой бокс `kind = title`. `footer` остаётся `none`: Verovio рисует там только свой логотип.
- **Проверка:** 40 партитур: 0 неразмеченных пикселей чернил, 62 бокса заголовков; `test_header_title_and_composer_are_labelled_and_boxed`. Наборы, собранные раньше, заголовков не содержат.
- **Статус:** `ИСПРАВЛЕНО`

#### U-31 — Проверка `bf16` на Intel `XPU`
- **Как решено:** Перед включением `BF16` вызывается `torch.xpu.is_bf16_supported()`, иначе `FP16`.
- **Проверка:** `test_pretrained_transfer_xpu_precision_and_extra_metrics` (с подменой ответа, без настоящей видеокарты Intel).
- **Статус:** `ИСПРАВЛЕНО`

### Найденные при первом обучении `v7.0` (2026-12-31)

#### U-33 — Валидация не видела ключей, а EMA первые эпохи показывала почти случайную модель
- **Как найдено:** после 1-й эпохи `score = 0.0017`, хотя сырые веса уже дают `HeadBlack 0.89`, `Staff 0.79`; в валидации 7 пикселей `ClefG` и 0 `ClefF`.
- **Причина:** единственный валидационный кроп брался из центра страницы, левое поле туда не попадало. `ModelEMA` с постоянным `0.999` после 300 обновлений хранит 74% случайных стартовых весов.
- **Как решено:** фиксированная сетка `3x3` по печатной части страницы (`_grid_crop_origin`), та же цена — один тайл на страницу; разгон EMA `min(decay, (1 + n) / (10 + n))`. Показатели до и после этой правки между собой не сравнимы.
- **Проверка:** на 169 тайлах валидации `ClefG` есть в 63, `ClefF` в 51, `Timesig` в 19; `test_validation_crops_cover_page_margins`, `test_ema_forgets_random_init_within_first_epoch`; `197 passed, 2 skipped`.
- **Статус:** `ИСПРАВЛЕНО`

### Закрытые в fix-pass (`b4da6dc`)

#### U-02 — Привязка `spanning`-лиг на Page 1 (`H5`)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `tests/test_svg_renderer.py`
- **Как решено (`b4da6dc`):** Поверх правок `82ab433` (`svgAdditionalAttribute`, `grandparent_t`, пропуск `<rect>` в `<g class="reh">`) в `_resolve_endpoint` проверка `is_spanning` перенесена до `ref_id` и введены пороги расстояния `endpoint → notehead` в единицах `interline` (`_MAX_SPANNING_ENDPOINT_DIST_IL = 6.0`, `_MAX_REF_ENDPOINT_DIST_IL = 8.0`). Дальние кросс-системные концы `spanning`-лиг/tie на Page 1 (и арки продолжения, и разорванные первые половины) получают `valid=False` с нулевым смещением, а валидные аккордовые и крутые 2-октавные штилевые лиги (`~0.7–4.3 IL`) остаются `valid=True`. Добавлены регрессионные тесты в `tests/test_svg_renderer.py`.
- **Проверка:** `ruff check src/dieza_unet_v7/data/svg_renderer.py tests/test_svg_renderer.py` (`All checks passed!`, exit 0); `pytest tests/test_svg_renderer.py -q` (`11 passed in 29.51s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-08 — `LayerNorm2d` молча зануляет признаки в `FP16` (`H3`)
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`, `src/dieza_unet_v7/export/quantize.py`, `tests/test_quantize.py`
- **Как решено (`b4da6dc`):** Исправлен `LayerNorm2d` в `FP16` и сохранение FP32-подграфов нормализации при ONNX FP16-конвертации без изменения архитектуры, имён модулей/параметров, форм и ключей `state_dict`.
- **Проверка:** `ruff check src/dieza_unet_v7/models/blocks.py src/dieza_unet_v7/export/quantize.py scripts/export_model.py tests/test_quantize.py` (`All checks passed!`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); живая проба `LayerNorm2d(4).half()` на `[256,-256,256,-256]`: `fp32=[1.0,-1.0,1.0,-1.0]`, `fp16=[1.0,-1.0,1.0,-1.0]`, `finite=True`, `nonzero=True`, `max_abs_diff=0`; Vision/Text ONNX FP16 сохраняют оригинальные `Cast` слоёв `norm`/`conv_encoder.{1,4,7,10}` в `FLOAT` и внутренние `value_info` в FP32; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-09 — Несовпадение `ndim` весов и стирание `1 px` штрихов на `1/8` в Deep Supervision (`H4`, `M5`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `tests/test_training.py`
- **Как решено (`b4da6dc`):** (`H4`) Добавлен `DiezaMultiTaskLoss._normalize_weight_4d`, приводящий `overlap_weight` и `confidence_weight` к `[B, 1, H, W]` `float32` со строгой проверкой форм и выравниванием устройства в `_downsample_weights_for_ds` (переведён в `classmethod`) и `forward`, что устраняет бродкастинг `[B, B, H, W]`. (`M5`) Порог `adaptive_avg_pool2d >= 0.25` на масштабе `1/8` (`scale_idx >= 2`) в `_downsample_targets_for_ds` ограничен классом `Staff` (индекс 1 из `V6_CLASSES.index("Staff")`) на обоих путях (3D softmax и 4D sigmoid, с обработкой `C=2`), поэтому `1 px` `Dot`/`Slur` и прочие тонкие переднеплановые штрихи сохраняются через `adaptive_max_pool2d`. Добавлены регрессионные тесты `test_multitask_loss_mixed_weight_ndim_b2` и `test_downsample_targets_ds_one_eighth_preserves_thin_strokes`.
- **Проверка:** `ruff check src/dieza_unet_v7/training/losses.py tests/test_training.py` (`All checks passed!`); `pytest tests/test_training.py -q` (`16 passed in 5.84s`); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-21 — Гейты качества/скорости `INT8 static QDQ` и защита финального `Conv` выхода `f4` (`H10`, `M11`)
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py`, `scripts/export_model.py`, `tests/test_quantize.py`
- **Как решено (`b4da6dc`):** (`H10`) Реализованы реальные гейты качества/`mIoU_rare`/скорости для FP16/INT8, строгий CLI статического INT8 с обязательным `--calib-dir`, ненулевой код возврата и удаление отклонённых артефактов при провале гейта, явная документация dynamic `text_int8`. (`M11`) В `collect_sensitive_nodes` добавлена защита `f4` `Conv` (`/vision/decoder/up_f4/fuse_conv2/fused_conv/Conv` остаётся неквантизованным, при этом квантизуются 52 внутренних `Conv`-узла).
- **Проверка:** `ruff check src/dieza_unet_v7/models/blocks.py src/dieza_unet_v7/export/quantize.py scripts/export_model.py tests/test_quantize.py` (`All checks passed!`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); живая проверка static INT8 QDQ подтвердила защиту `/vision/decoder/up_f4/fuse_conv2/fused_conv/Conv` и квантизацию 52 внутренних `Conv`; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-22 — `TiledOnnxSegmenter` blank-tile fast-path ломает `geom` и `acc_f4_weight` (`H9`)
- **Где найдено:** `src/dieza_unet_v7/export/baseline_eval.py`, `tests/test_export.py`
- **Как решено (`b4da6dc`):** Исправлена обработка пустых тайлов в `TiledOnnxSegmenter` (`geom`-логиты на blank-тайлах, корректный выпуск `geom`/`f4` на полностью пустой странице и обновление `acc_f4_weight` + `geom`-логитов в ветке `deferred_blank_jobs`). Добавлены регрессионные тесты в `tests/test_export.py`.
- **Проверка:** `ruff check src/dieza_unet_v7/export/baseline_eval.py src/dieza_unet_v7/models/heads.py src/dieza_unet_v7/export/onnx_export.py tests/test_export.py tests/test_models.py` (`All checks passed!`, exit 0); `pytest tests/test_export.py tests/test_models.py -q` (`32 passed, 1 skipped, 28 warnings in 17.17s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-27 — Смешанные `<words>+<dynamics>` сжимают bbox `mf` и красят прозу в `Dynamic (27)` (`H6`)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `tests/test_svg_renderer.py`
- **Как решено (`b4da6dc`):** Смешанные элементы `<g class="dynam"><text>` разбиваются на чистые per-`<tspan>` прогоны (без мутации DOM на SVG Verovio; fallback-разбиение для плоских смешанных `<text>`) с независимым извлечением кегля (`405 px` проза vs `720 px` SMuFL); проза направляется в `Text (22)` (`kind='other'`), SMuFL-глифы остаются в `Dynamic (27)` (`kind='dynamic'`), изоляция выполняется через `visibility='hidden'` (сохраняются точная раскладка и `full==union` в `resvg_py`) для `mask_u32` и точных растровых bbox (`Leipzig`: `Più mosso` `187×35`, `mf` `63×56`; `Bravura`: `Più mosso` `188×35`, `mf` `70×50`). Также включён `include_smufl=True` в `_extract_font_size` для чистых SMuFL `<text>`. *(Неблокирующее замечание аудита: при изоляции `mixed_dynam_leaves` `<text>` удаляется `display='none'` аналогично существующему поведению `draw_leaves`; скрытые прогоны по-прежнему исключены из `visible_text_cids`.)* Добавлены регрессионные тесты в `tests/test_svg_renderer.py`.
- **Проверка:** `ruff check src/dieza_unet_v7/data/svg_renderer.py tests/test_svg_renderer.py` (`All checks passed!`, exit 0); `pytest tests/test_svg_renderer.py -q` (`11 passed in 29.51s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-29 — `GRN` переполняется в `FP16` на `x * nx` и теряет FP32-upcast в ONNX (`H2`)
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`, `src/dieza_unet_v7/export/quantize.py`, `tests/test_quantize.py`
- **Как решено (`b4da6dc`):** Исправлены внутренние `FP32`-вычисления в `GRN` и сохранение оригинальных `Cast`/`FP32`-подграфов `GRN` при конвертации ONNX в FP16 (архитектура, имена модулей/параметров, формы и ключи `state_dict` сохранены без изменений). Математика намеренно оставлена без клэмпа, чтобы соответствовать точному `FP32`: в экстремальных случаях `gamma=1.0`, `ch0=1000` (остальные 127 каналов `0`/`1`/`randn`), где точный выход FP32 сам превышает максимум FP16 `65504` (`128983.73` / `114575.85` / `115354.69`), финальный каст в FP16 возвращает `inf` по диапазону IEEE 754; все входы, чей точный FP32-выход помещается в FP16, конечны и совпадают с FP32 с относительной погрешностью `0.02–0.08%`.
- **Проверка:** `ruff check src/dieza_unet_v7/models/blocks.py src/dieza_unet_v7/export/quantize.py scripts/export_model.py tests/test_quantize.py` (`All checks passed!`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); живые NCHW-пробы `GRN(128).half()`: `[full10+ch0=1000, gamma=1.0]` `57387.66 → 57376.00` (`finite=True`, `max_rel=0.000203`), `[ones+ch0=1000, gamma=0.1]` `12357.58 → 12352.00` (`finite=True`, `max_rel=0.000452`), `[ones+ch0=1000, gamma=0.0]` `1000.00 → 1000.00` (`finite=True`, `max_diff=0.0`), `[randn+ch0=100, gamma=1.0]` `5936.10 → 5936.00` (`finite=True`, `max_rel=0.000792`); Vision/Text ONNX FP16 сохраняют оригинальные `Cast` `GRN` в `FLOAT` и внутренние `value_info` в FP32; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-30 — 3D softmax откатывается на `fp32` вычитание на MPS и аллоцирует `float64` (`M6`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `tests/test_training.py`
- **Как решено (`b4da6dc`):** В 3D softmax `FocalTverskyLoss.forward` каст в `float64` и вычитание `wp_sum-tp`/`wy-tp` заменены на прямое `float32` per-sample обнуление через `scatter` для `fp` и построчный `[H, C]` `scatter_add` + `sum` для `tp` и `fn` (`1.0 - p_y`). Сохранена безопасность по памяти из `U-F04` (без one-hot `[B, H, W, C]` и с нулём аллокаций `float64`), относительная ошибка FN на `512×512` all-BG снижена с `1.67e-2` (`1.6669e-2`) до `1.18e-6` (`1.1840e-6`). Добавлен регрессионный тест `test_focal_tversky_softmax_3d_accuracy_without_float64`.
- **Проверка:** `ruff check src/dieza_unet_v7/training/losses.py tests/test_training.py` (`All checks passed!`); `pytest tests/test_training.py -q` (`16 passed in 5.84s`); проба `512×512` all-BG против `float64`-эталона (`rel_err_fn_loss`: `1.6669e-2 → 1.1840e-6`), `saved_tensors_hooks` + monkeypatched `Tensor.to` подтвердили отсутствие аллокаций `float64`; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

---

### Полностью подтверждённые по итогам аудита (`82ab433`)

#### U-03 — Расхождение числа SMuFL-шрифтов Verovio (2 встроенных vs 5 в конфигах) и тихий откат при `LOG_OFF`
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:443`, `configs/v7_*.yaml`
- **Как решено (`82ab433`):** Добавлена `get_available_verovio_fonts()` (`['Bravura', 'Leipzig']`) и fail-fast `ValueError` при запросе неустановленного SMuFL-шрифта; в `configs/v7_*.yaml` зафиксированы `["Leipzig", "Bravura"]`; диапазон `scale` расширен до `75..125` и добавлена рандомизация `spacingSystem` (`6..14`). *(Мелкое `L4`: на `svg_renderer.py:443` `scale` клампится как `max(10, int(scale))` вместо `[75, 125]`.)*
- **Проверка:** `pytest tests/test_svg_renderer.py` + независимый read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-05 — Недетерминированная валидация, отсутствие `'Text'` в `RARE_CROP_CLASSES`, устаревший `TarShardOMRDataset`
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py`, `scripts/train.py`
- **Как решено (`82ab433`):** В `ChoralOmrDataset` удалена зависимость валидации от `_call_counter`, добавлен `'Text'` в `RARE_CROP_CLASSES`, а `TarShardOMRDataset` полностью удалён из `scripts/train.py` (fail-fast импорт `dieza_unet_v7.data`).
- **Проверка:** `pytest tests/test_data.py tests/test_e2e_pipeline.py` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-07 — Узкие оценки боксов для широкой кириллицы и дефектный `TextDiacritic`
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `scripts/prepare_pdmx.py`
- **Как решено (`82ab433`):** Увеличены оценка ширины кириллических боксов и окно `_snap_bbox_to_mask`; `_extract_diacritic_mask` работает строго по объединению реальных чернил `Text | Dynamic | BarNumber` без прямоугольного fallback (включая `prepare_pdmx.py`).
- **Проверка:** `pytest tests/test_svg_renderer.py::test_pdmx_gate_fonts_smufl_mixed_dynamics_and_diacritics` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-10 — Канал `0 (BG)` включён в усреднение Sigmoid Tversky (`do_bg=False` отсутствует)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `src/dieza_unet_v7/training/self_train.py`
- **Как решено (`82ab433`):** В `FocalTverskyLoss` добавлен `do_bg: bool = False` для sigmoid (усреднение по `1..C-1`), а в `self_train.py` все 3 обращения к `probs[0]` заменены на согласованный `bg_prob = 1.0 - max(fg_probs)`.
- **Проверка:** `pytest tests/test_training.py::test_focal_tversky_sigmoid_multilabel_and_amp_stability tests/test_self_train.py` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-11 — В `AxialAttentionBlock` отсутствует 1D relative positional bias
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`
- **Как решено (`82ab433`):** Добавлены обучаемые таблицы `row_rel_bias` / `col_rel_bias` с клампом `[-max_rel_dist, +max_rel_dist]` через ONNX-opset-17-совместимый `clamp + gather` (поддерживает динамические `H, W`).
- **Проверка:** `pytest tests/test_models.py` (ORT паритет `≤ 9.537e-7`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-12 — CenterNet-пики от нецелых `(cx, cy)` выпадают из `gt >= 0.999`; скачок `neg_loss.mean()` и стартовый bias
- **Где найдено:** `src/dieza_unet_v7/data/masks.py`, `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/training/losses.py:304`
- **Как решено (`82ab433`):** Атомарно внедрены целочисленные центры с клампом `[0, w-1]`/`[0, h-1]` (`gt_peak == 1.0`), `neg_loss.sum()` при `num_pos == 0` и стартовая инициализация `GeometryHead.proj.bias[:2] = -4.6`. *(Примечание `L3`: `neg_loss.sum()` масштабируется линейно с `B * H * W`.)*
- **Проверка:** `pytest tests/test_data.py tests/test_models.py tests/test_training.py` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-13 — Head 2: 6 каналов вместо 8, нормализация на `(w, h)` тайла, `beta = 1.0`, 1-канальная `geom_mask`
- **Где найдено:** `src/dieza_unet_v7/constants.py`, `src/dieza_unet_v7/data/masks.py`, `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/training/losses.py`, `configs/v7_5..v8_0*.yaml`
- **Как решено (`82ab433`):** `V6_CLASSES 0..23` 1:1 с Go, `GEOM_CHANNELS` расширен до 8, смещения нормированы на `TARGET_INTERLINE = 20.0`, детерминированный приоритет при коллизиях, 2-канальная `geom_mask [B, 2, H, W]` и проброс `smooth_l1_beta = 0.1` из конфига.
- **Проверка:** `pytest tests/test_constants.py tests/test_data.py tests/test_training.py tests/test_e2e_pipeline.py` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-14 — `stem_up`/`stem_down` обучаются без `pos_weight` при доле `< 0.5%` пикселей
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `configs/v7_5..v8_0*.yaml`
- **Как решено (`82ab433`):** В `GeometryHeadLoss` добавлены `stem_pos_weight = 15.0` и полный гейтинг всех членов лосса по `has_geom_gt`.
- **Проверка:** `pytest tests/test_training.py::test_geometry_head_loss_channels_and_masking` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-16 — `boxes.to(dtype=f4.dtype)` ломает точность координат в `BF16` и `FP16`; `RoIAlign` требует единый dtype `T1`
- **Где найдено:** `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/export/quantize.py`
- **Как решено (`82ab433`):** `_roi_align_fp32` вызывает `roi_align(f4.float(), boxes.float(), ...)` внутри `torch.amp.autocast(enabled=False)`; `op_block_list=["RoiAlign"]` в `convert_onnx_to_fp16`.
- **Проверка:** `pytest tests/test_models.py tests/test_quantize.py::test_convert_onnx_to_fp16_keep_io_types_on_tiny_v7` + read-only аудит `82ab433`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-26 — В Docker-образе Vertex AI нет `google-cloud-storage` SDK и `gcloud` CLI
- **Где найдено:** `docker/vertex/Dockerfile`, `pyproject.toml`
- **Как решено (`82ab433`):** В `pyproject.toml` добавлен extra `vertex = ["google-cloud-storage>=2.16"]`; `docker/vertex/Dockerfile` ставит `.[train,data,vertex]` и проверяет импорт `google.cloud.storage` и `resolve_font_dirs()` на этапе сборки.
- **Проверка:** Проверка `pyproject.toml`, `docker/vertex/Dockerfile` и юнит-теста `GCSCheckpointSyncer` (`tests/test_launch.py`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-32 — `ruff` `RUF046` в `src/dieza_unet_v7/training/metrics.py:646` после переноса `check-plan`
- **Где найдено:** `src/dieza_unet_v7/training/metrics.py:646` (`GeometryAccumulator.update`)
- **Как решено:** Убран лишний внешний вызов `int(...)` вокруг `round(float(...))` (ветка `reserch` поверх `fcc1c9f`).
- **Проверка:** `ruff check src scripts tests` (`All checks passed!`) и `pytest tests/test_training.py`.
- **Статус:** `ИСПРАВЛЕНО`

---

### Исторические устранённые проблемы (`U-F01`…`U-F06`)

#### U-F01 — Противоречие в плане между `LayerNorm2d` и `StripConvNeXtBlock.fuse()`
- **Где найдено:** `docs/DIEZA_UNET_V7_PLAN.md` (разделы 3.1, 6.3, 7), `src/dieza_unet_v7/models/blocks.py`
- **Суть проблемы:** `LayerNorm2d` (поканальная нормировка на каждом пикселе) не сворачивается в веса свёртки, а свёртка трёх DW-веток (`7×7 + 1×15 + 15×1 = 79 MAC/ch`) в плотное `15×15` ядро (`225 MAC/ch`) увеличивает число операций в `2.85×`. Живой замер на ORT CPU (`1` intra-op поток на сессию при `runtime.NumCPU()` воркерах в `segment.go`): `F_4` `16.15 ms → 45.38 ms` (`2.81×`), `F_8` `8.49 ms → 24.01 ms` (`2.83×`), `F_16` `3.93 ms → 13.36 ms` (`3.40×`).
- **Как решено:** `StripConvNeXtBlock.fuse()` исключён из плана [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md) (коммит `5da41ee`, 2026-12-30); оставлены `LayerNorm2d` и 3 раздельные DW-ветки (`U-08`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F02 — Падение `IoUAccumulator` на Apple MPS из-за `float64`
- **Где найдено:** `src/dieza_unet_v7/training/metrics.py`
- **Суть проблемы:** Apple MPS не поддерживает тензоры `float64` на устройстве.
- **Как решено:** Перенос накопления `intersection`/`union` в `float64` на CPU (коммит `19991a8`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F03 — Потеря ~3.8% чернил классов `24..30` при проекции `32 → 24`, неполный holdout-blocklist и перекос страт PDMX
- **Где найдено:** `src/dieza_unet_v7/data/masks.py`, `src/dieza_unet_v7/data/pdmx_filter.py`
- **Суть проблемы:** При проекции 32-битных масок в 24 класса для Фазы 1 классы `24..30` превращались в `BG`; в блоклисте отсутствовала часть эталонов (`Архангельский`, `Сисаск`, `You Raise Me Up`); страты PDMX имели перекос 60/25/15 без `other`.
- **Как решено:** Добавлен `V7_TO_V6_FOLD`, расширен `HOLDOUT_BLOCKLIST_PATTERNS`, включена равная 4-сторонняя стратификация `25×4` (коммит `cfc3ce7`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F04 — CUDA OOM на T4 16 ГБ из-за one-hot в `FocalTverskyLoss` и BF16 на cc `< 8.0`
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `src/dieza_unet_v7/training/trainer.py` (пресеты `launch.py` добавлены отдельно в `57a4e8d`)
- **Суть проблемы:** Материализация `[B, H, W, C]` `int64` one-hot в `FocalTverskyLoss` и попытка BF16 на Turing (cc 7.5) вызывали OOM на T4.
- **Как решено:** Переписан точный Tversky через `gather` + `scatter_add` без one-hot, добавлен автоматический откат на `FP16 + GradScaler` для cc `< 8.0` (коммит `47ec571`; пресеты `batch_size × grad_accum` в `launch.py` — коммит `57a4e8d`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F05 — Расхождение схемы `PDMX.csv` (`subset:valid_mxl_pdf` vs `subset:all_valid`)
- **Где найдено:** `src/dieza_unet_v7/data/pdmx_filter.py`
- **Суть проблемы:** Реальный `PDMX.csv` с Zenodo использует колонку `subset:all_valid` / `subset:valid_mxl_pdf` с вариативным форматом булевых значений.
- **Как решено:** Поддержаны оба алиаса колонок и булево приведение, подтверждено реальным PDMX smoke-прогоном (коммит `64004c8`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F06 — Отсутствие стриминга прогресса обучения, сборки и экспорта
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py`, `notebooks/train_colab.ipynb` (экспорт в `train_local.py` и `vertex_entry.py` также переведён на `stream_command` в `U-19`)
- **Суть проблемы:** Вывод шагов буферизовался и не отображался в реальном времени во время длинных эпох и сборки шардов.
- **Как решено:** Добавлен периодический `flush=True` прогресс шагов в тренере и потоковый вывод команд (коммит `b1ac9a9`, завершено для экспорта в `U-19`).
- **Статус:** `ИСПРАВЛЕНО`
