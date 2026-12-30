# trouble.md — реестр найденных и устранённых проблем (`dieza-unet-v7+`)

**Единственный реестр дефектов, архитектурных блокеров и инженерных рисков репозитория `MasterErik/dieza-unet`.**  
План развития модели: [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md). Мониторинг: [MONITORING.md](MONITORING.md). Проблемы прод-движка `dieza-omr` (`T-1`…`T-23`, `P0`–`P2`) ведутся отдельно в `C:\go\dieza-omr\docs\trouble.md`.

### Правила ведения
- Префикс ID: **`U-NN`** (открытые/рабочие пункты) и **`U-FNN`** (исторические уже устранённые дефекты из коммитов до создания реестра; при закрытии новых пунктов `U-NN` сохраняет свой ID, меняет статус на `ИСПРАВЛЕНО` и переносится в раздел «Устранённые проблемы»).
- Для каждого пункта фиксируются: **где найдено**, **суть проблемы**, **как решаем / как решено**, **блокирует фазу**, **статус** (`ОТКРЫТО` / `ЧАСТИЧНО` / `ИСПРАВЛЕНО`).
- При закрытии пункта обязательно указывать коммит (или ветку до коммита) и способ проверки (pytest / ruff / живой замер / ONNX-паритет).

---

## Сводка (состояние на 2026-12-30, working tree на `reserch` поверх `0cef427`, не закоммичено)

> Базовый фикс-коммит `82ab433` закрыл `10` пунктов аудита полностью, но перекрёстный аудит + живые micro-probe выявили **`11 HIGH`**, **`12 MEDIUM`** и **`6` групп `LOW`** (включая 2 регрессии и остатки в 19 пунктах).  
> Текущий uncommitted fix-pass на ветке `reserch` (база `0cef427`) полностью закрыл и подтвердил проверками **`8`** пунктов (`U-02`, `U-08`, `U-09`, `U-21`, `U-22`, `U-27`, `U-29`, `U-30`) и частично закрыл подпункты в **`4`** пунктах (`U-01` `M1`, `U-15` `H3`/`M4`/`M8`/`L3 pos_embed`, `U-20` `H11`/`M12`, `U-24` `M2`). Общий прогон: `ruff check` → `All checks passed!`, `pytest` → `131 passed, 2 skipped, 61 warnings in 107.72s`.

| Группа | Открыто | Частично | Исправлено | Всего |
|---|---:|---:|---:|---:|
| Данные, SVG и PDMX | 1 | 4 | 7 | 12 |
| Архитектура и лоссы | 0 | 0 | 8 | 8 |
| Head 2 (Геометрия лиг и штилей) | 0 | 0 | 3 | 3 |
| Head 3 (Встроенный OCR) | 0 | 2 | 1 | 3 |
| Обучение, инфраструктура и Фаза 4 | 0 | 5 | 4 | 9 |
| Экспорт, квантизация и сшивка тайлов | 0 | 0 | 2 | 2 |
| Интеграция Go (`dieza-omr`) | 1 | 0 | 0 | 1 |
| **Итого** | **2** | **11** | **25** | **38** |

### Сводка по ID

Маркеры: `[ ]` ОТКРЫТО, `[~]` ЧАСТИЧНО, `[x]` ИСПРАВЛЕНО.

**Открытые (2):**
- [ ] **U-28** *(HIGH / PDMX)* — Включение `header/footer: auto` создаёт неразмеченные `pgHead`-чернила и логотип `footer.svg` при `adjustPageHeight=False` (намеренно держится `header="none", footer="none"` до реализации парсера `pgHead`/`pgFoot`)
- [ ] **U-23** *(Go Фаза 1b)* — В `dieza-omr/go/internal/ml/segment.go:259` `if c < 1 { c = 1 }` и пустые тайлы `+= 1` без окна сломают 2D-окно Ханна (отдельный PR в соседнем репозитории `dieza-omr` по подтверждению пользователя)

**Частично устранённые (11):**
- [~] **U-01** *(PDMX / v7.0, осталось L4)* — `M1` исправлен и проверен (`fail_on_empty_text` проверяет `<text>` отдельно от `<use>`); `L4` (`assets/fonts` в `pyproject.toml` для non-editable установок) отложено до merge `check-plan`
- [~] **U-04** *(v7.5 / v8.0, **H1 регрессия**/L2)* — `BG=1` и `*_xy` исправлены, но `valid_mask` (`confidence_weight`) не варпится в `ScanAugmentor` (`5/6` утечек); тест стартует с `0`
- [~] **U-06** *(PDMX / v7.0, **H7**/M3/L4)* — `--no-resume` + `completed_scores.jsonl` + `--config` добавлены, но resume неатомарен (нет `.tmp`+`fsync`+`os.replace`, `ok: True` до сброса хвоста, `ok: False` пропускаются, `row_idx` в ключе); `_page_cache` не потокобезопасен
- [~] **U-15** *(v7.8, осталось L3)* — `H3` (`LayerNorm2d` FP16), `M4` (right-pad invariance), `M8` (вырожденный/инвертированный `RoIAlign`) и `L3` (`pos_embed` guard) исправлены и проверены; остались legacy `f4_boxes` fallback в `scripts/train.py` и сторонний `TracerWarning` в `torchvision.ops._utils.check_roi_boxes_shape`
- [~] **U-17** *(v7.8, M9/L3)* — Квота `256` и `'\ufffd'` добавлены, но `_prepare_train_text_batch` при tensor-only `text_targets` режет только `boxes`; OOV `9999` даёт `'\ufffd'` vs `""`
- [~] **U-18** *(v7.5, L1)* — `--init-from`, `v7_5_multilabel_large.yaml` и fail-fast `--resume` добавлены; `load_pretrained_weights` расширяет 1D `.bias` при пропуске `.weight` (`0.0121%` вместо `0.0006%`), нет prior-shift `[0:24]` `softmax→sigmoid`
- [~] **U-19** *(v7.0 Vertex, **H8**/M10/L1)* — SSD + `GCSCheckpointSyncer` добавлены, но гонка на общих `*.upload_stage` теряет эпохи; в `vertex_entry.py` нет прямых обработчиков `SIGTERM`/`SIGINT`, exit `143` бросает `RuntimeError`, нет timeout у `upload_from_filename`
- [~] **U-20** *(v8.0, осталось **H1 регрессия**)* — `H11` (diff-merge в `import_cvat.py`) и `M12` (2-проходный дисковый стрим в `pseudo_label.py`) исправлены и проверены; `H1` (`valid_mask` warping в `dataset.py`, см. `U-04`) отложен до merge `check-plan`
- [~] **U-24** *(PDMX / v7.0, осталось L4)* — `M2` исправлен и проверен (`best_path`/алиасы в blocklist, пропуск `pd.NA`/sentinel-значений, общий канонический ID-namespace); `L4` (внешняя сверка 26 ID с `C:\go\dieza-omr\testsets\closed.json`) не выполнена (файл отсутствует/ограничение guardrail)
- [~] **U-25** *(v7.0 / v7.5 / v7.8, M7/L3)* — Метрики и canary добавлены, но `evaluate_geometry_predictions` не исключает `pred_peaks` на замаскированных GT (`F1=0.6667`), F1 усредняется невзвешенно по батчам, `evaluate_predicted_box_ocr` нигде не вызывается
- [~] **U-31** *(MEDIUM / v7.0, L1)* — Intel `XPU` `BF16` добавлен в `trainer.py`, но отсутствует проверка `torch.xpu.is_bf16_supported()`

**Устранённые полностью (25: 8 из fix-pass `reserch`/`0cef427` + 11 из аудита `82ab433`/`check-plan` + 6 исторических `U-F01`…`U-F06`):**
- [x] **U-02** *(PDMX / v7.5, H5)* — В `_resolve_endpoint` проверка `is_spanning` перенесена до `ref_id`, добавлены лимиты дистанции `endpoint→notehead` в единицах `IL` (`6.0` / `8.0`) (uncommitted `reserch` поверх `0cef427`)
- [x] **U-08** *(v7.0, H3)* — `LayerNorm2d` исправлен для `FP16`, сохранение FP32-подграфа norm в ONNX FP16 (uncommitted `reserch` поверх `0cef427`)
- [x] **U-09** *(v7.0 / v7.5 / v8.0, H4/M5)* — Нормализация весов в `[B,1,H,W]` `float32` через `_normalize_weight_4d`, порог `avg >= 0.25` на `1/8` ограничен `Staff (1)` с сохранением `1 px` `Dot`/`Slur` (uncommitted `reserch` поверх `0cef427`)
- [x] **U-21** *(v7.0 релиз, H10/M11)* — Защита `f4` `Conv` в `collect_sensitive_nodes`, реальные гейты качества/`mIoU_rare`/скорости, строгий `--calib-dir`, ненулевой exit и удаление отклонённых артефактов, явная документация dynamic `text_int8` (uncommitted `reserch` поверх `0cef427`)
- [x] **U-22** *(v7.5 / v7.8, H9)* — Исправлен blank-tile fast-path в `TiledOnnxSegmenter`: `geom` логиты, выпуск `geom`/`f4` на полностью пустой странице и обновление `acc_f4_weight` в `deferred_blank_jobs` (uncommitted `reserch` поверх `0cef427`)
- [x] **U-27** *(PDMX / v7.8, H6)* — Смешанные `<g class="dynam"><text>` делятся на чистые `<tspan>`-прогоны с независимым кеглем (`405 px` проза vs `720 px` SMuFL), проза идёт в `Text (22)`, SMuFL остаётся в `Dynamic (27)`, изоляция `visibility='hidden'` (uncommitted `reserch` поверх `0cef427`)
- [x] **U-29** *(v7.0, H2)* — Внутренние вычисления `GRN` в `FP32` и сохранение оригинальных `Cast`/`FP32`-подграфов в ONNX FP16 (без клэмпа: точный FP32 `> 65504` штатно даёт `inf` в FP16) (uncommitted `reserch` поверх `0cef427`)
- [x] **U-30** *(v7.0 / v7.5, M6)* — Прямой расчёт `tp`/`fp`/`fn` в 3D softmax `FocalTverskyLoss` в `float32` без `float64` и вычитания (`rel_err` `1.67e-2 → 1.18e-6`) (uncommitted `reserch` поверх `0cef427`)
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

### Данные, SVG и PDMX

#### U-28 — Включение `header/footer: auto` создаёт неразмеченные `pgHead`-чернила и логотип `footer.svg`
- **Где найдено:** `docs/DIEZA_UNET_V7_PLAN.md` (§2.2), `src/dieza_unet_v7/data/svg_renderer.py:448-449`
- **Суть проблемы:** При включении `header/footer: auto` группа `pgHead` отсутствует в `text_group_classes` (`2204 px` неразмеченного текста), координаты находятся на вложенном `<tspan class="rend">`, внутри встроен `<title class="labelAttr">title</title>`. При `adjustPageHeight=True` `pgFoot` вообще не создаётся, а при `False` Verovio добавляет логотип `footer.svg` (`7117 px` класса `Other`).
- **Как решаем:** Намеренно сохраняем `header="none", footer="none"` в `svg_renderer.py` до реализации полноценного парсера `pgHead` (с `footer="none"` и игнорированием `<title>`).
- **Блокирует фазу:** `PDMX-сборка` (как опция — заблокирована до доработки парсера)
- **Статус:** `ОТКРЫТО`

---

### Интеграция Go (`C:\go\dieza-omr`)

#### U-23 — Кламп `if c < 1 { c = 1 }` и пустые тайлы без окна в `dieza-omr/go/internal/ml/segment.go`
- **Где найдено:** `C:\go\dieza-omr\go\internal\ml\segment.go:187-197, 258-261` *(соседний репозиторий; правки запрещены без отдельного подтверждения пользователя)*
- **Суть проблемы:** На краях и углах страницы 2D-окно Ханна (`floor = 1e-3`) даёт суммарный вес `cnt[p] < 1.0`; кламп `if c < 1 { c = 1 }` подавляет вероятности на полях. Кроме того, пустые тайлы (`dark < 0.2%`) прибавляют `acc[0] += 1; cnt += 1` без окна и перебивают соседние непустые тайлы в зоне перекрытия.
- **Как решаем:** В Фазе 1b (отдельный PR в `dieza-omr` после честного A/B-замера `v7.0` в режиме `mean`) умножать на 2D-окно Ханна **все** тайлы (включая пустые) и заменить `if c < 1 { c = 1 }` на `if c < 1e-8 { c = 1e-8 }`, проверив прирост от Ханна отдельно на **обеих** моделях (`v6` и `v7.0`).
- **Блокирует фазу:** `Фаза 1b` (Go)
- **Статус:** `ОТКРЫТО`

---

## Частично устранённые проблемы

> Приоритет перед полной сборкой PDMX (`25–30k` стр.): **`U-06` (`H7`)**, **`U-24` (`L4`, внешняя сверка ID)**. *(Пункты `U-02` `H5`, `U-27` `H6`, `U-01` `M1`, `U-24` `M2` закрыты в working tree `reserch` поверх `0cef427`.)*  
> Приоритет перед Vertex / Фазой 4 / `v7.5` / `v7.8`: **`U-04`/`U-20` (`H1`)**, **`U-19` (`H8`)**, **`U-17` (`M9`)**, **`U-25` (`M7`)**, **`U-15` (`L3` legacy `f4_boxes`)**, **`U-18` (`L1`)**, **`U-31` (`L1`)**. *(Пункты `U-29` `H2`, `U-08`/`U-15` `H3`, `U-09` `H4`, `U-22` `H9`, `U-21` `H10`, `U-20` `H11`/`M12` закрыты в working tree `reserch` поверх `0cef427`.)*

#### U-01 — Вендоренные `.ttf`-шрифты и `font_dirs` (остаток `L4`)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `pyproject.toml`, `assets/fonts/`
- **Что уже сделано (`82ab433`):** Вендорены открытые `.ttf`/`.otf` (`Tinos`, `PT Serif`, `DejaVu Serif`, `Charis SIL`, `Leipzig.ttf`, `Bravura.otf` + лицензии), добавлены `COPY assets ./assets` и `resolve_font_dirs()` в `docker/vertex/Dockerfile`.
- **Исправлено и проверено (`working tree on reserch (0cef427, uncommitted)`):**
  - **`M1` (`MEDIUM`):** `fail_on_empty_text` в `src/dieza_unet_v7/data/svg_renderer.py` проверяет чернила `<text>` отдельно от не-`<text>` листьев (например, `<g class="dynam"><use>`) для каждого класса в `visible_text_cids` (с отслеживанием `display='none'` у предков) и бросает `RuntimeError` с именами пустых классов без ложных срабатываний на `<use>`-only `Dynamic`. Регрессионные тесты добавлены в `tests/test_svg_renderer.py`.
  - **Проверка:** `ruff check src/dieza_unet_v7/data/svg_renderer.py tests/test_svg_renderer.py` (`All checks passed!`, exit 0); `pytest tests/test_svg_renderer.py -q` (`11 passed in 29.51s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Осталось:**
  - **`L4` (`LOW`):** `pyproject.toml` не пакует `assets/fonts` для non-editable установок (отложено до merge `check-plan`).
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ЧАСТИЧНО`

#### U-04 — Регрессия: `valid_mask` (`confidence_weight`) не варпится в `ScanAugmentor` (**`H1`**, `L2`)
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py:529-563`, `src/dieza_unet_v7/data/augmentations.py:193-207, 323-376`, `tests/test_data.py:862-915`
- **Что уже сделано (`82ab433`):** Восстановление бита `0 (BG)` на белых полях после варпов и синхронный варп/сдвиг алиасов `*_xy`.
- **Осталось (аудит `82ab433`):**
  - **`H1` (`HIGH`, регрессия `82ab433`):** `tile_conf` кропается на `dataset.py:529-535`, но **не передаётся** в `self.augmentor(...)` (`L547-563`), который варпит только `aux_masks=[stem_up_mask, stem_down_mask]`. В пробе `128×128` неуверенные пиксели `valid_mask=0.0` утекли в `confidence_weight=1.0` в `5/6` вызовов `ds[0]`.
  - **`L2` (`LOW`):** `test_data.py:862-915` инициализирует фон нулями (`0`), поэтому не тестирует восстановление `BG=1` и `*_xy`-алиасы; обратный волновой варп (`augmentations.py:163-169`) — приближение 1-го порядка.
  - **Фикс:** передавать `tile_conf` через `ScanAugmentor` тем же nearest-neighbor варпом с согласованным fill и добавить тест выравнивания с `mask_u32`.
- **Блокирует фазу:** `v7.5`, `v8.0`
- **Статус:** `ЧАСТИЧНО`

#### U-06 — Неатомарный resume в `prepare_pdmx.py` и небезопасный `_page_cache` (**`H7`**, `M3`, `L4`)
- **Где найдено:** `scripts/prepare_pdmx.py:536-545, 576-588, 623-663, 759-782, 801-815, 998, 1046`, `src/dieza_unet_v7/data/dataset.py:259-280, 306-356`, `scripts/train.py:332-336`
- **Что уже сделано (`82ab433`):** Resume включён по умолчанию (флаг `--no-resume`, реестр `completed_scores.jsonl`), проброс `--config` из `train_local.py`, инкремент квоты после успешного рендера, `crops_per_page` и `_page_cache` в `ChoralOmrDataset`.
- **Осталось (аудит `82ab433`):**
  - **`H7` (`HIGH`, блокер PDMX):** (1) `.tar` пишется без `.tmp` + `fsync` + `os.replace`, `_scan_existing_shards` перепрыгивает битый файл (`max_num + 1`); (2) при переполнении шарда посреди партитуры (`98+4=102`) в `completed_scores.jsonl` пишется `ok: True`, пока хвостовые страницы ещё в RAM; (3) `_append_state_records` без `fsync`; (4) `ok: False` попадает в `done_ids` и никогда не ретраится; (5) `score_id` включает `row_idx`.
  - **`M3` (`MEDIUM`):** `_page_cache` (`default=4`, не вынесен в CLI/YAML) даёт ~`0.02%` hit rate при `shuffle=True` на 20k стр., держит `~1.8–5.6 ГБ` RAM на 8 воркерах и не потокобезопасен (без `Lock`/`__getstate__`). Нужен page-grouped sampler при `crops_per_page > 1` или `page_cache_size=0`.
  - **`L4` (`LOW`):** резкий скачок квот в `_compute_split_quotas` (`L576-588`) между `cap=200` (`150/25/25`) и `cap=201` (`171/16/14`).
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ЧАСТИЧНО`

#### U-15 — Head 3: legacy `f4_boxes` fallback и сторонний `TracerWarning` (остаток `L3`)
- **Где найдено:** `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/models/blocks.py`, `src/dieza_unet_v7/export/quantize.py`, `scripts/train.py:544-630`
- **Что уже сделано (`82ab433`):** Width-bucketed `RoIAlign` (`48/96/192/384`), `bool key_padding_mask` (`-1e4`, `And`/`Not`), внешний `RoIAlign` (`half_pixel`, `sampling_ratio=0`), ONNX `mode="roi"` с динамическими `N, W_roi, T`.
- **Исправлено и проверено (`working tree on reserch (0cef427, uncommitted)`):**
  - **`H3` (`HIGH`):** `LayerNorm2d` FP16 исправлен в `src/dieza_unet_v7/models/blocks.py`, а в Vision/Text ONNX FP16 оригинальные `Cast` и внутренние `value_info` `conv_encoder.{1,4,7,10}` сохраняются в `FLOAT`/FP32 (см. `U-08`).
  - **`M4` (`MEDIUM`):** исправлена строгая инвариантность к right-pad при `x >= w_valid` (включая `inf`/`NaN` и эквивалентность unpadded vs padded) в `src/dieza_unet_v7/models/heads.py` (подтверждено в PyTorch и ORT).
  - **`M8` (`MEDIUM`):** исправлена функция `_roi_align_single_numpy` (фактически расположена в `src/dieza_unet_v7/models/heads.py`) на вырожденных и инвертированных боксах, добавлен безопасный нулевой вывод при большом `invert_y`, где `torchvision 0.29.2+cpu` бросает `RuntimeError: vector too long`.
  - **`L3` (`pos_embed`):** добавлен bounds guard для `pos_embed` в `src/dieza_unet_v7/models/heads.py`.
  - **Проверка:** `ruff check src/dieza_unet_v7/export/baseline_eval.py src/dieza_unet_v7/models/heads.py src/dieza_unet_v7/export/onnx_export.py tests/test_export.py tests/test_models.py` (`All checks passed!`, exit 0); `pytest tests/test_export.py tests/test_models.py -q` (`32 passed, 1 skipped, 28 warnings in 17.17s`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Осталось:**
  - **`L3` (`LOW`):** legacy fallback экспорта `f4_boxes` в `scripts/train.py:544-630` (отложен до merge) и `TracerWarning` внутри сторонней `torchvision.ops._utils.check_roi_boxes_shape` на legacy-пути `f4_boxes`.
- **Блокирует фазу:** `v7.8`
- **Статус:** `ЧАСТИЧНО`

#### U-17 — Подрезка tensor-only `text_targets` и расхождение OOV в CTC-декодерах (`M9`, `L3`)
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py:278-307`, `src/dieza_unet_v7/training/losses.py:85`, `src/dieza_unet_v7/data/dataset.py:63`
- **Что уже сделано (`82ab433`):** Квотированный лимит `max_text_rois_per_batch = 256` (до `50%` приоритет, чанки на val) и 1-символьный `'\ufffd'` вместо `"<unk>"`.
- **Осталось (аудит `82ab433`):**
  - **`M9` (`MEDIUM`):** при tensor-only `text_targets`/`text_target_lengths` (без `text_strings`) `_prepare_train_text_batch` подрезает `boxes`, но не таргеты (`boxes=(4,5), text_targets=(12,), lengths=(6,)` → `ValueError`). Резать по `idx_t` или кидать явный `ValueError`.
  - **`L3` (`LOW`):** OOV-ID `9999` даёт `'\ufffd'` в `losses.py:85` vs `""` в `dataset.py:63`.
- **Блокирует фазу:** `v7.8`
- **Статус:** `ЧАСТИЧНО`

#### U-18 — Перенос 1D `.bias` при несовпадении ширины и отсутствие prior-shift `[0:24]` (`L1`)
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py:581-652`, `scripts/vertex_entry.py:97-105`, `configs/v7_5_multilabel_large.yaml:2`
- **Что уже сделано (`82ab433`):** `load_pretrained_weights(prefer_ema=True)`, `--init-from` во всех точках входа, fail-fast `--resume`/`--init-from`, `configs/v7_5_multilabel_large.yaml`, `bottleneck_attention_layers: 2` в `Base`.
- **Осталось (аудит `82ab433`):**
  - **`L1` (`LOW`):** `load_pretrained_weights` расширяет 1D `.bias` (`omr_head.classifier.bias`, `ds_heads.*.proj.bias`) даже при пропуске `.weight` по ширине (`v7_0_base -> v7_5_large`: измерено `0.0121%` вместо `0.0006%`); отсутствует prior-shift `[0:24]` при `softmax → sigmoid`; `vertex_entry.py:97-105` качает `--init-from` даже при восстановленном `last.pt`.
- **Блокирует фазу:** `v7.5`
- **Статус:** `ЧАСТИЧНО`

#### U-19 — Гонка `*.upload_stage` и отсутствие прямого `SIGTERM` в `vertex_entry.py` (**`H8`**, `M10`)
- **Где найдено:** `src/dieza_unet_v7/launch.py:239, 282-313, 327-330, 499-535, 591`, `scripts/vertex_entry.py`
- **Что уже сделано (`82ab433`):** Локальный SSD `/tmp/dieza/run`, `shutil.copy2`, `GCSCheckpointSyncer` с серверным `copy_blob` для `best.pt`, `stream_command`, стейджинг экспортов на SSD.
- **Осталось (аудит `82ab433`):**
  - **`H8` (`HIGH`):** фиксированные имена `<last.pt>.upload_stage` / `<history>.upload_stage` и перезапись `self._pending` теряют предыдущий `Future` — два вызова подряд дали `seen_payloads=[b'EPOCH_2']` и `FileNotFoundError`. Использовать уникальные per-call имена (UUID/счётчик) и очередь/лок активных `Future`.
  - **`M10` (`MEDIUM`):** в `vertex_entry.py` нет собственных обработчиков `SIGTERM`/`SIGINT`; exit code `143` от `train.py` кидает `RuntimeError` в `run_training()`; `upload_from_filename` без timeout, не-daemon `ThreadPoolExecutor` способен подвесить выход дольше 25s.
- **Блокирует фазу:** `v7.0` (Vertex AI Spot VM)
- **Статус:** `ЧАСТИЧНО`

#### U-20 — Фаза 4: не-варп `valid_mask` в `dataset.py` (остаток **`H1`**)
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py:529-563`, `scripts/import_cvat.py`, `scripts/pseudo_label.py`
- **Что уже сделано (`82ab433`):** Бит 22 в `extract_candidate_text_boxes`, рескейл к `TARGET_INTERLINE`, `tile_size=1024`, `valid_mask.png`, `has_geom_gt=False`, фильтрация `cvat_top_k` до записи шардов, `--real-train-dir`.
- **Исправлено и проверено (`working tree on reserch (0cef427, uncommitted)`):**
  - **`H11` (`HIGH`):** в `scripts/import_cvat.py` реализован diff-merge индексированных PNG-правок поверх lossless `masks_u32` (сравнение со снапшотами `masks_orig` при наличии, иначе проекция `V7_PRIORITY_ORDER`), сохраняются нетронутые multi-label перекрытия (например, `22|31`), применяются реальные правки пикселей, на проверенных человеком страницах обеспечиваются взаимоисключительность `BG` (бит 0) и заполнение неразмеченных дыр; diff-merge работает независимо от `prefer_indexed_edits` (флаг сохранён для CLI/API-совместимости).
  - **`M12` (`MEDIUM`):** `run_pseudo_labeling()` в `scripts/pseudo_label.py` переведён на 2-проходный дисковый стрим через `TemporaryDirectory` в `out_dir`: проход 1 пишет сжатые per-page PNG/zlib промежуточные файлы на диск и держит в RAM только лёгкие метаданные/скоры; проход 2 ранжирует сложнейшие страницы по скорам, экспортирует страницы CVAT по одной со снапшотами `masks_orig` и ссылками `mask_orig`, лениво стримит оставшиеся записи через генератор в `write_webdataset_shard` и гарантированно удаляет staging-каталог через контекстный менеджер. Регрессионные тесты (включая очистку при ошибках) добавлены в `tests/test_self_train.py`.
  - **Проверка:** `ruff check scripts/import_cvat.py scripts/pseudo_label.py tests/test_self_train.py` (`All checks passed!`); `pytest tests/test_self_train.py -q` (`8 passed, 1 skipped in 7.63s`; `test_pseudo_label_cli_smoke_v6_on_viskov_pdf` пропущен из-за отсутствия локального `v6` ONNX / fixture PDF); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Осталось:**
  - **`H1` (`HIGH`, регрессия):** `valid_mask` (`confidence_weight`) не варпится в `ScanAugmentor` в `src/dieza_unet_v7/data/dataset.py` (отложено до merge `check-plan`; см. `U-04`).
- **Блокирует фазу:** `v8.0`
- **Статус:** `ЧАСТИЧНО`

#### U-24 — Внешняя сверка ID `holdout_closed.json` с `dieza-omr` (остаток `L4`)
- **Где найдено:** `src/dieza_unet_v7/data/pdmx_filter.py`, `configs/holdout_closed.json`
- **Что уже сделано (`82ab433`):** Создан `configs/holdout_closed.json` со всеми 26 ID, добавлены `OPENSCORE_LIEDER_HOLDOUT_IDS` и `load_holdout_spec`.
- **Исправлено и проверено (`working tree on reserch (0cef427, uncommitted)`):**
  - **`M2` (`MEDIUM`, блокер PDMX):** в `src/dieza_unet_v7/data/pdmx_filter.py` (плюс 3 регрессионных теста в `tests/test_data.py`): (1) `best_path` (а также реальные PDMX/алиас-колонки путей и ID: `mxl_path`, `musicxml`, `pdf`, `mid`, `metadata`, `metadata:url`, `musescore_url`, `arrangement_id`) добавлены в сопоставление blocklist в `split_train_val_test`, так что все 26 ID OpenScore Lieder из `configs/holdout_closed.json` блокируются даже при наличии только в `best_path`; (2) добавлены `_is_missing_value` и `_MISSING_ID_SENTINELS` (`''`, `'<na>'`, `'<nat>'`, `'nan'`, `'none'`, `'null'`), используемые в `normalize_song_id`, `normalize_text_key`, `is_blocklisted_row` и `split_train_val_test` (пропуск `pd.NA`/`Int64`, `pd.NaT`, `None`, `NaN` и sentinel-строк вместо слияния в одну компоненту `'<NA>'`, с безопасной обработкой не-скалярных `pd.Series`); (3) `typed_key=(scol, song_key)` заменён на общий канонический ID-namespace для `song_id`, `best_arrangement` и `best_path` (отдельно от `composer_first`) через `normalize_song_id` (`12345.0`, `'12345.00'`, `' 0012345.0 '` → `'12345'`, булевы игнорируются, нецелые float вроде `'12345.5'` сохраняются).
  - **Проверка:** `ruff check src/dieza_unet_v7/data/pdmx_filter.py tests/test_data.py` (`All checks passed!`, exit 0); `pytest tests/test_data.py -q` (`25 passed in 3.30s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Осталось:**
  - **`L4` (`LOW`):** внешняя сверка идентичности 26 ID OpenScore Lieder с `C:\go\dieza-omr\testsets\closed.json` не выполнялась (файл отсутствует / пропущено по guardrail).
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ЧАСТИЧНО`

#### U-25 — Нефильтруемые `pred_peaks` на замаскированных GT и невзвешенный F1 (`M7`, `L3`)
- **Где найдено:** `src/dieza_unet_v7/training/metrics.py:574-625, 720-741`, `src/dieza_unet_v7/training/trainer.py:521-525`
- **Что уже сделано (`82ab433` + `check-plan`):** Добавлены `GeometryAccumulator`, `evaluate_geometry_predictions`, `evaluate_predicted_box_ocr`, `measure_system_tile_coverage` и canary `--holdout-scans-dir`.
- **Осталось (аудит `82ab433`, перепроверено после переноса `check-plan`):**
  - **`M7` (`MEDIUM`):** `GeometryAccumulator.update` (`metrics.py:574-625`) фильтрует `gt_pairs` по `geom_mask < 0.5`, но оставляет все `pred_peaks` (идеальная модель на `spanning`-лиге получает `geom_pair_f1=0.6667`). Исключать `pred_peaks`, совпавшие с замаскированным GT.
  - **`L3` (`LOW`):** `evaluate_predicted_box_ocr` нигде в `src/`/`scripts/` не вызывается; `trainer.py:521-525` усредняет F1 по батчам невзвешенно и не логирует `geom_stem_up_iou`/`geom_stem_down_iou`.
- **Блокирует фазу:** `v7.5`, `v7.8`
- **Статус:** `ЧАСТИЧНО`

#### U-31 — Нет проверки `torch.xpu.is_bf16_supported()` для Intel `XPU` (остаток `L1`)
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py:100-105`
- **Что уже сделано (`82ab433`):** В `_resolve_precision` и `torch.amp.autocast` поддержан `device.type == "xpu"` с `BF16` AMP.
- **Осталось (аудит `82ab433`):**
  - **`L1` (`LOW`):** не проверяется `torch.xpu.is_bf16_supported()` перед включением `BF16`.
- **Блокирует фазу:** `v7.0` (Intel XPU)
- **Статус:** `ЧАСТИЧНО`

---

## Устранённые проблемы

### Закрытые в fix-pass (`working tree on reserch (0cef427, uncommitted)`)

#### U-02 — Привязка `spanning`-лиг на Page 1 (`H5`)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `tests/test_svg_renderer.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** Поверх правок `82ab433` (`svgAdditionalAttribute`, `grandparent_t`, пропуск `<rect>` в `<g class="reh">`) в `_resolve_endpoint` проверка `is_spanning` перенесена до `ref_id` и введены пороги расстояния `endpoint → notehead` в единицах `interline` (`_MAX_SPANNING_ENDPOINT_DIST_IL = 6.0`, `_MAX_REF_ENDPOINT_DIST_IL = 8.0`). Дальние кросс-системные концы `spanning`-лиг/tie на Page 1 (и арки продолжения, и разорванные первые половины) получают `valid=False` с нулевым смещением, а валидные аккордовые и крутые 2-октавные штилевые лиги (`~0.7–4.3 IL`) остаются `valid=True`. Добавлены регрессионные тесты в `tests/test_svg_renderer.py`.
- **Проверка:** `ruff check src/dieza_unet_v7/data/svg_renderer.py tests/test_svg_renderer.py` (`All checks passed!`, exit 0); `pytest tests/test_svg_renderer.py -q` (`11 passed in 29.51s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-08 — `LayerNorm2d` молча зануляет признаки в `FP16` (`H3`)
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`, `src/dieza_unet_v7/export/quantize.py`, `tests/test_quantize.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** Исправлен `LayerNorm2d` в `FP16` и сохранение FP32-подграфов нормализации при ONNX FP16-конвертации без изменения архитектуры, имён модулей/параметров, форм и ключей `state_dict`.
- **Проверка:** `ruff check src/dieza_unet_v7/models/blocks.py src/dieza_unet_v7/export/quantize.py scripts/export_model.py tests/test_quantize.py` (`All checks passed!`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); живая проба `LayerNorm2d(4).half()` на `[256,-256,256,-256]`: `fp32=[1.0,-1.0,1.0,-1.0]`, `fp16=[1.0,-1.0,1.0,-1.0]`, `finite=True`, `nonzero=True`, `max_abs_diff=0`; Vision/Text ONNX FP16 сохраняют оригинальные `Cast` слоёв `norm`/`conv_encoder.{1,4,7,10}` в `FLOAT` и внутренние `value_info` в FP32; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-09 — Несовпадение `ndim` весов и стирание `1 px` штрихов на `1/8` в Deep Supervision (`H4`, `M5`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `tests/test_training.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** (`H4`) Добавлен `DiezaMultiTaskLoss._normalize_weight_4d`, приводящий `overlap_weight` и `confidence_weight` к `[B, 1, H, W]` `float32` со строгой проверкой форм и выравниванием устройства в `_downsample_weights_for_ds` (переведён в `classmethod`) и `forward`, что устраняет бродкастинг `[B, B, H, W]`. (`M5`) Порог `adaptive_avg_pool2d >= 0.25` на масштабе `1/8` (`scale_idx >= 2`) в `_downsample_targets_for_ds` ограничен классом `Staff` (индекс 1 из `V6_CLASSES.index("Staff")`) на обоих путях (3D softmax и 4D sigmoid, с обработкой `C=2`), поэтому `1 px` `Dot`/`Slur` и прочие тонкие переднеплановые штрихи сохраняются через `adaptive_max_pool2d`. Добавлены регрессионные тесты `test_multitask_loss_mixed_weight_ndim_b2` и `test_downsample_targets_ds_one_eighth_preserves_thin_strokes`.
- **Проверка:** `ruff check src/dieza_unet_v7/training/losses.py tests/test_training.py` (`All checks passed!`); `pytest tests/test_training.py -q` (`16 passed in 5.84s`); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-21 — Гейты качества/скорости `INT8 static QDQ` и защита финального `Conv` выхода `f4` (`H10`, `M11`)
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py`, `scripts/export_model.py`, `tests/test_quantize.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** (`H10`) Реализованы реальные гейты качества/`mIoU_rare`/скорости для FP16/INT8, строгий CLI статического INT8 с обязательным `--calib-dir`, ненулевой код возврата и удаление отклонённых артефактов при провале гейта, явная документация dynamic `text_int8`. (`M11`) В `collect_sensitive_nodes` добавлена защита `f4` `Conv` (`/vision/decoder/up_f4/fuse_conv2/fused_conv/Conv` остаётся неквантизованным, при этом квантизуются 52 внутренних `Conv`-узла).
- **Проверка:** `ruff check src/dieza_unet_v7/models/blocks.py src/dieza_unet_v7/export/quantize.py scripts/export_model.py tests/test_quantize.py` (`All checks passed!`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); живая проверка static INT8 QDQ подтвердила защиту `/vision/decoder/up_f4/fuse_conv2/fused_conv/Conv` и квантизацию 52 внутренних `Conv`; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-22 — `TiledOnnxSegmenter` blank-tile fast-path ломает `geom` и `acc_f4_weight` (`H9`)
- **Где найдено:** `src/dieza_unet_v7/export/baseline_eval.py`, `tests/test_export.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** Исправлена обработка пустых тайлов в `TiledOnnxSegmenter` (`geom`-логиты на blank-тайлах, корректный выпуск `geom`/`f4` на полностью пустой странице и обновление `acc_f4_weight` + `geom`-логитов в ветке `deferred_blank_jobs`). Добавлены регрессионные тесты в `tests/test_export.py`.
- **Проверка:** `ruff check src/dieza_unet_v7/export/baseline_eval.py src/dieza_unet_v7/models/heads.py src/dieza_unet_v7/export/onnx_export.py tests/test_export.py tests/test_models.py` (`All checks passed!`, exit 0); `pytest tests/test_export.py tests/test_models.py -q` (`32 passed, 1 skipped, 28 warnings in 17.17s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-27 — Смешанные `<words>+<dynamics>` сжимают bbox `mf` и красят прозу в `Dynamic (27)` (`H6`)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `tests/test_svg_renderer.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** Смешанные элементы `<g class="dynam"><text>` разбиваются на чистые per-`<tspan>` прогоны (без мутации DOM на SVG Verovio; fallback-разбиение для плоских смешанных `<text>`) с независимым извлечением кегля (`405 px` проза vs `720 px` SMuFL); проза направляется в `Text (22)` (`kind='other'`), SMuFL-глифы остаются в `Dynamic (27)` (`kind='dynamic'`), изоляция выполняется через `visibility='hidden'` (сохраняются точная раскладка и `full==union` в `resvg_py`) для `mask_u32` и точных растровых bbox (`Leipzig`: `Più mosso` `187×35`, `mf` `63×56`; `Bravura`: `Più mosso` `188×35`, `mf` `70×50`). Также включён `include_smufl=True` в `_extract_font_size` для чистых SMuFL `<text>`. *(Неблокирующее замечание аудита: при изоляции `mixed_dynam_leaves` `<text>` удаляется `display='none'` аналогично существующему поведению `draw_leaves`; скрытые прогоны по-прежнему исключены из `visible_text_cids`.)* Добавлены регрессионные тесты в `tests/test_svg_renderer.py`.
- **Проверка:** `ruff check src/dieza_unet_v7/data/svg_renderer.py tests/test_svg_renderer.py` (`All checks passed!`, exit 0); `pytest tests/test_svg_renderer.py -q` (`11 passed in 29.51s`, exit 0); общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-29 — `GRN` переполняется в `FP16` на `x * nx` и теряет FP32-upcast в ONNX (`H2`)
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`, `src/dieza_unet_v7/export/quantize.py`, `tests/test_quantize.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** Исправлены внутренние `FP32`-вычисления в `GRN` и сохранение оригинальных `Cast`/`FP32`-подграфов `GRN` при конвертации ONNX в FP16 (архитектура, имена модулей/параметров, формы и ключи `state_dict` сохранены без изменений). Математика намеренно оставлена без клэмпа, чтобы соответствовать точному `FP32`: в экстремальных случаях `gamma=1.0`, `ch0=1000` (остальные 127 каналов `0`/`1`/`randn`), где точный выход FP32 сам превышает максимум FP16 `65504` (`128983.73` / `114575.85` / `115354.69`), финальный каст в FP16 возвращает `inf` по диапазону IEEE 754; все входы, чей точный FP32-выход помещается в FP16, конечны и совпадают с FP32 с относительной погрешностью `0.02–0.08%`.
- **Проверка:** `ruff check src/dieza_unet_v7/models/blocks.py src/dieza_unet_v7/export/quantize.py scripts/export_model.py tests/test_quantize.py` (`All checks passed!`, exit 0); `pytest tests/test_quantize.py -q` (`9 passed, 25 warnings in 47.29s`, exit 0); живые NCHW-пробы `GRN(128).half()`: `[full10+ch0=1000, gamma=1.0]` `57387.66 → 57376.00` (`finite=True`, `max_rel=0.000203`), `[ones+ch0=1000, gamma=0.1]` `12357.58 → 12352.00` (`finite=True`, `max_rel=0.000452`), `[ones+ch0=1000, gamma=0.0]` `1000.00 → 1000.00` (`finite=True`, `max_diff=0.0`), `[randn+ch0=100, gamma=1.0]` `5936.10 → 5936.00` (`finite=True`, `max_rel=0.000792`); Vision/Text ONNX FP16 сохраняют оригинальные `Cast` `GRN` в `FLOAT` и внутренние `value_info` в FP32; общий прогон `pytest` (`131 passed, 2 skipped, 61 warnings in 107.72s`, exit 0).
- **Статус:** `ИСПРАВЛЕНО`

#### U-30 — 3D softmax откатывается на `fp32` вычитание на MPS и аллоцирует `float64` (`M6`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `tests/test_training.py`
- **Как решено (`working tree on reserch (0cef427, uncommitted)`):** В 3D softmax `FocalTverskyLoss.forward` каст в `float64` и вычитание `wp_sum-tp`/`wy-tp` заменены на прямое `float32` per-sample обнуление через `scatter` для `fp` и построчный `[H, C]` `scatter_add` + `sum` для `tp` и `fn` (`1.0 - p_y`). Сохранена безопасность по памяти из `U-F04` (без one-hot `[B, H, W, C]` и с нулём аллокаций `float64`), относительная ошибка FN на `512×512` all-BG снижена с `1.67e-2` (`1.6669e-2`) до `1.18e-6` (`1.1840e-6`). Добавлен регрессионный тест `test_focal_tversky_softmax_3d_accuracy_without_float64`.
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
