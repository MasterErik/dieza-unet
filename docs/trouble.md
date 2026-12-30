# trouble.md — реестр найденных и устранённых проблем (`dieza-unet-v7+`)

**Единственный реестр дефектов, архитектурных блокеров и инженерных рисков репозитория `MasterErik/dieza-unet`.**  
План развития модели: [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md). Проблемы прод-движка `dieza-omr` (`T-1`…`T-23`, `P0`–`P2`) ведутся отдельно в `C:\go\dieza-omr\docs\trouble.md`.

### Правила ведения
- Префикс ID: **`U-NN`** (открытые/рабочие пункты) и **`U-FNN`** (исторические уже устранённые дефекты из коммитов до создания реестра; при закрытии новых пунктов `U-NN` сохраняет свой ID, меняет статус на `ИСПРАВЛЕНО` и переносится в раздел «Устранённые проблемы»).
- Для каждого пункта фиксируются: **где найдено**, **суть проблемы**, **как решаем / как решено**, **блокирует фазу**, **статус** (`ОТКРЫТО` / `ЧАСТИЧНО` / `ИСПРАВЛЕНО`).
- При закрытии пункта обязательно указывать коммит (или ветку до коммита) и способ проверки (pytest / ruff / живой замер / ONNX-паритет).

---

## Сводка (состояние на 2026-12-30)

| Группа | Открыто | Частично | Исправлено | Всего |
|---|---:|---:|---:|---:|
| Данные, SVG и PDMX | 1 | 0 | 11 | 12 |
| Архитектура и лоссы | 0 | 0 | 8 | 8 |
| Head 2 (Геометрия лиг и штилей) | 0 | 0 | 3 | 3 |
| Head 3 (Встроенный OCR) | 0 | 0 | 3 | 3 |
| Обучение, инфраструктура и Фаза 4 | 0 | 0 | 8 | 8 |
| Экспорт, квантизация и сшивка тайлов | 0 | 0 | 2 | 2 |
| Интеграция Go (`dieza-omr`) | 1 | 0 | 0 | 1 |
| **Итого** | **2** | **0** | **35** | **37** |

### Сводка по ID

Маркеры: `[ ]` ОТКРЫТО, `[~]` ЧАСТИЧНО, `[x]` ИСПРАВЛЕНО.

**Открытые (2):**
- [ ] **U-28** *(HIGH / PDMX)* — Включение `header/footer: auto` создаёт неразмеченные `pgHead`-чернила и логотип `footer.svg` при `adjustPageHeight=False` (намеренно держится `header="none", footer="none"` до реализации парсера `pgHead`/`pgFoot`)
- [ ] **U-23** *(Go Фаза 1b)* — В `dieza-omr/go/internal/ml/segment.go:259` `if c < 1 { c = 1 }` и пустые тайлы `+= 1` без окна сломают 2D-окно Ханна (отдельный PR в соседнем репозитории `dieza-omr` по подтверждению пользователя)

**Устранённые (35: 29 из аудита `check-plan` + 6 исторических `U-F01`…`U-F06`):**
- [x] **U-01** *(PDMX / v7.0)* — Вендорены открытые `.ttf`/`.otf` шрифты в `assets/fonts/` и `docker/vertex/Dockerfile`, передача `font_dirs` в `resvg_py`, fail-fast проверка чернил `<text>`
- [x] **U-02** *(PDMX / v7.5)* — Включены `svgAdditionalAttribute` (`slur@startid`, `slur@endid`, `tie@startid`, `tie@endid`, `staff@n`), `spanning` → `geom_mask=0`, `grandparent_t` в `_extract_stem_direction`, пропуск `<rect>` в `<g class="reh">`
- [x] **U-03** *(PDMX)* — Fail-fast валидация SMuFL-шрифтов Verovio, `["Leipzig", "Bravura"]` в конфигах, `scale ∈ [75, 125]` и `spacingSystem`
- [x] **U-04** *(v7.0 / v7.5)* — Восстановление бита `0 (BG)` на белых полях после варпов `ScanAugmentor` и синхронный варп алиасов `*_xy`
- [x] **U-05** *(v7.0)* — Детерминированная валидация в `ChoralOmrDataset` без `_call_counter`, `'Text'` в `RARE_CROP_CLASSES`, удалён устаревший `TarShardOMRDataset` из `scripts/train.py`
- [x] **U-06** *(PDMX / v7.0)* — Resumable `prepare_pdmx.py --build-shards`, чтение `--config`, фикс квоты `min_eval_target`, счётчик после успешного рендера, `crops_per_page` + LRU-кэш в `ChoralOmrDataset`
- [x] **U-07** *(PDMX / v7.8)* — Расширенная оценка ширины кириллических боксов, `TextDiacritic` по объединению `Text | Dynamic | BarNumber` без прямоугольного fallback (включая `prepare_pdmx.py`)
- [x] **U-08** *(v7.0)* — `StripConvNeXtBlock` переведён на `LayerNorm2d` (без `StripConvNeXtBlock.fuse()`)
- [x] **U-09** *(v7.0 / v7.5 / v8.0)* — Сохраняющий штрихи Deep Supervision downsampling + раздельный консервативный пулинг `confidence_weight` и `overlap_weight`
- [x] **U-10** *(v7.5 / v8.0)* — `do_bg=False` в Sigmoid `FocalTverskyLoss` и замена всех 3 чтений `probs[0]` в `self_train.py` на `1 - max(fg)`
- [x] **U-11** *(v7.0)* — Добавлен ONNX-opset-17-безопасный 1D relative positional bias с клампом `[-max_rel, +max_rel]` в `AxialAttentionBlock`
- [x] **U-12** *(v7.5)* — Атомарный фикс CenterNet: целочисленные пики с клампом к границам, `neg_loss.sum()` при `num_pos == 0` и `geom_head.proj.bias[0:2] = -4.6`
- [x] **U-13** *(v7.5)* — Head 2 расширен до 8 каналов, нормализация на `TARGET_INTERLINE = 20.0`, `smooth_l1_beta = 0.1` из конфига, 2-канальная `geom_mask [B, 2, H, W]`
- [x] **U-14** *(v7.5)* — Добавлен `stem_pos_weight = 15.0` для разреженных каналов `stem_up`/`stem_down` в `GeometryHeadLoss`
- [x] **U-15** *(v7.8)* — Width-bucketed `RoIAlign` (`48/96/192/384`), `LayerNorm2d` в `conv_encoder`, специфицированный `key_padding_mask` (`bool`, `-1e4`, bool `And`/`Not`), внешний `RoIAlign` (`half_pixel`, `sampling_ratio=0`) и ONNX-обёртка `(roi, key_padding_mask)` с динамическими `N, W_roi, T`
- [x] **U-16** *(v7.8)* — `roi_align` выполняется строго в `float32` внутри `autocast(enabled=False)`; `op_block_list=["RoiAlign"]` в FP16-конвертации
- [x] **U-17** *(v7.8)* — Квотированный `max_text_rois_per_batch = 256` (чанками на val) и 1-символьный `'\ufffd'` вместо `"<unk>"` в обоих CTC-декодерах
- [x] **U-18** *(v7.5)* — Реализован `--init-from` (`load_pretrained_weights`, срез `24 → 32`, prior bias `-4.6`, сброс `ema.num_updates = 0`, fail-fast `--resume`/`--init-from`), добавлен `configs/v7_5_multilabel_large.yaml` и выровнены ветки `Base`/`Large`
- [x] **U-19** *(v7.0 Vertex)* — Локальный SSD-буфер (`/tmp/dieza/run`), `shutil.copy2`, `GCSCheckpointSyncer` (асинхронный `last.pt` + серверный `copy_blob` для `best.pt`), стейджинг экспортов через `stream_command` и `SIGTERM`/`SIGINT`-flush
- [x] **U-20** *(v8.0)* — Подключены `MixedSyntheticRealDataset` (`--real-train-dir`, `set_epoch`), фиксы `self_train.py` (бит 22 `mask_u32`, 8-ch `geom`, 2-ch `geom_mask`, отдельный `confidence_weight`, `has_geom_gt` гейтинг, lossless multi-label CVAT), `pseudo_label.py` (рескейл к `TARGET_INTERLINE`, `tile_size=1024`, `valid_mask.png`, исключение `cvat_top_k` до записи шардов) и `scripts/import_cvat.py`
- [x] **U-21** *(v7.0 релиз)* — Статическая по-канальная `INT8 QDQ` (`op_types_to_quantize=("Conv",)`, программный сбор чувствительных узлов, `--calib-dir`, реальный гейт качества и скорости), боевые размеры бенчмарка, фикс `dynamic_axes` `f4` в `train.py`
- [x] **U-22** *(v7.5 / v7.8)* — `TiledOnnxSegmenter` поддерживает lossless multi-label `mask_u32` без `argmax` и сшивку `geom` + `FP16 F_4` окном Ханна
- [x] **U-24** *(PDMX / v7.0)* — Добавлены 26 ID закрытых романсов OpenScore Lieder (`configs/holdout_closed.json`) и Union-Find по обоим `song_id` + `best_arrangement` и `artist_name`
- [x] **U-25** *(v7.0 / v7.5 / v7.8)* — Добавлены `--holdout-scans-dir` canary, `measure_system_tile_coverage`, `evaluate_geometry_predictions` (endpoint F1, pair F1, offset MAE px, stem IoU) и `evaluate_predicted_box_ocr`
- [x] **U-26** *(CRITICAL / Vertex AI)* — Добавлен `google-cloud-storage>=2.16` (extra `vertex`) в `pyproject.toml` и `docker/vertex/Dockerfile` с build-time проверкой импорта
- [x] **U-27** *(HIGH / PDMX)* — Разделение SMuFL `tspan` и текста в смешанных `<words>+<dynamics>`, сужен CSS без перезаписи `Leipzig`/`Bravura`, запрет инъекции ремарок в `<direction>` с `<dynamics>`, удалены `"mf"/"pp"/"ff"` из `CHORAL_REMARKS`
- [x] **U-29** *(MEDIUM / v7.0)* — `float32` upcast в `GRN.forward` (и сохранение `x.dtype`) — нет переполнения в `FP16` при `|x| >= 256`
- [x] **U-30** *(MEDIUM / v7.5)* — Прямой расчёт `fp`/`fn` в Sigmoid `FocalTverskyLoss` и `float64`-аккумуляция в Softmax (без `3.19%` cancellation)
- [x] **U-31** *(MEDIUM / v7.0)* — Поддержан Intel `XPU` `BF16` AMP в `trainer.py:_resolve_precision` и `torch.amp.autocast`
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
- **Где найдено:** `docs/DIEZA_UNET_V7_PLAN.md` (§2.2), `src/dieza_unet_v7/data/svg_renderer.py`
- **Суть проблемы:** При включении `header/footer: auto` группа `pgHead` отсутствует в `text_group_classes` (`2204 px` неразмеченного текста), координаты находятся на вложенном `<tspan class="rend">`, внутри встроен `<title class="labelAttr">title</title>`. При `adjustPageHeight=True` `pgFoot` вообще не создаётся, а при `False` Verovio добавляет логотип `footer.svg` (`7117 px` класса `Other`).
- **Как решаем:** Намеренно сохраняем `header="none", footer="none"` в `svg_renderer.py` до реализации полноценного парсера `pgHead` (с `footer="none"` и игнорированием `<title>`).
- **Блокирует фазу:** `PDMX-сборка` (как опция — заблокирована до доработки парсера)
- **Статус:** `ОТКРЫТО`

---

### Интеграция Go (`C:\go\dieza-omr`)

#### U-23 — Кламп `if c < 1 { c = 1 }` и пустые тайлы без окна в `dieza-omr/go/internal/ml/segment.go`
- **Где найдено:** `C:\go\dieza-omr\go\internal\ml\segment.go:187-196, 258-261` *(соседний репозиторий; правки запрещены без отдельного подтверждения пользователя)*
- **Суть проблемы:** На краях и углах страницы 2D-окно Ханна (`floor = 1e-3`) даёт суммарный вес `cnt[p] < 1.0`; кламп `if c < 1 { c = 1 }` подавляет вероятности на полях. Кроме того, пустые тайлы (`dark < 0.2%`) прибавляют `acc[0] += 1; cnt += 1` без окна и перебивают соседние непустые тайлы в зоне перекрытия.
- **Как решаем:** В Фазе 1b (отдельный PR в `dieza-omr` после честного A/B-замера `v7.0` в режиме `mean`) умножать на 2D-окно Ханна **все** тайлы (включая пустые) и заменить `if c < 1 { c = 1 }` на `if c < 1e-8 { c = 1e-8 }`, проверив прирост от Ханна отдельно на **обеих** моделях (`v6` и `v7.0`).
- **Блокирует фазу:** `Фаза 1b` (Go)
- **Статус:** `ОТКРЫТО`

---

## Устранённые проблемы

### Устранённые по итогам аудита (`check-plan` → `main`)

#### U-01 — Отсутствуют вендоренные `.ttf`-шрифты и `font_dirs` в `resvg_py` / Vertex Dockerfile
- **Где найдено:** `docker/vertex/Dockerfile`, `src/dieza_unet_v7/data/svg_renderer.py`, `assets/fonts/`
- **Суть проблемы:** В образе Vertex AI отсутствовали системные шрифты, `_render_svg_rgba` не передавал `font_dirs`, а `.woff2` из `verovio/data/fonts` давали `0` пикселей чернил в `resvg_py`.
- **Как решено:** Вендорены открытые `.ttf`/`.otf` шрифты в `assets/fonts/` (`Tinos`, `PT Serif`, `DejaVu Serif`, `Charis SIL`, `Leipzig.ttf`, `Bravura.otf` + файлы лицензий), добавлена `COPY assets ./assets` и build-time проверка `resolve_font_dirs()` в `docker/vertex/Dockerfile`, в `svg_renderer.py` добавлены `resolve_font_dirs`, передача `font_dirs` в `resvg_py.svg_to_bytes` и fail-fast проверка ненулевых чернил на `<text>` (с отдельной проверкой слоя `Text`, чтобы `<use>`-глифы `Dynamic` не маскировали пустой рендер шрифта).
- **Проверка:** Живая проверка `resvg_py` с `skip_system_fonts=True`, `pytest tests/test_svg_renderer.py` (`test_pdmx_gate_fonts_smufl_mixed_dynamics_and_diacritics` подтверждает падение `RuntimeError` при пустой `font_dirs`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-02 — Verovio не выводит `@startid`/`@endid`/`staff@n` в SVG; лиги привязываются к ближайшей головке по всей странице
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`
- **Суть проблемы:** Без `svgAdditionalAttribute` Verovio не эмитил ссылки концов лиг на ноты и номера станов, межстраничные `spanning`-лиги получали ложную пару, в `_extract_stem_direction` передавался `parent_t`, а `<rect>` в `<g class="reh">` размечался как `BarNumber`.
- **Как решено:** В `render_musicxml_to_svgs` по умолчанию передаётся `svgAdditionalAttribute: ["slur@startid", "slur@endid", "tie@startid", "tie@endid", "staff@n"]`; в `rasterize_svg_to_multilabel` головки индексируются по XML ID и стану предка `<g class="staff" data-n="...">`, `spanning`/односторонние концы помечаются `start_valid=False`/`end_valid=False`, в `_extract_stem_direction` передаётся `grandparent_t`, а `<rect>` рамки в `<g class="reh">` не попадает в `BarNumber`.
- **Проверка:** `pytest tests/test_svg_renderer.py` (`data-startid`, `data-endid`, `data-n="1"` и `start_valid`/`end_valid` проверены на реальном Verovio SVG).
- **Статус:** `ИСПРАВЛЕНО`

#### U-03 — Расхождение числа SMuFL-шрифтов Verovio (2 встроенных vs 5 в конфигах) и тихий откат при `LOG_OFF`
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `configs/v7_*.yaml`
- **Суть проблемы:** В `verovio 6.5.0` установлены только `Leipzig` и `Bravura`, остальные 3 шрифта из конфигов тихо откатывались на `Leipzig`; `scale` был `[85, 115]` без `spacingSystem`.
- **Как решено:** Добавлена `get_available_verovio_fonts()` и fail-fast `ValueError` при запросе неустановленного SMuFL-шрифта; в `configs/v7_*.yaml` зафиксированы `["Leipzig", "Bravura"]`; диапазон `scale` расширен до `75..125` и добавлена рандомизация `spacingSystem`.
- **Проверка:** `pytest tests/test_svg_renderer.py` (`render_musicxml_to_svgs(..., font="Leland")` вызывает `ValueError`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-04 — `ScanAugmentor` обнуляет бит `0 (BG)` на белых полях после геометрических варпов и не варпит `*_xy`-алиасы
- **Где найдено:** `src/dieza_unet_v7/data/augmentations.py`, `src/dieza_unet_v7/data/dataset.py`
- **Суть проблемы:** После поворота/перспективы/волны поля маски заливались `0` вместо бита `0 (BG)`, а алиасы координат лиг `start_xy`/`end_xy`/`target_start_xy`/`target_end_xy` не обновлялись при варпе и кропе.
- **Как решено:** В `ScanAugmentor` восстановлен бит `0 (BG)` на пикселях без активных FG-битов (`(mask & 0xFFFFFFFE) == 0`) и добавлен синхронный варп/сдвиг всех ключей координат лиг в `augmentations.py` и `dataset.py`.
- **Проверка:** `pytest tests/test_data.py::test_scan_augmentor_preserves_exact_u32_bits`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-05 — Недетерминированная валидация, отсутствие `'Text'` в `RARE_CROP_CLASSES`, устаревший `TarShardOMRDataset`
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py`, `scripts/train.py`
- **Суть проблемы:** Инкремент `_call_counter` менял валидационные кропы от эпохи к эпохе; в `RARE_CLASS_BITMASK` не было `'Text'`; `TarShardOMRDataset` в `train.py` имел несовместимую разметку.
- **Как решено:** В `ChoralOmrDataset` удалена зависимость валидации от `_call_counter` (фиксированный детерминированный кроп по `(page_idx, crop_slot)`), добавлен `'Text'` в `RARE_CROP_CLASSES`, а `TarShardOMRDataset` полностью удалён из `scripts/train.py` (жёсткий fail-fast импорт `dieza_unet_v7.data`).
- **Проверка:** `pytest tests/test_data.py tests/test_e2e_pipeline.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-06 — `prepare_pdmx.py --build-shards`: нет resume/чтения `--config`, завышение квоты `min_eval_target`, ранний счётчик квоты
- **Где найдено:** `scripts/prepare_pdmx.py`, `scripts/train_local.py`, `src/dieza_unet_v7/data/dataset.py`
- **Суть проблемы:** Билдер шардов не возобновлялся после обрыва, не читал `--config`, задирал `min_eval_target = round(cap * 0.125)` на больших прогонах и инкрементировал счётчик квоты до рендера; `ChoralOmrDataset` делал 1 кроп на распакованную страницу.
- **Как решено:** Добавлены `--resume` (пропуск уже собранных `score_id` по `build_state.json`/шардам), `--config` (пробрасывается и из `train_local.py`), исправлена формула квот без кражи долей у `train`, счётчик квоты сдвинут после успешного рендера, обновлён docstring `25/25/25/25`, а в `ChoralOmrDataset` добавлены `crops_per_page` и LRU-кэш `_page_cache`.
- **Проверка:** `pytest tests/test_data.py::test_prepare_pdmx_proportional_split_quotas tests/test_svg_renderer.py::test_prepare_pdmx_build_shards_mode`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-07 — Узкие оценки боксов для широкой кириллицы и дефектный `TextDiacritic`
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `scripts/prepare_pdmx.py`
- **Суть проблемы:** Коэффициент ширины `0.55` обрезал широкие кириллические слова (`щщшшжж`); `_extract_diacritic_mask` смотрел только на `Text (22)` и заливал пустую бумагу прямоугольником в fallback (и в `prepare_pdmx.py:357`).
- **Как решено:** Увеличены оценка ширины кириллических боксов и окно `_snap_bbox_to_mask`; `_extract_diacritic_mask` работает по объединению реальных чернил `Text | Dynamic | BarNumber` без прямоугольного fallback; аналогично исправлен `scripts/prepare_pdmx.py`.
- **Проверка:** `pytest tests/test_svg_renderer.py::test_pdmx_gate_fonts_smufl_mixed_dynamics_and_diacritics` (0 пикселей `TextDiacritic` на пустой бумаге, сохранены `щщшшжж`, `Più mosso`, `Ё`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-08 — `StripConvNeXtBlock` использует `BatchNorm2d` вместо `LayerNorm2d`
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`
- **Суть проблемы:** `nn.BatchNorm2d` в `StripConvNeXtBlock` шумел на микробатчах `1..4`.
- **Как решено:** Основная нормализация `StripConvNeXtBlock.norm` переведена на `LayerNorm2d(dim)` (при сохранении `BatchNorm2d` в `RepConvBlock` и `CoordAtt.bn1` по проекту и без `StripConvNeXtBlock.fuse()`).
- **Проверка:** `pytest tests/test_models.py::test_blocks_layernorm2d_grn_fp16_and_geom_prior_bias`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-09 — `mode="nearest"` в Deep Supervision стирает тонкие штрихи, а смешивание `conf_w * overlap_w` отравляет `max_pool`
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `src/dieza_unet_v7/training/self_train.py`
- **Суть проблемы:** `nearest` терял `1–2 px` линии стана и точки «ё», а предварительное умножение `overlap_t * conf_w` в `self_train.py` при `max_pool` протаскивало неуверенные пиксели с максимальным весом.
- **Как решено:** В `losses.py` добавлены `_downsample_targets_for_ds` (one-hot + `adaptive_max_pool2d` + `V6_PRIORITY_ORDER` для 3D softmax; `adaptive_max_pool2d` по FG `1..31` и `bg = 1 - max(fg)` для 4D sigmoid) и `_downsample_weights_for_ds` (раздельный консервативный пулинг `confidence_weight` по порогу `avg_pool >= 0.75` и `avg_pool` по `overlap_weight` с перемножением после пулинга); в `self_train.py` `confidence_weight` передаётся отдельно.
- **Проверка:** `pytest tests/test_training.py::test_multitask_loss_deep_supervision_geom_and_text tests/test_self_train.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-10 — Канал `0 (BG)` включён в усреднение Sigmoid Tversky (`do_bg=False` отсутствует)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `src/dieza_unet_v7/training/self_train.py`
- **Суть проблемы:** В `FocalTverskyLoss` (sigmoid) канал `0 (BG)` размывал редкие классы; в `self_train.py` три строки читали `probs[0]`.
- **Как решено:** В `FocalTverskyLoss` добавлен `do_bg: bool = False` для sigmoid (усреднение по `1..C-1`), а в `self_train.py` все 3 обращения к `probs[0]` заменены на согласованный `bg_prob = 1.0 - max(fg_probs)`.
- **Проверка:** `pytest tests/test_training.py::test_focal_tversky_sigmoid_multilabel_and_amp_stability tests/test_self_train.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-11 — В `AxialAttentionBlock` отсутствует 1D relative positional bias
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`
- **Суть проблемы:** В `AxialAttentionBlock` был только `3×3` CPE без 1D относительного позиционного смещения по строкам и столбцам.
- **Как решено:** Добавлены обучаемые таблицы `row_rel_bias` / `col_rel_bias` с клампом `[-max_rel_dist, +max_rel_dist]` через ONNX-opset-17-совместимый `clamp + gather` (поддерживает динамические `H, W`).
- **Проверка:** `pytest tests/test_models.py` (динамические формы `H×W` + ONNX ORT паритет `< 1e-4`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-12 — CenterNet-пики от нецелых `(cx, cy)` выпадают из `gt >= 0.999`; скачок `neg_loss.mean()` и стартовый bias
- **Где найдено:** `src/dieza_unet_v7/data/masks.py`, `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/training/losses.py`
- **Суть проблемы:** Дробный центр гауссианы давал `peak < 0.999`, `round(w - 0.3) == w` выпадал за границу, а `neg_loss.mean()` на пустых тайлах давал разрыв на 6 порядков.
- **Как решено:** Атомарно внедрены целочисленные центры с безопасным клампом `[0, w-1]`/`[0, h-1]` (`gt_peak == 1.0`), `neg_loss.sum()` при `num_pos == 0` и стартовая инициализация `GeometryHead.proj.bias[:2] = -4.6`.
- **Проверка:** `pytest tests/test_data.py::test_masks_overlap_weights_and_geom_targets tests/test_models.py tests/test_training.py::test_geometry_head_loss_channels_and_masking`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-13 — Head 2: 6 каналов вместо 8, нормализация на `(w, h)` тайла, `beta = 1.0`, 1-канальная `geom_mask`
- **Где найдено:** `src/dieza_unet_v7/constants.py`, `src/dieza_unet_v7/data/masks.py`, `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/training/losses.py`, `configs/v7_5..v8_0*.yaml`
- **Суть проблемы:** 6 каналов вызывали коллизию смещений на стыке последовательных лиг, деление на `(w, h)` ломало масштаб между `768`/`1024`, `smooth_l1_beta` не пробрасывался из конфига, а `geom_mask` была 1-канальной.
- **Как решено:** `GEOM_CHANNELS` расширен до 8 (`slur_start, slur_end, slur_start_dx, slur_start_dy, slur_end_dx, slur_end_dy, stem_up, stem_down`), смещения нормированы на `TARGET_INTERLINE = 20.0`, добавлены детерминированный приоритет при коллизиях, 2-канальная `geom_mask [B, 2, H, W]` и проброс `smooth_l1_beta = 0.1` из конфига.
- **Проверка:** `pytest tests/test_constants.py tests/test_data.py tests/test_training.py tests/test_e2e_pipeline.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-14 — `stem_up`/`stem_down` обучаются без `pos_weight` при доле `< 0.5%` пикселей
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `configs/v7_5..v8_0*.yaml`
- **Суть проблемы:** Голый `BCEWithLogitsLoss` на `< 0.5%` положительных пикселей штилей грозил схлопыванием в `0`.
- **Как решено:** В `GeometryHeadLoss` добавлен параметр `stem_pos_weight = 15.0` (пробрасывается из `loss.stem_pos_weight` в конфигах).
- **Проверка:** `pytest tests/test_training.py::test_geometry_head_loss_channels_and_masking`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-15 — Фиксированный `roi_size=(16, 160)`, утечка right-pad в `conv_encoder`, нет контракта `key_padding_mask` и статический `output_width` в ONNX `RoiAlign`
- **Где найдено:** `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/export/onnx_export.py`
- **Суть проблемы:** Фиксированный `(16, 160)` искажал короткие слоги и обрезал длинные ремарки; `BatchNorm2d`/`GroupNorm` в `conv_encoder` протекали от right-pad; отсутствовал контракт `key_padding_mask` и динамический внешний-RoI ONNX.
- **Как решено:** Введён width-bucketed `RoIAlign` (`48/96/192/384`, `W_valid >= 4` кратно `4`, `replicate-pad`), `conv_encoder` переведён на поканальный `LayerNorm2d` (нулевая утечка right-pad по ширине `W`), зафиксирован `key_padding_mask` (`bool [N, T]`, `True=pad`, `[N, 1, 1, T]`, `-1e4` совместимо с FP16 и FP32, чистая bool-защита `And`/`Not` без неподдерживаемого ORT `Where(bool)`), добавлена нарезка сверхшироких боксов `split_wide_text_box_by_ink`, NumPy-хелпер `extract_bucketed_rois_numpy` (`half_pixel`, `sampling_ratio=0`) и канонический ONNX-экспорт `mode="roi"` с входами `(roi, key_padding_mask)` и динамическими `num_boxes, w_roi, seq_len`.
- **Проверка:** `pytest tests/test_models.py tests/test_export.py tests/test_quantize.py tests/test_e2e_pipeline.py` (паритет PyTorch vs ORT FP32 и FP16 `< 1e-4` на `W_roi ∈ {48, 96, 192}`, точное совпадение NumPy и PyTorch RoIAlign `< 1e-4`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-16 — `boxes.to(dtype=f4.dtype)` ломает точность координат в `BF16` и `FP16`; `RoIAlign` требует единый dtype `T1`
- **Где найдено:** `src/dieza_unet_v7/models/heads.py`, `src/dieza_unet_v7/export/quantize.py`
- **Суть проблемы:** Приведение `boxes` к `BF16`/`FP16` квантовало координаты на `4–32 px`, а смешивание типов падало в `roi_align`.
- **Как решено:** В `DiezaUNetV7TextHead._roi_align_fp32` вызов `roi_align(f4.float(), boxes.float(), ...)` обёрнут в `torch.amp.autocast(enabled=False)`; при конвертации ONNX в FP16 (`convert_onnx_to_fp16`) добавлен `op_block_list=["RoiAlign"]`.
- **Проверка:** `pytest tests/test_models.py tests/test_quantize.py::test_convert_onnx_to_fp16_keep_io_types_on_tiny_v7`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-17 — Нет лимита `max_text_rois_per_batch = 256` и вставка `"<unk>"` в обоих CTC-декодерах
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py`, `src/dieza_unet_v7/training/losses.py`, `src/dieza_unet_v7/training/trainer.py`
- **Суть проблемы:** Сотни боксов на хоровой странице могли вызывать пики VRAM, а `"<unk>"` (5 символов) искажал `CER`/`WER`.
- **Как решено:** В `trainer.py` введён квотированный лимит `max_text_rois_per_batch = 256` (до `50%` под приоритетные слоги с диакритикой/ЦС/динамикой, остальное случайно; на валидации — чанками по `256`); в `ctc_greedy_decode` и `decode_text_ctc` токен `<unk>` декодируется как 1-символьный `'\ufffd'`.
- **Проверка:** `pytest tests/test_training.py tests/test_data.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-18 — Нет `--init-from`, рассогласована ширина/глубина фаз, молчаливый `--resume`, нет сброса EMA и `v7_5_multilabel_large`
- **Где найдено:** `scripts/train.py`, `src/dieza_unet_v7/launch.py`, `src/dieza_unet_v7/training/trainer.py`, `configs/v7_*.yaml`
- **Суть проблемы:** Не было переноса весов `24 → 32` между фазами, `--resume` молча игнорировал отсутствующий файл, ветки `Base`/`Large` не сходились по `bottleneck_attention_layers`, отсутствовал `v7_5_multilabel_large`.
- **Как решено:** Добавлены `DiezaTrainer.load_pretrained_weights(prefer_ema=True)` (срез `24 → 32`, prior bias `-4.6` для `24..31` и `geom_head[0:2]`, сброс `ema.num_updates = 0`, `start_epoch = 0`), `--init-from` во всех точках входа (`train.py`, `launch.py`, `train_local.py`, `vertex_entry.py`), fail-fast `FileNotFoundError` на `--resume`/`--init-from`, конфиг `configs/v7_5_multilabel_large.yaml` + пресет в `launch.py`, а в `v7_5_multilabel_base.yaml` выровнен `bottleneck_attention_layers: 2`.
- **Проверка:** `pytest tests/test_training.py::test_pretrained_transfer_xpu_precision_and_extra_metrics tests/test_launch.py tests/test_models.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-19 — Прямая запись чекпоинтов в `/gcs/...` (FUSE), невыполнимый 30s Spot grace на `*BEST*` Large и отсутствие `SIGTERM`
- **Где найдено:** `scripts/vertex_entry.py`, `scripts/train.py`, `scripts/train_local.py`, `src/dieza_unet_v7/training/trainer.py`, `src/dieza_unet_v7/launch.py`
- **Суть проблемы:** Прямая запись в FUSE и двойная заливка `last.pt + best.pt` не укладывались в 30s Spot grace, не было обработки `SIGTERM`, а экспорты не стримились через `stream_command`.
- **Как решено:** `vertex_entry.py` работает на локальном SSD (`/tmp/dieza/run`), `trainer.py` копирует `best.pt` через `shutil.copy2` и поддерживает `mid_epoch_ckpt_every` + `request_stop()`; добавлен `GCSCheckpointSyncer` (асинхронная атомарная заливка `last.pt` + серверный `bucket.copy_blob` для `best.pt` + `flush(timeout_sec=25.0)`); перехват `SIGTERM`/`SIGINT` добавлен в `train.py` и `launch.py:stream_command`; вызовы `export_model.py` в `train_local.py` и `vertex_entry.py` переведены на `stream_command` со стейджингом на SSD.
- **Проверка:** `pytest tests/test_launch.py::test_gcs_checkpoint_syncer_async_and_server_side_best_copy`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-20 — Неучтённые баги и неподключённая инфраструктура Фазы 4 в `self_train.py`, `pseudo_label.py`, `train.py`
- **Где найдено:** `src/dieza_unet_v7/training/self_train.py`, `scripts/pseudo_label.py`, `scripts/import_cvat.py`, `scripts/train.py`
- **Суть проблемы:** `extract_candidate_text_boxes` искал single-label `== 22`, `pseudo_label.py` терял `valid_mask.png`, не рескейлил PDF к `TARGET_INTERLINE`, писал шарды до исключения `cvat_top_k`; `self_train.py` хардкодил 6-ch `geom` и не гейтил `GeometryHeadLoss` по `has_geom_gt`; отсутствовал `scripts/import_cvat.py` и `--real-train-dir`.
- **Как решено:** `extract_candidate_text_boxes` читает бит 22 (+ 31) прямо из `mask_u32`; `pseudo_label.py` автооценивает и рескейлит сканы к `TARGET_INTERLINE = 20.0`, использует `--tile-size 1024`, сохраняет `valid_mask.png` и `has_geom_gt=False`, фильтрует `cvat_top_k` до записи шардов; `self_train.py` сохраняет lossless multi-label `masks_u32/*.u32.zlib` в CVAT-пакет и передаёт отдельный `confidence_weight` + 8-ch `geom` + 2-ch `geom_mask` + `has_geom_gt`; `GeometryHeadLoss` полностью обнуляется при `has_geom_gt=False`; создан `scripts/import_cvat.py` и подключён `--real-train-dir` (`MixedSyntheticRealDataset` + `set_epoch`) в `train.py`.
- **Проверка:** `pytest tests/test_self_train.py tests/test_training.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-21 — `quantize.py` использует `quantize_dynamic` без гейта, `nodes_to_exclude` ссылается на несуществующие имена узлов, нет `--calib-dir`
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py`, `scripts/export_model.py`, `scripts/train.py`, `scripts/train_local.py`, `scripts/vertex_entry.py`
- **Суть проблемы:** Использовалась медленная `quantize_dynamic` с `"passed": True`, имена узлов не совпадали с ONNX-графом, не было `--calib-dir`, паритет/бенчмарк шли на `64²–128²`, а `train.py` делил `out_h/out_w` между `logits` и `f4`.
- **Как решено:** Реализованы `collect_sensitive_nodes`, `ShardCalibrationDataReader` и `quantize_onnx_int8_static` (`QuantFormat.QDQ`, `per_channel=True`, `op_types_to_quantize=("Conv",)` + автогейт по качеству и скорости vs FP32); добавлен `--calib-dir` и `--int8-mode` во все обёртки экспорта; дефолтный `--benchmark-size` берётся из `data.tile_size` (`768`/`1024`); исправлены `dynamic_axes` (`h4`/`w4`) для `f4` в `train.py`.
- **Проверка:** `pytest tests/test_quantize.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-22 — `TiledOnnxSegmenter` сшивает только `logits` и схлопывает multi-label через `argmax`
- **Где найдено:** `src/dieza_unet_v7/export/baseline_eval.py`
- **Суть проблемы:** `TiledOnnxSegmenter` не сохранял multi-label битовую маску и не сшивал `geom` и `F_4`.
- **Как решено:** В `TiledOnnxSegmenter.predict_page` добавлена lossless битовая маска `mask_u32` в режиме `sigmoid` (без `argmax`) и сшивка выходов `geom` (`float32`, `1×`) и `f4` (`float16`, `stride=4`) тем же 2D-окном Ханна.
- **Проверка:** `pytest tests/test_export.py::test_tiled_onnx_segmenter_synthetic_and_overlay`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-24 — 26 закрытых романсов OpenScore Lieder отсутствуют в блоклисте `pdmx_filter.py` + неполный Union-Find
- **Где найдено:** `src/dieza_unet_v7/data/pdmx_filter.py`, `configs/holdout_closed.json`
- **Суть проблемы:** 26 ID OpenScore Lieder (`4945676`…`6772888`) не были заблокированы, а Union-Find брал только один из `song_id`/`best_arrangement` без `artist_name`.
- **Как решено:** Создан `configs/holdout_closed.json` со всеми 26 ID, добавлены `OPENSCORE_LIEDER_HOLDOUT_IDS` и `load_holdout_spec` в `pdmx_filter.py`, Union-Find объединяет компоненты по обоим `song_id` + `best_arrangement`, а также `composer_name` и `artist_name`.
- **Проверка:** `pytest tests/test_data.py::test_pdmx_openscore_lieder_holdout_and_union_find_keys`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-25 — Неполные метрики валидации и отсутствие canary на реальных сканах с 1-го этапа
- **Где найдено:** `src/dieza_unet_v7/training/metrics.py`, `src/dieza_unet_v7/training/trainer.py`, `scripts/train.py`, `src/dieza_unet_v7/launch.py`
- **Суть проблемы:** В валидации не было canary на реальных сканах, замера покрытия систем в тайле, метрик Head 2 (F1 пары концов, MAE px, stem IoU) и раздельного full-page predicted-box CER.
- **Как решено:** Добавлены `evaluate_geometry_predictions`, `evaluate_predicted_box_ocr` и `measure_system_tile_coverage` в `metrics.py`; в `DiezaTrainer` интегрированы `val_loss_{omr,geom,text}`, метрики Head 2 в `history.jsonl` и периодический `canary_callback` через `--holdout-scans-dir`.
- **Проверка:** `pytest tests/test_training.py::test_pretrained_transfer_xpu_precision_and_extra_metrics`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-26 — В Docker-образе Vertex AI нет `google-cloud-storage` SDK и `gcloud` CLI
- **Где найдено:** `docker/vertex/Dockerfile`, `pyproject.toml`
- **Суть проблемы:** В контейнере Vertex AI отсутствовал клиент GCS для асинхронной выгрузки чекпоинтов (`U-19`).
- **Как решено:** В `pyproject.toml` добавлен optional-dependency `vertex = ["google-cloud-storage>=2.16"]`; `docker/vertex/Dockerfile` устанавливает `.[train,data,vertex]` и проверяет импорт `google.cloud.storage` на этапе сборки образа.
- **Проверка:** Проверка конфигурации `pyproject.toml`, `docker/vertex/Dockerfile` и юнит-тест `GCSCheckpointSyncer` (`tests/test_launch.py`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-27 — Смешанные `<words>+<dynamics>` сливаются в `<g class="dynam"><text>` с PUA-глифом Leipzig + динамика в `CHORAL_REMARKS`
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py`, `src/dieza_unet_v7/data/xml_cyrillic.py`
- **Суть проблемы:** Verovio склеивал `<words>Più mosso</words>+<dynamics><mf/></dynamics>` в один `<text>` с `\ue52d`, из-за чего падал `validate_choral_text`, кегль становился `720`, а CSS `!important` перебивал шрифт `Leipzig`; в `CHORAL_REMARKS` лежали `"mf"/"pp"/"ff"`.
- **Как решено:** В `svg_renderer.py` разделены SMuFL-`tspan` (`U+E520..U+E53D`) и текстовые `tspan`, исключён SMuFL-кегль, CSS-инъекция не затрагивает элементы с `font-family="Leipzig"/"Bravura"`; в `xml_cyrillic.py` удалены `"mf"/"pp"/"ff"` из `CHORAL_REMARKS` и запрещена инъекция ремарок в `<direction>` с `<dynamics>`.
- **Проверка:** `pytest tests/test_svg_renderer.py::test_pdmx_gate_fonts_smufl_mixed_dynamics_and_diacritics tests/test_data.py`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-29 — `GRN` переполняется в `FP16` при `|x| >= 256`
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py`
- **Суть проблемы:** В `GRN.forward` `x.pow(2)` в `FP16` давал `inf`/`NaN` при `|x| >= 256`.
- **Как решено:** Вычисление RMS-нормы переведено в `float32` (`x_f = x.float()`) с возвратом результата в `x.dtype`.
- **Проверка:** `pytest tests/test_models.py::test_blocks_layernorm2d_grn_fp16_and_geom_prior_bias` (проверено на `x = 300.0` в `FP16`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-30 — Catastrophic cancellation в `FocalTverskyLoss` (`FP32` относительная ошибка до `3.19%`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`
- **Суть проблемы:** Вычитание `sum(p) - tp` / `sum(y) - tp` на фоне 91% BG теряло до `3.19%` относительной точности в `FP32`.
- **Как решено:** В Sigmoid `FocalTverskyLoss` `fp` и `fn` считаются напрямую по `(1.0 - targets_oh)` и `targets_oh`; в Softmax аккумулирование выполняется в `float64`.
- **Проверка:** `pytest tests/test_training.py::test_focal_tversky_softmax_and_overlap_weight tests/test_training.py::test_focal_tversky_sigmoid_multilabel_and_amp_stability`.
- **Статус:** `ИСПРАВЛЕНО`

#### U-31 — Противоречие по Intel `XPU` AMP (`trainer.py` возвращает `FP32` вместо `BF16`)
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py`
- **Суть проблемы:** `_resolve_precision` при `device.type != "cuda"` безусловно возвращал `FP32`, вопреки плану и `launch.py`.
- **Как решено:** В `_resolve_precision` и `torch.amp.autocast` поддержан `device.type == "xpu"` с `BF16` AMP.
- **Проверка:** `pytest tests/test_training.py::test_pretrained_transfer_xpu_precision_and_extra_metrics`.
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
