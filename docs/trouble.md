# trouble.md — реестр найденных и устранённых проблем (`dieza-unet-v7+`)

**Единственный реестр дефектов, архитектурных блокеров и инженерных рисков репозитория `MasterErik/dieza-unet`.**  
План развития модели: [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md). Мониторинг: [MONITORING.md](MONITORING.md). Проблемы прод-движка `dieza-omr` (`T-1`…`T-23`, `P0`–`P2`) ведутся отдельно в `C:\go\dieza-omr\docs\trouble.md`.

### Правила ведения
- Префикс ID: **`U-NN`** (открытые/рабочие пункты) и **`U-FNN`** (исторические уже устранённые дефекты из коммитов до создания реестра; при закрытии новых пунктов `U-NN` сохраняет свой ID, меняет статус на `ИСПРАВЛЕНО` и переносится в раздел «Устранённые проблемы»).
- Для каждого пункта фиксируются: **где найдено**, **суть проблемы**, **как решаем / как решено**, **блокирует фазу**, **статус** (`ОТКРЫТО` / `ЧАСТИЧНО` / `ИСПРАВЛЕНО`).
- При закрытии пункта обязательно указывать коммит (или ветку до коммита) и способ проверки (pytest / ruff / живой замер / ONNX-паритет).

---

## Сводка (состояние на 2026-12-30, по итогам read-only аудита HEAD `82ab433`)

> Базовый фикс-коммит `82ab433` закрыл `10` пунктов аудита полностью, но перекрёстный аудит + живые micro-probe выявили **`11 HIGH`**, **`12 MEDIUM`** и **`6` групп `LOW`** (включая 2 регрессии и остатки в 19 пунктах). Статусы этих 19 пунктов снижены до `ЧАСТИЧНО` до отдельного fix-pass.

| Группа | Открыто | Частично | Исправлено | Всего |
|---|---:|---:|---:|---:|
| Данные, SVG и PDMX | 1 | 6 | 5 | 12 |
| Архитектура и лоссы | 0 | 4 | 4 | 8 |
| Head 2 (Геометрия лиг и штилей) | 0 | 0 | 3 | 3 |
| Head 3 (Встроенный OCR) | 0 | 2 | 1 | 3 |
| Обучение, инфраструктура и Фаза 4 | 1 | 5 | 3 | 9 |
| Экспорт, квантизация и сшивка тайлов | 0 | 2 | 0 | 2 |
| Интеграция Go (`dieza-omr`) | 1 | 0 | 0 | 1 |
| **Итого** | **3** | **19** | **16** | **38** |

### Сводка по ID

Маркеры: `[ ]` ОТКРЫТО, `[~]` ЧАСТИЧНО, `[x]` ИСПРАВЛЕНО.

**Открытые (3):**
- [ ] **U-28** *(HIGH / PDMX)* — Включение `header/footer: auto` создаёт неразмеченные `pgHead`-чернила и логотип `footer.svg` при `adjustPageHeight=False` (намеренно держится `header="none", footer="none"` до реализации парсера `pgHead`/`pgFoot`)
- [ ] **U-23** *(Go Фаза 1b)* — В `dieza-omr/go/internal/ml/segment.go:259` `if c < 1 { c = 1 }` и пустые тайлы `+= 1` без окна сломают 2D-окно Ханна (отдельный PR в соседнем репозитории `dieza-omr` по подтверждению пользователя)
- [ ] **U-32** *(LOW / Lint)* — `ruff` `RUF046` в `src/dieza_unet_v7/training/metrics.py:646` (перенесено из `check-plan`): лишний `int(...)` вокруг `round(...)`

**Частично устранённые — остатки аудита `82ab433` (19):**
- [~] **U-01** *(PDMX / v7.0, M1/L4)* — Шрифты и `font_dirs` добавлены, но `fail_on_empty_text` обходится `<use>`-глифами `Dynamic`; `assets/fonts` не упакованы для non-editable установок
- [~] **U-02** *(PDMX / v7.5, **H5**)* — `svgAdditionalAttribute` добавлен, но продолжения `spanning`-лиг на Page 1 получают `start_valid=True` (`242–685 px`, `if ref_id:` раньше `if is_spanning:`)
- [~] **U-04** *(v7.5 / v8.0, **H1 регрессия**/L2)* — `BG=1` и `*_xy` исправлены, но `valid_mask` (`confidence_weight`) не варпится в `ScanAugmentor` (`5/6` утечек); тест стартует с `0`
- [~] **U-06** *(PDMX / v7.0, **H7**/M3/L4)* — `--no-resume` + `completed_scores.jsonl` + `--config` добавлены, но resume неатомарен (нет `.tmp`+`fsync`+`os.replace`, `ok: True` до сброса хвоста, `ok: False` пропускаются, `row_idx` в ключе); `_page_cache` не потокобезопасен
- [~] **U-08** *(v7.0, **H3**)* — `StripConvNeXtBlock.norm` переведён на `LayerNorm2d`, но `LayerNorm2d` молча зануляет признаки в `FP16` при `|x - mean| >= 256`
- [~] **U-09** *(v7.0 / v7.5 / v8.0, **H4**/M5)* — Сохраняющий штрихи DS и раздельный пулинг добавлены, но смешанные `[B,H,W]`/`[B,1,H,W]` веса бродкастятся в `[B,B,H,W]`, а `1/8` (`avg >= 0.25`) стирает `1 px` `Staff`/`Dot`/`Slur`
- [~] **U-15** *(v7.8, **H3**/M4/M8/L3)* — Width-bucketed `RoIAlign` и `mode="roi"` ONNX добавлены, но `LayerNorm2d` обнуляется в `FP16`, halo `[64:72]` протекает из right-pad, `_roi_align_single_numpy` расходится на вырожденных/инвертированных боксах, `pos_embed` ограничен `256`
- [~] **U-17** *(v7.8, M9/L3)* — Квота `256` и `'\ufffd'` добавлены, но `_prepare_train_text_batch` при tensor-only `text_targets` режет только `boxes`; OOV `9999` даёт `'\ufffd'` vs `""`
- [~] **U-18** *(v7.5, L1)* — `--init-from`, `v7_5_multilabel_large.yaml` и fail-fast `--resume` добавлены; `load_pretrained_weights` расширяет 1D `.bias` при пропуске `.weight` (`0.0121%` вместо `0.0006%`), нет prior-shift `[0:24]` `softmax→sigmoid`
- [~] **U-19** *(v7.0 Vertex, **H8**/M10/L1)* — SSD + `GCSCheckpointSyncer` добавлены, но гонка на общих `*.upload_stage` теряет эпохи; в `vertex_entry.py` нет прямых обработчиков `SIGTERM`/`SIGINT`, exit `143` бросает `RuntimeError`, нет timeout у `upload_from_filename`
- [~] **U-20** *(v8.0, **H1 регрессия**/**H11**/M12)* — Фаза 4 подключена, но `valid_mask` не варпится, `import_cvat.py` либо игнорирует PNG-правки, либо затирает multi-label перекрытия, а `run_pseudo_labeling()` держит `~17.5 ГБ` на 200 сканов в RAM
- [~] **U-21** *(v7.0 релиз, **H10**/M11)* — Статический `INT8 QDQ` и `--calib-dir` добавлены, но гейт выродился в `isfinite()` (нет `mIoU_rare > 0.5%`, `passed=False` игнорируется с exit `0`), а `collect_sensitive_nodes()` оставляет финальный `Conv` выхода `f4` квантизованным
- [~] **U-22** *(v7.5 / v7.8, **H9**)* — `TiledOnnxSegmenter` сшивает `mask_u32`/`geom`/`f4`, но blank-tile fast-path даёт `geom=0.0` (`sigmoid=0.50`) и забывает обновить `acc_f4_weight` в `deferred_blank_jobs`
- [~] **U-24** *(PDMX / v7.0, M2/L4)* — `configs/holdout_closed.json` добавлен, но `best_path` отсутствует в `blocklist_path_cols` (**`26/26` ID Lieder проходят!**), `pd.NA` сливается в `"<NA>"`, `(scol, song_key)` не объединяет `song_id` с `best_arrangement`
- [~] **U-25** *(v7.0 / v7.5 / v7.8, M7/L3)* — Метрики и canary добавлены, но `evaluate_geometry_predictions` не исключает `pred_peaks` на замаскированных GT (`F1=0.6667`), F1 усредняется невзвешенно по батчам, `evaluate_predicted_box_ocr` нигде не вызывается
- [~] **U-27** *(HIGH / PDMX, **H6**)* — Разделение `<words>+<dynamics>` добавлено, но bbox `mf` сжимается до `3×5 px` (`Leipzig`) / `12×20 px` (`Bravura`), а проза `Più mosso` попадает в `Dynamic (27)`
- [~] **U-29** *(MEDIUM / v7.0, **H2**)* — В `GRN.forward` добавлен `float32` upcast только для RMS, но `x * nx` всё ещё переполняется в `FP16` (`inf` при `|x|=1000`), а `convert_onnx_to_fp16` сносит `/grn/Cast` в `FLOAT16`
- [~] **U-30** *(MEDIUM / v7.5, M6)* — Прямой Sigmoid `fp`/`fn` добавлен, но 3D softmax откатывается на `fp32` вычитание на MPS (`2.95e-3`) и аллоцирует `0.84–1.69 GiB` `float64` на CPU/CUDA
- [~] **U-31** *(MEDIUM / v7.0, L1)* — Intel `XPU` `BF16` добавлен в `trainer.py`, но отсутствует проверка `torch.xpu.is_bf16_supported()`

**Устранённые полностью (16: 10 из аудита `82ab433` + 6 исторических `U-F01`…`U-F06`):**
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

### Обучение и валидация

#### U-32 — `ruff` `RUF046` в `src/dieza_unet_v7/training/metrics.py:646` после переноса `check-plan`
- **Где найдено:** `src/dieza_unet_v7/training/metrics.py:646` (`GeometryAccumulator.update`)
- **Суть проблемы:** `mask_sum = int(round(float(...)))` вызывает `RUF046: Value being cast to 'int' is already an integer` (`round(float)` в Python 3 уже возвращает `int`).
- **Как решаем:** Убрать внешний вызов `int(...)`, оставив `mask_sum = round(...)`.
- **Блокирует фазу:** нет (гигиена CI / `ruff check`)
- **Статус:** `ОТКРЫТО`

---

## Частично устранённые проблемы (остатки аудита `82ab433`)

> Приоритет перед полной сборкой PDMX (`25–30k` стр.): **`U-02` (`H5`)**, **`U-27` (`H6`)**, **`U-06` (`H7`)**, **`U-24` (`M2`)**, **`U-01` (`M1`)**.  
> Приоритет перед FP16 / ONNX / Vertex / Фазой 4: **`U-04`/`U-20` (`H1`)**, **`U-29` (`H2`)**, **`U-08`/`U-15` (`H3`)**, **`U-09` (`H4`)**, **`U-19` (`H8`)**, **`U-22` (`H9`)**, **`U-21` (`H10`)**, **`U-20` (`H11`)**.

#### U-01 — Вендоренные `.ttf`-шрифты и `font_dirs` (остатки `M1`, `L4`)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:1500-1515`, `pyproject.toml`, `assets/fonts/`
- **Что уже сделано (`82ab433`):** Вендорены открытые `.ttf`/`.otf` (`Tinos`, `PT Serif`, `DejaVu Serif`, `Charis SIL`, `Leipzig.ttf`, `Bravura.otf` + лицензии), добавлены `COPY assets ./assets` и `resolve_font_dirs()` в `docker/vertex/Dockerfile`.
- **Осталось (аудит `82ab433`):**
  - **`M1` (`MEDIUM`):** `fail_on_empty_text` обходится для `<text>` в `Dynamic`/`BarNumber` при наличии `<g class="dynam"><use>` (`Dynamic px: 100, Text/BarNumber px: 0` без `RuntimeError`). Проверять каждый класс из `visible_text_cids` отдельно от `<use>`.
  - **`L4` (`LOW`):** `pyproject.toml` не пакует `assets/fonts` для non-editable установок.
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ЧАСТИЧНО`

#### U-02 — Привязка `spanning`-лиг на Page 1 (остаток **`H5`**)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:1557-1583`
- **Что уже сделано (`82ab433`):** Передаются `svgAdditionalAttribute` (`slur@startid`, `slur@endid`, `tie@startid`, `tie@endid`, `staff@n`), `grandparent_t` в `_extract_stem_direction`, пропуск `<rect>` в `<g class="reh">`.
- **Осталось (аудит `82ab433`):**
  - **`H5` (`HIGH`, блокер PDMX):** в `_resolve_endpoint` проверка `if ref_id:` возвращает `(hit, True)` **до** `if is_spanning:` (`L1576`). На 2-страничном SVG Page 1 три `spanning`-арки с `data-startid="#h9y4ao4"` получили `start_valid=True` при дистанциях `241.6 / 453.8 / 684.6 px`.
  - **Фикс:** проверять `is_spanning` и локальную дистанцию `endpoint → notehead` (в единицах `interline`) до доверия `ref_id`; добавить регрессионный тест multi-system Page 1.
- **Блокирует фазу:** `PDMX-сборка`, `v7.5`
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

#### U-08 — `LayerNorm2d` молча зануляет признаки в `FP16` (остаток **`H3`**)
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py:19-23`
- **Что уже сделано (`82ab433`):** `StripConvNeXtBlock.norm` переведён на `LayerNorm2d(dim)` (без `StripConvNeXtBlock.fuse()`).
- **Осталось (аудит `82ab433`):**
  - **`H3` (`HIGH`):** `(x - mean).pow(2)` считается в `x.dtype` без upcast. Проба `LayerNorm2d(4).half()` на `[256, -256, 256, -256]` даёт `[0.0, 0.0, 0.0, 0.0]` (`var=inf` → тихое обнуление во всех `StripConvNeXtBlock` и 4 слоях `conv_encoder` `TextHead`).
  - **Фикс:** вычислять `mean`, `var`, `x_norm` в `float32` с возвратом к `x.dtype` и удерживать подграф в FP32 при FP16-конвертации ONNX.
- **Блокирует фазу:** `v7.0` (FP16-инференс), `v7.8`
- **Статус:** `ЧАСТИЧНО`

#### U-09 — Несовпадение `ndim` весов и стирание `1 px` штрихов на `1/8` в Deep Supervision (**`H4`**, `M5`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py:536-537, 549-550, 565-588, 624-628`
- **Что уже сделано (`82ab433`):** `_downsample_targets_for_ds` (one-hot + `max_pool` для 3D softmax; FG `max_pool` + `bg = 1 - max(fg)` для 4D sigmoid) и раздельный консервативный пулинг `confidence_weight`/`overlap_weight`.
- **Осталось (аудит `82ab433`):**
  - **`H4` (`HIGH`):** смешанные `[B, H, W]` и `[B, 1, H, W]` `overlap_weight`/`confidence_weight` бродкастятся в `[B, B, H, W]` → `ValueError` при `B >= 2` (и тихий `[1,1,H,W]` при `B=1`). Нормализовать оба веса к одному `ndim` перед перемножением в обоих местах.
  - **`M5` (`MEDIUM`):** порог `adaptive_avg_pool2d >= 0.25` на `1/8` стирает `1 px` `Staff`/`Dot`/`Slur` и граничные `2 px` линии стана (`dot_kept=0`, `slur_px=0`). Ограничить `>= 0.25` классом `Staff (1)` или задокументировать.
- **Блокирует фазу:** `v7.0`, `v7.5`, `v8.0`
- **Статус:** `ЧАСТИЧНО`

#### U-15 — Head 3: `LayerNorm2d` FP16 (**`H3`**), right-pad halo (`M4`), вырожденные боксы (`M8`), `pos_embed` (`L3`)
- **Где найдено:** `src/dieza_unet_v7/models/heads.py:235-248, 424-447`, `src/dieza_unet_v7/export/onnx_export.py:302-307`, `scripts/train.py:544-630`, `tests/test_models.py:322`
- **Что уже сделано (`82ab433`):** Width-bucketed `RoIAlign` (`48/96/192/384`), `bool key_padding_mask` (`-1e4`, `And`/`Not`), внешний `RoIAlign` (`half_pixel`, `sampling_ratio=0`), ONNX `mode="roi"` с динамическими `N, W_roi, T`.
- **Осталось (аудит `82ab433`):**
  - **`H3` (`HIGH`):** `LayerNorm2d` в `conv_encoder` зануляется в `FP16` при `|x - mean| >= 256` (см. `U-08`).
  - **`M4` (`MEDIUM`):** горизонтальное поле рецепции `conv_encoder` `[4t-11, 4t+11]` при `w_valid=64` читает `[64:72]` из right-pad — произвольный паддинг меняет `t=14..15` (`1.16/1.30`) и через attention все токены (`0.0598/0.9521`). Тест `test_models.py:322` маскирует это проверкой `x >= 76`. Зафиксировать `replicate-pad` в контракте/метаданных ONNX или маскировать halo перед `LayerNorm2d`.
  - **`M8` (`MEDIUM`):** `_roi_align_single_numpy` расходится с `torchvision` на вырожденных (`x1=x2=10`: `3.236`) и инвертированных (`x1=40, x2=10`: `2.456`) боксах. Клампить `max(roi_end - roi_start, 0.0)`.
  - **`L3` (`LOW`):** `pos_embed` ограничен `max_pos_len=256` (`W_roi <= 1024`; при `1088` ORT падает `BroadcastIterator 256 by 272`); fallback экспорта `train.py:544-630` держит старую сигнатуру `(f4, boxes)`; `tests/test_export.py::test_export_text_onnx_and_parity` печатает `TracerWarning` (`if not condition:`).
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

#### U-20 — Фаза 4: потеря multi-label в `import_cvat.py`, RAM в `pseudo_label.py`, не-варп `valid_mask` (**`H1`**, **`H11`**, `M12`)
- **Где найдено:** `scripts/import_cvat.py:72-84`, `scripts/pseudo_label.py:219-282`, `src/dieza_unet_v7/data/dataset.py:529-563`
- **Что уже сделано (`82ab433`):** Бит 22 в `extract_candidate_text_boxes`, рескейл к `TARGET_INTERLINE`, `tile_size=1024`, `valid_mask.png`, `has_geom_gt=False`, фильтрация `cvat_top_k` до записи шардов, `--real-train-dir`.
- **Осталось (аудит `82ab433`):**
  - **`H1` (`HIGH`, регрессия):** `valid_mask` (`confidence_weight`) не варпится в `ScanAugmentor` (см. `U-04`).
  - **`H11` (`HIGH`):** `import_cvat.py` при `prefer_indexed_edits=False` (дефолт) всегда читает неправленный `masks_u32/*.u32.zlib`, а при `--prefer-indexed-edits` single-label PNG затирает перекрытые биты (`22|31` → `bit22=False, bit31=True`). Нужен diff-merge поверх `masks_u32` (или per-layer бинарные маски).
  - **`M12` (`MEDIUM`):** `run_pseudo_labeling()` держит все несжатые массивы в RAM (`~87.5 МБ/стр.` → `~17.5 ГБ` на 200 сканов). Нужен 2-проходный стрим через диск.
- **Блокирует фазу:** `v8.0`
- **Статус:** `ЧАСТИЧНО`

#### U-21 — Гейт `INT8 static QDQ` выродился в `isfinite()` и не защищает финальный `Conv` выхода `f4` (**`H10`**, `M11`)
- **Где найдено:** `scripts/export_model.py:272-291, 362-368`, `src/dieza_unet_v7/export/quantize.py:308, 331-367, 540-563`
- **Что уже сделано (`82ab433`):** Реализованы `collect_sensitive_nodes`, `ShardCalibrationDataReader`, `quantize_onnx_int8_static` (`QuantFormat.QDQ`, `per_channel=True`, `op_types_to_quantize=("Conv",)`), `--calib-dir`, боевой `--benchmark-size`, `h4`/`w4` в `dynamic_axes`.
- **Осталось (аудит `82ab433`):**
  - **`H10` (`HIGH`):** `max_abs_diff_tol` не передаётся (остаётся `np.isfinite`), проверки `mIoU_rare > 0.5%` нет, при `benchmark=False` `speed_ok=True`, при `passed=False` `.onnx` сохраняется с exit `0`, без `--calib-dir` тихий fallback на dynamic (`text_int8` всегда dynamic), `convert_onnx_to_fp16` хардкодит `"passed": True`.
  - **`M11` (`MEDIUM`):** `collect_sensitive_nodes()` обходит только `Cast/Identity/Reshape/Transpose` и останавливается на `coord_att/Mul_1`, оставляя финальный `Conv` выхода `f4` (`up_f4/fuse_conv2/fused_conv/Conv`) квантизованным.
- **Блокирует фазу:** `v7.0` (релиз INT8)
- **Статус:** `ЧАСТИЧНО`

#### U-22 — `TiledOnnxSegmenter` blank-tile fast-path ломает `geom` и `acc_f4_weight` (остаток **`H9`**)
- **Где найдено:** `src/dieza_unet_v7/export/baseline_eval.py:322-355, 389-396, 417-436`
- **Что уже сделано (`82ab433`):** Lossless `mask_u32` без `argmax` и сшивка `geom` (`1×`) и `f4` (`FP16`, `stride=4`) окном Ханна.
- **Осталось (аудит `82ab433`):**
  - **`H9` (`HIGH`):** на пустом тайле `acc_weight`/`acc_f4_weight` растут, а в `acc_geom`/`acc_f4` добавляется `0.0` → `geom[0,32,10]=0.0` (`sigmoid=0.50`) и `geom[6,32,10]=0.0` (`sigmoid=0.50`). На полностью пустой странице ключи `geom`/`f4` пропадают, а в ветке `deferred_blank_jobs` забыто обновление `acc_f4_weight`.
  - **Фикс:** прибавлять `-10.0 * win` в логит-каналы `geom[0,1,6,7]` (и `0.0` в `dx/dy [2..5]`) либо выключать `skip_blank_tiles` при `geom`/`f4`; обновить `acc_f4_weight` в `deferred_blank_jobs`.
- **Блокирует фазу:** `v7.5`, `v7.8`
- **Статус:** `ЧАСТИЧНО`

#### U-24 — `best_path` отсутствует в `blocklist_path_cols` (**`26/26` OpenScore Lieder проходят!**) (`M2`, `L4`)
- **Где найдено:** `src/dieza_unet_v7/data/pdmx_filter.py:637-679`, `configs/holdout_closed.json`
- **Что уже сделано (`82ab433`):** Создан `configs/holdout_closed.json` со всеми 26 ID, добавлены `OPENSCORE_LIEDER_HOLDOUT_IDS` и `load_holdout_spec`.
- **Осталось (аудит `82ab433`):**
  - **`M2` (`MEDIUM`, блокер PDMX):** (1) `best_path` есть в `primary_song_cols`, но отсутствует в `blocklist_path_cols` → **`26/26` ID проходят незаблокированными**; (2) нет `pd.isna(song_val)` → `pd.NA` (`Int64`) становится строкой `"<NA>"` и сливает все строки без ID в одну test-компоненту; (3) `typed_key = (scol, song_key)` не объединяет `song_id` с `best_arrangement` и `12345` с `12345.0`.
  - **`L4` (`LOW`):** `C:\go\dieza-omr\testsets\closed.json` отсутствует локально — внешнюю идентичность 26 ID сверить не удалось.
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

#### U-27 — Смешанные `<words>+<dynamics>` сжимают bbox `mf` до `3×5 px` и красят прозу в `Dynamic (27)` (остаток **`H6`**)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:985-1035, 1388-1532`
- **Что уже сделано (`82ab433`):** Разделение SMuFL `tspan` (`U+E520..U+E53D`) и текстовых `tspan`, сужен CSS, удалены `"mf"/"pp"/"ff"` из `CHORAL_REMARKS`.
- **Осталось (аудит `82ab433`):**
  - **`H6` (`HIGH`, блокер PDMX):** `_estimate_text_width_vb` сдвигает `cursor_x` дальше SMuFL `mf` и берёт `fs_vb=405px` вместо `720px`; `_snap_bbox_to_mask` привязывает оба сегмента к общей маске `Dynamic`: на `Leipzig` `mf` → **`3×5 px`** (вместо `61×54`), `Più mosso` → `[262,199,508,255]`; на `Bravura` `mf` → `12×20 px` (вместо `67×48`). Проза `Più mosso` попадает в бит `27` (`2888–2998 px`).
  - **Фикс:** изолировать отдельные `<tspan>` при снапе, хранить SMuFL-кегль раздельно и относить не-SMuFL текст к классу `Text (22)`.
- **Блокирует фазу:** `PDMX-сборка`, `v7.8`
- **Статус:** `ЧАСТИЧНО`

#### U-29 — `GRN` переполняется в `FP16` на `x * nx` и теряет FP32-upcast в ONNX (остаток **`H2`**)
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py:208-262`, `src/dieza_unet_v7/models/blocks.py:39-46`
- **Что уже сделано (`82ab433`):** Добавлен `x_f = x.float()` для вычисления RMS-нормы в `GRN.forward`.
- **Осталось (аудит `82ab433`):**
  - **`H2` (`HIGH`):** (1) в PyTorch `x * nx` всё ещё считается в `x.dtype` (`GRN(128).half()` при `1` канале `=1000.0`, `gamma=1.0` даёт `finite: False, max: inf`); (2) `_safe_convert_float_to_float16` переписывает `/grn/Cast` в `FLOAT16 (10)` (в `op_block_list` только `RoiAlign`).
  - **Фикс:** считать `x_f * nx_f`, `gamma`, `beta` в `float32` до обратного каста и сохранять оригинальные `Cast(to=FLOAT)` / FP32-подграф `GRN` в `quantize.py`.
- **Блокирует фазу:** `v7.0` (FP16-инференс)
- **Статус:** `ЧАСТИЧНО`

#### U-30 — 3D softmax откатывается на `fp32` вычитание на MPS и аллоцирует `float64` (остаток `M6`)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py:180-205`
- **Что уже сделано (`82ab433`):** Прямой расчёт `fp`/`fn` в Sigmoid `FocalTverskyLoss`.
- **Осталось (аудит `82ab433`):**
  - **`M6` (`MEDIUM`):** 3D softmax откатывается на `float32` вычитание (`wp_sum - tp`/`wy - tp`) на Apple MPS (`max_rel_err_fn=2.95e-3` при `512²`), а `probs.to(float64)` на CPU/CUDA аллоцирует `0.84–1.69 GiB` при `B=8, 768²`. Считать `fp`/`fn` напрямую.
- **Блокирует фазу:** `v7.0` / `v7.5`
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
