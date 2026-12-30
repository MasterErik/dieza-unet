# trouble.md — реестр найденных и устранённых проблем (`dieza-unet-v7+`)

**Единственный реестр дефектов, архитектурных блокеров и инженерных рисков репозитория `MasterErik/dieza-unet`.**  
План развития модели: [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md). Проблемы прод-движка `dieza-omr` (`T-1`…`T-23`, `P0`–`P2`) ведутся отдельно в `C:\go\dieza-omr\docs\trouble.md`.

### Правила ведения
- Префикс ID: **`U-NN`** (открытые/рабочие пункты) и **`U-FNN`** (исторические уже устранённые дефекты из коммитов до создания реестра; при закрытии новых пунктов `U-NN` сохраняет свой ID, меняет статус на `ИСПРАВЛЕНО` и переносится в раздел «Устранённые проблемы»).
- Для каждого пункта фиксируются: **где найдено**, **суть проблемы**, **как решаем / как решено**, **блокирует фазу**, **статус** (`ОТКРЫТО` / `ЧАСТИЧНО` / `ИСПРАВЛЕНО`).
- При закрытии пункта обязательно указывать коммит и способ проверки (pytest / живой замер / ONNX-паритет).

---

## Сводка (состояние на 2026-12-30)

| Группа | Открыто | Частично | Исправлено | Всего |
|---|---:|---:|---:|---:|
| Данные, SVG и PDMX | 8 | 0 | 2 | 10 |
| Архитектура и лоссы | 4 | 0 | 2 | 6 |
| Head 2 (Геометрия лиг и штилей) | 3 | 0 | 0 | 3 |
| Head 3 (Встроенный OCR) | 3 | 0 | 0 | 3 |
| Обучение, инфраструктура и Фаза 4 | 4 | 0 | 2 | 6 |
| Экспорт, квантизация и сшивка тайлов | 2 | 0 | 0 | 2 |
| Интеграция Go (`dieza-omr`) | 1 | 0 | 0 | 1 |
| **Итого** | **25** | **0** | **6** | **31** |

### Сводка по ID

Маркеры: `[ ]` ОТКРЫТО, `[~]` ЧАСТИЧНО, `[x]` ИСПРАВЛЕНО.

**Открытые (по порядку зависимостей):**
- [ ] **U-01** *(PDMX / v7.0)* — Нет вендоренных `.ttf`-шрифтов и `font_dirs` в `resvg_py` / Vertex Dockerfile (`.woff2` из Verovio дают 0 чернил)
- [ ] **U-02** *(PDMX / v7.5)* — Verovio не выводит `data-startid`/`data-endid`/`data-staff` без `svgAdditionalAttribute`; лиги привязываются к ближайшей головке по всей странице
- [ ] **U-03** *(PDMX)* — В `verovio 6.5.0` встроено 2 SMuFL-шрифта (`Leipzig`, `Bravura`), а в конфигах заявлены 5
- [ ] **U-04** *(v7.0 / v7.5)* — `ScanAugmentor` обнуляет бит `0 (BG)` на белых полях после геометрических варпов (`fill=0`)
- [ ] **U-05** *(v7.0)* — Недетерминированная валидация (`_call_counter`), нет `'Text'` в `RARE_CROP_CLASSES`, тихий fallback `TarShardOMRDataset`
- [ ] **U-06** *(PDMX / v7.0)* — `prepare_pdmx.py --build-shards` не возобновляется и не читает `data.*` из `--config`; 1 кроп на распакованную страницу
- [ ] **U-07** *(PDMX / v7.8)* — Узкая оценка боксов под широкую кириллицу и заливка пустого прямоугольника в fallback `TextDiacritic`
- [ ] **U-08** *(v7.0)* — `StripConvNeXtBlock` использует `BatchNorm2d` вместо `LayerNorm2d`
- [ ] **U-09** *(v7.0 / v7.5)* — `mode="nearest"` в Deep Supervision стирает линии стана и точки «ё» (нужна аккуратная замена без порчи 3D ID в `v7.0` и `BG` в `v7.5+`)
- [ ] **U-10** *(v7.5 / v8.0)* — `BG (0)` участвует в усреднении Sigmoid Tversky (`do_bg=False` отсутствует); согласование `probs[0]` с `self_train.py`
- [ ] **U-11** *(v7.0)* — В `AxialAttentionBlock` отсутствует 1D relative positional bias (пока только CPE `3×3`)
- [ ] **U-12** *(v7.5)* — CenterNet-пики в `masks.py` строятся от нецелых `(cx, cy)` и выпадают из `gt >= 0.999`; разрыв `neg_loss.mean()` на ~6 порядков и стартовый bias
- [ ] **U-13** *(v7.5)* — Head 2 имеет 6 каналов вместо 8, нормализация на `(w, h)` вместо `TARGET_INTERLINE = 20.0`, `beta = 1.0`, 1-канальная `geom_mask`
- [ ] **U-14** *(v7.5)* — `stem_up`/`stem_down` (`< 0.5%` пикселей) обучаются голым `BCEWithLogitsLoss` без `pos_weight`
- [ ] **U-15** *(v7.8)* — Фиксированный `roi_size=(16, 160)`, нет `key_padding_mask` в Transformer, а ONNX `RoiAlign` (opset 17) имеет статический атрибут `output_width`
- [ ] **U-16** *(v7.8)* — `boxes.to(dtype=f4.dtype)` квантует координаты (`4–8 px` в `BF16`-тайле, `16–32 px` на странице, `2–4 px` в `FP16`); `RoIAlign` требует единый dtype `T1` для `f4` и `boxes`
- [ ] **U-17** *(v7.8)* — Нет лимита `max_text_rois_per_batch = 256` (с квотой) и оба CTC-декодера (`losses.py`, `dataset.py`) выводят 5-символьную строку `"<unk>"`
- [ ] **U-18** *(v7.5)* — Нет `--init-from` (`load_pretrained_weights` `24 → 32`) и рассогласована ширина/глубина фаз в конфигах (`--resume` на `v8.0` даёт 0 эпох)
- [ ] **U-19** *(v7.0 Vertex)* — Чекпоинты в `vertex_entry.py` пишутся прямо в `/gcs/...` (FUSE); нет локального SSD-буфера, атомарного асинхронного синка и `SIGTERM`-flush для Spot VM
- [ ] **U-20** *(v8.0)* — `MixedSyntheticRealDataset`, `valid_mask.png`, `has_geom_gt=False`, исключение `cvat_top_k` и `scripts/import_cvat.py` не подключены к `train.py`
- [ ] **U-21** *(v7.0 релиз)* — `quantize.py` использует `quantize_dynamic` (медленный `ConvInteger`) с `"passed": True`, а `export_model.py` гоняет паритет/бенчмарк на `64²–128²` вместо `768²`/`1024²`
- [ ] **U-22** *(v7.5 / v7.8)* — `TiledOnnxSegmenter` сшивает только `logits` (нет сшивки `geom` и `FP16 F_4` окном Ханна, `argmax` в multi-label)
- [ ] **U-23** *(Go Фаза 1b)* — В `dieza-omr/go/internal/ml/segment.go:259` `if c < 1 { c = 1 }` и пустые тайлы `+= 1` без окна сломают 2D-окно Ханна (проверять Ханна отдельно на `v6` и `v7.0`)
- [ ] **U-24** *(PDMX / v7.0)* — В `HOLDOUT_BLOCKLIST_PATTERNS` (`pdmx_filter.py`) отсутствуют 26 закрытых романсов OpenScore Lieder (`4945676`…`6772888`) из `ddkolja/dieza-omr/testsets/closed.json` — риск утечки в `train` PDMX
- [ ] **U-25** *(v7.0 / v7.5 / v7.8)* — Неполные метрики валидации: нет `--holdout-scans-dir` canary с 1-го этапа, нет F1 пары концов лиг + тип связи, нет раздельного oracle-CER и full-page predicted-box CER в Python

**Устранённые:**
- [x] **U-F01** — Противоречие в плане между `LayerNorm2d` и `StripConvNeXtBlock.fuse()` (замер ORT CPU: `2.81×–3.40×` замедление → `fuse()` удалён из плана, `5da41ee`)
- [x] **U-F02** — Падение `IoUAccumulator` на Apple MPS из-за отсутствия `float64` на устройстве (`19991a8`)
- [x] **U-F03** — Потеря ~3.8% чернил классов `24..30` при проекции `32 → 24`, неполный holdout-blocklist и перекос страт PDMX (`cfc3ce7`)
- [x] **U-F04** — CUDA OOM на T4 16 ГБ из-за one-hot `[B, H, W, C]` в `FocalTverskyLoss` и BF16 на cc `< 8.0` (`47ec571`)
- [x] **U-F05** — Расхождение колонок `PDMX.csv` (`subset:valid_mxl_pdf` vs `subset:all_valid`) (`64004c8`)
- [x] **U-F06** — Буферизация вывода без стриминга прогресса обучения/экспорта (`b1ac9a9`)

---

## Открытые проблемы

### Данные, SVG и PDMX

#### U-01 — Отсутствуют вендоренные `.ttf`-шрифты и `font_dirs` в `resvg_py` / Vertex Dockerfile
- **Где найдено:** `docker/vertex/Dockerfile:1-22`, `src/dieza_unet_v7/data/svg_renderer.py:42-52, 908-913`
- **Суть проблемы:** В Docker-образе Vertex AI не установлены системные шрифты, а `_render_svg_rgba` вызывает `resvg_py.svg_to_bytes` без `font_dirs`. При отсутствии шрифтов `<text>` рендерится пустым. В `verovio/data/fonts` есть `Tinos-*.woff2` (OFL), но живая проверка показала: `resvg_py.svg_to_bytes(..., font_dirs=[...], skip_system_fonts=True)` на `.woff2` даёт ровно **`0` пикселей чернил** (usvg/fontdb не читает `.woff2`).
- **Как решаем:** Вендорить открытые `.ttf`/`.otf`-шрифты (`Tinos`/`Liberation Serif`, `PT Serif`, `DejaVu Serif`, `Charis SIL`, Regular/Bold/Italic/BoldItalic; без проприетарных Times New Roman/Georgia) в `assets/fonts/`, копировать их в `docker/vertex/Dockerfile`, передавать `font_dirs` в `resvg_py.svg_to_bytes` и добавить fail-fast проверку ненулевых чернил на непустом `<text>`.
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ОТКРЫТО`

#### U-02 — Verovio не выводит `@startid`/`@endid`/`@staff` в SVG; лиги привязываются к ближайшей головке по всей странице
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:292-313, 1196-1201`
- **Суть проблемы:** По умолчанию Verovio рендерит `<g id="..." class="slur">` без ссылок на ноты, а `_nearest_notehead` ищет ближайшую головку по всей странице — это запекает межстановые ошибки (`T-16`) в GT Head 2. Живой тест `verovio 6.5.0` показал, что для межстраничной лиги на странице 2 существует `<g class="slur" data-startid="#..." data-endid="#...">`, чей `endid` отсутствует в DOM этой страницы.
- **Как решаем:** Передать в `tk.setOptions` опцию `svgAdditionalAttribute: ["slur@startid", "slur@endid", "tie@startid", "tie@endid", "slur@staff", "tie@staff"]`, извлекать ноты по `data-startid`/`data-endid` (префикс `data-` и `#`, целится в `<g class="note">`/`chord`), fallback — строго в пределах того же `data-staff`; если парный конец отсутствует на странице/в кропе — выставлять `0` в соответствующем канале `geom_mask`.
- **Блокирует фазу:** `PDMX-сборка` (чтобы не перерендерить 25–30k страниц), `v7.5`
- **Статус:** `ОТКРЫТО`

#### U-03 — Расхождение числа SMuFL-шрифтов Verovio (2 встроенных vs 5 в конфигах)
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:38-39`, `configs/v7_*.yaml`
- **Суть проблемы:** В конфигах и плане перечислены 5 музыкальных шрифтов (`Leipzig, Bravura, Leland, Gootville, Petaluma`), но в `verovio 6.5.0` (`verovio/data/fonts`) присутствуют только `Leipzig` и `Bravura` (в `svg_renderer.py:39` используется `BUNDLED_MUSIC_FONTS = ("Leipzig", "Bravura")`).
- **Как решаем:** Либо вендорить SMuFL-ресурсы `Leland`, `Gootville`, `Petaluma` и подключать их через `resourcePath` Verovio до сборки корпуса, либо явно зафиксировать 2 шрифта в конфигах и коде.
- **Блокирует фазу:** `PDMX-сборка`
- **Статус:** `ОТКРЫТО`

#### U-04 — `ScanAugmentor` обнуляет бит `0 (BG)` на белых полях после геометрических варпов
- **Где найдено:** `src/dieza_unet_v7/data/augmentations.py:181`
- **Суть проблемы:** После поворота/перспективы/волны изображение заливается белым (`cval=255.0`), а `mask_u32` — значением `fill=0` (`BG=0`, все FG-классы `0`). В multi-label режиме белая бумага на полях получает противоречивый таргет `BG=0`, тогда как внутри страницы бумага имеет `BG=1` (в `dataset.py:349` для `_crop_and_pad` это уже обработано, а в `augmentations.py` — нет).
- **Как решаем:** Восстанавливать бит `0 (BG)` на пикселях без активных FG-битов: `warped_mask[(warped_mask & 0xFFFFFFFE) == 0] |= 1` (или `fill=1` для `mask_u32`, если входная маска использует бит `BG`).
- **Блокирует фазу:** `v7.0`, `v7.5`
- **Статус:** `ОТКРЫТО`

#### U-05 — Недетерминированная валидация, отсутствие `'Text'` в `RARE_CROP_CLASSES`, тихий fallback `TarShardOMRDataset`
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py:36-38, 424-426`, `scripts/train.py:479-499`
- **Суть проблемы:** В `ChoralOmrDataset.__getitem__` инкремент `_call_counter` меняет случайный кроп на валидации между эпохами (метрика `best.pt` шумит). В `RARE_CLASS_BITMASK` нет `'Text'` (обычные кириллические слоги без верхних точек не попадают в целевое центрирование). При ошибке импорта `dieza_unet_v7.data` `train.py` молча откатывается на `TarShardOMRDataset`, который ресайзит целую страницу и искажает `interline`.
- **Как решаем:** Для `val` — детерминированная сетка/фиксированный кроп от `idx` без `_call_counter`; разделить `RARE_CROP_CLASSES` (с `'Text'`) и `RARE_TRACKED_CLASSES`; убрать или заблокировать fallback `TarShardOMRDataset` для реальных шардов.
- **Блокирует фазу:** `v7.0`
- **Статус:** `ОТКРЫТО`

#### U-06 — `prepare_pdmx.py --build-shards` не возобновляется и не читает `data.*` из `--config`; 1 кроп на страницу
- **Где найдено:** `scripts/prepare_pdmx.py`, `src/dieza_unet_v7/data/dataset.py:293-336`
- **Суть проблемы:** Сборка 8000 партитур при обрыве начинается заново, а параметры из YAML (`--config`) не подхватываются. В обучении `ChoralOmrDataset` распаковывает PNG+zlib полной страницы ради одного кропа, что создаёт CPU-бутылочное горлышко на A100/H100.
- **Как решаем:** Добавить resumable-логику по уже записанным шардам/`score_id` + чтение `data.*` из `--config`; в `ChoralOmrDataset` извлекать `2–4` кропа с одной распакованной страницы (или мини-кэш в воркере).
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ОТКРЫТО`

#### U-07 — Узкие оценки боксов для широкой кириллицы и прямоугольный fallback в `TextDiacritic`
- **Где найдено:** `src/dieza_unet_v7/data/svg_renderer.py:791-800, 965-975`
- **Суть проблемы:** Оценка ширины `0.55 * fs * len(text)` занижает ширину широких кириллических глифов (`ш, щ, ж, м, ы, ю`), а в `_extract_diacritic_mask` при отсутствии чернил в верхней полосе fallback заливает сплошной прямоугольник без чернил.
- **Как решаем:** Увеличить коэффициент ширины для широких кириллических глифов (и окно привязки `_snap_bbox_to_mask`), убрать прямоугольный fallback в `_extract_diacritic_mask` (ставить `TextDiacritic` только по реальным чернилам `Text | Dynamic | BarNumber`).
- **Блокирует фазу:** `PDMX-сборка`, `v7.8`
- **Статус:** `ОТКРЫТО`

#### U-24 — 26 закрытых романсов OpenScore Lieder из `testsets/closed.json` отсутствуют в блоклисте `pdmx_filter.py`
- **Где найдено:** `src/dieza_unet_v7/data/pdmx_filter.py:43-75` (выявлено при сверке с `ddkolja/dieza-omr/testsets/closed.json` в `ddkolja/dieza-omr#2`)
- **Суть проблемы:** В закрытом бенчмарке `dieza-omr` (`testsets/closed.json`) помимо «Сосны» и Вискова содержатся **26 произведений `voice-piano` OpenScore Lieder** с MuseScore ID (`4945676`…`6772888`). Поскольку корпус PDMX собран с MuseScore и включает OpenScore Lieder, отсутствие этих ID и их метаданных в `HOLDOUT_BLOCKLIST_PATTERNS` грозит прямой утечкой закрытых эталонов в `train` у `dieza-unet`.
- **Как решаем:** Без связывания Python- и Go-пайплайнов подключить JSON-список holdout (MuseScore ID `4945676`…`6772888` + композиторы/названия из `closed.json`) в `pdmx_filter.py`, отправляя все совпадения и их Union-Find-компоненты строго в `test` (или полностью исключая из шардов обучения).
- **Блокирует фазу:** `PDMX-сборка`, `v7.0`
- **Статус:** `ОТКРЫТО`

---

### Архитектура и лоссы

#### U-08 — `StripConvNeXtBlock` использует `BatchNorm2d` вместо `LayerNorm2d`
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py:293-345` (`L318`)
- **Суть проблемы:** В `StripConvNeXtBlock` после суммы DW-веток стоит `nn.BatchNorm2d(dim)`, что шумит при микробатче `1..4` (при `grad_accum` / OOM back-off) и расходится со стандартным ConvNeXt V2. (Вопрос `StripConvNeXtBlock.fuse()` закрыт замером — см. `U-F01`.)
- **Как решаем:** Заменить `self.norm = nn.BatchNorm2d(dim)` на `LayerNorm2d(dim)` в `StripConvNeXtBlock`, сохранив `BatchNorm2d` в `RepConvBlock` для `RepConvBlock.fuse()`.
- **Блокирует фазу:** `v7.0`
- **Статус:** `ОТКРЫТО`

#### U-09 — `mode="nearest"` в Deep Supervision стирает тонкие линии стана и точки «ё»
- **Где найдено:** `src/dieza_unet_v7/training/losses.py:424-431, 466-469`
- **Суть проблемы:** Точечная интерполяция `nearest` на `1/4` (`F_4`) и `1/8` пропускает `1–2 px` линии стана и точки над «ё». При этом наивная замена на `adaptive_max_pool2d` сломает: (а) `v7.0` softmax, где `targets` — 3D `int64` ID классов (`Other=23` перезапишет `Dot=18`/`Sharp=9`/`Staff=1`); (б) канал `0 (BG)` в `v7.5+` sigmoid (`max_pool(bg)` выставит `BG=1` одновременно с `FG=1` на всех тонких штрихах); (в) масштаб `1/8`, где шаг линеек сжимается до `2.5 px` и `max_pool` склонен сливать близкие штрихи.
- **Как решаем:** Для `v7.0` (`ndim == 3`) делать one-hot + `adaptive_max_pool2d` + проекцию по `V6_PRIORITY_ORDER` (или soft `avg_pool`). Для `v7.5+` (`ndim == 4`) делать `adaptive_max_pool2d` по FG-каналам `1..31` (на `1/8` держать малый вес или ограничить `max_pool` масштабами `1/2`, `1/4`), а `bg_ds = 1.0 - fg_ds.max(dim=1, keepdim=True).values`; для `overlap_weight` — `adaptive_max_pool2d`.
- **Блокирует фазу:** `v7.0`, `v7.5`
- **Статус:** `ОТКРЫТО`

#### U-10 — Канал `0 (BG)` включён в усреднение Sigmoid Tversky (`do_bg=False` отсутствует)
- **Где найдено:** `src/dieza_unet_v7/training/losses.py:216-218`, `src/dieza_unet_v7/training/self_train.py:165`
- **Суть проблемы:** В `FocalTverskyLoss` (режим `sigmoid`) канал `0 (BG)` (~91% пикселей) усредняется наравне с редкими классами, размывая градиент. Дополнительно: если в будущем исключать `BG` и из `Focal BCE`, `self_train.py:165` проверяет `probs[0] >= bg_conf_thresh` и сломается без правки.
- **Как решаем:** Добавить флаг `do_bg: bool = False` для `sigmoid` в `FocalTverskyLoss` (усреднять Tversky по каналам `1..C-1`), предварительно исправив `BG`-бит в `ScanAugmentor` (`U-04`). Если `BG` исключается и из BCE, заменить `probs[0] >= bg_conf_thresh` в `self_train.py:165` на `max(fg_probs) <= 1 - bg_conf_thresh`.
- **Блокирует фазу:** `v7.5`, `v8.0`
- **Статус:** `ОТКРЫТО`

#### U-11 — В `AxialAttentionBlock` отсутствует 1D relative positional bias
- **Где найдено:** `src/dieza_unet_v7/models/blocks.py:348-440`
- **Суть проблемы:** В плане заявлено обучаемое 1D относительное позиционное смещение по строкам и столбцам в `AxialAttentionBlock`, но в коде сейчас есть только `3×3` CPE (`self.cpe`). Добавлять его позже Фазы 1 неудобно (меняет `state_dict` bottleneck).
- **Как решаем:** Добавить ONNX-безопасный 1D relative distance bias (поддерживающий динамические `H, W`) до старта `v7.0` либо осознанно зафиксировать CPE-only вариант в плане.
- **Блокирует фазу:** `v7.0`
- **Статус:** `ОТКРЫТО`

---

### Head 2 (Геометрия лиг и штилей)

#### U-12 — CenterNet-пики от нецелых `(cx, cy)` выпадают из `gt >= 0.999`; скачок `neg_loss.mean()` и стартовый bias
- **Где найдено:** `src/dieza_unet_v7/data/masks.py:159-174`, `src/dieza_unet_v7/training/losses.py:259-274`
- **Суть проблемы:** В `_draw_gaussian_2d` гауссиана центрируется в дробных `(cx, cy)`, поэтому на целочисленной сетке при `sigma = 3.0` пик уже при сдвиге `(0.2, 0.2)` равен `0.9956 < 0.999`, а при `(0.5, 0.5)` — `0.9726`: почти все концы лиг не попадают в `pos_mask = gt >= 0.999` и штрафуются как негативы. При `num_pos == 0` возвращается `neg_loss.mean()` вместо `neg_loss.sum()` — провал на **~6 порядков** на `768²×2`. При этом с `init bias = -2.19` (`p ≈ 0.10`) `neg_loss.sum()` на старте равен **`~1268`** на `768²×2` (`~2250` на `1024²×2`).
- **Как решаем:** Центрировать гауссиану в целочисленных `(round(cx), round(cy))` (`gt_peak == 1.0`), при `num_pos == 0` возвращать `neg_loss.sum()`, инициализировать `geom_head.proj.bias[0:2] = -4.6` (`p = 0.01`, `neg_loss.sum() ≈ 1.17` на `768²×2`) или добавить warmup `geom_loss_weight`.
- **Блокирует фазу:** `v7.5`
- **Статус:** `ОТКРЫТО`

#### U-13 — Head 2: 6 каналов вместо 8, нормализация на `(w, h)` тайла, `beta = 1.0`, 1-канальная `geom_mask`
- **Где найдено:** `src/dieza_unet_v7/constants.py:65-72`, `src/dieza_unet_v7/data/masks.py:185-272`, `src/dieza_unet_v7/training/losses.py:276-315`, `configs/v7_5..v8_0*.yaml`, `tests/test_{constants,export,quantize,self_train}.py`
- **Суть проблемы:** Общие каналы `slur_offset_x/y` перезаписывают друг друга на стыке последовательных лиг (`T-4`, `T-17`); деление смещений на `(w, h)` ломает масштаб между `768`, `1024` и краевыми тайлами; `smooth_l1_beta = 1.0` слишком груб; 1-канальная `geom_mask [B, H, W]` не позволяет независимо маскировать `start` и `end` при стыковке валидной и межстраничной/обрезанной кропом лиги.
- **Как решаем:** Расширить `GEOM_CHANNELS` до 8 (`slur_start, slur_end, slur_start_dx, slur_start_dy, slur_end_dx, slur_end_dy, stem_up, stem_down`), нормализовать смещения на `TARGET_INTERLINE = 20.0`, поставить `smooth_l1_beta = 0.1` (`2 px`), перейти на 2-канальную `geom_mask [B, 2, H, W]`, синхронно обновить конфиги и тесты. Для редкой коллизии «2 `start`» / «2 `end`» на одной головке задать детерминированный приоритет.
- **Блокирует фазу:** `v7.5`
- **Статус:** `ОТКРЫТО`

#### U-14 — `stem_up`/`stem_down` обучаются без `pos_weight` при доле `< 0.5%` пикселей
- **Где найдено:** `src/dieza_unet_v7/training/losses.py:308`
- **Суть проблемы:** Замер на рендере Verovio дал `stem_up = 0.356%`, `stem_down = 0.485%` (на целой странице с полями — `~0.1–0.3%`). Обычный `F.binary_cross_entropy_with_logits` без `pos_weight` рискует схлопнуть оба канала в константу `0`.
- **Как решаем:** Добавить `pos_weight` (порядка `10–30`, подобрать на валидации) или `Focal BCE` / `Tversky` на каналы `stem_up/stem_down`.
- **Блокирует фазу:** `v7.5`
- **Статус:** `ОТКРЫТО`

---

### Head 3 (Встроенный OCR)

#### U-15 — Фиксированный `roi_size=(16, 160)`, нет `key_padding_mask` в Transformer, статический `output_width` в ONNX `RoiAlign`
- **Где найдено:** `src/dieza_unet_v7/models/heads.py:78-246`, `src/dieza_unet_v7/export/onnx_export.py:293-355`
- **Суть проблемы:** При `roi_size=(16, 160)` (`T=40`) короткие слоги растягиваются, а длинные ремарки обрезаются. При переходе на корзины `W_roi ∈ {48, 96, 192, 384}` с `right-pad` без `key_padding_mask` слои `ONNXSafeTransformerEncoderLayer` подмешивают паддинг в признаки глифов. Кроме того, в спецификации ONNX `RoiAlign` (opset 16/17) `output_height`/`output_width` — **статические INT-атрибуты**, поэтому динамический `W_roi` внутри одного узла `RoiAlign` невозможен.
- **Как решаем:** Добавить `key_padding_mask` в `ONNXSafeTransformerEncoderLayer` и бакетинг по `W_roi ∈ {48, 96, 192, 384}` с `input_lengths` (длинные заголовки `> 24:1` резать по вертикальным провалам чернил на инференсе). Для ONNX-экспорта вынести билинейный `RoIAlign` по корзинам наружу в Go/Python и экспортировать единый динамический `dieza-v7-text.onnx` от входов `roi [N, C_f4, 16, W_roi]` + `key_padding_mask [N, T]`.
- **Блокирует фазу:** `v7.8`
- **Статус:** `ОТКРЫТО`

#### U-16 — `boxes.to(dtype=f4.dtype)` ломает точность координат в `BF16` и `FP16`; `RoIAlign` требует единый dtype `T1`
- **Где найдено:** `src/dieza_unet_v7/models/heads.py:224-231`, `src/dieza_unet_v7/export/quantize.py:209-231`
- **Суть проблемы:** В `BF16` (дефолт на A100/H100) шаг квантования координат равен **`4–8 px`** уже на обычном обучающем тайле `768–1024 px` и **`16–32 px`** на странице `3500–4500 px`; в `FP16` — `2–4 px` на странице (сдвигает точки «ё»). При этом живая проверка показала, что и `torchvision.ops.roi_align(f4_fp16/bf16, boxes_fp32)` падает (`RuntimeError: input should have the same type as rois`), и ONNX `RoiAlign` требует единый тип `T1` для `X` и `rois`.
- **Как решаем:** В PyTorch выполнять `roi_align(f4.float(), boxes.float(), ...)` внутри `torch.amp.autocast(enabled=False)` и возвращать выход `roi` к рабочему dtype. В ONNX-экспорте либо вынести `RoIAlign` в `float32` наружу (см. `U-15`), либо передавать `op_block_list=["RoiAlign"]` в `convert_float_to_float16`.
- **Блокирует фазу:** `v7.8`
- **Статус:** `ОТКРЫТО`

#### U-17 — Нет лимита `max_text_rois_per_batch = 256` и вставка `"<unk>"` в обоих CTC-декодерах
- **Где найдено:** `src/dieza_unet_v7/data/dataset.py:46-58, 491-553`, `src/dieza_unet_v7/training/losses.py:43-69` (`L66`), `src/dieza_unet_v7/training/trainer.py`
- **Суть проблемы:** Плотная хоровая страница может дать сотни текстовых боксов и вызвать пик VRAM. Оба декодера — `ctc_greedy_decode` (`losses.py:66`) и `decode_text_ctc` (`dataset.py:55`) — при `idx == 1` (`TEXT_UNK`) возвращают 5-символьную строку `"<unk>"`, искажая `CER`/`WER`.
- **Как решаем:** В обучении ввести `max_text_rois_per_batch = 256` с квотой (до 50% приоритетных боксов с диакритикой/церковнославянским/динамикой, остальное — случайная выборка), на валидации/инференсе прогонять чанками по `256`. Убрать вставку `"<unk>"` в обоих декодерах (заменить на пропуск или односимвольный маркер, единый с `compute_cer_wer`).
- **Блокирует фазу:** `v7.8`
- **Статус:** `ОТКРЫТО`

---

### Обучение, инфраструктура и Фаза 4

#### U-18 — Нет `--init-from` и рассогласована ширина/глубина фаз в конфигах
- **Где найдено:** `scripts/train.py`, `src/dieza_unet_v7/training/trainer.py:394-413`, `configs/v7_0_base_dropin.yaml`, `configs/v7_5_multilabel_base.yaml`, `configs/v7_8_multitask_large.yaml`, `configs/v8_0_realscan_large.yaml`
- **Суть проблемы:** В `train.py` есть только `--resume` (`strict=True`, восстанавливает `start_epoch = epoch + 1`, оптимизатор и `best_score`). При переходе `v7.0 → v7.5` мешают `24 → 32` классов и `bottleneck_attention_layers: 2 → 3`; при `v7.5 → v7.8` меняется ширина (`[48..384]` → `[64..512]`, `0%` переноса); при `v7.8 (60 эп.) → v8.0 (10 эп.)` цикл `range(60, 10)` выполнит **0 эпох**.
- **Как решаем:** Реализовать `--init-from` (`DiezaTrainer.load_pretrained_weights(prefer_ema=True)` с копированием `[0:24]` в `32`-классовую голову, сбросом `start_epoch=0`, оптимизатора и `best_score=-inf`) и выровнять ветки конфигов (`Base`: `[48..384], bottleneck=2`; `Large`: `[64..512], bottleneck=4`).
- **Блокирует фазу:** `v7.5`
- **Статус:** `ОТКРЫТО`

#### U-19 — Прямая запись чекпоинтов в `/gcs/...` (FUSE) и отсутствие `SIGTERM`-flush на Spot VM
- **Где найдено:** `scripts/vertex_entry.py:61-101`, `src/dieza_unet_v7/training/trainer.py:372-392`
- **Суть проблемы:** `vertex_entry.py` отдаёт `out_dir = /gcs/<bucket>/runs/<name>` прямо в `train.py`: запись `last.pt` (`~260 МБ` Base, `~660–880 МБ` Large) и двойная сериализация `best.pt` тормозят GPU на сетевом FUSE, а `os.replace(.tmp, last.pt)` на `gcsfuse` вызывает серверный `Copy + Delete`. На Spot VM вытеснение без обработки `SIGTERM` в родительском `vertex_entry.py` может оборвать загрузку и потерять эпоху.
- **Как решаем:** Писать `last.pt`/`history.jsonl` на локальный SSD (`/tmp/dieza/run`), копировать `best.pt` через `shutil.copy2`, синхронизировать в GCS асинхронно через `gcloud storage cp` / GCS SDK (атомарный коммит объекта без перезаписи старого `last.pt` до конца выгрузки). В родительском `vertex_entry.py` перехватывать `SIGTERM`, прокидывать дочернему `train.py` и гарантированно делать `join()` фоновой выгрузки в пределах 30s Spot grace period.
- **Блокирует фазу:** `v7.0` (Vertex AI)
- **Статус:** `ОТКРЫТО`

#### U-20 — Инфраструктура Фазы 4 (`MixedSyntheticRealDataset`, `valid_mask.png`, `has_geom_gt`, `import_cvat.py`) не подключена в `train.py`
- **Где найдено:** `src/dieza_unet_v7/training/self_train.py`, `scripts/pseudo_label.py`, `scripts/train.py`
- **Суть проблемы:** `MixedSyntheticRealDataset` не подключён в `train.py` (`--real-train-dir`, `set_epoch`), `confidence_weight` (`valid_mask.png`) не сохраняется в шарды и не умножается на `overlap_weight`, нет маскирования `has_geom_gt=False`, приведения реальных сканов к `TARGET_INTERLINE = 20 px`, строгого исключения dev/test и `cvat_top_k` страниц из автошардов, регламента ручной проверки выборки псевдоразметки и скрипта `scripts/import_cvat.py`.
- **Как решаем:** Подключить полный цикл Фазы 4 согласно разделу 5.2 и 7 плана до старта `v8.0`, соблюдая чистый аблейшн (не менять одновременно размер модели и долю реальных данных).
- **Блокирует фазу:** `v8.0`
- **Статус:** `ОТКРЫТО`

#### U-25 — Неполные метрики валидации и отсутствие canary на реальных сканах с 1-го этапа
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py:310-370`, `src/dieza_unet_v7/training/metrics.py` (по результатам анализа `ddkolja/dieza-omr#2`)
- **Суть проблемы:** В `DiezaTrainer.validate()` сейчас нет: (1) периодического canary-прогона на реальных сканах (`--holdout-scans-dir`) с этапа `v7.0` и замера доли систем, помещающихся в тайл `768²`/`1024²`; (2) метрик Head 2 — F1 отдельных концов, **F1 пары концов + тип связи (`Slur`/`Tie`)** (включая выход за край тайла), MAE offset в px и IoU штилей; (3) раздельного **oracle-CER** (по GT-боксам) и **full-page predicted-box CER** (с учётом пропусков и вставок рамок).
- **Как решаем:** Внедрять поэтапно чисто в Python (без привязки к Go): для `v7.0` — `--holdout-scans-dir` canary + скрипт замера покрытия систем в тайле; для `v7.5b` — метрики Head 2 включая F1 пары концов и тип связи; для `v7.8` — full-page predicted-box CER поверх `extract_candidate_text_boxes` на предсказанной маске `Text | TextDiacritic | BarNumber` (и сравнение 2–3 кандидатов по MusicXML уже на гейте приёмки).
- **Блокирует фазу:** `v7.0` (canary), `v7.5b` (Head 2 F1), `v7.8` (full-page CER)
- **Статус:** `ОТКРЫТО`

---

### Экспорт, квантизация и сшивка тайлов

#### U-21 — `quantize.py` использует медленный `quantize_dynamic` без гейта, а `export_model.py` тестирует на `64²–128²`
- **Где найдено:** `src/dieza_unet_v7/export/quantize.py:298-355`, `scripts/export_model.py:131, 171-174`
- **Суть проблемы:** `quantize_onnx_int8_dynamic` применяет `quantize_dynamic` (QUInt8 `ConvInteger` на CPU часто медленнее FP32) и возвращает захардкоженное `"passed": True`. Верификация ORT-паритета идёт на `64×64` и `128×160`, а бенчмарк — на `benchmark_size = 128`, что не отражает реальные тайлы `768²`/`1024²`.
- **Как решаем:** Реализовать статическую по-канальную квантизацию (`quantize_static`, `QuantFormat.QDQ`, `per_channel=True`) с калибровкой на 64–128 валидационных тайлах и `nodes_to_exclude` (`LayerNorm2d`, `GRN`, `AxialAttention`, `RoIAlign`, при необходимости вход/выход); перевести паритет и бенчмарк на `768²`/`1024²` + краевой `512×768`; добавить автогейт (отбраковка при падении `mIoU_rare > 0.5%` или замедлении относительно FP32 на CPU).
- **Блокирует фазу:** `v7.0` (релиз)
- **Статус:** `ОТКРЫТО`

#### U-22 — `TiledOnnxSegmenter` сшивает только `logits` и схлопывает multi-label через `argmax`
- **Где найдено:** `src/dieza_unet_v7/export/baseline_eval.py:216, 286-340`
- **Суть проблемы:** `TiledOnnxSegmenter` читает только первый выход ONNX (`logits`) и всегда делает `np.argmax(probs, axis=0)` даже при `activation="sigmoid"`, не поддерживает мульти-выход (`geom`, `FP16 F_4`) и сшивку этих тензоров окном Ханна.
- **Как решаем:** Поддержать multi-label битовую маску (`probs[1:] >= thr`) без `argmax` и сшивку `geom` (`1×`) и `FP16 F_4` (`stride=4`) тем же 2D-окном Ханна.
- **Блокирует фазу:** `v7.5`, `v7.8`
- **Статус:** `ОТКРЫТО`

---

### Интеграция Go (`C:\go\dieza-omr`)

#### U-23 — Кламп `if c < 1 { c = 1 }` и пустые тайлы без окна в `dieza-omr/go/internal/ml/segment.go`
- **Где найдено:** `C:\go\dieza-omr\go\internal\ml\segment.go:187-196, 258-261` *(соседний репозиторий; правки только по отдельному подтверждению пользователя)*
- **Суть проблемы:** На краях и углах страницы 2D-окно Ханна (`floor = 1e-3`) даёт суммарный вес `cnt[p] < 1.0`; кламп `if c < 1 { c = 1 }` подавляет вероятности на полях. Кроме того, пустые тайлы (`dark < 0.2%`) прибавляют `acc[0] += 1; cnt += 1` без окна и перебивают соседние непустые тайлы в зоне перекрытия.
- **Как решаем:** В Фазе 1b (отдельный PR в `dieza-omr` после честного A/B-замера `v7.0` в режиме `mean`) умножать на 2D-окно Ханна **все** тайлы (включая пустые) и заменить `if c < 1 { c = 1 }` на `if c < 1e-8 { c = 1e-8 }`, проверив прирост от Ханна отдельно на **обеих** моделях (`v6` и `v7.0`).
- **Блокирует фазу:** `Фаза 1b` (Go)
- **Статус:** `ОТКРЫТО`

---

## Устранённые проблемы

#### U-F01 — Противоречие в плане между `LayerNorm2d` и `StripConvNeXtBlock.fuse()`
- **Где найдено:** `docs/DIEZA_UNET_V7_PLAN.md` (разделы 3.1, 6.3, 7), `src/dieza_unet_v7/models/blocks.py:293-345`
- **Суть проблемы:** `LayerNorm2d` (поканальная нормировка на каждом пикселе) не сворачивается в веса свёртки, а свёртка трёх DW-веток (`7×7 + 1×15 + 15×1 = 79 MAC/ch`) в плотное `15×15` ядро (`225 MAC/ch`) увеличивает число операций в `2.85×`. Живой замер на ORT CPU (1 поток, как в проде `onnx.go`): `F_4` `16.15 ms → 45.38 ms` (`2.81×`), `F_8` `8.49 ms → 24.01 ms` (`2.83×`), `F_16` `3.93 ms → 13.36 ms` (`3.40×`).
- **Как решено:** `StripConvNeXtBlock.fuse()` исключён из плана [DIEZA_UNET_V7_PLAN.md](DIEZA_UNET_V7_PLAN.md) (коммит `5da41ee`, 2026-12-30); оставляем `LayerNorm2d` и 3 раздельные DW-ветки (`U-08`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F02 — Падение `IoUAccumulator` на Apple MPS из-за `float64`
- **Где найдено:** `src/dieza_unet_v7/training/metrics.py`
- **Суть проблемы:** Apple MPS не поддерживает тензоры `float64` на устройстве.
- **Как решено:** Перенос накопления `intersection`/`union` в `float64` на CPU (коммит `19991a8`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F03 — Потеря ~3.8% чернил классов `24..30` при проекции `32 → 24`, неполный holdout-blocklist и перекос страт PDMX
- **Где найдено:** `src/dieza_unet_v7/data/masks.py`, `src/dieza_unet_v7/data/pdmx_filter.py`
- **Суть проблемы:** При проекции 32-битных масок в 24 класса для Фазы 1 классы `24..30` превращались в `BG`; в блоклисте отсутствовали часть эталонов (`Архангельский`, `Сисаск`, `You Raise Me Up`); страты PDMX имели перекос 60/25/15 без `other`.
- **Как решено:** Добавлен `V7_TO_V6_FOLD`, расширен `HOLDOUT_BLOCKLIST_PATTERNS`, включена равная 4-сторонняя стратификация `25×4` (коммит `cfc3ce7`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F04 — CUDA OOM на T4 16 ГБ из-за one-hot в `FocalTverskyLoss` и BF16 на cc `< 8.0`
- **Где найдено:** `src/dieza_unet_v7/training/losses.py`, `src/dieza_unet_v7/training/trainer.py`, `src/dieza_unet_v7/launch.py`
- **Суть проблемы:** Материализация `[B, H, W, C]` `int64` one-hot в `FocalTverskyLoss` и попытка BF16 на Turing (cc 7.5) вызывали OOM на T4.
- **Как решено:** Переписан точный Tversky через `gather` + `scatter_add` без one-hot, добавлен автоматический откат на `FP16 + GradScaler` для cc `< 8.0` и пресеты `batch_size × grad_accum` (коммит `47ec571`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F05 — Расхождение схемы `PDMX.csv` (`subset:valid_mxl_pdf` vs `subset:all_valid`)
- **Где найдено:** `src/dieza_unet_v7/data/pdmx_filter.py`
- **Суть проблемы:** Реальный `PDMX.csv` с Zenodo использует колонку `subset:all_valid` / `subset:valid_mxl_pdf` с вариативным форматом булевых значений.
- **Как решено:** Поддержаны оба алиаса колонок и булево приведение, подтверждено реальным PDMX smoke-прогоном (коммит `64004c8`).
- **Статус:** `ИСПРАВЛЕНО`

#### U-F06 — Отсутствие стриминга прогресса обучения, сборки и экспорта
- **Где найдено:** `src/dieza_unet_v7/training/trainer.py`, `notebooks/train_colab.ipynb`
- **Суть проблемы:** Вывод шагов буферизовался и не отображался в реальном времени во время длинных эпох и сборки шардов.
- **Как решено:** Добавлен периодический `flush=True` прогресс шагов в тренере и потоковый вывод команд (коммит `b1ac9a9`).
- **Статус:** `ИСПРАВЛЕНО`
