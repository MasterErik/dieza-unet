# План радикального улучшения `dieza-unet-v7+` (Архитектура, PDMX, Обучение и Go-интеграция)

**Обновлён:** 2026-12-30 (полный аудит плана/кода, живые замеры `Verovio`/`resvg_py`/`RoIAlign`/`ORT CPU` и разбор `ddkolja/dieza-omr#2`)  
**Репозиторий:** `MasterErik/dieza-unet` (совместная разработка с `ddkolja`)  
**Реестр найденных и устранённых проблем:** [trouble.md](trouble.md)  
**Базовая рабочая модель:** `dieza-unet-v6.onnx` (активный прод-артефакт, 24 класса, `softmax` 1 класс/пиксель, внешний Tesseract; в `C:\go\dieza-omr` локальный fallback — `models/dieza-unet-v3.onnx`, `7 760 280` параметров (`~7.76M`), путь переопределяется через `OMR_MODEL_PATH`).  
**Ключевые вводные:**
1. **Собственные веса:** обучение с нуля и поэтапный перенос весов (`--init-from`) на открытом корпусе `PDMX` (Public Domain / CC0) — никаких сторонних проприетарных/GPL чекпоинтов.
2. **Три среды обучения и GPU-first инференс:** основное обучение — локальная рабочая станция с GPU `64 ГБ`, тяжёлые прогоны — **Vertex AI** (`A100` / `H100`), **Google Colab** — только smoke/пробные прогоны (см. [TRAINING.md](TRAINING.md)). Инференс — `ONNX Runtime` на GPU (`CUDA / TensorRT / DirectML / Vulkan`) + калиброванный `INT8 QDQ` / `FP32` fallback на CPU.
3. **Встроенный слой распознавания текста (Multi-Task Head 3):** полный отказ от внешнего Tesseract во всех точках вызова `dieza-omr` за счёт общей пирамиды признаков `F_4`.

---

## 1. Диагноз постоянных проблем `dieza-omr` (по `C:\go\dieza-omr\docs\trouble.md`)

*(Актуальный срез по чек-листу `T-1…T-23` в `C:\go\dieza-omr\docs\trouble.md`: **15 открытых `[ ]`**, **4 частичных `[~]`** (`T-6, T-10, T-16, T-20`) и **4 исправленных `[x]`** (`T-9, T-18, T-21, T-22`, плюс `T-S1-a` в архиве); из 19 незакрытых `T-1…T-23` лиги/завязки затрагивают **7 открытых + 1 частичный** тикет + `T-bass13` из раздела «Прочее».)*

| Постоянная проблема | Примеры тикетов | Корневая причина в `v3/v6` | Решение в `v7+` |
|---|---|---|---|
| **Лиги и завязки** (`7 [ ] + 1 [~]` из `19` незакрытых `T-1…T-23`, + `T-bass13`) | `T-1, T-4, T-5, T-11, T-14, T-16 [~], T-17, T-19, T-bass13` | В модели **нет классов `Slur`/`Tie`** — они собираются эвристикой по «остаточным чернилам» (`curves.go`) | Классы **`Slur`, `Tie`** + **Head 2**: CenterNet heatmaps концов дуг (`start/end`) и раздельные `interline`-нормализованные 2D-offsets к нотам |
| **Слипание символов в одном пикселе** | `T-10 [~]` (`f` + лига + штиль), `T-2/T-3` (бекары/диезы), `T-7/T-13` (разрыв штиля) | **Softmax (1 класс/пиксель)** — послойные маски сжимаются в 1 байт (`Grid8`) | **Multi-Label `Sigmoid` (`[1, 32, H, W]`)** + `GridU32` в Go: пиксель одновременно принадлежит `Staff + Stem + Slur + Dynamic` |
| **Динамика и ложные акценты** | `T-6 [~]` (лишний `>`), `T-10 [~]` (`f`), `T-23` (`p` тенора) | Нет классов `Dynamic`, `Hairpin`, `Accent`; эвристика путает `>` со штилем, а `f`/`mf` — со слогами | Классы **`Dynamic`, `Hairpin`, `Accent`, `BarNumber`, `ClefC`, `TextDiacritic`** (`24 → 32` канала) |
| **Текст, буква «ё» и латиница** | `T-yo`, `T-20 [~]` *(в архиве уже `[x]`: `T-18`, `T-21`, `T-S1-a`)* | Внешний **Tesseract** теряет точки «ё» и не видит музыкального контекста; хрупкий OCR-пайплайн | **Встроенная текстовая голова (Head 3)** поверх `F_4` (сохраняющий пропорции `RoIAlign → Transformer + CTC`) + канал `TextDiacritic` |
| **Малый контекст и швы на тайлах** | `T-11, T-14, T-16 [~], T-23` | 4-уровневый `Conv 3×3` не видит соседние системы; в `segment.go` простое среднее `acc/cnt` | Анизотропный энкодер + **Axial Transformer Bottleneck** (`F_16`) + **2D-окно Ханна** для `logits`, `geom` и `F_4` |

---

## 2. Обучающий корпус на базе PDMX (`zenodo.org/records/14648209`)

- **Состав и лицензия:** `254 077` партитур (`222 856+` без конфликтов лицензий, Public Domain / CC0; нужные архивы — только `mxl.tar.gz` `1.9 ГБ` и `PDMX.csv` `~210 МБ`).
- **Единый источник разметки:** из `Verovio` SVG одновременно извлекаются 32-битные послойные маски OMR, геометрия лиг/штилей и точные `(bbox, текст)` всех слогов, ремарок, динамики и заголовков. Полярность входа строго едина с продом Go (`segment.go`): `float32 [0, 1]`, бумага = `1.0`, чернила = `0.0`, `TARGET_INTERLINE = 20.0 px`.

### 2.1. Фильтрация, стратификация и защита от утечек (`~8 000` партитур → `25–30k` страниц)
1. **Жёсткие фильтры (`pdmx_filter.py`):** `subset:no_license_conflict == True`, `subset:valid_mxl_pdf == True` (алиас `subset:all_valid`), непустой `mxl`, приоритет `subset:rated_deduplicated == True` (с опциональным добором из `subset:deduplicated`). После строгих фильтров остаётся **`10 266`** партитур (`complex: 3 031`, `other: 2 742`, `choral: 2 357`, `keyboard: 2 136`) → потолок при равных долях ≈ **`8 500`** (`MAX_SCORES = 8000`).
2. **Стратификация (`DEFAULT_STRATA_RATIOS`, 25×4):** по **25%** `choral`, `keyboard`, `complex`, `other` — модель обязана одинаково уверенно читать любые партитуры.
3. **Leak-free split:** связные компоненты Union-Find по **обоим** ключам `song_id` и `best_arrangement` **и** нормализованному композитору (`composer_name` / `artist_name`) до нарезки тайлов. Контрольные произведения и композиторы (`HOLDOUT_BLOCKLIST_PATTERNS`: Танеев «Сосна», Чесноков «Ныне отпущаеши», Висков «Херувимская», Архангельский, Сисаск, «You Raise Me Up», а также все **26 закрытых романсов OpenScore Lieder** из `ddkolja/dieza-omr/testsets/closed.json` с MuseScore ID `4945676`…`6772888`, см. `U-24`) принудительно отправляются в `test` — без связывания Python- и Go-пайплайнов, через JSON-список holdout.
4. **Контракт 24-классовой проекции для Фазы 1 (`V7_TO_V6_FOLD` в `masks.py`):** в шардах хранится полная 32-битная маска (`mask.u32.zlib`), а при обучении `v7.0` классы `24..30` сворачиваются в родительские классы `v6` до `V6_PRIORITY_ORDER` (`Dynamic, BarNumber → Text (22)`; `Slur, Tie, Hairpin, Accent, ClefC → Other (23)`), спасая ~3.8% пикселей чернил от попадания в `BG`.

### 2.2. Шрифты, гравировка, точность SVG-таргетов и аугментации
1. **Детерминированный пакет шрифтов (обязательно до генерации PDMX и для Linux/Vertex):**
   - Вендорить в репозитории (`assets/fonts/`) и копировать в `docker/vertex/Dockerfile` открытые **`.ttf`/`.otf`-шрифты** с полным покрытием современной/дореволюционной кириллицы (`ѣ, і, ѳ, ѵ, ё`) и европейской латиницы (`Tinos`/`Liberation Serif`, `DejaVu Serif`, `PT Serif`, `Charis SIL` в начертаниях Regular/Bold/Italic/BoldItalic; никаких Times New Roman/Georgia), передавая `font_dirs` напрямую в `resvg_py.svg_to_bytes` с fail-fast проверкой ненулевых чернил на непустом `<text>`. *(Важно: встроенные в `verovio/data/fonts` файлы `Tinos-*.woff2` имеют формат `.woff2`, который `resvg_py`/usvg не читает — проверка дала `0` пикселей чернил.)*
   - Музыкальные SMuFL-шрифты Verovio: в пакете `verovio 6.5.0` из коробки доступны **2** шрифта (`Leipzig`, `Bravura`); незарегистрированные имена (`Leland`, `Gootville`, `Petaluma`) при `LOG_OFF` тихо откатываются на `Leipzig`, поэтому в коде добавляется валидация шрифтов, а в конфигах фиксируются доступные `["Leipzig", "Bravura"]` (до возможного вендоринга дополнительных SMuFL-ресурсов). Дополнительно: масштаб `-s 75..125`, разброс `spacingStaff` и `spacingSystem`. *(Включение `header/footer: auto` заблокировано (`U-28`): при `adjustPageHeight=True` `pgFoot` не создаётся, при `False` Verovio добавляет логотип `footer.svg` как `Other`, а `pgHead` содержит неразмеченные чернила и `<title class="labelAttr">` — включать только после отдельной доработки парсера `pgHead` при `footer="none"`.)*
2. **Точность извлечения GT из SVG (`svg_renderer.py`):**
   - Передавать в Verovio опцию `svgAdditionalAttribute: ["slur@startid", "slur@endid", "tie@startid", "tie@endid", "staff@n"]` (проверено в `verovio 6.5.0`: на MusicXML `<slur>`/`<tie>` атрибут `slur@staff` не эмитится, а `staff@n` стабильно ставит `data-n="1..N"` на предке `<g class="staff">`). Концы лиг привязываются к `<g class="note">`/`chord` по **`data-startid="#..."` / `data-endid="#..."`** (fallback строго внутри **того же стана** `<g class="staff" data-n="...">`, чтобы не запекать межстановые ошибки `T-16`). Для межстраничных продолжений (`class="... spanning"`) или при выходе парного конца за пределы страницы/кропа в соответствующем канале `geom_mask` ставится `0`.
   - Разделять SMuFL-глифы динамики (`E520..E53D`) и текст внутри смешанных `<g class="dynam"><text>` (исключить SMuFL-кегль `720px`, не перебивать `font-family="Leipzig"/"Bravura"` CSS-правилом `!important`, не инжектировать ремарки в `<direction>` с `<dynamics>` и убрать `"mf"/"pp"/"ff"` из `CHORAL_REMARKS`, см. `U-27`). Не размечать декоративную рамку `<rect>` внутри `<g class="reh">` как `BarNumber`; передавать `grandparent_t` в `_extract_stem_direction`.
   - Расширить оценку боксов под широкие кириллические глифы (`ш, щ, ж, м, ы, ю`), а маску `TextDiacritic (31)` ставить только по реальным чернилам надстрочных элементов из объединения **`Text | Dynamic | BarNumber`** (включая `prepare_pdmx.py`), полностью убрав fallback-заливку пустого прямоугольника (`U-07`).
   - Верхний отступ `+0.45 * interline` под точки «ё»/«й» применяется ровно один раз в `ChoralOmrDataset`.
3. **Аугментации скана/фото (`ScanAugmentor`):** поворот `±2.5°`, перспективные и волновые искажения, морфология штрихов, размытие, JPEG, виньетка, просвечивание оборота. Маски `uint32` трансформируются целочисленным `nearest-neighbor`; на белых полях после геом. варпов (`augmentations.py:181`, сейчас `fill=0` — для `v7.0` softmax некритично, блокер `v7.5+` multi-label) бит `0 (BG)` обязательно восстанавливается как `(mask & 0xFFFFFFFE) == 0`, а при геометрическом варпе координат лиг обновляются все алиасы (`start`/`end`/`start_note`/`end_note` и `*_xy`).

---

## 3. Архитектура `dieza-unet-v7+` (Модульное семейство + Multi-Task)

Реализованный каркас в двух профилях (чтобы перенос весов между фазами шёл без потерь, ширина профилей фиксируется по всей лестнице обучения):

| Профиль | Каналы энкодера (`F_2..F_16`) | Глубины / Axial-блоки | Параметры (train / fused) | Назначение |
|---|---|---|---:|---|
| **`v7-Base`** | `[48, 96, 192, 384]` | `(2, 3, 4)` / `2` блока | `~15.9–18.3M` / `15.4–17.8M` | Быстрый GPU-инференс + CPU-fallback (`FP32` / `INT8 QDQ`), тайл `768²` |
| **`v7-Large`** | `[64, 128, 256, 512]` | `(2, 3, 4)` → опц. `(3, 4, 6)` / `4–6` блоков | `~40.7M` (`39.8M` fused, опц. до `55M`) | Максимальное качество OMR + встроенного OCR на GPU (`FP16/BF16`), тайл `1024²` |

### 3.1. Визуальный энкодер (`AnisotropicEncoder`, `F_2 → F_16`)
- **Мягкий свёрточный Stem (`stride=2 → stride=4`):** сохраняет субпиксельную точность линий стана (`1–2 px`), точек над «ё» и флагов нот.
- **Анизотропные блоки `StripConvNeXtBlock` на `F_4, F_8, F_16`:**
  - Параллельные depthwise-свёртки `7×7 + 1×15 (горизонталь) + 15×1 (вертикаль)` — под геометрию нотоносцев/вязок/лиг и штилей/тактовых черт. Ветки при экспорте **НЕ сворачиваются** в единое плотное `15×15` DW-ядро (`79` vs `225` MAC/канал; живой замер на ORT CPU 1T показал замедление в **`2.81×–3.40×`** при свёртке в `15×15`, см. `U-F01` в [trouble.md](trouble.md)).
  - Нормализация **`LayerNorm2d`** (вместо `BatchNorm2d` — стандарт ConvNeXt V2 и инвариантность самих блоков `StripConvNeXtBlock` к малому микробатчу `1..4` при `grad_accum` и OOM back-off; `BatchNorm2d` сохраняется в `RepConvBlock` для линейного `RepConvBlock.fuse()` и в `CoordAtt.bn1`).
  - **GRN** (RMS `sqrt(mean(x²)+ε)` с обязательным upcast в `float32`, т.к. в `FP16` при `|x| >= 256` `x²` переполняет `65504`, см. `U-29`) + **`CoordAtt`** (раздельное внимание по `X` и `Y`).
  - **`RepConvBlock`** (со strip-ветками `1×7`, `7×1` на `stride=1`): при экспорте в ONNX сворачивается в `float64` в одну свёртку `Conv2d`.
- **Bottleneck на `F_16` (`stride=16`, `AxialAttentionBlock`):**
  - Построчное и постолбцовое Self-Attention с `3×3` CPE и обучаемым **1D относительным позиционным смещением (relative distance bias с клампом `[-max_rel, +max_rel]`)** по вертикали/горизонтали (внедряется строго до `v7.0`) — на тайле `768²`/`1024²` охватывает 2–3 хоровые системы по вертикали (реальную долю систем, помещающихся в тайл по ширине и высоте при `interline=20px`, замерить на валидации до старта `v7.0`, `T-2/T-3`, `T-10`, `T-11/T-14`, `T-16`, `T-23`).

### 3.2. Декодер (`FPNUNetDecoder`, `F_16 → F_8 → F_4 → F_2 → F_1`)
- Top-down пирамида **`Resize (bilinear) + RepConvBlock + CoordAtt`** с skip-конкатенацией (без `ConvTranspose`-артефактов).
- **Deep Supervision** на масштабах `1/2`, `1/4` (`F_4`), `1/8` (при экспорте головы полностью удаляются), без потери `1–2 px` линий стана и точек «ё» от `nearest`:
  - В **`v7.0` (`softmax`, 3D `int64`-индексы):** `adaptive_max_pool2d` **нельзя** применять напрямую к целочисленным ID классов (иначе `Other=23` затрёт `Dot=18`/`Sharp=9`/`Staff=1`) — используется one-hot + `adaptive_max_pool2d` + проекция по `V6_PRIORITY_ORDER` (либо `avg_pool` по one-hot как мягкие таргеты).
  - В **`v7.5+` (`sigmoid`, `[B, 32, H, W]`):** `adaptive_max_pool2d` применяется к foreground-каналам `1..31` (для `1/8`, где шаг линеек сжимается до `2.5 px`, держится малый вес `0.4³ = 0.064` либо `max_pool` ограничивается масштабами `1/2` и `1/4`), а канал `0 (BG)` пересчитывается как `bg_ds = 1 - max(fg_ds)`.
  - **Раздельный пулинг `confidence_weight` и `overlap_weight`:** в Фазе 4 `confidence_weight` **нельзя** заранее умножать на `overlap_weight` до `adaptive_max_pool2d` (иначе `max_pool` вытянет 1 уверенный пиксель `3.0` из ячейки с 62/64 неуверенными пикселями `0.0`). `confidence_weight` даунсэмплится консервативно (`min_pool`/порог `avg_pool`), чистый `overlap_weight` — `avg_pool` (или ограниченный `max_pool`), и только после пулинга перемножается `ds_conf * ds_ow`.

### 3.3. Три специализированные головы и многотайловая склейка

```text
Вход [B, 1, H, W] (float32, бумага=1.0, чернила=0.0, interline=20px)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  AnisotropicEncoder (StripConvNeXt + RepConv + Axial F16)│
│         + Resize-RepConv-CoordAtt U-Net декодер          │
└───────────┬─────────────────────┬────────────────────────┘
            │ F_1 (full-res)      │ F_4 (stride=4, high-res)
            ▼                     ▼
   ┌────────────────┐    ┌─────────────────────────────────┐
   │ Head 1: OMR    │    │ Head 3: Встроенный OCR текста   │
   │ 32 кл. Sigmoid │    │ Width-bucketed RoIAlign(F_4)    │
   │ (v7.0: 24 Soft)│    │   в float32, H=16, W∈{48..384}  │
   ├────────────────┤    │   (в ONNX: внешний RoIAlign +   │
   │ Head 2: Geom   │    │    roi[N,C,16,W] + pad_mask)    │
   │ 8 каналов:     │    │   → Conv + Transformer + CTC    │
   │ start/end hm,  │    │   Алфавит CHORAL_ALPHABET (263) │
   │ start/end dx,dy│    └─────────────────────────────────┘
   │ (в ед. IL=20), │
   │ stem_up/down   │
   └────────────────┘
```

1. **Head 1 — OMR Segmentation (`24` канала `Softmax` в `v7.0`; `32` канала `Sigmoid` в `v7.5+`):**
   - `0..23`: базовые классы `v6` (1:1 с `constants.go`).
   - `24..31`: `Slur (24)`, `Tie (25)`, `Hairpin (26)`, `Dynamic (27)`, `Accent (28)`, `BarNumber (29)`, `ClefC (30)`, `TextDiacritic (31)`.
   - Модель всегда выдаёт **сырые логиты** (`logits`); в режиме `Sigmoid` foreground определяется по битовой маске `sigmoid(logits[1:]) >= thr` (`GridU32`), без схлопывания через `argmax`.
2. **Head 2 — Geometry & Association (`8` каналов, сырые выходы с явным контрактом активаций):**
   - `0..1` (`slur_start`, `slur_end`): логиты → `sigmoid` (гауссовы пики CenterNet на целочисленных `(round(cx), round(cy))`, `gt_peak == 1.0`, `init bias = -4.6` (`p ≈ 0.01`) во избежание стартового всплеска `neg_loss.sum()` на `768²`/`1024²`).
   - `2..3` (`slur_start_dx`, `slur_start_dy`) и `4..5` (`slur_end_dx`, `slur_end_dy`): линейный выход без активации, нормализованный на фиксированный **`TARGET_INTERLINE = 20.0 px`** (`dx = (tx - px) / 20.0`), с **2-канальной маской `geom_mask [B, 2, H, W]`** (`start_offset_valid`, `end_offset_valid`). Разделение start/end устраняет перезапись векторов на стыке последовательных лиг (`T-4`, `T-17`), а 2-канальная маска корректно обнуляет лосс на односторонних/межстраничных лигах. Известное ограничение: при коллизии «2 `start`» или «2 `end`» на одной головке применяется детерминированный приоритет (например, более короткая дуга / tie перед phrasing slur).
   - `6..7` (`stem_up`, `stem_down`): логиты → `sigmoid` (обучение с `pos_weight`, т.к. доля пикселей штилей `< 0.5%`).
3. **Head 3 — Встроенный OCR текста (`DiezaUNetV7TextHead`):**
   - **Сохраняющий пропорции width-bucketed `RoIAlign` + `key_padding_mask`:** масштабирование высоты бокса к `H_roi = 16` с сохранением пропорций глифов и группировкой по корзинам ширины `W_roi ∈ {48, 96, 192, 384}` (`T = W_roi // 4 ∈ {12, 24, 48, 96}` шагов CTC, `W_valid >= 4` округляется вверх до кратности `4` с `replicate-pad` и поканальным `LayerNorm2d` в `conv_encoder`, чтобы right-pad не загрязнял крайние валидные CTC-шаги, не смещал `BatchNorm2d` и не протекал по пространственной ширине `W` как в `GroupNorm`). Контракт `key_padding_mask`: `bool [N, T]` (`True` = паддинг), broadcast `[N, 1, 1, T]` внутри `ONNXSafeTransformerEncoderLayer`, безопасное маскирование через `torch.where` с `-1e4` (точно представимо в `FP16` и `FP32` без `-inf` при конвертации в FP16) и чистую bool-защиту (`And`/`Not` без `Where(bool)`) от полностью замаскированной строки (`W_valid >= 4`). Для длинных заголовков во всю страницу (`> 24:1`) на инференсе применяется нарезка на слова/фрагменты по вертикальным провалам чернил.
   - **Весь `RoIAlign` строго в `float32` (и в обучении, и в инференсе):** и `torchvision.ops.roi_align`, и ONNX `RoiAlign` (opset 16/17) требуют единый dtype `T1` для `X` и `rois`, поэтому в PyTorch вызывается `roi_align(f4.float(), boxes.float(), ..., aligned=True, sampling_ratio=0)` внутри `autocast(enabled=False)` (критично уже в **`BF16`-обучении на A100/H100**, где шаг `bfloat16` равен `4–8 px` на тайле `768–1024 px` и `16–32 px` на странице; в `FP16` — `2–4 px`).
   - **Экспорт ONNX opset 17 для динамического `W_roi`:** в спецификации ONNX `RoiAlign` параметры `output_height`/`output_width` — **статические INT-атрибуты**, поэтому динамический `W_roi` внутри одного узла `RoiAlign` невозможен. В проде внешний билинейный `RoIAlign` по корзинам (строгий контракт: `coordinate_transformation_mode="half_pixel"` (`-0.5`), `sampling_ratio=0`, координаты `float32` поверх сшитой `FP16 F_4`) выполняется в Go/Python, а единый динамический `dieza-v7-text.onnx` принимает `roi [N, C_f4, 16, W_roi]` и `key_padding_mask [N, T]` с динамическими осями `N`, `W_roi` и `T`.
   - Для защиты от пиков VRAM на плотных страницах в обучении действует лимит `max_text_rois_per_batch = 256` с **квотой** (до `50%` слотов под боксы с диакритикой/церковнославянским/динамикой, остальное случайно — без вытеснения базового алфавита), а на валидации/инференсе боксы прогоняются чанками по `256`. При CTC-декодировании в **обоих** декодерах (`losses.py:ctc_greedy_decode` и `dataset.py:decode_text_ctc`) токен `<unk>` декодируется как 1-символьный `'\ufffd'` (а не 5-символьная строка `"<unk>"`).
4. **Многотайловая склейка на странице (`TiledOnnxSegmenter` и Go `segment.go`):**
   - Тайл инференса согласуется с конфигом модели (`768` для `Base`, `1024` для `Large`), перекрытие — **2D-окно Ханна**.
   - Помимо `logits`, тем же окном Ханна сшиваются `geom` (в разрешении `1×`) и карта признаков **`F_4` (`stride=4`, итоговый `FP16`-буфер ≈ `100–102 MiB` для `Base` и `~135 MiB` для `Large` на странице `2500×3500`, плюс временный `FP32`-аккумулятор Ханна `~267–272 MiB` во время сшивки)**, после чего один вызов `dieza-v7-text.onnx` распознаёт все текстовые боксы страницы, включая слова на границах тайлов.

---

## 4. Функция потерь, метрики и оптимизация

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{OMR}} + \lambda_{\text{geom}} \mathcal{L}_{\text{geom}} + \lambda_{\text{text}} \mathcal{L}_{\text{text}} + \lambda_{\text{ds}} \mathcal{L}_{\text{deep\_sup}}$$

- **$\mathcal{L}_{\text{OMR}}$:** в `v7.0` — взвешенный `CrossEntropy + Softmax Tversky`; в `v7.5+` — `Focal BCE (γ=2)` + **`Multi-Label Tversky` (`α=0.3, β=0.7`, канал `0 BG` исключён из усреднения Tversky: `do_bg=False`; `fp`/`fn` считаются напрямую по `(1 - targets_oh)` и `targets_oh` без вычитания `sum(p)-tp`, устраняя `3.19%` ошибку cancellation в `FP32`, см. `U-30`)**. При фиксе `BG`-бита на полях `ScanAugmentor` канал `0` в `Focal BCE` остаётся согласованным; если в дальнейшем `BG` отключать и в `Focal BCE`, в Фазе 4 (`self_train.py`, строки `167, 181, 190`) нужно заменить чтение `probs[0]` на `1 - max(fg_probs)`.
- **Overlap-Boundary Weighting (`×3.0` во всех конфигах и по умолчанию в лоссе):** пиксели с `≥ 2` активными foreground-классами получают вес `3.0`; в Фазе 4 `confidence_weight` (`0.0` на неуверенных псевдоразмеченных пикселях) хранится отдельным тензором, пулится в Deep Supervision консервативно и только после пулинга умножается на `overlap_weight`.
- **$\mathcal{L}_{\text{geom}}$:** CenterNet Focal Loss (атомарное внедрение: целочисленные пики, `neg_loss.sum()` при `num_pos == 0` и стартовый `bias = -4.6`, иначе без `-4.6` старт взрывается до `~204k–363k`) + маскированный `Smooth L1` с **`beta = 0.1`** (пробрасывается из конфига, переход L2→L1 на `2 px` в единицах `interline`) по **2-канальной `geom_mask [B, 2, H, W]`** + взвешенный `BCEWithLogits` (`pos_weight`) на разреженных `stem_up/down` (`< 0.5%` пикселей). При `has_geom_gt = False` (реальные сканы без GT геометрии) весь `GeometryHeadLoss` (включая `neg_loss` и `stem_loss`) маскируется в `0`.
- **$\mathcal{L}_{\text{text}}$:** `CTCLoss` с точными `input_lengths` и строгим `label_smoothing = 0.0`.
- **Разделение классов кроппинга и чекпоинтинга:**
  - `RARE_CROP_CLASSES` (65% центрирования кропов): редкие знаки `v6` + все новые классы `v7` + **`Text`** (чтобы кириллические/церковнославянские слоги без верхних точек тоже попадали в целевой сэмплинг).
  - `RARE_TRACKED_CLASSES` (метрика `mIoU_rare` для `best.pt`): `Sharp, Flat, Natural, Dot, Flag` (в `v7.0`) + все новые классы `v7` (`Slur, Tie, Hairpin, Dynamic, Accent, BarNumber, ClefC, TextDiacritic`) в `v7.5+` (`BG` всегда исключён).
- **Оптимизация:** `AdamW` (`wd=1e-2`), `CosineAnnealingLR` + linear warmup, **EMA (`decay=0.999`)**, `BF16` AMP (CUDA cc `≥ 8.0` и Intel `XPU` — с фиксом `_resolve_precision` в `trainer.py`, см. `U-31`) / `FP16 + GradScaler` (CUDA cc `< 8.0`), эффективный батч `16` (`batch_size × grad_accum`), `clip_grad_norm = 1.0`.

---

## 5. Дорожная карта, перенос весов и интеграция в `dieza-omr`

### 5.1. Протокол переноса весов между фазами (`--init-from` vs `--resume`)
- `--resume <last.pt>` используется **только** для продолжения прерванного обучения того же конфига (с fail-fast ошибкой, если указанный файл не найден).
- Для перехода между фазами (`v7.0 → v7.5 → v7.8 → v8.0`) вводится **`--init-from <best.pt>`** во всех точках входа (`train.py`, `launch.py`, `train_local.py`, `vertex_entry.py`, `train.init_from` в YAML, `DiezaTrainer.load_pretrained_weights(prefer_ema=True)`):
  1. Загружает совпадающие по форме веса EMA в `model` и `ema`, сбрасывает `ema.num_updates = 0`, `start_epoch = 0`, оптимизатор, scheduler и `best_score = -inf` (устраняет баг `0` эпох при переходе `v7.8 → v8.0`).
  2. При расширении `24 → 32` классов копирует строки `[0:24]` в `omr_head.classifier` и `ds_heads.*.proj` (при смене `softmax → sigmoid` логиты `[0:24]` инициализируются со сдвигом под prior редких классов), задаёт prior bias init `-4.6` для новых классов `24..31` (иначе старт `p ≈ 0.5`) и `geom_head.proj.bias[0:2] = -4.6` (опционально 2 эпохи прогрева новых голов при замороженном бэкбоне).
  3. **Разведение веток `Base` vs `Large`:** перенос `v7.0-Base → v7.5-Large` даёт только `0.0006%` совпавших весов (`v7.0-Base → v7.5-Base` при `bottleneck=2` — `99.77%`). Поэтому поддерживаются две согласованные по ширине лестницы:
     - **Ветка `Base`** (`[48, 96, 192, 384]`, строго `bottleneck_attention_layers = 2` во всех `Base`-конфигах): `v7.0-Base → v7.5-Base`.
     - **Ветка `Large`** (`[64, 128, 256, 512]`, `bottleneck_attention_layers = 4`, конфиг `configs/v7_5_multilabel_large.yaml`): `v7.5-Large` обучается с нуля (или от `v7.0-Large`) → `100%` перенос весов энкодера и декодера в `v7.8-Large → v8.0-Large`.

### 5.2. Четыре контролируемых релиза

| Фаза | Модель | Что меняется в модели и в `dieza-omr` | Гейт приёмки (Go/No-Go) |
|---|---|---|---|
| **Фаза 1a** | **`v7.0`** *(Pure Drop-in)* | `v7-Base` (24 класса `softmax`, `V7_TO_V6_FOLD`), обучение на PDMX (`25×4` страт) + вендоренные шрифты + скан-аугментации + canary-контроль на реальных сканах с 1-го этапа. **`0` правок в Go** (`OMR_MODEL_PATH=<путь к dieza-v7-vision.onnx>`, опц. алиас `dieza-unet-v7.0.onnx`) | Честное A/B сравнение на одинаковой склейке `mean` (текущее поведение `segment.go`; флаг `blend=mean` в Python `baseline_eval.py`): строго лучше `dieza-unet-v6.onnx` на «Сосне» (исторический счёт `≥ 334/449`, с поправкой на известный баг эталона `T-sosna-bass`, 0 регрессий) и эталонах |
| **Фаза 1b** | **Окно Ханна в Go** | Отдельный точечный PR в `dieza-omr/go/internal/ml/segment.go`: 2D-окно Ханна на **всех** тайлах (включая пустые!) + замена `if c < 1 { c = 1 }` на `if c < 1e-8 { c = 1e-8 }`. Проверяется на **обеих** моделях (`v6` и `v7.0`), чтобы разделить вклад модели и вклад Ханна | Дополнительный прирост на швах тайлов (`T-11, T-14, T-16, T-23`) без затухания вероятностей на краях |
| **Фаза 2a** | **`v7.5a`** *(Multi-Label 32)* | `--init-from v7.0` *(ветка Base)* или с нуля *(ветка Large)* → только переход на **32 канала `Sigmoid`** (без Head 2, чтобы отделить эффект multi-label от геометрии), версионирование контракта выходов/порогов и проверка сохранения ≥ 2 меток в одном пикселе до Go-сборщика | Подтверждённое разделение перекрытий (`T-10`, `T-6`, `T-23`, маски `Slur`/`Tie`) без регрессий по базовым классам |
| **Фаза 2b** | **`v7.5b`** *(+ Head 2 Geom)* | `--init-from v7.5a` → подключение **Head 2 (8 каналов)**; в Go: обобщение `onnx.go` (мульти-выход, GPU providers), `GridU32` + `GeometryGrid`, сшивка `geom`, упрощение `curves.go` и `marks_accent.go` | Рост **F1 пары концов лиг + тип связи (`Slur`/`Tie`)** (включая край тайла), закрытие открытых лиг `T-1…T-23`, `T-bass13` |
| **Фаза 3** | **`v7.8`** *(Встроенный OCR)* | `--init-from v7.5b` → подключение **Head 3** (width-bucketed `RoIAlign(F_4) → CTC`), сшивка `FP16 F_4` в `segment.go`, двухшаговая замена всех **4 прямых `exec.Command("tesseract")`** (`marks_ocr.go`, `marks_labels.go`, `lyrics_header.go`, `api/passport.go`) и связанных хелперов (**10 нетестовых Go-файлов**, включая `marks.go`, `marks_words.go`, `dyn_skel.go`, `lyrics_marks.go`, `lyrics_attach.go`, `marks_chords.go`): (3a) готовые боксы; (3b) боксы по связным компонентам `Text \| TextDiacritic \| BarNumber` | Раздельный **oracle-CER** и **full-page predicted-box CER** (с пропусками/вставками) `< 2%` на кириллице, церковнославянском и диакритике, `0` потерь `ё` (`T-yo`), отбор из top-2..3 кандидатов по MusicXML, отключение `tesseract` |
| **Фаза 4** | **`v8.0`** *(Real-Scan Noisy Student)* | `--init-from v7.8` → `10` эпох на `MixedSyntheticRealDataset` (`70%` синтетика + `30%` реальные сканы, приведённые к `TARGET_INTERLINE = 20 px`; размер модели фиксирован — не менять ширину и долю реальных данных в одном запуске!): ручная проверка выборки псевдоразметки до запуска, сохранение `confidence_weight` (`valid_mask.png`), маскирование `has_geom_gt=False`, строгое исключение dev/test и `cvat_top_k=30` из автошардов до записи `.tar`, обратный импорт через `scripts/import_cvat.py` | Подтверждённое качество на отложенных реальных хоровых сканах и фото с телефона |

---

## 6. Инфраструктура обучения и инженерные гейты

### 6.1. Данные и совместная работа (`MasterErik` + `ddkolja`)
- **Генерация шардов:** возобновляемый (resumable по `score_id`/шардам) Python-билдер `scripts/prepare_pdmx.py` (запуск через `scripts/train_local.py --build-pdmx --max-scores 8000 --build-only`, с чтением параметров `data.*` из `--config`). Формат: WebDataset `.tar` по 100 страниц (`gray.png`, `mask.u32.zlib`, `meta.json`, `stem_dir.png`, в Фазе 4 — `valid_mask.png`).
- **Амортизация CPU-декомпрессии:** `ChoralOmrDataset` извлекает `2–4` кропа с одной распакованной страницы (или держит мини-кэш в воркере), чтобы не упираться в `zlib`/PNG на `A100`/`H100`; упрощённый фолбэк `TarShardOMRDataset` в `train.py` отключается в пользу жёсткой проверки `dieza_unet_v7.data`.
- **Общие ресурсы:** код — `MasterErik/dieza-unet` (`main`); общий Google Drive `dieza-unet-v7` (в `shards/{train,val,test}` лежит пересобранный без утечек пробный набор на `600` стр. / `201` партитуру: `train 436`, `val 97`, `test 67` — для отладки и smoke-тестов).

### 6.2. Три среды обучения (подробно — [TRAINING.md](TRAINING.md))

| Среда | Роль | Железо | Этапы | Точка входа |
|---|---|---|---|---|
| **Локальная рабочая станция** | **основное обучение** | GPU `64 ГБ` (CUDA / ROCm / XPU / MPS) | сборка полного датасета PDMX; Фазы `v7.0`, `v7.5` (и `v7.8`/`v8.0` при `8 × 2`) | `scripts/train_local.py` |
| **Vertex AI (кредиты Google AI Ultra)** | тяжёлые прогоны | `A100 40/80 ГБ`, `H100 80 ГБ` (1 GPU, `on-demand` / `spot` / `flex-start`) | Фазы `v7.5-Large`, `v7.8-Large`, `v8.0` | `scripts/vertex_submit.py` → `scripts/vertex_entry.py` |
| **Google Colab (бесплатный)** | только smoke / проба | `T4 16 ГБ` | быстрая проверка свежего `main` | `notebooks/train_colab.ipynb` |

- **Надёжный чекпоинтинг в Vertex AI (включая Spot VM):** в `pyproject.toml` и `docker/vertex/Dockerfile` добавляется `google-cloud-storage` SDK (`U-26`). Запись `last.pt` (`~256 МБ` Base, `~653–869 МБ` Large), `history.jsonl` и стейджинг ONNX-экспортов ведутся на локальный SSD VM (`/tmp/dieza/run`), локальный `best.pt` копируется через `shutil.copy2` без двойной сериализации, а в `gs://<bucket>/runs/<name>` асинхронно выгружается **только `last.pt`** (и `history.jsonl`), тогда как на `*BEST*`-эпохах `best.pt` создаётся **серверным `bucket.copy_blob` / `rewrite`** внутри GCS (иначе одновременная заливка `last.pt + best.pt = 1.30–1.74 ГБ` не укладывается в 30-секундный Spot grace period). И `vertex_entry.py`, и `train.py` перехватывают `SIGTERM`/`SIGINT` и гарантированно выполняют `join()` фоновой выгрузки с дедлайном `< 30 с`.

### 6.3. Обязательные гейты качества перед релизом
1. **Детерминированная валидация и наблюдаемость (полная спецификация — [MONITORING.md](MONITORING.md)):** валидация идёт по фиксированной сетке тайлов (без случайного джиттера кропов от эпохи к эпохе); в `history.jsonl` пишутся `val_loss_{omr,geom,text}`, метрики Head 2 (F1 отдельных концов, **F1 пары концов + тип связи `Slur`/`Tie`** включая обрезанные краем тайла, MAE offset в px, IoU направления штилей) и оба OCR-показателя — **oracle-CER** (на GT-боксах) и **full-page predicted-box CER** (в Python поверх `extract_candidate_text_boxes` с учётом пропусков и вставок) + пары `gt_texts / decoded_texts`; с самого первого этапа (`v7.0`) каждые 5 эпох гоняется canary-проверка на 2–3 реальных сканах (`--holdout-scans-dir`), а перед приёмкой сравниваются 2–3 лучших чекпоинта по итоговому MusicXML.
2. **Экспорт ONNX (`opset 17`) и честная квантизация (`scripts/export_model.py`):**
   - `RepConvBlock.fuse()` (без `StripConvNeXtBlock.fuse()`) + удаление Deep Supervision → паритет `PyTorch EMA vs ORT < 1e-4` на **боевых формах тайлов** (`768×768`, `1024×1024` и краевом `512×768`). Артефакты: `dieza-v7-vision.onnx` (и `dieza-v7-text.onnx` при `split_text_onnx: true`).
   - **`FP16`** (для GPU): для `dieza-v7-text_fp16.onnx` `RoIAlign` вынесен наружу в Go/Python в `float32` (контракт `half_pixel`, `sampling_ratio=0`), а при встроенном `RoIAlign` защищён через `op_block_list=["RoiAlign"]`.
   - **`INT8 QDQ`** (для CPU-fallback): **калиброванная статическая по-канальная QDQ-квантизация** (`quantize_static`, `QuantFormat.QDQ`, `per_channel=True` на 64–128 валидационных тайлах через CLI `--calib-dir`) вместо медленной динамической `ConvInteger`, с **`op_types_to_quantize=["Conv"]`** и программным сбором точных имён ONNX-узлов для исключения (входной/выходной `Conv`, `AxialAttention` / `RoIAlign` при расширении на `MatMul` — т.к. в ONNX-графе `LayerNorm2d`/`GRN`/`SiLU`/`GELU` развёрнуты в примитивы `ReduceMean/Pow/Sqrt/Div/Erf/Sigmoid/Mul`). Калибровка, паритет и автогейт (отбраковка при просадке `mIoU_rare > 0.5%` или если `INT8` медленнее `FP32` на CPU) выполняются строго на боевых тайлах `768²`/`1024²`.
3. **Приёмка в `dieza-omr`:** прогон `go test ./test/sosna_eval`, `probev36` (`PROBE_CHORDS=1`) и всех отложенных эталонов (Висков, Архангельский, Сисаск, «You Raise Me Up»).

---

## 7. Приоритетный бэклог правок кода по итогам аудита

Полный учёт найденных и устранённых проблем ведётся в **[docs/trouble.md](trouble.md)** (`U-01`…`U-31`, `U-F01`…`U-F06`). Все Python/Docker/конфиг-пункты ниже (**29 из 31**) реализованы в репозитории `dieza-unet`; открытыми остаются только правка Go (`U-23`, отдельный PR в `dieza-omr` в Фазе 1b) и опция `header/footer: auto` (`U-28`, заблокирована до парсера `pgHead`/`pgFoot`).

- **До генерации полного датасета PDMX (выполнить один раз, чтобы не перерендерить 25–30k страниц под Фазу 2/3):**
  1. `[x]` Добавить все **26 закрытых романсов OpenScore Lieder** (`4945676`…`6772888` из `ddkolja/dieza-omr/testsets/closed.json`) в блоклист `pdmx_filter.py` (JSON-список `configs/holdout_closed.json`, группировка по обоим `song_id` + `best_arrangement` и `artist_name`, `U-24`).
  2. `[x]` Вендорить `.ttf`/`.otf`-шрифты (`Tinos`, `PT Serif`, `DejaVu Serif`, `Charis SIL`, `Leipzig`, `Bravura`) в `assets/fonts/` и `docker/vertex/Dockerfile`, передавать `font_dirs` в `resvg_py` + fail-fast проверка чернил (`U-01`); валидировать SMuFL-шрифты Verovio и зафиксировать 2 встроенных шрифта в конфигах (`U-03`).
  3. `[x]` Включить `svgAdditionalAttribute` (`slur@startid`, `slur@endid`, `tie@startid`, `tie@endid`, `staff@n`) и обработку `spanning` в `svg_renderer.py`, разделить смешанные `<words>+<dynamics>` (`U-27`), починить ширину кириллических боксов и убрать прямоугольный fallback в `TextDiacritic` (по объединению `Text | Dynamic | BarNumber`, включая `prepare_pdmx.py`, `U-02`, `U-07`). `[ ]` Не включать `header/footer: auto` до парсера `pgHead`/`pgFoot` (`U-28`).
  4. `[x]` Сделать `prepare_pdmx.py --build-shards` возобновляемым, исправить квоту `min_eval_target` и счётчик после рендера, добавить чтение `data.*` из `--config` (`U-06`).
- **До старта Фазы 1 (`v7.0`):**
  1. `[x]` Сделать валидацию в `ChoralOmrDataset` детерминированной, добавить `'Text'` в `RARE_CROP_CLASSES`, удалить `TarShardOMRDataset` из `train.py`, починить `fill=0 → BG` и варп алиасов `*_xy` в `ScanAugmentor` (`U-04`, `U-05`).
  2. `[x]` Перевести `StripConvNeXtBlock` на `LayerNorm2d` (без `StripConvNeXtBlock.fuse()`), добавить `float32` upcast в `GRN` (`U-29`), добавить 1D relative bias с клампом в `AxialAttentionBlock` (до заморозки весов `v7.0`), исправить Deep Supervision downsampling (с раздельным консервативным пулингом `confidence_weight` и `overlap_weight`) и `FP32` cancellation в `FocalTverskyLoss` (`U-08`, `U-09`, `U-11`, `U-30`), починить Intel `XPU` BF16 AMP в `trainer.py` (`U-31`).
  3. `[x]` Добавить `google-cloud-storage` в `pyproject.toml`/`Dockerfile` (`U-26`), локальный SSD-чекпоинтинг с асинхронным GCS-синком `last.pt`, серверной копией `best.pt`, стейджингом экспортов и `SIGTERM`-flush в `train.py` и `vertex_entry.py` (`U-19`); добавить `--holdout-scans-dir` canary с 1-го этапа и замер доли систем в тайле (`U-25`); в `export_model.py`/`quantize.py` перевести паритет/бенчмарк на `768²`/`1024²` и статический `INT8 QDQ` (`op_types_to_quantize=["Conv"]` + `--calib-dir` + гейт, `U-21`).
  4. `[ ]` В `dieza-omr` (`segment.go`, Фаза 1b, отдельным опытом на `v6` и `v7.0`): окно Ханна на всех тайлах (включая пустые) + `if c < 1e-8 { c = 1e-8 }` (`U-23`).
- **До старта Фазы 2 (`v7.5a` → `v7.5b`):**
  1. `[x]` Реализовать `--init-from` (`load_pretrained_weights` со срезом `24 → 32`, prior bias init `24..31`, сбросом `ema.num_updates = 0`, fail-fast на `--resume`/`--init-from`), добавить `configs/v7_5_multilabel_large.yaml` и выровнять ветки (`Base` `bottleneck=2` vs `Large` `bottleneck=4`) (`U-18`).
  2. `[x]` **`v7.5a` (Multi-Label):** исключить `BG (0)` из Sigmoid Tversky (`do_bg=False`, синхронизировав с `self_train.py:167,181,190`), поддержать lossless multi-label `mask_u32` без `argmax` (`U-10`, `U-22`).
  3. `[x]` **`v7.5b` (+ Head 2):** атомарно внедрить целочисленные CenterNet-пики (с клампом к границам), `init bias = -4.6` и `neg_loss.sum()`; перевести Head 2 на `8` каналов, 2-канальную `geom_mask [B, 2, H, W]`, нормализацию на `TARGET_INTERLINE = 20.0` (`smooth_l1_beta = 0.1` из конфига), `pos_weight` для `stem_up/down`, гейтинг всего `GeometryHeadLoss` по `has_geom_gt` и метрику **F1 пары концов + тип связи** (`U-12`, `U-13`, `U-14`, `U-25`).
- **До старта Фазы 3 (`v7.8`):**
  1. `[x]` Перевести весь `roi_align` в `float32` (`f4.float()`, `boxes.float()`, `aligned=True`, `sampling_ratio=0`, `autocast(enabled=False)` — критично уже для `BF16`-обучения) (`U-16`).
  2. `[x]` Перевести Head 3 на width-bucketed `RoIAlign` (`W_roi ∈ {48, 96, 192, 384}`, `W_valid >= 4` кратно `4`, `LayerNorm2d` в `conv_encoder`) + специфицированный `key_padding_mask` (`bool`, `True=pad`, `[N,1,1,T]`, `-1e4`, bool `And`/`Not` без `Where(bool)`) в `ONNXSafeTransformerEncoderLayer` + `input_lengths`, с экспорт-обёрткой `(roi, key_padding_mask)` и динамической осью `T` для внешнего `RoIAlign` (`half_pixel`, `sampling_ratio=0`) (`U-15`).
  3. `[x]` Добавить квотированный `max_text_rois_per_batch = 256`, заменить `"<unk>"` на `'\ufffd'` в обоих CTC-декодерах (`losses.py` и `dataset.py`) и считать раздельно oracle-CER и full-page predicted-box CER в Python (`U-17`, `U-25`); добавить сшивку `geom` и `FP16 F_4` окном Ханна в `TiledOnnxSegmenter` (`U-22`).
- **До старта Фазы 4 (`v8.0`):**
  1. `[x]` Подключить `MixedSyntheticRealDataset` (`--real-train-dir`, `set_epoch`), починить `extract_candidate_text_boxes` (по биту 22 `mask_u32`), `pseudo_label.py` (рескейл к `TARGET_INTERLINE`, `tile_size=1024`, запись `valid_mask.png`, фильтрация `cvat_top_k` до записи шардов), `self_train.py` (8 каналов + 2-канальная `geom_mask` + раздельный `confidence_weight` + lossless multi-label CVAT) и добавить `scripts/import_cvat.py` (`U-20`).
