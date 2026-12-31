# AGENTS.md — `dieza-unet-v7+`

R&D, обучение и экспорт `ONNX opset 17` собственной OMR-модели (сегментация нот, геометрия лиг/штилей, хоровой OCR).

- План (`v7.0` → `v8.0`): [docs/DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md)
- Проблемы репо: [docs/trouble.md](docs/trouble.md) — обновлять при находке и фиксе бага (с коммитом и проверкой).
- Бейзлайн: `dieza-unet-v6.onnx`.

## Среда
- Эта машина: Windows (PowerShell 5.1), `AMD Radeon RX 6600` (8 ГБ VRAM, без CUDA), 15.9 ГБ RAM, `uv` (Python 3.11) — только разработка, тесты и верификация ONNX.
- Обучение: локальный GPU 64 ГБ (`scripts/train_local.py`), Vertex AI A100/H100 (`scripts/vertex_submit.py`), Colab — только smoke. См. [README.md](README.md).

## Жёсткие правила
Без подтверждения пользователя **запрещено**:
- Добавлять чужие предобученные веса в продуктовые ONNX-артефакты (данные `PDMX` — CC0 / Public Domain).
- Загружать защищённые авторским правом партитуры во внешние API или публичные репо.
- Коммитить датасеты, веса, `.venv` и секреты (`HF_TOKEN`, токены Drive/Colab).
- Запускать глобальный `pip install -U` (использовать `uv venv` и `pyproject.toml`).

## Критерии качества
- Индексы базовых классов `0..23` в `src/dieza_unet_v7/constants.py` фиксированы для совместимости с `v6` (`V7_CLASSES[:24] == V6_CLASSES`).
- Любой экспорт `.onnx` должен пройти паритет `PyTorch vs onnxruntime` (`max_abs_diff < 1e-4`).

<!-- pane-agent-context:start -->
## Pane
One Pane per feature (reviews/fixes as tabs, never plain `git worktree`). Use `$PANE_SCRATCH_DIR` and `runpane machine cleanup`, `notify` for approvals, `secrets_request`/`secrets_lease` for secrets, and the `pane` skill or `runpane agent-context --json` for details.
<!-- pane-agent-context:end -->
