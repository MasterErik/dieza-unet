# AGENTS.md — Инструкции для агентов (`dieza-unet-v7+`)

## Назначение репозитория
R&D и обучение нового поколения собственной OMR-модели **`dieza-unet-v7+`** (GPU-обучение на локальной карте 64 ГБ и в Vertex AI, Multi-Label сегментация нот, геометрия лиг/штилей, встроенный слой распознавания хорового текста, экспорт в `ONNX opset 17`).

- Полный план и фазы (`v7.0` → `v7.5` → `v7.8` → `v8.0`): **[docs/DIEZA_UNET_V7_PLAN.md](docs/DIEZA_UNET_V7_PLAN.md)**.
- Реестр найденных и устранённых проблем репозитория `dieza-unet`: **[docs/trouble.md](docs/trouble.md)** (обновлять сразу при обнаружении нового бага и после его исправления с указанием коммита и проверки).
- Базовая рабочая модель прода: **`dieza-unet-v6.onnx`** (соседний репозиторий `C:\go\dieza-omr`, там же локальный `models/dieza-unet-v3.onnx` и реестр проблем прода `docs/trouble.md`).
- Архив отклонённых VLM-пилотов Этапа 0: `docs/archive/`.

## Профиль локальной машины
- **ОС:** Windows (PowerShell 5.1)
- **GPU:** `AMD Radeon RX 6600` (8 ГБ VRAM; **NVIDIA CUDA отсутствует**)
- **RAM:** 15.9 ГБ
- **Python / менеджер пакетов:** `uv` (`cpython-3.11.15-windows-x86_64-none`)
- **Обучение:** три среды (см. [docs/TRAINING.md](docs/TRAINING.md)) — основная локальная рабочая станция с GPU `64 ГБ` (`scripts/train_local.py`), тяжёлые прогоны в **Vertex AI** на `A100` / `H100` (`scripts/vertex_submit.py`), **Google Colab** — только smoke / пробные прогоны; эта машина (`RX 6600`) используется для разработки, тестов и верификации ONNX.

## Жёсткие правила и ограничения
Без отдельного подтверждения пользователя **запрещено**:
- Изменять продакшн-код или модели в соседнем репозитории `C:\go\dieza-omr`.
- Добавлять чужие предобученные веса в продуктовые ONNX-артефакты (политика собственных весов; данные `PDMX` — Public Domain / CC0).
- Загружать защищённые авторским правом партитуры во внешние облачные API или публичные репозитории.
- Коммитить датасеты, веса (`.onnx`, `.pt`, `.tar`), виртуальные окружения (`.venv/`) и секреты (`HF_TOKEN`, токены Drive/Colab).
- Выполнять глобальный `pip install -U` — использовать `uv venv` и `pyproject.toml`.

## Критерии качества при разработке
- Индексы классов `0..23` в `src/dieza_unet_v7/constants.py` **обязаны** 1-в-1 совпадать с `C:\go\dieza-omr\go\internal\ml\constants.go`.
- Любой экспорт `.onnx` обязан проходить проверку паритета `PyTorch vs onnxruntime` (`max_abs_diff < 1e-4`) до переноса в `dieza-omr`.

<!-- pane-agent-context:start -->
## Pane

This repository is used with [Pane](https://runpane.com). Drive it with the CLI or the `pane` MCP server.

Pane: one per feature (one worktree, one branch). Before creating one, find the feature's Pane (`runpane panes list --json`, match the branch) and create one only when none exists. Tab: reviews, review reruns, QA, fixes and follow-ups for a feature go in new tabs in its Pane (`runpane panels create --pane <id>`), never a new Pane or a plain `git worktree`. With the MCP tools, open a tab with `panels_create`, or `agents_start` with `pane`.

When you need the person (a choice, an approval, a short answer), call the `notify` MCP tool (or `runpane notify`) instead of asking in the terminal. If it returns `waiting`, call it again with `resume`; if it returns `unavailable`, ask in the terminal. Claude's own card (AskUserQuestion) is only for a quick question in the chat the person is typing in, about their latest message, that steers only this turn; everything else is an approval card, and Codex and other agents always use one. A worker in a Pane Session (`PANE_SESSION_DIR` set, `PANE_ORCHESTRATION_SESSION_ID` unset) doesn't call `notify`: it reports blocked to its orchestrator with `runpane report --state blocked --question "<question>"`. Its orchestrator relays that card with `runpane notify --relays <item> ...`, the answer goes straight to the worker's tab, and the orchestrator records it with `runpane inbox ack <item> --decision <D-n>`. For an API key, token or password, call `secrets_request` (or `runpane secrets request`), never `ask`; if that returns `unavailable`, ask the person to save it in Pane under Settings > Secrets. For a secret from 1Password, call `secrets_lease` (or `runpane secrets lease`) and wait; on `SECRET_LEASE_ENDED`, run the next step it names.

To free disk or memory, run `runpane machine health` and delete only with `runpane machine cleanup` (a dry run until `--yes`), never `rm`. Put QA roots and test instances in the Pane's scratch folder (`$PANE_SCRATCH_DIR`).

CLI: `npm i -g runpane` (or `npx --yes runpane@latest`), then `runpane doctor --json`. Full command reference: `runpane agent-context --json`.

Devices: the `device_*` MCP tools (or `runpane devices`) open an iOS simulator or Android emulator as a tab in the calling Pane, then drive it. `runpane docs read --doc docs/DEVICES.md` has the rest.

Browser work in Pane: for any work in a web page (opening it, reading a signed-in page, clicking, typing, screenshots, checking your own change), use Pane's browser tools, browser_* or runpane browser. They drive Pane's browser, which is shared with the person and signed in as them. Use another browser tool (Claude in Chrome, Playwright MCP, a Playwright or Puppeteer script, curl on a page that needs sign-in) only when browser_* is unavailable, when it fails twice on the same step, or when the person names that tool. Public pages you only need to read may use web fetch.

MCP: packaged Pane registers a stdio server named `pane` with Claude Code, Codex, and Cursor. Check the connection with `claude mcp list`, `codex mcp list`, or `agent mcp list`. Cursor may ask you to enable `pane` with `agent mcp enable pane`. If tools are missing, add it in the agent's MCP settings: Claude Code `claude mcp add --scope user pane -- npx --yes runpane@latest mcp`; Codex (`~/.codex/config.toml`) table `[mcp_servers.pane]` with `command = "npx"` and `args = ["--yes", "runpane@latest", "mcp"]`; Cursor (`~/.cursor/mcp.json`) uses `mcpServers.pane` with the same `npx` command and args; any other stdio client uses them too.
<!-- pane-agent-context:end -->
