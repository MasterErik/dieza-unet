"""Modular training telemetry, canonical JSONL logging, TensorBoard/DVCLive sinks, alerting, and heartbeat watchdog (Stages M1-M3).

See ``docs/MONITORING.md`` and ``docs/MONITORING_REVIEW.md`` for the canonical schemas of:
  - ``run_manifest.json`` — run lineage, attempt_id, git/config/dataset fingerprints, schema versions
  - ``steps.jsonl``       — intra-epoch optimization & hardware telemetry every N optimizer steps
  - ``epochs.jsonl``      — per-epoch canonical record with anchor/phase metrics and raw TP/FP/FN stats
  - ``alerts.jsonl``      — local alert audit log (NaN steps, non-finite loss, forecast alerts, SIGTERM)
  - ``heartbeat.json``    — atomic liveness & remote checkpoint sync visibility for external watchdogs
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import math
import numbers
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

logger = logging.getLogger(__name__)

LOG_SCHEMA_VERSION = 1
METRIC_SCHEMA_VERSION = 1
HEARTBEAT_SCHEMA_VERSION = 1

HEARTBEAT_TERMINAL_STATES: frozenset[str] = frozenset({"finished", "interrupted", "aborted"})
HEARTBEAT_SLOW_STATES: frozenset[str] = frozenset({"validate", "canary"})

DEFAULT_ALERT_STATUSES: tuple[str, ...] = (
    "RED_DIVERGENCE",
    "RED_UNDERPERFORM",
    "YELLOW_DOMAIN_DRIFT",
)

_DVCLIVE_MANIFEST_PARAM_KEYS: tuple[str, ...] = (
    "experiment",
    "phase",
    "profile",
    "activation",
    "num_classes",
    "num_params",
    "init_mode",
    "change_tag",
    "change_category",
    "git_sha",
    "config_hash",
)

_FORECAST_SCALAR_KEYS: tuple[str, ...] = (
    "expected_now",
    "pred_final",
    "pred_final_std",
    "z_score",
    "gate_reach_prob",
    "roi_per_gpu_hour",
    "overfitting_gap",
)

_OCR_PHASE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "oracle_cer",
        "oracle_wer",
        "pred_box_cer",
        "box_f1",
        "diacritic_acc",
        "ctc_blank_ratio",
    }
)

_ALERT_FORBIDDEN_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "path",
        "filepath",
        "dirpath",
        "dir",
        "folder",
        "file",
        "filename",
        "files",
        "holdout",
        "image",
        "images",
        "img",
        "imgs",
        "png",
        "jpg",
        "jpeg",
        "tif",
        "tiff",
        "webp",
        "bmp",
        "pdf",
        "bytes",
        "byte",
        "blob",
        "base64",
        "b64",
        "buffer",
        "lyric",
        "lyrics",
        "transcript",
        "token",
        "secret",
        "password",
        "passwd",
        "apikey",
        "webhook",
        "url",
        "uri",
        "auth",
        "authorization",
        "cookie",
        "cookies",
        "overlay",
        "overlays",
        "visual",
        "visuals",
    }
)

_ALERT_FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "path",
    "filepath",
    "filename",
    "holdout",
    "base64",
    "lyric",
    "ocr_word",
    "worst_word",
    "pred_text",
    "gt_text",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "webhook",
    "raw_stats",
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_URI_SCHEME_RE = re.compile(r"^(?:file|gs|s3|http|https|ftp|data|gdrive):", re.IGNORECASE)
_FILE_EXT_RE = re.compile(
    r"\.(?:png|jpe?g|webp|tiff?|bmp|pdf|svg|tar|gz|zip|pt|pth|onnx|ckpt|"
    r"ya?ml|jsonl?|py|txt|csv|xml|mxl|mei|musicxml)\b",
    re.IGNORECASE,
)
_MAX_ALERT_SCALARS = 32
_MAX_ALERT_STR_LEN = 160

_SYNC_URI_RE = re.compile(
    r"(?:file|gs|s3|http|https|ftp|gdrive)://[^\s'\",;)}\]]+",
    re.IGNORECASE,
)
_SYNC_DATA_URI_RE = re.compile(r"\bdata:[^\s'\",;)}\]]+", re.IGNORECASE)
_SYNC_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)}\]]+")
_SYNC_UNC_PATH_RE = re.compile(r"\\\\[^\s'\",;)}\]]+")
_SYNC_UNIX_PATH_RE = re.compile(r"(?:^|(?<=[\s(\['\":=,]))(?:~|\.\.?)?/[^\s'\",;)}\]]+")
_SYNC_FILE_TOKEN_RE = re.compile(
    r"[^\s'\",;)}\]]+\.(?:png|jpe?g|webp|tiff?|bmp|pdf|svg|tar|gz|zip|pt|pth|onnx|ckpt|"
    r"ya?ml|jsonl?|py|txt|csv|xml|mxl|mei|musicxml)\b",
    re.IGNORECASE,
)
_SYNC_AUTH_SCHEME_RE = re.compile(r"\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_SYNC_SECRET_KV_RE = re.compile(
    r"\b(token|secret|password|passwd|api[_-]?key|authorization|auth|cookie)(\s*[=:]\s*)[^\s,;)}\]]+",
    re.IGNORECASE,
)

VALID_CHANGE_CATEGORIES: frozenset[str] = frozenset(
    {
        "baseline",
        "data",
        "architecture",
        "loss",
        "head",
        "hyperparams",
        "metric_formula",
        "postprocess",
    }
)

_CANONICAL_GRAD_GROUPS: tuple[str, ...] = (
    "encoder",
    "decoder",
    "omr",
    "geom",
    "ds",
    "text",
)


def compute_config_hash(cfg: Mapping[str, Any]) -> str:
    """Return a deterministic ``sha256:<hex>`` fingerprint of a YAML config mapping."""
    payload = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def compute_dataset_fingerprint(
    data_dir: str | Path | None,
    *,
    label: str | None = None,
) -> str:
    """Compute a fast deterministic fingerprint over ``*.tar`` shard filenames and byte sizes."""
    if data_dir is None:
        return label or "synthetic"
    p = Path(data_dir)
    if not p.is_dir():
        return label or f"missing:{p.name}"
    tars = sorted(p.glob("*.tar"))
    if not tars:
        return label or f"empty:{p.name}"
    h = hashlib.sha256()
    for fp in tars:
        try:
            sz = fp.stat().st_size
        except OSError:
            sz = -1
        h.update(f"{fp.name}:{sz}\n".encode())
    return f"shards:{len(tars)}:{h.hexdigest()[:16]}"


def get_git_metadata(cwd: str | Path | None = None) -> dict[str, Any]:
    """Safely capture short git SHA, branch, and dirty flag (never fails outside a git repo)."""
    repo_cwd = str(cwd) if cwd is not None else str(Path(__file__).resolve().parents[3])

    def _run_git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=repo_cwd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    sha = _run_git("rev-parse", "--short=12", "HEAD")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    porcelain = _run_git("status", "--porcelain")
    dirty: bool | None = bool(porcelain) if porcelain is not None else None
    return {
        "git_sha": sha,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def infer_phase_label(cfg: Mapping[str, Any]) -> str:
    """Infer a concise phase label (e.g. ``v7.0``, ``v7.5``, ``v7.8``, ``v8.0``) from config."""
    exp = str(cfg.get("experiment", "")).lower()
    for token, label in (
        ("v8_0", "v8.0"),
        ("v8.0", "v8.0"),
        ("v7_8", "v7.8"),
        ("v7.8", "v7.8"),
        ("v7_5b", "v7.5b"),
        ("v7_5a", "v7.5a"),
        ("v7_5", "v7.5"),
        ("v7.5", "v7.5"),
        ("v7_0", "v7.0"),
        ("v7.0", "v7.0"),
    ):
        if token in exp:
            return label
    phase = cfg.get("phase")
    return f"phase_{phase}" if phase is not None else "unknown"


def _parse_attempt_id(value: Any, *, default: int = 1) -> int:
    """Parse a positive 1-based attempt identifier, returning ``default`` if missing or invalid."""
    if value is None or isinstance(value, bool):
        return max(1, int(default))
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return max(1, int(default))
    return parsed if parsed >= 1 else max(1, int(default))


def resolve_next_attempt_id(out_dir: str | Path) -> int:
    """Determine the 1-based ``attempt_id`` for a run directory.

    Inspects ``<out_dir>/run_manifest.json`` if present: reads ``attempt_id`` (defaulting to
    ``1`` if absent or invalid) and returns ``attempt_id + 1`` for a resumed run, or ``1`` for
    a fresh run directory without an existing manifest.
    """
    manifest_path = Path(out_dir) / "run_manifest.json"
    if not manifest_path.is_file():
        return 1
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 1
    if not isinstance(data, Mapping):
        return 1
    prev_attempt = _parse_attempt_id(data.get("attempt_id"), default=1)
    return prev_attempt + 1


def _sanitize_sync_error(
    error: str | BaseException | None,
    *,
    max_len: int = _MAX_ALERT_STR_LEN,
) -> str | None:
    """Sanitize a sync error message to a short single-line string without paths, URIs, or secrets."""
    if error is None:
        return None
    raw = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    text = re.sub(r"[\r\n\t\x00]+", " ", raw).strip()
    if not text:
        return None
    text = _SYNC_URI_RE.sub("<redacted_uri>", text)
    text = _SYNC_DATA_URI_RE.sub("<redacted_uri>", text)
    text = _SYNC_WIN_PATH_RE.sub("<redacted_path>", text)
    text = _SYNC_UNC_PATH_RE.sub("<redacted_path>", text)
    text = _SYNC_UNIX_PATH_RE.sub("<redacted_path>", text)
    text = _SYNC_FILE_TOKEN_RE.sub("<redacted_file>", text)
    text = _SYNC_AUTH_SCHEME_RE.sub(r"\1 <redacted_secret>", text)
    text = _SYNC_SECRET_KV_RE.sub(r"\1\2<redacted_secret>", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    limit = max(16, int(max_len))
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def _parse_utc_iso(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC ``datetime`` (or ``None`` if invalid)."""
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _is_pid_alive(pid: int) -> bool:
    """Return ``True`` if a local OS process with ``pid`` is currently running (Windows & POSIX)."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited_info = 0x1000
        still_active = 259
        error_access_denied = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(process_query_limited_info, False, pid)
        if not handle:
            return ctypes.get_last_error() == error_access_denied
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) == 0:
                return False
            return int(exit_code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def build_run_manifest(
    *,
    cfg: Mapping[str, Any],
    out_dir: str | Path,
    device: torch.device | str,
    precision: str,
    init_mode: str = "scratch",
    init_source_path: str | Path | None = None,
    transfer_ratio: float | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    existing_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical ``run_manifest.json`` payload (docs/MONITORING.md §3.4)."""
    out_path = Path(out_dir)
    meta = dict(extra_meta) if extra_meta is not None else {}
    mon_cfg = cfg.get("monitoring", {}) if isinstance(cfg.get("monitoring"), Mapping) else {}
    git_meta = get_git_metadata()
    now_utc = datetime.now(UTC).isoformat()

    parent_run_id = meta.get("parent_run_id")
    if parent_run_id is None and init_source_path is not None and init_mode == "init_from":
        parent_run_id = Path(init_source_path).parent.name

    change_tag = meta.get("change_tag") or mon_cfg.get("change_tag")
    change_category = meta.get("change_category") or mon_cfg.get("change_category")
    notes = meta.get("notes") or mon_cfg.get("notes")

    created_at = (
        str(existing_manifest["created_at_utc"])
        if existing_manifest and existing_manifest.get("created_at_utc")
        else now_utc
    )
    resumed_count = int(existing_manifest.get("resumed_count", 0)) if existing_manifest else 0
    if init_mode == "resume":
        resumed_count += 1

    if meta.get("attempt_id") is not None:
        attempt_id = _parse_attempt_id(meta.get("attempt_id"), default=1)
    elif existing_manifest and init_mode == "resume":
        prev_default = max(1, int(existing_manifest.get("resumed_count", 0)) + 1)
        prev_attempt = _parse_attempt_id(existing_manifest.get("attempt_id"), default=prev_default)
        attempt_id = prev_attempt + 1
    else:
        attempt_id = 1

    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), Mapping) else {}
    manifest: dict[str, Any] = {
        "schema_version": LOG_SCHEMA_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "run_id": str(meta.get("run_id") or out_path.name),
        "attempt_id": attempt_id,
        "created_at_utc": created_at,
        "updated_at_utc": now_utc,
        "experiment": str(cfg.get("experiment", "unnamed")),
        "phase": str(meta.get("phase") or infer_phase_label(cfg)),
        "profile": str(cfg.get("profile", "unknown")),
        "environment": str(meta.get("environment") or os.environ.get("DIEZA_ENV") or "local"),
        "device": str(device),
        "precision": str(precision),
        "num_classes": int(model_cfg.get("num_classes", 24)),
        "num_params": int(meta["num_params"]) if meta.get("num_params") is not None else None,
        "num_train_samples": int(meta["num_train_samples"]) if meta.get("num_train_samples") is not None else None,
        "activation": str(model_cfg.get("activation", "softmax")),
        "geom_head": bool(model_cfg.get("geom_head", False)),
        "text_head": bool(model_cfg.get("text_head", False)),
        **git_meta,
        "config_path": str(meta["config_path"]) if meta.get("config_path") is not None else None,
        "config_hash": compute_config_hash(cfg),
        "dataset_fingerprint": str(meta.get("dataset_fingerprint") or "unknown"),
        "val_fingerprint": str(meta.get("val_fingerprint") or "unknown"),
        "parent_run_id": parent_run_id,
        "init_mode": str(init_mode),
        "init_source_path": str(init_source_path) if init_source_path is not None else None,
        "transfer_ratio": round(float(transfer_ratio), 6) if transfer_ratio is not None else None,
        "resumed_count": resumed_count,
        "change_tag": str(change_tag) if change_tag is not None else None,
        "change_category": str(change_category) if change_category is not None else None,
        "notes": str(notes) if notes is not None else None,
    }
    if existing_manifest and init_mode == "resume":
        # Preserve original lineage metadata across Spot/resume restarts
        for keep_key in ("parent_run_id", "change_tag", "change_category", "notes", "transfer_ratio"):
            if manifest.get(keep_key) is None and existing_manifest.get(keep_key) is not None:
                manifest[keep_key] = existing_manifest[keep_key]
    return manifest


def classify_param_group(param_name: str) -> str:
    """Map a parameter name in ``DiezaUNetV7`` (or test models) to a logical gradient group."""
    parts = param_name.split(".")
    joined = "." + param_name + "."
    if ".text_head." in joined or ".text_proj." in joined or parts[0] in ("text_head", "text_proj"):
        return "text"
    if ".geom_head." in joined or parts[0] == "geom_head":
        return "geom"
    if ".omr_head." in joined or parts[0] == "omr_head":
        return "omr"
    if ".ds_heads." in joined or ".ds_head." in joined or parts[0] in ("ds_heads", "ds_head"):
        return "ds"
    if ".decoder." in joined or parts[0] == "decoder":
        return "decoder"
    if ".encoder." in joined or ".stem." in joined or parts[0] in ("encoder", "stem"):
        return "encoder"
    return "other"


def _sum_squares(t: torch.Tensor) -> float:
    """Sum of squares in float64, or float32 on Apple MPS, which has no float64 support."""
    dtype = torch.float32 if t.device.type == "mps" else torch.float64
    return float(t.pow(2).sum(dtype=dtype).item())


@torch.no_grad()
def compute_grad_norms_by_group(model: nn.Module) -> tuple[dict[str, float], bool]:
    """Compute pre-clip L2 gradient norms globally and per architectural group (encoder/decoder/heads).

    Returns ``(grad_norms, has_nonfinite)``. All canonical groups are always present in ``grad_norms``.
    """
    sq_sums: dict[str, float] = {g: 0.0 for g in _CANONICAL_GRAD_GROUPS}
    other_sq = 0.0
    total_sq = 0.0
    has_nonfinite = False

    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        g_float = grad.detach().float()
        if not bool(torch.isfinite(g_float).all().item()):
            has_nonfinite = True
            continue
        sq = _sum_squares(g_float)
        total_sq += sq
        grp = classify_param_group(name)
        if grp in sq_sums:
            sq_sums[grp] += sq
        else:
            other_sq += sq

    norms: dict[str, float] = {"total": round(math.sqrt(total_sq), 6)}
    for grp in _CANONICAL_GRAD_GROUPS:
        norms[grp] = round(math.sqrt(sq_sums[grp]), 6)
    if other_sq > 0.0:
        norms["other"] = round(math.sqrt(other_sq), 6)
    return norms, has_nonfinite


@torch.no_grad()
def compute_ema_param_delta(model: nn.Module, ema_module: nn.Module) -> float:
    """Compute scale-invariant relative L2 distance ``||θ_ema - θ_raw|| / (||θ_ema|| + 1e-12)``."""
    model_params = dict(model.named_parameters())
    diff_sq = 0.0
    ema_sq = 0.0
    for name, ema_p in ema_module.named_parameters():
        if not ema_p.is_floating_point() or name not in model_params:
            continue
        raw_p = model_params[name].detach()
        if raw_p.shape != ema_p.shape:
            continue
        ep = ema_p.detach().float()
        rp = raw_p.to(device=ep.device, dtype=torch.float32)
        diff_sq += _sum_squares(ep - rp)
        ema_sq += _sum_squares(ep)
    return float(math.sqrt(diff_sq) / (math.sqrt(ema_sq) + 1e-12))


def get_peak_vram_gb(device: torch.device) -> float | None:
    """Return peak allocated accelerator memory in GiB, or None on CPU/MPS."""
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated(device)) / float(1024**3), 4)
        if device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            return round(float(torch.xpu.max_memory_allocated(device)) / float(1024**3), 4)
    except (RuntimeError, ValueError, AttributeError):
        return None
    return None


@runtime_checkable
class MetricSink(Protocol):
    """Pluggable sink interface for training telemetry (JSONL, TensorBoard, DVCLive, etc.)."""

    def log_manifest(self, manifest: Mapping[str, Any]) -> None: ...

    def log_step(self, record: Mapping[str, Any]) -> None: ...

    def log_epoch(self, record: Mapping[str, Any]) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class JsonlSink:
    """Canonical local file sink writing ``run_manifest.json``, ``steps.jsonl``, and ``epochs.jsonl``."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        run_id: str | None = None,
        attempt_id: int = 1,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out_dir / "run_manifest.json"
        self.steps_path = self.out_dir / "steps.jsonl"
        self.epochs_path = self.out_dir / "epochs.jsonl"
        self.run_id: str | None = (
            run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
        )
        self.attempt_id: int = _parse_attempt_id(attempt_id, default=1)

    def load_existing_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.is_file():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _enrich_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        enriched = dict(record)
        if ("run_id" not in enriched or enriched["run_id"] is None) and self.run_id is not None:
            enriched["run_id"] = self.run_id
        if "attempt_id" not in enriched or enriched["attempt_id"] is None:
            enriched["attempt_id"] = self.attempt_id
        if "timestamp_utc" not in enriched or not enriched["timestamp_utc"]:
            enriched["timestamp_utc"] = datetime.now(UTC).isoformat()
        return enriched

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        run_id = manifest.get("run_id")
        if isinstance(run_id, str) and run_id.strip():
            self.run_id = run_id.strip()
        if manifest.get("attempt_id") is not None:
            self.attempt_id = _parse_attempt_id(manifest.get("attempt_id"), default=self.attempt_id)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(manifest), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def log_step(self, record: Mapping[str, Any]) -> None:
        enriched = self._enrich_record(record)
        with self.steps_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        enriched = self._enrich_record(record)
        with self.epochs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class TensorBoardSink:
    """Optional TensorBoard sink writing to ``<out_dir>/tb/`` (works locally and in Vertex AI TensorBoard).

    Degrades gracefully to a no-op when the optional ``tensorboard`` package is not installed.
    """

    def __init__(
        self,
        log_dir: str | Path,
        *,
        enabled: bool = True,
        writer: Any | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self._writer: Any | None = None
        self.active = False

        if not enabled:
            return
        if writer is not None:
            self._writer = writer
            self.active = True
            return

        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-untyped]
        except ImportError:
            logger.info(
                "TensorBoard package not installed; TensorBoardSink disabled "
                "(install optional extra: pip install -e '.[monitoring]')."
            )
            return

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))
        self.active = True

    def _add_scalar(self, tag: str, value: Any, step: int) -> None:
        if not self.active or self._writer is None or value is None:
            return
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return
        if math.isnan(fval) or math.isinf(fval):
            return
        self._writer.add_scalar(tag, fval, int(step))

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        if not self.active or self._writer is None:
            return
        if hasattr(self._writer, "add_text"):
            pretty = "```json\n" + json.dumps(dict(manifest), ensure_ascii=False, indent=2) + "\n```"
            self._writer.add_text("run/manifest", pretty, global_step=0)

    def log_step(self, record: Mapping[str, Any]) -> None:
        if not self.active or self._writer is None:
            return
        step = int(record.get("global_step", 0))
        self._add_scalar("step/loss", record.get("loss"), step)
        self._add_scalar("step/lr", record.get("lr"), step)
        self._add_scalar("step/grad_clip_rate", record.get("grad_clip_rate"), step)
        self._add_scalar("step/nan_skipped", record.get("nan_skipped"), step)
        self._add_scalar("step/ema_param_delta", record.get("ema_param_delta"), step)
        self._add_scalar("step/step_time_ms", record.get("step_time_ms"), step)
        self._add_scalar("step/data_wait_ratio", record.get("data_wait_ratio"), step)
        self._add_scalar("step/vram_peak_gb", record.get("vram_peak_gb"), step)

        loss_share = record.get("loss_share")
        if isinstance(loss_share, Mapping):
            for k, v in loss_share.items():
                self._add_scalar(f"step/loss_share/{k}", v, step)

        grad_norm = record.get("grad_norm")
        if isinstance(grad_norm, Mapping):
            for k, v in grad_norm.items():
                self._add_scalar(f"step/grad_norm/{k}", v, step)

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        if not self.active or self._writer is None:
            return
        ep = int(record.get("epoch", 0)) + 1
        self._add_scalar("epoch/lr", record.get("lr"), ep)
        self._add_scalar("epoch/elapsed_sec", record.get("elapsed_sec"), ep)
        self._add_scalar("epoch/gpu_hours_cum", record.get("gpu_hours_cum"), ep)

        train_m = record.get("train")
        if isinstance(train_m, Mapping):
            for k, v in train_m.items():
                self._add_scalar(f"loss/train_{k}", v, ep)

        val_m = record.get("val")
        if isinstance(val_m, Mapping):
            for k, v in val_m.items():
                self._add_scalar(f"loss/val_{k}" if "loss" in k else f"val/{k}", v, ep)

        anchor = record.get("anchor")
        if isinstance(anchor, Mapping):
            for k, v in anchor.items():
                self._add_scalar(f"anchor/{k}", v, ep)

        phase_m = record.get("phase_metrics")
        if isinstance(phase_m, Mapping):
            for k, v in phase_m.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if k.startswith("geom_"):
                        self._add_scalar(f"geom/{k[5:]}", v, ep)
                    elif k in _OCR_PHASE_METRIC_KEYS:
                        self._add_scalar(f"ocr/{k}", v, ep)
                    else:
                        self._add_scalar(f"phase/{k}", v, ep)
            strata_m = phase_m.get("per_stratum_miou_rare")
            if isinstance(strata_m, Mapping):
                for st_name, st_val in strata_m.items():
                    self._add_scalar(f"stratum/{st_name}", st_val, ep)

        forecast_m = record.get("forecast")
        if isinstance(forecast_m, Mapping):
            for f_key in _FORECAST_SCALAR_KEYS:
                self._add_scalar(f"forecast/{f_key}", forecast_m.get(f_key), ep)

        canary = record.get("canary")
        if isinstance(canary, Mapping):
            for k, v in canary.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self._add_scalar(f"canary/{k}", v, ep)

        per_cls = record.get("class_ious")
        if isinstance(per_cls, Mapping):
            for cls_name, iou_v in per_cls.items():
                self._add_scalar(f"class_iou/{cls_name}", iou_v, ep)

    def flush(self) -> None:
        if self.active and self._writer is not None and hasattr(self._writer, "flush"):
            self._writer.flush()

    def close(self) -> None:
        if self.active and self._writer is not None and hasattr(self._writer, "close"):
            self._writer.close()
        self.active = False


def _to_finite_float(value: Any) -> float | None:
    """Convert a real numeric scalar (excluding ``bool``/``str``/``bytes``) to a finite Python ``float``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, numbers.Real)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _is_nonfinite_number(value: Any) -> bool:
    """Return ``True`` when ``value`` is a real numeric scalar equal to ``NaN`` or ``±Inf``."""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float, numbers.Real)):
        return not math.isfinite(float(value))
    return False


def _is_unsafe_alert_key(key: str, *, is_string_value: bool) -> bool:
    """Return ``True`` when a payload key name indicates paths, media, lyrics, or credentials."""
    low = key.lower()
    for sub in _ALERT_FORBIDDEN_KEY_SUBSTRINGS:
        if sub in low:
            return True
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", low) if tok}
    if tokens & _ALERT_FORBIDDEN_KEY_TOKENS:
        return True
    return bool(is_string_value and (tokens & {"scan", "scans"}))


def _looks_like_private_or_path_string(val: str) -> bool:
    """Return ``True`` if a string resembles a filesystem path, URI, data blob, or multiline text."""
    s = val.strip()
    if not s:
        return False
    if len(s) > _MAX_ALERT_STR_LEN:
        return True
    if "\n" in s or "\r" in s or "\x00" in s:
        return True
    if "\\" in s:
        return True
    if _WINDOWS_DRIVE_RE.match(s) or _URI_SCHEME_RE.match(s):
        return True
    if s.startswith(("/", "./", "../", "~/")):
        return True
    if s.count("/") >= 2:
        return True
    return bool(_FILE_EXT_RE.search(s))


def _sanitize_alert_scalars(
    payload: Mapping[str, Any] | None,
) -> dict[str, str | int | float | bool | None]:
    """Sanitize alert payload strictly to privacy-safe JSON primitive scalars."""
    if not payload or not isinstance(payload, Mapping):
        return {}
    clean: dict[str, str | int | float | bool | None] = {}
    for raw_key, raw_val in payload.items():
        if len(clean) >= _MAX_ALERT_SCALARS:
            break
        if not isinstance(raw_key, str):
            continue
        key = raw_key.strip()
        if not key or len(key) > 64:
            continue
        if isinstance(raw_val, (bytes, bytearray, memoryview, os.PathLike)):
            continue
        is_str = isinstance(raw_val, str)
        if _is_unsafe_alert_key(key, is_string_value=is_str):
            continue
        if raw_val is None or isinstance(raw_val, bool):
            clean[key] = raw_val
        elif isinstance(raw_val, int):
            clean[key] = int(raw_val)
        elif isinstance(raw_val, float):
            if math.isnan(raw_val):
                clean[key] = "nan"
            elif math.isinf(raw_val):
                clean[key] = "inf" if raw_val > 0 else "-inf"
            else:
                clean[key] = float(raw_val)
        elif isinstance(raw_val, numbers.Real):
            fval = float(raw_val)
            if math.isnan(fval):
                clean[key] = "nan"
            elif math.isinf(fval):
                clean[key] = "inf" if fval > 0 else "-inf"
            else:
                clean[key] = fval
        elif is_str:
            s_val = raw_val.strip()
            if _looks_like_private_or_path_string(s_val):
                continue
            clean[key] = s_val
    return clean


def _infer_alert_severity(event_type: str, payload: Mapping[str, Any] | None = None) -> str:
    """Derive a canonical severity label (``CRITICAL`` / ``WARNING`` / ``INFO``) for an alert."""
    if payload is not None and isinstance(payload.get("severity"), str):
        cand = payload["severity"].strip().upper()
        if cand in {"CRITICAL", "ERROR", "WARNING", "INFO"}:
            return cand
    upper = event_type.strip().upper()
    if any(tok in upper for tok in ("RED", "CRITICAL", "FATAL", "NONFINITE", "DIVERG", "ERROR", "FAIL")):
        return "CRITICAL"
    if any(tok in upper for tok in ("YELLOW", "WARN", "NAN", "SIGTERM", "PREEMPT", "INTERRUPT", "DRIFT")):
        return "WARNING"
    return "INFO"


class DVCLiveSink:
    """Optional lightweight DVCLive sink writing scalar params/metrics to ``<out_dir>`` (Stage M3).

    Degrades gracefully to an inactive no-op when ``enabled=False`` or ``dvclive`` is not installed.
    Strictly logs only allowlisted scalar hyperparameters and finite numeric scalars (never image
    bytes, holdout scan paths, or copyrighted content).
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        enabled: bool = False,
        live: Any | None = None,
        save_dvc_exp: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.save_dvc_exp = bool(save_dvc_exp)
        self._live: Any | None = None
        self.active = False

        if not enabled:
            return
        if live is not None:
            self._live = live
            self.active = True
            return

        try:
            from dvclive import Live  # type: ignore[import-untyped,import-not-found]
        except ImportError:
            logger.info(
                "dvclive package not installed; DVCLiveSink disabled "
                "(install optional package: pip install dvclive)."
            )
            return

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._live = Live(dir=str(self.out_dir), save_dvc_exp=self.save_dvc_exp)
        self.active = True

    def _log_metric(self, tag: str, value: Any) -> None:
        if not self.active or self._live is None:
            return
        fval = _to_finite_float(value)
        if fval is None:
            return
        self._live.log_metric(tag, fval)

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        if not self.active or self._live is None:
            return
        params: dict[str, str | int | float | bool] = {}
        for key in _DVCLIVE_MANIFEST_PARAM_KEYS:
            val = manifest.get(key)
            if val is None:
                continue
            if isinstance(val, bool):
                params[key] = val
            elif isinstance(val, int):
                params[key] = int(val)
            elif isinstance(val, (float, numbers.Real)):
                fval = float(val)
                if math.isfinite(fval):
                    params[key] = fval
            elif isinstance(val, str):
                params[key] = val
        if not params:
            return
        if hasattr(self._live, "log_params"):
            self._live.log_params(params)
        elif hasattr(self._live, "log_param"):
            for k, v in params.items():
                self._live.log_param(k, v)

    def log_step(self, record: Mapping[str, Any]) -> None:
        # Keep DVCLive plots lightweight and crisp at per-epoch granularity.
        return None

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        if not self.active or self._live is None:
            return
        self._log_metric("epoch/lr", record.get("lr"))
        self._log_metric("epoch/elapsed_sec", record.get("elapsed_sec"))
        self._log_metric("epoch/gpu_hours_cum", record.get("gpu_hours_cum"))

        train_m = record.get("train")
        if isinstance(train_m, Mapping):
            for k, v in train_m.items():
                self._log_metric(f"train/{k}", v)

        val_m = record.get("val")
        if isinstance(val_m, Mapping):
            for k, v in val_m.items():
                self._log_metric(f"val/{k}", v)

        anchor = record.get("anchor")
        if isinstance(anchor, Mapping):
            for k, v in anchor.items():
                self._log_metric(f"anchor/{k}", v)

        phase_m = record.get("phase_metrics")
        if isinstance(phase_m, Mapping):
            for k, v in phase_m.items():
                if k == "per_stratum_miou_rare":
                    continue
                fval = _to_finite_float(v)
                if fval is None:
                    continue
                if k.startswith("geom_"):
                    self._live.log_metric(f"geom/{k[5:]}", fval)
                elif k in _OCR_PHASE_METRIC_KEYS:
                    self._live.log_metric(f"ocr/{k}", fval)
                else:
                    self._live.log_metric(f"phase/{k}", fval)
            strata_m = phase_m.get("per_stratum_miou_rare")
            if isinstance(strata_m, Mapping):
                for st_name, st_val in strata_m.items():
                    self._log_metric(f"stratum/{st_name}", st_val)

        canary = record.get("canary")
        if isinstance(canary, Mapping):
            for k, v in canary.items():
                self._log_metric(f"canary/{k}", v)

        forecast_m = record.get("forecast")
        if isinstance(forecast_m, Mapping):
            for f_key in _FORECAST_SCALAR_KEYS:
                self._log_metric(f"forecast/{f_key}", forecast_m.get(f_key))

        if hasattr(self._live, "next_step"):
            self._live.next_step()

    def flush(self) -> None:
        if self.active and self._live is not None and hasattr(self._live, "flush"):
            self._live.flush()

    def close(self) -> None:
        if self.active and self._live is not None and hasattr(self._live, "end"):
            self._live.end()
        self.active = False


class AlertSink:
    """Training alert sink writing ``<out_dir>/alerts.jsonl`` and optional scalar-only webhooks (Stage M3).

    Automatically alerts on skipped NaN/Inf steps (rate-limited per epoch), non-finite epoch losses,
    and configured forecast statuses (deduplicated per ``(epoch, status)``). Also exposes
    :meth:`notify_event` for explicit hooks such as ``SIGTERM`` / Spot VM preemption.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        enabled: bool = True,
        webhook_url: str | None = None,
        webhook_timeout_sec: float = 3.0,
        alert_statuses: Sequence[str] = DEFAULT_ALERT_STATUSES,
        http_sender: Callable[[str, dict[str, Any], float], None] | None = None,
        run_id: str | None = None,
        attempt_id: int = 1,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.alerts_path = self.out_dir / "alerts.jsonl"
        self.enabled = bool(enabled)
        self.webhook_url: str | None = (
            webhook_url.strip() if isinstance(webhook_url, str) and webhook_url.strip() else None
        )
        self.webhook_timeout_sec = max(0.1, float(webhook_timeout_sec))
        self.alert_statuses: frozenset[str] = frozenset(str(s) for s in alert_statuses)
        self._http_sender = http_sender

        self._run_id: str = (
            run_id.strip() if isinstance(run_id, str) and run_id.strip() else self.out_dir.name
        )
        self.attempt_id: int = _parse_attempt_id(attempt_id, default=1)
        self._phase: str = "unknown"
        self._last_epoch: int | None = None
        self._last_global_step: int | None = None
        self._emitted_keys: set[tuple[int | None, str]] = set()

    @property
    def run_id(self) -> str:
        return self._run_id

    @run_id.setter
    def run_id(self, value: str | None) -> None:
        if isinstance(value, str) and value.strip():
            self._run_id = value.strip()

    @staticmethod
    def _extract_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _send_webhook_urllib(url: str, payload: dict[str, Any], timeout_sec: float) -> None:
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("Webhook URL must use http:// or https:// scheme")
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec):
            pass

    def _deliver_webhook(self, webhook_payload: dict[str, Any]) -> None:
        if not self.webhook_url:
            return
        try:
            if self._http_sender is not None:
                self._http_sender(self.webhook_url, webhook_payload, self.webhook_timeout_sec)
            else:
                self._send_webhook_urllib(self.webhook_url, webhook_payload, self.webhook_timeout_sec)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "AlertSink webhook delivery failed for %s (%s): %s",
                webhook_payload.get("event_type"),
                type(exc).__name__,
                exc,
            )

    def _emit_alert(
        self,
        *,
        event_type: str,
        severity: str,
        epoch: int | None,
        global_step: int | None,
        message: str,
        payload: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        attempt_id: int | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        scalars = _sanitize_alert_scalars(payload)
        safe_message = _sanitize_sync_error(message, max_len=512) or ""
        rec_run_id = (
            run_id.strip()
            if isinstance(run_id, str)
            and run_id.strip()
            and not _looks_like_private_or_path_string(run_id.strip())
            else self._run_id
        )
        rec_attempt_id = (
            _parse_attempt_id(attempt_id, default=self.attempt_id)
            if attempt_id is not None
            else self.attempt_id
        )
        rec_ts = (
            timestamp_utc.strip()
            if isinstance(timestamp_utc, str)
            and timestamp_utc.strip()
            and not _looks_like_private_or_path_string(timestamp_utc.strip())
            else datetime.now(UTC).isoformat()
        )
        alert_record: dict[str, Any] = {
            "schema_version": LOG_SCHEMA_VERSION,
            "timestamp_utc": rec_ts,
            "run_id": rec_run_id,
            "attempt_id": rec_attempt_id,
            "phase": self._phase,
            "event_type": event_type,
            "severity": severity,
            "epoch": epoch,
            "global_step": global_step,
            "message": safe_message,
            "scalars": scalars,
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self.alerts_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(alert_record, ensure_ascii=False, allow_nan=False) + "\n")

        if self.webhook_url:
            ep_part = f" ep={epoch + 1}" if epoch is not None else ""
            summary_text = (
                f"[{severity}] {rec_run_id} ({self._phase}){ep_part} {event_type}: {safe_message}"
            )
            webhook_payload: dict[str, Any] = {
                "text": summary_text,
                "content": summary_text,
                **alert_record,
            }
            self._deliver_webhook(webhook_payload)

        return alert_record

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        run_id = manifest.get("run_id")
        if isinstance(run_id, str) and run_id.strip():
            self._run_id = run_id.strip()
        if manifest.get("attempt_id") is not None:
            self.attempt_id = _parse_attempt_id(manifest.get("attempt_id"), default=self.attempt_id)
        phase = manifest.get("phase")
        if isinstance(phase, str) and phase.strip():
            self._phase = phase.strip()

    def log_step(self, record: Mapping[str, Any]) -> None:
        ep = self._extract_int(record.get("epoch"))
        step = self._extract_int(record.get("global_step"))
        if ep is not None:
            self._last_epoch = ep
        if step is not None:
            self._last_global_step = step

        if not self.enabled:
            return

        nan_skipped = self._extract_int(record.get("nan_skipped")) or 0
        if nan_skipped <= 0:
            return

        dedup_key = (ep, "nan_step")
        if dedup_key in self._emitted_keys:
            return
        self._emitted_keys.add(dedup_key)

        ep_label = ep + 1 if ep is not None else "?"
        step_label = step if step is not None else "?"
        rec_run_id = record.get("run_id") if isinstance(record.get("run_id"), str) else None
        rec_attempt_id = self._extract_int(record.get("attempt_id"))
        rec_ts = record.get("timestamp_utc") if isinstance(record.get("timestamp_utc"), str) else None
        self._emit_alert(
            event_type="NAN_STEP",
            severity="WARNING",
            epoch=ep,
            global_step=step,
            message=f"Skipped {nan_skipped} NaN/Inf optimizer step(s) at epoch {ep_label} (step {step_label})",
            payload={
                "nan_skipped": nan_skipped,
                "loss": record.get("loss"),
                "lr": record.get("lr"),
                "grad_clip_rate": record.get("grad_clip_rate"),
            },
            run_id=rec_run_id,
            attempt_id=rec_attempt_id,
            timestamp_utc=rec_ts,
        )

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        ep = self._extract_int(record.get("epoch"))
        step = self._extract_int(record.get("global_step"))
        if ep is not None:
            self._last_epoch = ep
        if step is not None:
            self._last_global_step = step

        if not self.enabled:
            return

        train_m = record.get("train") if isinstance(record.get("train"), Mapping) else {}
        val_m = record.get("val") if isinstance(record.get("val"), Mapping) else {}
        train_loss = train_m.get("loss", record.get("train_loss"))
        val_loss = val_m.get("loss", record.get("val_loss"))
        ep_label = ep + 1 if ep is not None else "?"
        rec_run_id = record.get("run_id") if isinstance(record.get("run_id"), str) else None
        rec_attempt_id = self._extract_int(record.get("attempt_id"))
        rec_ts = record.get("timestamp_utc") if isinstance(record.get("timestamp_utc"), str) else None

        if _is_nonfinite_number(train_loss) or _is_nonfinite_number(val_loss):
            nan_key = (ep, "NONFINITE_LOSS")
            if nan_key not in self._emitted_keys:
                self._emitted_keys.add(nan_key)
                self._emit_alert(
                    event_type="NONFINITE_LOSS",
                    severity="CRITICAL",
                    epoch=ep,
                    global_step=step,
                    message=f"Non-finite loss at epoch {ep_label} (train_loss={train_loss}, val_loss={val_loss})",
                    payload={
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "lr": record.get("lr"),
                    },
                    run_id=rec_run_id,
                    attempt_id=rec_attempt_id,
                    timestamp_utc=rec_ts,
                )

        forecast_m = record.get("forecast")
        if isinstance(forecast_m, Mapping):
            status = str(forecast_m.get("status") or "").strip()
            if status and status in self.alert_statuses:
                status_key = (ep, status)
                if status_key not in self._emitted_keys:
                    self._emitted_keys.add(status_key)
                    severity = (
                        "CRITICAL"
                        if status.startswith("RED")
                        else ("WARNING" if status.startswith("YELLOW") else "INFO")
                    )
                    target_metric = forecast_m.get("target_metric")
                    z_val = _to_finite_float(forecast_m.get("z_score"))
                    p_val = _to_finite_float(forecast_m.get("gate_reach_prob"))
                    msg_parts = [f"Forecast status {status} at epoch {ep_label}"]
                    if isinstance(target_metric, str) and target_metric:
                        msg_parts.append(f"metric={target_metric}")
                    if z_val is not None:
                        msg_parts.append(f"z={z_val:+.2f}")
                    if p_val is not None:
                        msg_parts.append(f"P_gate={p_val:.2f}")
                    fc_payload: dict[str, Any] = {
                        "status": status,
                        "stage": forecast_m.get("stage"),
                        "target_metric": target_metric,
                    }
                    for f_key in _FORECAST_SCALAR_KEYS:
                        if f_key in forecast_m:
                            fc_payload[f_key] = forecast_m.get(f_key)
                    if val_loss is not None:
                        fc_payload["val_loss"] = val_loss
                    if val_m.get("score") is not None:
                        fc_payload["val_score"] = val_m.get("score")
                    self._emit_alert(
                        event_type=status,
                        severity=severity,
                        epoch=ep,
                        global_step=step,
                        message=" | ".join(msg_parts),
                        payload=fc_payload,
                        run_id=rec_run_id,
                        attempt_id=rec_attempt_id,
                        timestamp_utc=rec_ts,
                    )

    def notify_event(
        self,
        event_type: str,
        message: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Emit an explicit alert event (e.g. ``SIGTERM`` / Spot VM preemption) to JSONL and webhook."""
        if not self.enabled:
            return None
        evt = str(event_type).strip() or "EVENT"
        msg = str(message).strip()[:500]
        ep = self._extract_int(payload.get("epoch")) if isinstance(payload, Mapping) else None
        if ep is None:
            ep = self._last_epoch
        step = self._extract_int(payload.get("global_step")) if isinstance(payload, Mapping) else None
        if step is None:
            step = self._last_global_step
        rec_run_id = (
            payload.get("run_id")
            if isinstance(payload, Mapping) and isinstance(payload.get("run_id"), str)
            else None
        )
        rec_attempt_id = (
            self._extract_int(payload.get("attempt_id")) if isinstance(payload, Mapping) else None
        )
        rec_ts = (
            payload.get("timestamp_utc")
            if isinstance(payload, Mapping) and isinstance(payload.get("timestamp_utc"), str)
            else None
        )
        severity = _infer_alert_severity(evt, payload)
        return self._emit_alert(
            event_type=evt,
            severity=severity,
            epoch=ep,
            global_step=step,
            message=msg,
            payload=payload,
            run_id=rec_run_id,
            attempt_id=rec_attempt_id,
            timestamp_utc=rec_ts,
        )

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class MetricsLogger:
    """Fan-out telemetry logger dispatching canonical manifest/step/epoch events to pluggable sinks."""

    def __init__(
        self,
        sinks: Sequence[MetricSink] = (),
        *,
        run_id: str | None = None,
        attempt_id: int | None = None,
    ) -> None:
        self.sinks: list[MetricSink] = list(sinks)
        self.run_id: str | None = (
            run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
        )
        if self.run_id is None and self.jsonl_sink is not None and self.jsonl_sink.run_id is not None:
            self.run_id = self.jsonl_sink.run_id

        if attempt_id is not None:
            self.attempt_id: int = _parse_attempt_id(attempt_id, default=1)
        elif self.jsonl_sink is not None:
            self.attempt_id = self.jsonl_sink.attempt_id
        elif self.alert_sink is not None:
            self.attempt_id = self.alert_sink.attempt_id
        else:
            self.attempt_id = 1

        self._sync_provenance_to_sinks(
            propagate_run_id=self.run_id is not None,
            propagate_attempt_id=attempt_id is not None,
        )

    def _sync_provenance_to_sinks(
        self,
        *,
        propagate_run_id: bool = True,
        propagate_attempt_id: bool = True,
    ) -> None:
        for sink in self.sinks:
            if isinstance(sink, (JsonlSink, AlertSink)):
                if propagate_run_id and self.run_id is not None:
                    sink.run_id = self.run_id
                if propagate_attempt_id:
                    sink.attempt_id = self.attempt_id

    @classmethod
    def create_default(
        cls,
        out_dir: str | Path,
        *,
        enable_tensorboard: bool = True,
        enable_dvclive: bool = False,
        enable_alerts: bool = True,
        alert_webhook_url: str | None = None,
        extra_sinks: Sequence[MetricSink] = (),
        run_id: str | None = None,
        attempt_id: int = 1,
    ) -> MetricsLogger:
        out = Path(out_dir)
        resolved_attempt = _parse_attempt_id(attempt_id, default=1)
        sinks: list[MetricSink] = [
            JsonlSink(out, run_id=run_id, attempt_id=resolved_attempt),
            TensorBoardSink(out / "tb", enabled=enable_tensorboard),
            DVCLiveSink(out / "dvclive", enabled=enable_dvclive),
            AlertSink(
                out,
                enabled=enable_alerts,
                webhook_url=alert_webhook_url,
                run_id=run_id,
                attempt_id=resolved_attempt,
            ),
            *extra_sinks,
        ]
        return cls(sinks=sinks, run_id=run_id, attempt_id=resolved_attempt)

    @property
    def jsonl_sink(self) -> JsonlSink | None:
        for s in self.sinks:
            if isinstance(s, JsonlSink):
                return s
        return None

    @property
    def tensorboard_sink(self) -> TensorBoardSink | None:
        for s in self.sinks:
            if isinstance(s, TensorBoardSink):
                return s
        return None

    @property
    def dvclive_sink(self) -> DVCLiveSink | None:
        for s in self.sinks:
            if isinstance(s, DVCLiveSink):
                return s
        return None

    @property
    def alert_sink(self) -> AlertSink | None:
        for s in self.sinks:
            if isinstance(s, AlertSink):
                return s
        return None

    def load_existing_manifest(self) -> dict[str, Any] | None:
        sink = self.jsonl_sink
        return sink.load_existing_manifest() if sink is not None else None

    def _enrich_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        enriched = dict(record)
        if ("run_id" not in enriched or enriched["run_id"] is None) and self.run_id is not None:
            enriched["run_id"] = self.run_id
        if "attempt_id" not in enriched or enriched["attempt_id"] is None:
            enriched["attempt_id"] = self.attempt_id
        if "timestamp_utc" not in enriched or not enriched["timestamp_utc"]:
            enriched["timestamp_utc"] = datetime.now(UTC).isoformat()
        return enriched

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        run_id = manifest.get("run_id")
        if isinstance(run_id, str) and run_id.strip():
            self.run_id = run_id.strip()
        if manifest.get("attempt_id") is not None:
            self.attempt_id = _parse_attempt_id(manifest.get("attempt_id"), default=self.attempt_id)
        for sink in self.sinks:
            sink.log_manifest(manifest)

    def log_step(self, record: Mapping[str, Any]) -> None:
        enriched = self._enrich_record(record)
        for sink in self.sinks:
            sink.log_step(enriched)

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        enriched = self._enrich_record(record)
        for sink in self.sinks:
            sink.log_epoch(enriched)

    def notify_event(
        self,
        event_type: str,
        message: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Dispatch an out-of-band lifecycle/alert event to any sink exposing ``notify_event``."""
        self._sync_provenance_to_sinks(
            propagate_run_id=self.run_id is not None,
            propagate_attempt_id=True,
        )
        for sink in self.sinks:
            hook = getattr(sink, "notify_event", None)
            if callable(hook):
                try:
                    hook(event_type, message, payload)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "MetricSink %s notify_event(%s) failed: %s",
                        type(sink).__name__,
                        event_type,
                        exc,
                    )

    def flush(self) -> None:
        for sink in self.sinks:
            sink.flush()

    def close(self) -> None:
        for sink in self.sinks:
            try:
                sink.flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("MetricSink %s flush failed: %s", type(sink).__name__, exc)
            try:
                sink.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("MetricSink %s close failed: %s", type(sink).__name__, exc)


class HeartbeatTracker:
    """Thread-safe atomic heartbeat writer (``<out_dir>/heartbeat.json``) for external watchdogs (Point #3).

    Stores strictly scalar progress & sync metadata (never images, pixel buffers, or private paths)
    and writes atomically via ``heartbeat.json.tmp`` + ``os.replace``.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        run_id: str | None = None,
        attempt_id: int = 1,
        pid: int | None = None,
        min_write_interval_sec: float = 5.0,
        initial_state: str = "init",
        write_on_init: bool = True,
        clock: Callable[[], float] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.heartbeat_path = self.out_dir / "heartbeat.json"
        self.min_write_interval_sec = max(0.0, float(min_write_interval_sec))
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._now_fn: Callable[[], datetime] = now_fn if now_fn is not None else (lambda: datetime.now(UTC))
        self._lock = threading.Lock()

        init_utc = self._now_fn().isoformat()
        resolved_run_id = (
            run_id.strip() if isinstance(run_id, str) and run_id.strip() else self.out_dir.name
        )
        self._run_id: str = resolved_run_id
        self._attempt_id: int = _parse_attempt_id(attempt_id, default=1)
        self._pid: int = int(pid) if pid is not None else os.getpid()
        self._state: str = str(initial_state).strip() or "init"
        self._started_utc: str = init_utc
        self._state_started_utc: str = init_utc
        self._last_progress_utc: str = init_utc
        self._epoch: int | None = None
        self._global_step: int = 0
        self._microbatch_step: int = 0
        self._last_synced_ckpt_utc: str | None = None
        self._last_synced_ckpt_epoch: int | None = None
        self._last_synced_ckpt_step: int | None = None
        self._last_sync_error: str | None = None
        self._sync_consecutive_failures: int = 0
        self._sync_ok_count: int = 0
        self._last_write_mono: float | None = None

        if write_on_init:
            with self._lock:
                self._write_locked(self._snapshot_locked())
                self._last_write_mono = self._clock()

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "schema_version": HEARTBEAT_SCHEMA_VERSION,
            "run_id": self._run_id,
            "attempt_id": self._attempt_id,
            "pid": self._pid,
            "state": self._state,
            "started_utc": self._started_utc,
            "state_started_utc": self._state_started_utc,
            "last_progress_utc": self._last_progress_utc,
            "epoch": self._epoch,
            "global_step": self._global_step,
            "microbatch_step": self._microbatch_step,
            "last_synced_ckpt_utc": self._last_synced_ckpt_utc,
            "last_synced_ckpt_epoch": self._last_synced_ckpt_epoch,
            "last_synced_ckpt_step": self._last_synced_ckpt_step,
            "last_sync_error": self._last_sync_error,
            "sync_consecutive_failures": self._sync_consecutive_failures,
            "sync_ok_count": self._sync_ok_count,
        }

    def _write_locked(self, payload: Mapping[str, Any]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.heartbeat_path.with_name(f"{self.heartbeat_path.name}.tmp")
        serialized = json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n"
        tmp.write_text(serialized, encoding="utf-8")
        # Brief retry loop defends against transient Windows sharing violations with external readers
        for attempt in range(3):
            try:
                os.replace(tmp, self.heartbeat_path)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.01)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the current heartbeat fields."""
        with self._lock:
            return self._snapshot_locked()

    def update(
        self,
        state: str | None = None,
        epoch: int | None = None,
        global_step: int | None = None,
        microbatch_step: int | None = None,
        force_write: bool = False,
    ) -> dict[str, Any]:
        """Update training phase/progress counters and flush ``heartbeat.json`` (rate-limited for step ticks).

        Always writes immediately when ``state`` changes, when entering a terminal state, on the
        first write, or when ``force_write=True``.
        """
        with self._lock:
            now_iso = self._now_fn().isoformat()
            now_mono = self._clock()
            state_changed = False
            if state is not None:
                new_state = str(state).strip()
                if new_state and new_state != self._state:
                    self._state = new_state
                    self._state_started_utc = now_iso
                    state_changed = True
            self._last_progress_utc = now_iso
            if epoch is not None:
                self._epoch = int(epoch)
            if global_step is not None:
                self._global_step = int(global_step)
            if microbatch_step is not None:
                self._microbatch_step = int(microbatch_step)

            payload = self._snapshot_locked()
            is_terminal = self._state.lower() in HEARTBEAT_TERMINAL_STATES
            interval_elapsed = (
                self._last_write_mono is None
                or (now_mono - self._last_write_mono) >= self.min_write_interval_sec
            )
            if force_write or state_changed or is_terminal or interval_elapsed:
                self._write_locked(payload)
                self._last_write_mono = now_mono
            return payload

    def record_sync_result(
        self,
        ok: bool,
        epoch: int | None = None,
        global_step: int | None = None,
        error: str | BaseException | None = None,
    ) -> dict[str, Any]:
        """Record the outcome of an async checkpoint sync and write ``heartbeat.json`` immediately."""
        with self._lock:
            now_iso = self._now_fn().isoformat()
            now_mono = self._clock()
            if ok:
                self._last_synced_ckpt_utc = now_iso
                if epoch is not None:
                    self._last_synced_ckpt_epoch = int(epoch)
                if global_step is not None:
                    self._last_synced_ckpt_step = int(global_step)
                self._last_sync_error = None
                self._sync_consecutive_failures = 0
                self._sync_ok_count += 1
            else:
                self._sync_consecutive_failures += 1
                self._last_sync_error = _sanitize_sync_error(error) or "sync_failed"

            payload = self._snapshot_locked()
            self._write_locked(payload)
            self._last_write_mono = now_mono
            return payload


def _extract_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def check_run_watchdog(
    run_dir: str | Path,
    *,
    train_stall_sec: float = 900.0,
    validate_stall_sec: float = 1800.0,
    sync_stale_sec: float = 3600.0,
    check_pid: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Externally inspect ``<run_dir>/heartbeat.json`` to detect dead, stalled, or sync-failing runs (Point #3).

    Distinguishes slow validation/canary passes (``WARN_SLOW_VALIDATE``) from stalled training
    (``ALERT_STALLED``), respects terminal states (``FINISHED``, ``INTERRUPTED``, ``ABORTED``),
    and surfaces remote checkpoint sync degradation (``WARN_SYNC_FAILING`` / ``ALERT_SYNC_STALE``).
    """
    run_path = Path(run_dir)
    hb_path = run_path / "heartbeat.json"

    def _empty_result(status: str, reason: str, *, is_alert: bool) -> dict[str, Any]:
        return {
            "run_id": run_path.name,
            "run_dir": str(run_path),
            "status": status,
            "state": None,
            "attempt_id": None,
            "pid": None,
            "epoch": None,
            "global_step": None,
            "microbatch_step": None,
            "progress_age_sec": None,
            "state_age_sec": None,
            "sync_age_sec": None,
            "last_synced_ckpt_utc": None,
            "last_synced_ckpt_epoch": None,
            "last_synced_ckpt_step": None,
            "sync_consecutive_failures": 0,
            "sync_ok_count": 0,
            "last_sync_error": None,
            "reasons": [reason],
            "is_alert": is_alert,
        }

    if not hb_path.is_file():
        return _empty_result("NO_HEARTBEAT", "heartbeat.json not found", is_alert=False)

    try:
        raw_hb = json.loads(hb_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_result(
            "INVALID_HEARTBEAT",
            "heartbeat.json is unreadable or malformed JSON",
            is_alert=True,
        )
    if not isinstance(raw_hb, Mapping):
        return _empty_result(
            "INVALID_HEARTBEAT",
            "heartbeat.json payload is not a JSON object",
            is_alert=True,
        )

    if now_utc is None:
        now = datetime.now(UTC)
    elif now_utc.tzinfo is None:
        now = now_utc.replace(tzinfo=UTC)
    else:
        now = now_utc.astimezone(UTC)

    run_id = str(raw_hb.get("run_id") or run_path.name)
    raw_state = raw_hb.get("state")
    state = str(raw_state).strip().lower() if isinstance(raw_state, str) and raw_state.strip() else "unknown"
    attempt_id = _extract_optional_int(raw_hb.get("attempt_id"))
    pid = _extract_optional_int(raw_hb.get("pid"))
    epoch = _extract_optional_int(raw_hb.get("epoch"))
    global_step = _extract_optional_int(raw_hb.get("global_step"))
    microbatch_step = _extract_optional_int(raw_hb.get("microbatch_step"))

    progress_dt = _parse_utc_iso(raw_hb.get("last_progress_utc"))
    started_dt = _parse_utc_iso(raw_hb.get("started_utc"))
    state_dt = _parse_utc_iso(raw_hb.get("state_started_utc"))
    last_synced_utc_raw = raw_hb.get("last_synced_ckpt_utc")
    last_synced_ckpt_utc = (
        last_synced_utc_raw.strip()
        if isinstance(last_synced_utc_raw, str) and last_synced_utc_raw.strip()
        else None
    )
    sync_dt = _parse_utc_iso(last_synced_ckpt_utc)

    progress_age_sec = float((now - progress_dt).total_seconds()) if progress_dt is not None else None
    state_age_sec = float((now - state_dt).total_seconds()) if state_dt is not None else None
    started_age_sec = float((now - started_dt).total_seconds()) if started_dt is not None else None
    sync_age_sec = float((now - sync_dt).total_seconds()) if sync_dt is not None else None

    last_synced_ckpt_epoch = _extract_optional_int(raw_hb.get("last_synced_ckpt_epoch"))
    last_synced_ckpt_step = _extract_optional_int(raw_hb.get("last_synced_ckpt_step"))
    sync_consecutive_failures = max(0, _extract_optional_int(raw_hb.get("sync_consecutive_failures")) or 0)
    sync_ok_count = max(0, _extract_optional_int(raw_hb.get("sync_ok_count")) or 0)
    last_sync_error = _sanitize_sync_error(raw_hb.get("last_sync_error"))

    reasons: list[str] = []
    if state in HEARTBEAT_TERMINAL_STATES:
        status = state.upper()
        is_alert = False
    else:
        pid_dead = bool(check_pid and pid is not None and not _is_pid_alive(pid))
        if pid_dead:
            reasons.append(f"local process pid={pid} is no longer alive while state={state}")

        is_slow_state = state in HEARTBEAT_SLOW_STATES
        active_threshold = float(validate_stall_sec) if is_slow_state else float(train_stall_sec)
        is_stalled = progress_age_sec is not None and progress_age_sec > active_threshold
        is_slow_validate = (
            not is_stalled
            and is_slow_state
            and progress_age_sec is not None
            and progress_age_sec > float(train_stall_sec)
        )
        if is_stalled and progress_age_sec is not None:
            reasons.append(
                f"no progress for {progress_age_sec:.1f}s in state={state} "
                f"(threshold={active_threshold:.1f}s)"
            )
        elif is_slow_validate and progress_age_sec is not None:
            reasons.append(
                f"slow {state} phase for {progress_age_sec:.1f}s "
                f"(> train_stall_sec={train_stall_sec:.1f}s, <= validate_stall_sec={validate_stall_sec:.1f}s)"
            )

        sync_failing = sync_consecutive_failures > 0
        fallback_unsynced_age = started_age_sec if started_age_sec is not None else state_age_sec
        never_synced_stale = (
            sync_failing
            and sync_age_sec is None
            and fallback_unsynced_age is not None
            and fallback_unsynced_age > float(sync_stale_sec)
        )
        sync_stale = (sync_age_sec is not None and sync_age_sec > float(sync_stale_sec)) or never_synced_stale
        if never_synced_stale and fallback_unsynced_age is not None:
            reasons.append(
                f"remote checkpoint never synced after {fallback_unsynced_age:.1f}s (> {sync_stale_sec:.1f}s) "
                f"with {sync_consecutive_failures} consecutive failure(s)"
            )
        elif sync_stale and sync_failing and sync_age_sec is not None:
            reasons.append(
                f"remote checkpoint sync stale ({sync_age_sec:.1f}s > {sync_stale_sec:.1f}s) "
                f"with {sync_consecutive_failures} consecutive failure(s)"
            )
        elif sync_stale and sync_age_sec is not None:
            reasons.append(
                f"remote checkpoint sync stale ({sync_age_sec:.1f}s > {sync_stale_sec:.1f}s)"
            )
        elif sync_failing:
            reasons.append(
                f"remote checkpoint sync failing ({sync_consecutive_failures} consecutive failure(s))"
            )

        if pid_dead:
            status = "ALERT_PROCESS_DEAD"
        elif is_stalled:
            status = "ALERT_STALLED"
        elif sync_stale:
            status = "ALERT_SYNC_STALE"
        elif sync_failing:
            status = "WARN_SYNC_FAILING"
        elif is_slow_validate:
            status = "WARN_SLOW_VALIDATE"
        else:
            status = "OK"
        is_alert = status.startswith("ALERT_")

    return {
        "run_id": run_id,
        "run_dir": str(run_path),
        "status": status,
        "state": state,
        "attempt_id": attempt_id,
        "pid": pid,
        "epoch": epoch,
        "global_step": global_step,
        "microbatch_step": microbatch_step,
        "progress_age_sec": progress_age_sec,
        "state_age_sec": state_age_sec,
        "sync_age_sec": sync_age_sec,
        "last_synced_ckpt_utc": last_synced_ckpt_utc,
        "last_synced_ckpt_epoch": last_synced_ckpt_epoch,
        "last_synced_ckpt_step": last_synced_ckpt_step,
        "sync_consecutive_failures": sync_consecutive_failures,
        "sync_ok_count": sync_ok_count,
        "last_sync_error": last_sync_error,
        "reasons": reasons,
        "is_alert": is_alert,
    }
