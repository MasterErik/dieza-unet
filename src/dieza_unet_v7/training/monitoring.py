"""Modular training telemetry, canonical JSONL logging, TensorBoard/DVCLive sinks, and alerting (Stages M1-M3).

See ``docs/MONITORING.md`` for the canonical schemas of:
  - ``run_manifest.json`` — run lineage, git/config/dataset fingerprints, schema versions
  - ``steps.jsonl``       — intra-epoch optimization & hardware telemetry every N optimizer steps
  - ``epochs.jsonl``      — per-epoch canonical record with anchor/phase metrics and raw TP/FP/FN stats
  - ``alerts.jsonl``      — local alert audit log (NaN steps, non-finite loss, forecast alerts, SIGTERM)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import numbers
import os
import re
import subprocess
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

    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), Mapping) else {}
    manifest: dict[str, Any] = {
        "schema_version": LOG_SCHEMA_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "run_id": str(meta.get("run_id") or out_path.name),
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
        sq = float(g_float.pow(2).sum(dtype=torch.float64).item())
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
        diff_sq += float((ep - rp).pow(2).sum(dtype=torch.float64).item())
        ema_sq += float(ep.pow(2).sum(dtype=torch.float64).item())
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

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out_dir / "run_manifest.json"
        self.steps_path = self.out_dir / "steps.jsonl"
        self.epochs_path = self.out_dir / "epochs.jsonl"

    def load_existing_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.is_file():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(manifest), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def log_step(self, record: Mapping[str, Any]) -> None:
        with self.steps_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        with self.epochs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")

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

        self._run_id: str = self.out_dir.name
        self._phase: str = "unknown"
        self._last_epoch: int | None = None
        self._last_global_step: int | None = None
        self._emitted_keys: set[tuple[int | None, str]] = set()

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
    ) -> dict[str, Any]:
        scalars = _sanitize_alert_scalars(payload)
        alert_record: dict[str, Any] = {
            "schema_version": LOG_SCHEMA_VERSION,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "run_id": self._run_id,
            "phase": self._phase,
            "event_type": event_type,
            "severity": severity,
            "epoch": epoch,
            "global_step": global_step,
            "message": message,
            "scalars": scalars,
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self.alerts_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(alert_record, ensure_ascii=False, allow_nan=False) + "\n")

        if self.webhook_url:
            ep_part = f" ep={epoch + 1}" if epoch is not None else ""
            summary_text = f"[{severity}] {self._run_id} ({self._phase}){ep_part} {event_type}: {message}"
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
        severity = _infer_alert_severity(evt, payload)
        return self._emit_alert(
            event_type=evt,
            severity=severity,
            epoch=ep,
            global_step=step,
            message=msg,
            payload=payload,
        )

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class MetricsLogger:
    """Fan-out telemetry logger dispatching canonical manifest/step/epoch events to pluggable sinks."""

    def __init__(self, sinks: Sequence[MetricSink] = ()) -> None:
        self.sinks: list[MetricSink] = list(sinks)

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
    ) -> MetricsLogger:
        out = Path(out_dir)
        sinks: list[MetricSink] = [
            JsonlSink(out),
            TensorBoardSink(out / "tb", enabled=enable_tensorboard),
            DVCLiveSink(out / "dvclive", enabled=enable_dvclive),
            AlertSink(out, enabled=enable_alerts, webhook_url=alert_webhook_url),
            *extra_sinks,
        ]
        return cls(sinks=sinks)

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

    def log_manifest(self, manifest: Mapping[str, Any]) -> None:
        for sink in self.sinks:
            sink.log_manifest(manifest)

    def log_step(self, record: Mapping[str, Any]) -> None:
        for sink in self.sinks:
            sink.log_step(record)

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        for sink in self.sinks:
            sink.log_epoch(record)

    def notify_event(
        self,
        event_type: str,
        message: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Dispatch an out-of-band lifecycle/alert event to any sink exposing ``notify_event``."""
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
