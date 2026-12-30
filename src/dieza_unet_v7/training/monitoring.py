"""Modular training telemetry, canonical JSONL logging, and TensorBoard sink for dieza-unet-v7+ (Stage M1).

See ``docs/MONITORING.md`` for the canonical schemas of:
  - ``run_manifest.json`` — run lineage, git/config/dataset fingerprints, schema versions
  - ``steps.jsonl``       — intra-epoch optimization & hardware telemetry every N optimizer steps
  - ``epochs.jsonl``      — per-epoch canonical record with anchor/phase metrics and raw TP/FP/FN stats
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

logger = logging.getLogger(__name__)

LOG_SCHEMA_VERSION = 1
METRIC_SCHEMA_VERSION = 1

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
                if isinstance(v, (int, float)):
                    if k.startswith("geom_"):
                        self._add_scalar(f"geom/{k[5:]}", v, ep)
                    elif k in ("oracle_cer", "oracle_wer", "pred_box_cer", "diacritic_acc", "ctc_blank_ratio"):
                        self._add_scalar(f"ocr/{k}", v, ep)
                    else:
                        self._add_scalar(f"phase/{k}", v, ep)
            strata_m = phase_m.get("per_stratum_miou_rare")
            if isinstance(strata_m, Mapping):
                for st_name, st_val in strata_m.items():
                    self._add_scalar(f"stratum/{st_name}", st_val, ep)

        forecast_m = record.get("forecast")
        if isinstance(forecast_m, Mapping):
            for f_key in (
                "expected_now",
                "pred_final",
                "pred_final_std",
                "z_score",
                "gate_reach_prob",
                "roi_per_gpu_hour",
                "overfitting_gap",
            ):
                self._add_scalar(f"forecast/{f_key}", forecast_m.get(f_key), ep)

        canary = record.get("canary")
        if isinstance(canary, Mapping):
            for k, v in canary.items():
                if isinstance(v, (int, float)):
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
        extra_sinks: Sequence[MetricSink] = (),
    ) -> MetricsLogger:
        out = Path(out_dir)
        sinks: list[MetricSink] = [
            JsonlSink(out),
            TensorBoardSink(out / "tb", enabled=enable_tensorboard),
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
