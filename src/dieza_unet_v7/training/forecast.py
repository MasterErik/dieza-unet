"""Trajectory forecasting, retrospective recomputation, and macro-evolution math for dieza-unet-v7+ (Stage M2).

Implements the mathematical models documented in ``docs/MONITORING.md`` §5 and ``docs/MONITORING_THEORY.md``:
  - Micro-level curve families: Shifted Power-Law (loss), Inverse Power-Law, Weibull, MMF (Hill), Transfer Dip.
  - Empirical Bayes / MAP 3-model ensemble via bounded ``scipy.optimize.least_squares``.
  - Real-time indicators & health traffic light (``z_score``, ``gate_reach_prob``, ``roi_per_gpu_hour``,
    ``overfitting_gap``, ``domain_drift``, ``GREEN`` / ``BLUE_CHECK_LEAK`` / ``YELLOW_*`` / ``RED_*``).
  - Retrospective metric recomputation directly from canonical ``raw_stats`` (TP/FP/FN, geom, OCR counts).
  - Macro-level evolution across versions: Error-Reduction Budget, Logit additive scale, Scaling Law E(N, D),
    5-axis Readiness Radar, and ``runs/registry.jsonl`` I/O.

Keep this module free of top-level ``dieza_unet_v7.data`` imports (heavy optional dependencies).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import least_squares

from dieza_unet_v7.constants import RARE_TRACKED_CLASSES, V6_CORE_RARE_CLASSES
from dieza_unet_v7.training.metrics import (
    composite_checkpoint_score,
    compute_metrics_from_raw_counts,
    compute_rare_miou,
    compute_v6_all23_miou,
    compute_v6_core5_miou,
    compute_v7_extra8_miou,
)

DEFAULT_TRAJECTORIES_PATH: Path = (
    Path(__file__).resolve().parents[3] / "configs" / "monitoring" / "expected_trajectories.yaml"
)

DEFAULT_REGISTRY_DIR: Path = Path("registry")

REGISTRY_SCHEMA_VERSION = 1

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "z_warn": 1.5,
    "z_leak": 2.0,
    "leak_consecutive_epochs": 3,
    "underperform_consecutive_epochs": 3,
    "gate_stop_prob": 0.10,
    "gate_stop_min_progress": 0.40,
    "gate_stop_mode": "advisory",
    "plateau_min_progress": 0.50,
    "plateau_window_epochs": 5,
    "plateau_consecutive_windows": 2,
    "val_loss_spike_ratio": 0.25,
    "ctc_blank_collapse_threshold": 0.95,
    "ctc_blank_min_epoch": 5,
    "ctc_empty_pred_collapse_threshold": 0.50,
    "ctc_collapse_min_cer": 0.85,
    "domain_drift_entropy_delta": 0.01,
    "domain_drift_consecutive": 2,
    "e_floor_default": 0.05,
    "prior_band_min_std": 0.025,
}

_WIN_RESERVED_STEMS: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

_PHASE_ALIASES: dict[str, str] = {
    "v7_0": "v7.0",
    "v7.0": "v7.0",
    "phase_1": "v7.0",
    "1": "v7.0",
    "v7_5": "v7.5",
    "v7.5": "v7.5",
    "phase_2": "v7.5",
    "2": "v7.5",
    "v7_5a": "v7.5a",
    "v7.5a": "v7.5a",
    "v7_5b": "v7.5b",
    "v7.5b": "v7.5b",
    "v7_8": "v7.8",
    "v7.8": "v7.8",
    "phase_3": "v7.8",
    "3": "v7.8",
    "v8_0": "v8.0",
    "v8.0": "v8.0",
    "phase_4": "v8.0",
    "4": "v8.0",
}


# ---------------------------------------------------------------------------
# Configuration & Registry I/O
# ---------------------------------------------------------------------------


def load_expected_trajectories(path: str | Path | None = None) -> dict[str, Any]:
    """Load expected trajectory priors, thresholds, and readiness radar config from YAML."""
    cfg_path = Path(path) if path is not None else DEFAULT_TRAJECTORIES_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Expected trajectories config not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Invalid YAML root in {cfg_path}: expected mapping")
    return data


def resolve_phase_config(
    phase: str | None,
    trajectories: Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve a run's phase string (e.g. ``v7.0``, ``v7_5``, ``phase_2``) against trajectories YAML."""
    if not phase or not trajectories:
        return None, None
    phases = trajectories.get("phases")
    if not isinstance(phases, Mapping):
        return None, None

    raw = str(phase).strip()
    if raw in phases and isinstance(phases[raw], Mapping):
        return raw, dict(phases[raw])

    low = raw.lower()
    canonical = _PHASE_ALIASES.get(low, low)
    if canonical in phases and isinstance(phases[canonical], Mapping):
        return canonical, dict(phases[canonical])

    for k, v in phases.items():
        if str(k).lower() == canonical and isinstance(v, Mapping):
            return str(k), dict(v)

    if canonical == "v7.5" and "v7.5a" in phases and isinstance(phases["v7.5a"], Mapping):
        return "v7.5a", dict(phases["v7.5a"])

    return None, None


def _sanitize_run_id_filename(run_id: str) -> str:
    """Convert an arbitrary ``run_id`` into a safe, portable filename stem (no path separators or hidden dots)."""
    raw = str(run_id or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        return "unnamed"
    if cleaned.lower() in _WIN_RESERVED_STEMS:
        cleaned = f"run_{cleaned}"
    return cleaned[:120]


def _extract_entries_from_json_payload(payload: Any) -> list[dict[str, Any]]:
    """Flatten a per-run registry JSON document (dict, list of dicts, or dict with ``entries``)."""
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, Mapping):
        raw_entries = payload.get("entries")
        if isinstance(raw_entries, list):
            outer_run_id = payload.get("run_id")
            out: list[dict[str, Any]] = []
            for item in raw_entries:
                if isinstance(item, Mapping):
                    rec = dict(item)
                    if outer_run_id is not None and not rec.get("run_id"):
                        rec["run_id"] = outer_run_id
                    out.append(rec)
            return out
        return [dict(payload)]
    return []


def load_registry(registry_path: str | Path) -> list[dict[str, Any]]:
    """Load milestone/baseline records from a ``registry/`` directory or legacy ``registry.jsonl``.

    - If ``registry_path`` is a directory: reads all non-hidden ``*.json`` files sorted by filename,
      flattening single dicts, lists of dicts, or per-run documents with ``entries: [...]``, and
      returns all entries in chronological ``recorded_at`` order.
    - If ``registry_path`` is a ``.json`` file: loads and flattens that single JSON document.
    - If ``registry_path`` is a ``.jsonl`` file: preserves line-by-line JSONL loading.
    """
    p = Path(registry_path)
    if p.is_dir():
        indexed_entries: list[tuple[int, dict[str, Any]]] = []
        order_idx = 0
        json_files = sorted(
            (f for f in p.glob("*.json") if f.is_file() and not f.name.startswith(".")),
            key=lambda f: f.name,
        )
        for jf in json_files:
            try:
                payload = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for item in _extract_entries_from_json_payload(payload):
                indexed_entries.append((order_idx, item))
                order_idx += 1
        indexed_entries.sort(
            key=lambda pair: (
                str(pair[1].get("recorded_at_utc") or pair[1].get("recorded_at") or ""),
                pair[0],
            )
        )
        return [item for _, item in indexed_entries]

    if not p.is_file():
        return []

    if p.suffix.lower() == ".json":
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        entries = _extract_entries_from_json_payload(payload)
        entries.sort(
            key=lambda item: str(item.get("recorded_at_utc") or item.get("recorded_at") or "")
        )
        return entries

    entries_jsonl: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries_jsonl.append(obj)
    return entries_jsonl


def append_registry_entry(registry_path: str | Path, entry: Mapping[str, Any]) -> Path:
    """Persist a milestone or baseline evaluation record to ``registry/<run_id>.json`` or ``registry.jsonl``.

    - When ``registry_path`` ends with ``.jsonl``, appends a single JSON line (legacy behavior).
    - Otherwise treats ``registry_path`` as a per-run registry directory (e.g. ``Path("registry")``),
      merges into ``<registry_path>/<safe_run_id>.json`` preserving full chronological history in
      ``entries`` alongside latest merged fields, and writes atomically via ``.json.tmp`` + ``os.replace``.
    """
    p = Path(registry_path)
    record = {k: v for k, v in entry.items() if k != "entries"}
    record.setdefault("schema_version", REGISTRY_SCHEMA_VERSION)
    record.setdefault("recorded_at_utc", datetime.now(UTC).isoformat())

    if p.suffix.lower() == ".jsonl":
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return p

    p.mkdir(parents=True, exist_ok=True)
    run_id_raw = str(record.get("run_id") or "").strip()
    safe_stem = _sanitize_run_id_filename(run_id_raw)
    target_path = p / f"{safe_stem}.json"

    existing_entries: list[dict[str, Any]] = []
    if target_path.is_file():
        try:
            existing_payload = json.loads(target_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_payload = None
        if existing_payload is not None:
            existing_entries = _extract_entries_from_json_payload(existing_payload)

    existing_entries.append(record)

    merged_doc: dict[str, Any] = {}
    for item in existing_entries:
        for k, v in item.items():
            if k == "entries":
                continue
            if v is not None or k not in merged_doc:
                if isinstance(v, Mapping) and isinstance(merged_doc.get(k), Mapping):
                    merged_sub = dict(merged_doc[k])
                    for sk, sv in v.items():
                        if sv is not None or sk not in merged_sub:
                            merged_sub[sk] = sv
                    merged_doc[k] = merged_sub
                else:
                    merged_doc[k] = v

    merged_doc["schema_version"] = REGISTRY_SCHEMA_VERSION
    merged_doc["run_id"] = run_id_raw or safe_stem
    merged_doc["recorded_at_utc"] = record["recorded_at_utc"]
    merged_doc["entries"] = existing_entries

    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    tmp_path.write_text(json.dumps(merged_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, target_path)
    return target_path


# ---------------------------------------------------------------------------
# Cross-Machine Training Run Registry Snapshot & Reconstruction
# ---------------------------------------------------------------------------

_CURVE_SCALAR_MAP: tuple[tuple[str, str], ...] = (
    ("train_loss", "train_loss"),
    ("val_loss", "val_loss"),
    ("miou_v6_core5", "miou_v6_core5"),
    ("miou_v6_all23", "miou_v6_all23"),
    ("miou_rare", "miou_rare"),
    ("miou_v7_extra8", "miou_v7_extra8"),
    ("overlap_pixel_f1", "overlap_pixel_f1"),
    ("geom_endpoint_f1", "geom_endpoint_f1"),
    ("geom_pair_f1", "geom_pair_f1"),
    ("geom_offset_mae_px", "geom_offset_mae_px"),
    ("geom_stem_miou", "geom_stem_miou"),
    ("oracle_cer", "oracle_cer"),
    ("pred_box_cer", "pred_box_cer"),
    ("box_f1", "box_f1"),
    ("diacritic_acc", "diacritic_acc"),
    ("ctc_blank_ratio", "ctc_blank_ratio"),
    ("ctc_empty_pred_ratio", "ctc_empty_pred_ratio"),
    ("score", "score"),
    ("raw_score", "raw_score"),
    ("ema_vs_raw_gap", "ema_vs_raw_gap"),
    ("gpu_hours_cum", "gpu_hours_cum"),
    ("canary_mean_entropy", "canary.mean_entropy"),
    ("canary_uncertain_frac", "canary.uncertain_frac"),
    ("canary_epoch_stability_iou", "canary.epoch_stability_iou"),
    ("canary_mean_fg_fraction", "canary.mean_fg_fraction"),
)


def _sanitize_portable_config_path(raw: Any) -> str | None:
    """Keep config references portable (relative ``configs/...`` or basename; never local drive/home paths)."""
    if raw is None:
        return None
    s = str(raw).strip().replace("\\", "/")
    if not s:
        return None
    low = s.lower()
    marker = "/configs/"
    if marker in low:
        idx = low.rfind(marker)
        return s[idx + 1 :]
    if low.startswith("configs/"):
        return s
    return Path(s).name


def _finite_float(v: Any, digits: int = 6) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return round(fv, digits)


def _read_dedup_run_epochs(run_dir: Path) -> list[dict[str, Any]]:
    """Read and deduplicate ``epochs.jsonl`` (or legacy ``history.jsonl``) from a run directory."""
    src = run_dir / "epochs.jsonl"
    if not src.is_file():
        src = run_dir / "history.jsonl"
    if not src.is_file():
        return []
    by_ep: dict[int, dict[str, Any]] = {}
    for idx, line in enumerate(src.read_text(encoding="utf-8").splitlines()):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            ep = int(obj.get("epoch", idx))
            by_ep[ep] = obj
    return [by_ep[ep] for ep in sorted(by_ep)]


def build_training_run_registry_entry(
    run_dir: str | Path,
    *,
    run_id: str | None = None,
    change_tag: str | None = None,
    change_category: str | None = None,
    notes: str | None = None,
    include_epoch_curve: bool = True,
) -> dict[str, Any]:
    """Build a compact, Git-friendly, privacy-safe evolution snapshot from a training run directory.

    Includes strictly scalar metrics, provenance hashes, scaling-law metadata ``(num_params,
    num_train_samples)``, and a compact scalar ``epoch_curve`` so ``scripts/monitor_report.py``
    can reconstruct full model evolution curves, forecasts, backtests, 2x2 scaling deltas, and
    Readiness Radar on any fresh machine with only ``git pull``.

    Never includes weights, images, raw ``raw_stats`` pixel tables, OCR text snippets, or local
    filesystem paths to copyrighted holdout scans.
    """
    rdir = Path(run_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Training run directory does not exist: {rdir}")

    manifest: dict[str, Any] = {}
    manifest_path = rdir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, dict):
                manifest = parsed
        except (OSError, json.JSONDecodeError):
            manifest = {}

    epochs = _read_dedup_run_epochs(rdir)
    if not epochs:
        raise ValueError(f"No epoch records found in {rdir} (expected epochs.jsonl or history.jsonl)")

    last_ep = epochs[-1]
    resolved_run_id = str(run_id or manifest.get("run_id") or rdir.name).strip() or rdir.name

    # Identify best epoch by finite composite score (fallback to last epoch)
    best_ep = last_ep
    best_score_val: float | None = None
    for rec in epochs:
        sc = extract_metric_value(rec, "score")
        if sc is not None and math.isfinite(sc) and (best_score_val is None or sc >= best_score_val):
            best_score_val = float(sc)
            best_ep = rec

    # Compact per-epoch scalar curve (~3-6 KB for 50 epochs)
    epoch_curve: list[dict[str, Any]] = []
    if include_epoch_curve:
        for idx, rec in enumerate(epochs):
            pt: dict[str, Any] = {"epoch": int(rec.get("epoch", idx))}
            for out_k, metric_k in _CURVE_SCALAR_MAP:
                v = extract_metric_value(rec, metric_k)
                fv = _finite_float(v)
                if fv is not None:
                    pt[out_k] = fv
            epoch_curve.append(pt)

    # Extract latest scalar per-stratum mIoU (strictly numeric)
    per_stratum: dict[str, float] = {}
    pm = last_ep.get("phase_metrics") if isinstance(last_ep.get("phase_metrics"), Mapping) else {}
    raw_strata = pm.get("per_stratum_miou_rare") or last_ep.get("per_stratum_miou_rare")
    if isinstance(raw_strata, Mapping):
        for sk, sv in sorted(raw_strata.items()):
            fv = _finite_float(sv)
            if fv is not None:
                per_stratum[str(sk)] = fv

    # Extract latest online forecast summary (strictly scalar)
    fc_summary: dict[str, Any] | None = None
    raw_fc = last_ep.get("forecast")
    if isinstance(raw_fc, Mapping):
        fc_summary = {
            "status": str(raw_fc.get("status") or ""),
            "stage": str(raw_fc.get("stage") or ""),
            "target_metric": str(raw_fc.get("target_metric") or ""),
            "expected_now": _finite_float(raw_fc.get("expected_now")),
            "pred_final": _finite_float(raw_fc.get("pred_final")),
            "pred_final_std": _finite_float(raw_fc.get("pred_final_std")),
            "z_score": _finite_float(raw_fc.get("z_score"), digits=4),
            "gate_reach_prob": _finite_float(raw_fc.get("gate_reach_prob"), digits=4),
        }

    resolved_cat = str(
        change_category or manifest.get("change_category") or "training"
    ).strip() or "training"

    def _m(key: str) -> float | None:
        return _finite_float(extract_metric_value(last_ep, key))

    entry: dict[str, Any] = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "kind": "training_run",
        "run_id": resolved_run_id,
        "phase": str(manifest.get("phase") or "unknown"),
        "profile": str(manifest.get("profile") or "unknown"),
        "experiment": str(manifest.get("experiment") or resolved_run_id),
        "environment": manifest.get("environment"),
        "device": manifest.get("device"),
        "precision": manifest.get("precision"),
        "num_classes": manifest.get("num_classes"),
        "num_params": manifest.get("num_params"),
        "num_train_samples": manifest.get("num_train_samples"),
        "activation": manifest.get("activation"),
        "geom_head": manifest.get("geom_head"),
        "text_head": manifest.get("text_head"),
        "git_sha": manifest.get("git_sha"),
        "git_branch": manifest.get("git_branch"),
        "git_dirty": manifest.get("git_dirty"),
        "config_path": _sanitize_portable_config_path(manifest.get("config_path")),
        "config_hash": manifest.get("config_hash"),
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "val_fingerprint": manifest.get("val_fingerprint"),
        "parent_run_id": manifest.get("parent_run_id"),
        "init_mode": manifest.get("init_mode"),
        "transfer_ratio": _finite_float(manifest.get("transfer_ratio"), digits=4),
        "change_tag": change_tag if change_tag is not None else manifest.get("change_tag"),
        "change_category": resolved_cat,
        "notes": notes if notes is not None else manifest.get("notes"),
        "metric_schema_version": int(
            last_ep.get("metric_schema_version") or manifest.get("metric_schema_version") or 1
        ),
        "created_at_utc": str(
            manifest.get("created_at_utc") or last_ep.get("timestamp_utc") or datetime.now(UTC).isoformat()
        ),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "epochs_completed": len(epochs),
        "epochs_planned": int(
            last_ep.get("epochs_planned") or manifest.get("epochs_planned") or len(epochs)
        ),
        "best_epoch": int(best_ep.get("epoch", len(epochs) - 1)),
        "best_score": _finite_float(best_score_val),
        "global_step": last_ep.get("global_step") or manifest.get("global_step"),
        "gpu_hours_cum": _m("gpu_hours_cum"),
        "train_loss": _m("train_loss"),
        "val_loss": _m("val_loss"),
        "anchor": {
            "miou_v6_core5": _m("miou_v6_core5"),
            "miou_v6_all23": _m("miou_v6_all23"),
        },
        "miou_rare": _m("miou_rare"),
        "miou_v7_extra8": _m("miou_v7_extra8"),
        "overlap_pixel_f1": _m("overlap_pixel_f1"),
        "per_stratum_miou_rare": per_stratum or None,
        "geom_endpoint_f1": _m("geom_endpoint_f1"),
        "geom_pair_f1": _m("geom_pair_f1"),
        "geom_offset_mae_px": _m("geom_offset_mae_px"),
        "geom_stem_miou": _m("geom_stem_miou"),
        "oracle_cer": _m("oracle_cer"),
        "pred_box_cer": _m("pred_box_cer"),
        "box_f1": _m("box_f1"),
        "diacritic_acc": _m("diacritic_acc"),
        "score": _m("score"),
        "raw_score": _m("raw_score"),
        "ema_vs_raw_gap": _m("ema_vs_raw_gap"),
        "forecast_summary": fc_summary,
        "epoch_curve": epoch_curve,
    }
    return entry


def record_training_run_to_registry(
    run_dir: str | Path,
    registry_path: str | Path = DEFAULT_REGISTRY_DIR,
    *,
    run_id: str | None = None,
    change_tag: str | None = None,
    change_category: str | None = None,
    notes: str | None = None,
    include_epoch_curve: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Persist a completed training run's evolution snapshot into ``registry/<run_id>.json``."""
    entry = build_training_run_registry_entry(
        run_dir,
        run_id=run_id,
        change_tag=change_tag,
        change_category=change_category,
        notes=notes,
        include_epoch_curve=include_epoch_curve,
    )
    target = append_registry_entry(registry_path, entry)
    return target, entry


def reconstruct_epoch_records_from_registry(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Reconstruct ``epochs.jsonl``-compatible records from a ``training_run`` registry snapshot.

    Used by ``scripts/monitor_report.py`` on fresh machines where local ``runs/`` is empty so
    historical training runs still render trajectories, MAP forecasts, backtests, and scaling laws.
    """
    raw_curve = entry.get("epoch_curve")
    if not isinstance(raw_curve, list) or not raw_curve:
        return []

    schema_ver = int(entry.get("metric_schema_version") or 1)
    total_pts = len(raw_curve)
    per_stratum = (
        dict(entry["per_stratum_miou_rare"])
        if isinstance(entry.get("per_stratum_miou_rare"), Mapping)
        else None
    )

    records: list[dict[str, Any]] = []
    for idx, pt in enumerate(raw_curve):
        if not isinstance(pt, Mapping):
            continue
        ep_idx = int(pt.get("epoch", idx))
        phase_metrics: dict[str, Any] = {}
        for k in (
            "miou_rare",
            "miou_v7_extra8",
            "overlap_pixel_f1",
            "geom_endpoint_f1",
            "geom_pair_f1",
            "geom_offset_mae_px",
            "geom_stem_miou",
            "oracle_cer",
            "pred_box_cer",
            "box_f1",
            "diacritic_acc",
            "ctc_blank_ratio",
            "ctc_empty_pred_ratio",
        ):
            if pt.get(k) is not None:
                phase_metrics[k] = pt[k]
        if idx == total_pts - 1 and per_stratum:
            phase_metrics["per_stratum_miou_rare"] = dict(per_stratum)

        canary: dict[str, Any] = {}
        for c_src, c_dst in (
            ("canary_mean_entropy", "mean_entropy"),
            ("canary_uncertain_frac", "uncertain_frac"),
            ("canary_epoch_stability_iou", "epoch_stability_iou"),
            ("canary_mean_fg_fraction", "mean_fg_fraction"),
        ):
            if pt.get(c_src) is not None:
                canary[c_dst] = pt[c_src]

        rec: dict[str, Any] = {
            "epoch": ep_idx,
            "metric_schema_version": schema_ver,
            "gpu_hours_cum": pt.get("gpu_hours_cum"),
            "train": {"loss": pt.get("train_loss")},
            "val": {
                "loss": pt.get("val_loss"),
                "score": pt.get("score"),
                "raw_score": pt.get("raw_score"),
                "ema_vs_raw_gap": pt.get("ema_vs_raw_gap"),
            },
            "anchor": {
                "miou_v6_core5": pt.get("miou_v6_core5"),
                "miou_v6_all23": pt.get("miou_v6_all23"),
            },
            "phase_metrics": phase_metrics,
        }
        if canary:
            rec["canary"] = canary
        records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Micro-level Curve Families
# ---------------------------------------------------------------------------


def _as_t_array(t: float | Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(t, dtype=np.float64)
    return np.maximum(arr, 0.0)


def eval_power_law_loss(
    t: float | Sequence[float] | np.ndarray,
    l_inf: float,
    a: float,
    t0: float,
    alpha: float,
) -> np.ndarray:
    """Shifted power-law loss curve: ``L(t) = L_inf + A * (t + t0)^(-alpha)``."""
    t_arr = _as_t_array(t)
    base = np.maximum(t_arr + max(float(t0), 1e-6), 1e-6)
    return float(l_inf) + float(a) * np.power(base, -float(alpha))


def eval_inverse_power(
    t: float | Sequence[float] | np.ndarray,
    m0: float,
    m_max: float,
    tau: float,
    beta: float,
) -> np.ndarray:
    """Inverse power-law saturating quality curve: ``M_max - (M_max - M0) * (1 + t/tau)^(-beta)``."""
    t_arr = _as_t_array(t)
    safe_tau = max(float(tau), 1e-6)
    return float(m_max) - (float(m_max) - float(m0)) * np.power(1.0 + t_arr / safe_tau, -float(beta))


def eval_weibull(
    t: float | Sequence[float] | np.ndarray,
    m0: float,
    m_max: float,
    tau: float,
    gamma: float,
) -> np.ndarray:
    """Weibull saturating quality curve: ``M_max - (M_max - M0) * exp(-(t/tau)^gamma)``."""
    t_arr = _as_t_array(t)
    safe_tau = max(float(tau), 1e-6)
    ratio = np.maximum(t_arr / safe_tau, 0.0)
    exponent = -np.power(ratio, float(gamma))
    exponent = np.clip(exponent, -700.0, 0.0)
    return float(m_max) - (float(m_max) - float(m0)) * np.exp(exponent)


def eval_mmf(
    t: float | Sequence[float] | np.ndarray,
    m0: float,
    m_max: float,
    k: float,
    kappa: float,
) -> np.ndarray:
    """Hill / Morgan-Mercer-Flodin curve in overflow-safe ratio form."""
    t_arr = _as_t_array(t)
    safe_k = max(float(k), 1e-6)
    ratio = np.maximum(t_arr / safe_k, 0.0)
    # Use log-space clipping to prevent float64 overflow for large kappa
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = np.where(ratio > 0.0, np.exp(np.clip(float(kappa) * np.log(np.maximum(ratio, 1e-30)), -700.0, 700.0)), 0.0)
    frac = z / (1.0 + z)
    return float(m0) + (float(m_max) - float(m0)) * frac


def apply_transfer_dip(
    y: np.ndarray | float,
    t: float | Sequence[float] | np.ndarray,
    dip: float,
    tau_dip: float,
) -> np.ndarray:
    """Apply warm-start head-addition transient dip peaking at ``t == tau_dip`` with amplitude ``dip``."""
    y_arr = np.asarray(y, dtype=np.float64)
    if dip <= 0.0:
        return y_arr
    t_arr = _as_t_array(t)
    safe_td = max(float(tau_dip), 1e-6)
    u = t_arr / safe_td
    kernel = u * np.exp(np.clip(1.0 - u, -700.0, 50.0))
    return y_arr - float(dip) * kernel


def eval_prior_curve(
    t: float | Sequence[float] | np.ndarray,
    prior_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate a phase's prior curve family from ``expected_trajectories.yaml``."""
    family = str(prior_cfg.get("family", "weibull")).lower().strip()
    m0 = float(prior_cfg.get("m0", 0.25))
    m_max = float(prior_cfg.get("m_max", 0.85))
    tau = float(prior_cfg.get("tau", prior_cfg.get("k", 10.0)))

    is_transfer = family.endswith("_transfer")
    base_family = family[: -len("_transfer")] if is_transfer else family

    if base_family == "inverse_power":
        beta = float(prior_cfg.get("beta", 0.7))
        y = eval_inverse_power(t, m0, m_max, tau, beta)
    elif base_family == "mmf":
        kappa = float(prior_cfg.get("kappa", 1.2))
        y = eval_mmf(t, m0, m_max, tau, kappa)
    else:
        gamma = float(prior_cfg.get("gamma", 1.15))
        y = eval_weibull(t, m0, m_max, tau, gamma)

    if is_transfer:
        dip = float(prior_cfg.get("dip", 0.0))
        tau_dip = float(prior_cfg.get("tau_dip", 2.5))
        y = apply_transfer_dip(y, t, dip, tau_dip)

    return np.clip(y, 0.0, 1.0)


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function ``Phi(x)``."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def gate_reach_probability(pred_final: float, pred_std: float, gate_min: float) -> float:
    """Probability ``P(M(T_end) >= gate_min) = 1 - Phi((gate_min - pred_final) / pred_std)``."""
    std = max(float(pred_std), 1e-6)
    z = (float(gate_min) - float(pred_final)) / std
    return float(min(max(1.0 - normal_cdf(z), 0.0), 1.0))


def fit_power_law_loss(
    epochs: Sequence[float],
    losses: Sequence[float],
    total_epochs: int | None = None,
) -> dict[str, Any] | None:
    """Fit ``L(t) = L_inf + A * (t + t0)^(-alpha)`` to observed positive finite losses."""
    t_raw = np.asarray(epochs, dtype=np.float64)
    y_raw = np.asarray(losses, dtype=np.float64)
    valid = np.isfinite(t_raw) & np.isfinite(y_raw) & (t_raw > 0.0) & (y_raw > 0.0)
    if int(valid.sum()) < 4:
        return None
    t = t_raw[valid]
    y = y_raw[valid]

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    y_span = max(y_max - y_min, 1e-4)

    x0 = np.array([max(0.0, y_min * 0.6), max(y_span * 1.5, 0.05), 1.0, 0.5], dtype=np.float64)
    lb = np.array([0.0, 1e-5, 0.05, 0.25], dtype=np.float64)
    ub = np.array([max(y_min * 0.99, 1e-4), max(y_max * 20.0, 10.0), 50.0, 0.95], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-7, ub - 1e-7)

    def _res(params: np.ndarray) -> np.ndarray:
        return eval_power_law_loss(t, params[0], params[1], params[2], params[3]) - y

    try:
        sol = least_squares(_res, x0=x0, bounds=(lb, ub), method="trf", max_nfev=250)
    except (ValueError, RuntimeError):
        return None

    l_inf, a, t0, alpha = [float(v) for v in sol.x]
    fitted = eval_power_law_loss(t, l_inf, a, t0, alpha)
    rmse = float(np.sqrt(np.mean((fitted - y) ** 2)))
    t_end = int(total_epochs) if total_epochs is not None else int(np.max(t))
    t_grid = np.arange(1, max(t_end, int(np.max(t))) + 1, dtype=np.float64)
    curve = eval_power_law_loss(t_grid, l_inf, a, t0, alpha)

    return {
        "params": {
            "l_inf": round(l_inf, 6),
            "a": round(a, 6),
            "t0": round(t0, 4),
            "alpha": round(alpha, 4),
        },
        "rmse": round(rmse, 6),
        "epochs": [int(v) for v in t_grid],
        "curve": [round(float(v), 6) for v in curve],
    }


# ---------------------------------------------------------------------------
# Empirical Bayes / MAP 3-Model Ensemble Forecasting
# ---------------------------------------------------------------------------


def _prior_band_std(
    t: np.ndarray,
    total_epochs: int,
    prior_cfg: Mapping[str, Any],
    min_std: float,
) -> np.ndarray:
    m_max_std = max(float(prior_cfg.get("m_max_prior_std", 0.06)), min_std)
    prog = np.clip(t / max(float(total_epochs), 1.0), 0.0, 1.0)
    return np.maximum(min_std, m_max_std * (0.55 + 0.45 * prog))


def fit_forecast_ensemble(
    epochs: Sequence[float],
    values: Sequence[float],
    total_epochs: int,
    phase_cfg: Mapping[str, Any],
    *,
    is_transfer: bool | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit the 3-family MAP ensemble (Inverse Power-Law, Weibull, MMF) and predict ``1..total_epochs``.

    During warmup (``t <= max(5, warmup_epochs + 3)``), returns the prior trajectory from ``phase_cfg``.
    After warmup, fits all three bounded curves with exponentially decaying recency weights and
    a decaying MAP penalty toward ``prior_curve.m_max``, then combines them via tail-RMSE weights.
    """
    thr = {**DEFAULT_THRESHOLDS, **(dict(thresholds) if thresholds else {})}
    min_std = float(thr["prior_band_min_std"])

    prior_cfg = dict(phase_cfg.get("prior_curve") or {})
    warmup_epochs = int(phase_cfg.get("warmup_epochs", 3))
    t_warm = max(5, warmup_epochs + 3)

    t_raw = np.asarray(epochs, dtype=np.float64)
    y_raw = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(t_raw) & np.isfinite(y_raw) & (t_raw > 0.0)
    t_obs = t_raw[valid]
    y_obs = np.clip(y_raw[valid], 0.0, 1.0)

    max_obs_t = int(np.max(t_obs)) if len(t_obs) > 0 else 1
    t_end = max(int(total_epochs), max_obs_t, 1)
    t_grid = np.arange(1, t_end + 1, dtype=np.float64)

    prior_grid = eval_prior_curve(t_grid, prior_cfg)
    prior_std_grid = _prior_band_std(t_grid, t_end, prior_cfg, min_std)

    t_now = float(t_obs[-1]) if len(t_obs) > 0 else 1.0
    prior_now = float(eval_prior_curve(t_now, prior_cfg))
    prior_now_std = float(_prior_band_std(np.asarray([t_now]), t_end, prior_cfg, min_std)[0])

    if len(t_obs) <= t_warm:
        return {
            "stage": "warmup",
            "t_warm": t_warm,
            "epochs": [int(v) for v in t_grid],
            "prior_curve": [round(float(v), 6) for v in prior_grid],
            "prior_std_curve": [round(float(v), 6) for v in prior_std_grid],
            "ensemble_curve": [round(float(v), 6) for v in prior_grid],
            "ensemble_std_curve": [round(float(v), 6) for v in prior_std_grid],
            "expected_now": round(prior_now, 6),
            "expected_now_std": round(prior_now_std, 6),
            "pred_final": round(float(prior_grid[-1]), 6),
            "pred_final_std": round(float(prior_std_grid[-1]), 6),
            "model_weights": {},
            "models": {},
        }

    # Adaptive MAP stage (len(t_obs) > t_warm)
    m0_prior = float(prior_cfg.get("m0", float(y_obs[0])))
    m_max_prior = float(prior_cfg.get("m_max", 0.85))
    m_max_prior_std = max(float(prior_cfg.get("m_max_prior_std", 0.06)), 0.015)
    tau_prior = max(float(prior_cfg.get("tau", 10.0)), 1.0)

    family_str = str(prior_cfg.get("family", "")).lower()
    use_transfer = bool(is_transfer) if is_transfer is not None else family_str.endswith("_transfer")
    use_transfer = use_transfer and len(t_obs) >= 8
    tau_dip_fixed = max(float(prior_cfg.get("tau_dip", 2.5)), 1.0)
    dip_prior = float(prior_cfg.get("dip", 0.03)) if use_transfer else 0.0

    # Exponentially decaying recency weights (higher weight on recent epochs)
    recency_w = np.exp(-0.10 * (t_obs[-1] - t_obs))
    recency_w = recency_w * (len(t_obs) / max(float(np.sum(recency_w)), 1e-12))
    sqrt_w = np.sqrt(recency_w)

    # Prior regularization decays as 1 / t_obs_count
    lambda_prior = 1.5 * (float(t_warm) / float(len(t_obs)))
    sqrt_lambda = math.sqrt(lambda_prior)

    # Ensure m_max search space comfortably covers observed max and prior ceiling
    obs_min = float(np.min(y_obs))
    obs_max = float(np.max(y_obs))
    m0_init = float(np.clip(min(float(y_obs[0]), m0_prior), 0.0, max(obs_max - 0.01, 0.01)))
    m_max_init = float(np.clip(max(m_max_prior, obs_max + 0.02), min(0.995, obs_max + 0.005), 0.995))

    m0_lb = 0.0
    m0_ub = min(0.98, max(obs_min + 0.25, float(y_obs[0]) + 0.15, 0.15))
    m_max_lb = max(0.05, min(0.98, obs_max - 0.03))
    m_max_ub = 0.999

    tail_len = max(4, len(t_obs) // 2)
    tail_slice = slice(len(t_obs) - tail_len, len(t_obs))

    specs: list[tuple[str, Any, list[float], list[float], list[float]]] = [
        (
            "inverse_power",
            eval_inverse_power,
            [m0_init, m_max_init, tau_prior, float(prior_cfg.get("beta", 0.8))],
            [m0_lb, m_max_lb, 0.5, 0.15],
            [m0_ub, m_max_ub, max(float(t_end) * 4.0, 40.0), 4.0],
        ),
        (
            "weibull",
            eval_weibull,
            [m0_init, m_max_init, tau_prior, float(prior_cfg.get("gamma", 1.15))],
            [m0_lb, m_max_lb, 0.5, 0.30],
            [m0_ub, m_max_ub, max(float(t_end) * 4.0, 40.0), 3.5],
        ),
        (
            "mmf",
            eval_mmf,
            [m0_init, m_max_init, tau_prior, float(prior_cfg.get("kappa", 1.2))],
            [m0_lb, m_max_lb, 0.5, 0.30],
            [m0_ub, m_max_ub, max(float(t_end) * 4.0, 40.0), 4.0],
        ),
    ]

    fitted_models: dict[str, dict[str, Any]] = {}
    for name, fn, x0_base, lb_base, ub_base in specs:
        x0_list = list(x0_base)
        lb_list = list(lb_base)
        ub_list = list(ub_base)
        if use_transfer:
            x0_list.append(dip_prior)
            lb_list.append(0.0)
            ub_list.append(0.15)

        lb = np.asarray(lb_list, dtype=np.float64)
        ub = np.asarray(ub_list, dtype=np.float64)
        # Ensure strict lb < ub
        ub = np.maximum(ub, lb + 1e-4)
        x0 = np.clip(np.asarray(x0_list, dtype=np.float64), lb + 1e-6, ub - 1e-6)

        def _eval_model(t_vec: np.ndarray, params: np.ndarray, _fn: Any = fn) -> np.ndarray:
            y_pred = _fn(t_vec, params[0], params[1], params[2], params[3])
            if use_transfer:
                y_pred = apply_transfer_dip(y_pred, t_vec, params[4], tau_dip_fixed)
            return y_pred

        def _residuals(params: np.ndarray, _eval: Any = _eval_model) -> np.ndarray:
            y_hat = _eval(t_obs, params)
            data_res = sqrt_w * (y_hat - y_obs)
            prior_m_res = sqrt_lambda * (params[1] - m_max_prior) / m_max_prior_std
            # Gentle anchor on m_max >= m0 to keep curves non-decreasing
            mono_pen = 5.0 * max(0.0, float(params[0] - params[1]))
            extras = [prior_m_res, mono_pen]
            if use_transfer:
                extras.append(sqrt_lambda * (params[4] - dip_prior) / 0.04)
            return np.concatenate([data_res, np.asarray(extras, dtype=np.float64)])

        try:
            sol = least_squares(_residuals, x0=x0, bounds=(lb, ub), method="trf", max_nfev=250)
            params = sol.x
        except (ValueError, RuntimeError):
            continue

        y_hat_obs = np.clip(_eval_model(t_obs, params), 0.0, 1.0)
        y_hat_grid = np.clip(_eval_model(t_grid, params), 0.0, 1.0)
        err = y_hat_obs - y_obs
        tail_rmse = float(np.sqrt(np.mean(err[tail_slice] ** 2)))
        dof = max(1, len(t_obs) - len(params))
        sigma_res = float(np.sqrt(np.sum(recency_w * (err**2)) / dof))
        sigma_res = max(sigma_res, 0.004)

        param_dict = {
            "m0": round(float(params[0]), 6),
            "m_max": round(float(params[1]), 6),
            "tau": round(float(params[2]), 4),
            "shape": round(float(params[3]), 4),
        }
        if use_transfer:
            param_dict["dip"] = round(float(params[4]), 5)
            param_dict["tau_dip"] = round(float(tau_dip_fixed), 4)

        fitted_models[name] = {
            "params": param_dict,
            "tail_rmse": round(tail_rmse, 6),
            "sigma_res": round(sigma_res, 6),
            "pred_final": round(float(y_hat_grid[-1]), 6),
            "curve": y_hat_grid,
        }

    if not fitted_models:
        return {
            "stage": "warmup_fallback",
            "t_warm": t_warm,
            "epochs": [int(v) for v in t_grid],
            "prior_curve": [round(float(v), 6) for v in prior_grid],
            "prior_std_curve": [round(float(v), 6) for v in prior_std_grid],
            "ensemble_curve": [round(float(v), 6) for v in prior_grid],
            "ensemble_std_curve": [round(float(v), 6) for v in prior_std_grid],
            "expected_now": round(prior_now, 6),
            "expected_now_std": round(prior_now_std, 6),
            "pred_final": round(float(prior_grid[-1]), 6),
            "pred_final_std": round(float(prior_std_grid[-1]), 6),
            "model_weights": {},
            "models": {},
        }

    rmses = np.asarray([m["tail_rmse"] for m in fitted_models.values()], dtype=np.float64)
    scale_s = max(0.01, float(np.median(rmses)))
    raw_weights: dict[str, float] = {}
    for name, info in fitted_models.items():
        r = float(info["tail_rmse"])
        raw_weights[name] = math.exp(-((r**2) / (2.0 * (scale_s**2))))
    w_sum = sum(raw_weights.values())
    if w_sum <= 0.0:
        weights = {k: 1.0 / len(fitted_models) for k in fitted_models}
    else:
        weights = {k: v / w_sum for k, v in raw_weights.items()}

    ens_curve = np.zeros_like(t_grid, dtype=np.float64)
    for name, info in fitted_models.items():
        ens_curve += weights[name] * info["curve"]
    ens_curve = np.clip(ens_curve, 0.0, 1.0)

    # Law of total variance + mild horizon uncertainty growth for future extrapolation
    horizon_factor = 1.0 + 0.5 * np.maximum(0.0, t_grid - t_now) / max(float(t_end), 1.0)
    ens_var = np.zeros_like(t_grid, dtype=np.float64)
    for name, info in fitted_models.items():
        p_m = weights[name]
        s_res = float(info["sigma_res"])
        diff = info["curve"] - ens_curve
        ens_var += p_m * ((s_res**2) * horizon_factor + (diff**2))
    ens_std_curve = np.sqrt(np.maximum(ens_var, 1e-8))

    serialized_models = {
        name: {
            "weight": round(weights[name], 4),
            "params": info["params"],
            "tail_rmse": info["tail_rmse"],
            "sigma_res": info["sigma_res"],
            "pred_final": info["pred_final"],
        }
        for name, info in fitted_models.items()
    }

    return {
        "stage": "adaptive",
        "t_warm": t_warm,
        "epochs": [int(v) for v in t_grid],
        "prior_curve": [round(float(v), 6) for v in prior_grid],
        "prior_std_curve": [round(float(v), 6) for v in prior_std_grid],
        "ensemble_curve": [round(float(v), 6) for v in ens_curve],
        "ensemble_std_curve": [round(float(v), 6) for v in ens_std_curve],
        "expected_now": round(prior_now, 6),
        "expected_now_std": round(prior_now_std, 6),
        "pred_final": round(float(ens_curve[-1]), 6),
        "pred_final_std": round(float(ens_std_curve[-1]), 6),
        "model_weights": {k: round(v, 4) for k, v in weights.items()},
        "models": serialized_models,
    }


# ---------------------------------------------------------------------------
# Retrospective Metric Recomputation & Record Extraction
# ---------------------------------------------------------------------------


def recompute_epoch_metrics(
    epoch_record: Mapping[str, Any],
    *,
    rare_classes: Sequence[str] | None = None,
    v6_core_classes: Sequence[str] | None = None,
    text_weight: float = 0.4,
) -> dict[str, Any]:
    """Recompute IoU/Precision/Recall/F1, anchors, geom, OCR, and composite score from ``raw_stats``."""
    raw = epoch_record.get("raw_stats")
    out: dict[str, Any] = {}
    if not isinstance(raw, Mapping):
        return out

    rare_set = tuple(rare_classes) if rare_classes is not None else RARE_TRACKED_CLASSES
    v6_core_set = tuple(v6_core_classes) if v6_core_classes is not None else V6_CORE_RARE_CLASSES

    per_class_raw = raw.get("per_class")
    class_ious: dict[str, float] = {}
    if isinstance(per_class_raw, Mapping):
        per_class = compute_metrics_from_raw_counts(per_class_raw)
        out["per_class_metrics"] = per_class
        class_ious = {k: v["iou"] for k, v in per_class.items()}
        out["class_ious"] = class_ious
        out["miou_rare"] = compute_rare_miou(class_ious, rare_classes=rare_set)
        out["miou_v7_extra8"] = compute_v7_extra8_miou(class_ious)

    v6_raw = raw.get("v6_fold_per_class")
    if isinstance(v6_raw, Mapping):
        v6_metrics = compute_metrics_from_raw_counts(v6_raw)
        v6_ious = {k: v["iou"] for k, v in v6_metrics.items()}
        out["v6_fold_ious"] = v6_ious
        out["miou_v6_core5"] = compute_v6_core5_miou(v6_ious, core_classes=v6_core_set)
        out["miou_v6_all23"] = compute_v6_all23_miou(v6_ious)
    elif class_ious:
        out["miou_v6_core5"] = compute_v6_core5_miou(class_ious, core_classes=v6_core_set)
        out["miou_v6_all23"] = compute_v6_all23_miou(class_ious)

    ov_raw = raw.get("overlap")
    if isinstance(ov_raw, Mapping):
        tp = int(ov_raw.get("tp", 0))
        fp = int(ov_raw.get("fp", 0))
        fn = int(ov_raw.get("fn", 0))
        denom = 2 * tp + fp + fn
        out["overlap_pixel_f1"] = float((2 * tp) / denom) if denom > 0 else None

    geom_raw = raw.get("geom")
    if isinstance(geom_raw, Mapping):
        def _f1(tp_k: str, fp_k: str, fn_k: str) -> float:
            tp_v = int(geom_raw.get(tp_k, 0))
            fp_v = int(geom_raw.get(fp_k, 0))
            fn_v = int(geom_raw.get(fn_k, 0))
            d = 2 * tp_v + fp_v + fn_v
            return float((2 * tp_v) / d) if d > 0 else 1.0

        def _iou(tp_k: str, fp_k: str, fn_k: str) -> float | None:
            tp_v = int(geom_raw.get(tp_k, 0))
            fp_v = int(geom_raw.get(fp_k, 0))
            fn_v = int(geom_raw.get(fn_k, 0))
            u = tp_v + fp_v + fn_v
            return float(tp_v / u) if u > 0 else None

        out["geom_endpoint_f1"] = _f1("ep_tp", "ep_fp", "ep_fn")
        out["geom_pair_f1"] = _f1("pair_tp", "pair_fp", "pair_fn")
        off_cnt = int(geom_raw.get("offset_count", 0))
        off_sum = float(geom_raw.get("offset_abs_sum_px", 0.0))
        out["geom_offset_mae_px"] = float(off_sum / off_cnt) if off_cnt > 0 else 0.0
        su = _iou("stem_up_tp", "stem_up_fp", "stem_up_fn")
        sd = _iou("stem_down_tp", "stem_down_fp", "stem_down_fn")
        stem_vals = [v for v in (su, sd) if v is not None]
        out["geom_stem_miou"] = float(sum(stem_vals) / len(stem_vals)) if stem_vals else 0.0

    ocr_raw = raw.get("ocr")
    cer: float | None = None
    if isinstance(ocr_raw, Mapping):
        if "total_chars" in ocr_raw or "char_edits" in ocr_raw:
            tot_c = int(ocr_raw.get("total_chars", 0))
            tot_w = int(ocr_raw.get("total_words", 0))
            ch_e = int(ocr_raw.get("char_edits", 0))
            wd_e = int(ocr_raw.get("word_edits", 0))
            cer = float(ch_e / tot_c) if tot_c > 0 else 0.0
            wer = float(wd_e / tot_w) if tot_w > 0 else 0.0
            out["oracle_cer"] = cer
            out["oracle_wer"] = wer
        dia_hits = ocr_raw.get("diacritic_hits")
        dia_tot = ocr_raw.get("diacritic_total")
        if dia_hits is not None and dia_tot is not None and int(dia_tot) > 0:
            out["diacritic_acc"] = float(int(dia_hits) / int(dia_tot))
        blk_steps = ocr_raw.get("blank_steps")
        tot_steps = ocr_raw.get("total_steps")
        if blk_steps is not None and tot_steps is not None and int(tot_steps) > 0:
            out["ctc_blank_ratio"] = float(int(blk_steps) / int(tot_steps))
        empty_preds = ocr_raw.get("empty_preds")
        nonempty_gt = ocr_raw.get("nonempty_gt_count")
        if empty_preds is not None and nonempty_gt is not None and int(nonempty_gt) > 0:
            out["ctc_empty_pred_ratio"] = float(int(empty_preds) / int(nonempty_gt))
        pred_char_sum = ocr_raw.get("pred_char_sum")
        gt_char_sum = ocr_raw.get("gt_char_sum")
        if pred_char_sum is not None and gt_char_sum is not None and int(gt_char_sum) > 0:
            out["ctc_pred_gt_len_ratio"] = float(int(pred_char_sum) / int(gt_char_sum))

    if "miou_rare" in out:
        out["score"] = composite_checkpoint_score(
            float(out["miou_rare"]),
            cer,
            text_weight=text_weight,
        )

    return out


def extract_metric_value(record: Mapping[str, Any], metric_name: str) -> float | None:
    """Extract a scalar metric from either canonical ``epochs.jsonl`` or flat ``history.jsonl``."""
    if not metric_name:
        return None

    def _to_float(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f

    # Support dotted paths like "val.loss", "anchor.miou_v6_core5", "canary.mean_entropy"
    if "." in metric_name:
        cur: Any = record
        for part in metric_name.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        return _to_float(cur)

    # Search canonical sections in deterministic priority order
    section_order = ("anchor", "phase_metrics", "val", "train", "canary")
    for sec in section_order:
        sub = record.get(sec)
        if isinstance(sub, Mapping) and metric_name in sub:
            val = _to_float(sub[metric_name])
            if val is not None:
                return val

    # Direct top-level flat fallback (history.jsonl compatibility)
    if metric_name in record:
        return _to_float(record[metric_name])

    # Common aliases
    aliases = {
        "val_loss": ("val", "loss"),
        "train_loss": ("train", "loss"),
        "cer": ("phase_metrics", "oracle_cer"),
        "oracle_cer": ("phase_metrics", "oracle_cer"),
    }
    if metric_name in aliases:
        sec, key = aliases[metric_name]
        sub = record.get(sec)
        if isinstance(sub, Mapping) and key in sub:
            return _to_float(sub[key])

    return None


# ---------------------------------------------------------------------------
# Real-time Сверка & Health Traffic Light
# ---------------------------------------------------------------------------


def evaluate_run_forecast(
    epoch_records: Sequence[Mapping[str, Any]],
    phase_cfg: Mapping[str, Any],
    *,
    thresholds: Mapping[str, Any] | None = None,
    total_epochs: int | None = None,
    is_transfer: bool | None = None,
    include_curves: bool = False,
    rare_classes_override: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Evaluate trajectory forecast, health indicators, and traffic-light status for a run."""
    if not epoch_records:
        return None

    thr = {**DEFAULT_THRESHOLDS, **(dict(thresholds) if thresholds else {})}
    target_metric = str(phase_cfg.get("target_metric", "miou_rare"))
    t_total = int(total_epochs or phase_cfg.get("total_epochs", 40))
    gate_min = float(phase_cfg.get("gate_min", 0.75))
    plateau_min_delta = float(phase_cfg.get("plateau_min_delta_per_5ep", 0.002))
    min_roi = float(phase_cfg.get("min_roi_per_gpu_hour", 0.002))
    w_plat = max(2, int(thr["plateau_window_epochs"]))

    epochs_1based: list[int] = []
    metric_vals: list[float] = []
    train_losses: list[float | None] = []
    val_losses: list[float | None] = []
    gpu_hours: list[float | None] = []
    canary_entropies: list[tuple[int, float]] = []
    ctc_records: list[tuple[int, float, float | None, float | None]] = []

    for idx, rec in enumerate(epoch_records):
        ep1 = int(rec.get("epoch", idx)) + 1
        val_m: float | None = None
        if rare_classes_override is not None and target_metric in ("miou_rare", "score"):
            recomp = recompute_epoch_metrics(rec, rare_classes=rare_classes_override)
            val_m = recomp.get(target_metric)
        if val_m is None:
            val_m = extract_metric_value(rec, target_metric)
        if val_m is None and target_metric != "score":
            val_m = extract_metric_value(rec, "score")
        if val_m is not None:
            epochs_1based.append(ep1)
            metric_vals.append(float(val_m))

        train_losses.append(extract_metric_value(rec, "train_loss"))
        val_losses.append(extract_metric_value(rec, "val_loss"))
        gh = rec.get("gpu_hours_cum")
        gpu_hours.append(float(gh) if isinstance(gh, (int, float)) else None)

        ent = extract_metric_value(rec, "canary.mean_entropy")
        if ent is not None and math.isfinite(ent):
            canary_entropies.append((ep1, ent))

        ctc_b = extract_metric_value(rec, "phase_metrics.ctc_blank_ratio")
        if ctc_b is None:
            ctc_b = extract_metric_value(rec, "ctc_blank_ratio")
        if ctc_b is not None and math.isfinite(ctc_b):
            ctc_empty = extract_metric_value(rec, "phase_metrics.ctc_empty_pred_ratio")
            if ctc_empty is None:
                ctc_empty = extract_metric_value(rec, "ctc_empty_pred_ratio")
            if ctc_empty is None:
                raw_ocr = (rec.get("raw_stats") or {}).get("ocr") if isinstance(rec.get("raw_stats"), Mapping) else None
                if isinstance(raw_ocr, Mapping):
                    ep_cnt = raw_ocr.get("empty_preds")
                    ng_cnt = raw_ocr.get("nonempty_gt_count")
                    if ep_cnt is not None and ng_cnt is not None and int(ng_cnt) > 0:
                        ctc_empty = float(int(ep_cnt) / int(ng_cnt))
            if ctc_empty is not None and not math.isfinite(ctc_empty):
                ctc_empty = None

            ctc_cer = extract_metric_value(rec, "phase_metrics.oracle_cer")
            if ctc_cer is None:
                ctc_cer = extract_metric_value(rec, "cer")
            if ctc_cer is None:
                raw_ocr = (rec.get("raw_stats") or {}).get("ocr") if isinstance(rec.get("raw_stats"), Mapping) else None
                if isinstance(raw_ocr, Mapping) and ("total_chars" in raw_ocr or "char_edits" in raw_ocr):
                    tot_c = int(raw_ocr.get("total_chars", 0))
                    if tot_c > 0:
                        ctc_cer = float(int(raw_ocr.get("char_edits", 0)) / tot_c)
            if ctc_cer is not None and not math.isfinite(ctc_cer):
                ctc_cer = None

            ctc_records.append((ep1, ctc_b, ctc_empty, ctc_cer))

    if not metric_vals:
        return None

    t_arr = np.asarray(epochs_1based, dtype=np.float64)
    y_arr = np.asarray(metric_vals, dtype=np.float64)
    t_now = int(epochs_1based[-1])
    fact_now = float(metric_vals[-1])

    ens = fit_forecast_ensemble(
        t_arr,
        y_arr,
        total_epochs=t_total,
        phase_cfg=phase_cfg,
        is_transfer=is_transfer,
        thresholds=thr,
    )

    prior_cfg = dict(phase_cfg.get("prior_curve") or {})
    min_std = float(thr["prior_band_min_std"])
    prior_at_obs = eval_prior_curve(t_arr, prior_cfg)
    prior_std_at_obs = _prior_band_std(t_arr, max(t_total, t_now), prior_cfg, min_std)
    z_series = (y_arr - prior_at_obs) / np.maximum(prior_std_at_obs, 1e-6)
    z_now = float(z_series[-1])

    pred_final = float(ens["pred_final"])
    pred_final_std = float(ens["pred_final_std"])
    p_gate = gate_reach_probability(pred_final, pred_final_std, gate_min)

    # Marginal velocity / ROI over sliding window w_plat
    roi_per_gpu_hour: float | None = None
    delta_window: float | None = None
    plateau_hits = 0
    if len(y_arr) > w_plat:
        # Use 2-epoch smoothed metric when available to avoid single-epoch noise
        def _smooth(arr: np.ndarray, pos: int) -> float:
            if pos <= 0:
                return float(arr[0])
            return float(0.5 * (arr[pos] + arr[pos - 1]))

        delta_window = _smooth(y_arr, len(y_arr) - 1) - _smooth(y_arr, len(y_arr) - 1 - w_plat)

        # Compute ROI per GPU hour if gpu_hours_cum is available and positive delta
        h_now = gpu_hours[-1]
        h_prev = gpu_hours[len(y_arr) - 1 - w_plat] if len(gpu_hours) >= len(y_arr) else None
        if h_now is not None and h_prev is not None and (h_now - h_prev) > 1e-6:
            roi_per_gpu_hour = float(delta_window / (h_now - h_prev))

        # Check consecutive plateau windows
        req_windows = int(thr["plateau_consecutive_windows"])
        for offset in range(req_windows):
            end_i = len(y_arr) - 1 - offset
            start_i = end_i - w_plat
            if start_i < 0:
                break
            d_w = _smooth(y_arr, end_i) - _smooth(y_arr, start_i)
            is_low_delta = d_w < plateau_min_delta
            is_low_roi = False
            if (
                len(gpu_hours) >= len(y_arr)
                and gpu_hours[end_i] is not None
                and gpu_hours[start_i] is not None
                and (gpu_hours[end_i] - gpu_hours[start_i]) > 0.05  # type: ignore[operator]
            ):
                is_low_roi = (d_w / (gpu_hours[end_i] - gpu_hours[start_i])) < min_roi  # type: ignore[operator]
            if is_low_delta or is_low_roi:
                plateau_hits += 1
            else:
                break

    # Overfitting gap G_gen = L_val - L_train
    overfitting_gap: float | None = None
    last_tl = train_losses[-1]
    last_vl = val_losses[-1]
    if last_tl is not None and last_vl is not None and math.isfinite(last_tl) and math.isfinite(last_vl):
        overfitting_gap = round(float(last_vl - last_tl), 6)

    # Domain drift check: val_loss improved while canary entropy rose > +0.01
    ent_delta_thr = float(thr["domain_drift_entropy_delta"])
    drift_consecutive_req = int(thr["domain_drift_consecutive"])
    drift_events = 0
    if len(canary_entropies) >= 2:
        val_loss_by_ep = {
            int(rec.get("epoch", i)) + 1: val_losses[i]
            for i, rec in enumerate(epoch_records)
            if val_losses[i] is not None and math.isfinite(val_losses[i])  # type: ignore[arg-type]
        }
        for j in range(len(canary_entropies) - 1, 0, -1):
            ep_c, ent_c = canary_entropies[j]
            ep_p, ent_p = canary_entropies[j - 1]
            vl_c = val_loss_by_ep.get(ep_c)
            vl_p = val_loss_by_ep.get(ep_p)
            if vl_c is not None and vl_p is not None and (vl_c < vl_p) and ((ent_c - ent_p) > ent_delta_thr):
                drift_events += 1
            else:
                break
    domain_drift = drift_events >= 1

    # Hard crash / non-finite divergence checks vs non-fatal diagnostic warnings (Point #7)
    reasons: list[str] = []
    diagnostic_warnings: list[str] = []
    diverged = False
    if any(
        v is not None and (math.isnan(v) or math.isinf(v))
        for v in (train_losses[-1], val_losses[-1])
    ):
        diverged = True
        reasons.append("NaN/Inf detected in latest train or validation loss")

    last_rec = epoch_records[-1]
    nonfinite_aborted = bool(last_rec.get("nonfinite_aborted"))
    for sec_key in ("train", "val"):
        sec_val = last_rec.get(sec_key)
        if isinstance(sec_val, Mapping) and sec_val.get("nonfinite_aborted"):
            nonfinite_aborted = True
    if nonfinite_aborted:
        diverged = True
        reasons.append("Run aborted due to non-finite loss/gradients (nonfinite_aborted)")

    finite_vl = [v for v in val_losses if v is not None and math.isfinite(v)]
    if len(finite_vl) >= 3 and finite_vl[-3] > 1e-8:
        jump = (finite_vl[-1] - finite_vl[-3]) / finite_vl[-3]
        if jump > float(thr["val_loss_spike_ratio"]):
            warn_msg = f"val_loss spiked +{jump * 100:.1f}% over last 2 epochs"
            diagnostic_warnings.append(warn_msg)
            reasons.append(warn_msg)

    if ctc_records:
        last_ctc_ep, last_ctc_val, last_ctc_empty, last_ctc_cer = ctc_records[-1]
        empty_thr = float(thr["ctc_empty_pred_collapse_threshold"])
        cer_thr = float(thr["ctc_collapse_min_cer"])
        empty_corroborated = last_ctc_empty is not None and last_ctc_empty >= empty_thr
        cer_corroborated = last_ctc_cer is not None and last_ctc_cer >= cer_thr
        if (
            last_ctc_ep >= int(thr["ctc_blank_min_epoch"])
            and last_ctc_val > float(thr["ctc_blank_collapse_threshold"])
            and (empty_corroborated or cer_corroborated)
        ):
            details: list[str] = [f"blank_ratio={last_ctc_val:.3f}"]
            if last_ctc_empty is not None:
                details.append(f"empty_pred_ratio={last_ctc_empty:.3f}")
            if last_ctc_cer is not None:
                details.append(f"oracle_cer={last_ctc_cer:.3f}")
            warn_msg = f"CTC collapse warning at epoch {last_ctc_ep} ({', '.join(details)})"
            diagnostic_warnings.append(warn_msg)
            reasons.append(warn_msg)

    # Consecutive z-score tails
    z_warn = float(thr["z_warn"])
    z_leak = float(thr["z_leak"])
    under_req = int(thr["underperform_consecutive_epochs"])
    leak_req = int(thr["leak_consecutive_epochs"])

    consec_under = 0
    for zv in reversed(z_series):
        if zv < -z_warn:
            consec_under += 1
        else:
            break

    consec_leak = 0
    for zv in reversed(z_series):
        if zv > z_leak:
            consec_leak += 1
        else:
            break

    is_warmup = ens["stage"] == "warmup"
    progress = float(t_now) / max(float(t_total), 1.0)
    gate_stop_mode = str(thr.get("gate_stop_mode", "advisory")).strip().lower()
    low_gate_prob = (
        ens["stage"] == "adaptive"
        and progress >= float(thr["gate_stop_min_progress"])
        and p_gate < float(thr["gate_stop_prob"])
    )
    advisory_check = bool(low_gate_prob and gate_stop_mode != "strict")
    gate_reason = (
        f"gate_reach_prob={p_gate:.2f} < {float(thr['gate_stop_prob']):.2f} at {progress * 100:.0f}% progress"
    )

    status = "GREEN"
    if diverged:
        status = "RED_DIVERGENCE"
    elif is_warmup:
        status = "WARMUP"
        reasons.append(
            f"Warmup stage: insufficient epochs for adaptive forecast "
            f"(epoch {t_now} <= t_warm {ens['t_warm']})"
        )
    elif consec_under >= under_req or (low_gate_prob and gate_stop_mode == "strict"):
        status = "RED_UNDERPERFORM"
        if consec_under >= under_req:
            reasons.append(f"z_score={z_now:+.2f} < -{z_warn:.1f} for {consec_under} consecutive epochs")
        if low_gate_prob:
            reasons.append(gate_reason)
    elif diagnostic_warnings:
        status = "YELLOW_DIAGNOSTIC"
        if low_gate_prob:
            reasons.append(f"Advisory gate check: {gate_reason}")
    elif low_gate_prob:
        status = "YELLOW_CHECK_GATE"
        reasons.append(f"Advisory gate check: {gate_reason}")
    elif drift_events >= drift_consecutive_req:
        status = "YELLOW_DOMAIN_DRIFT"
        reasons.append(f"Domain drift: val_loss improved while canary entropy rose {drift_events}x consecutively")
    elif progress > float(thr["plateau_min_progress"]) and plateau_hits >= int(thr["plateau_consecutive_windows"]):
        status = "YELLOW_PLATEAU"
        reasons.append(
            f"Plateau: Δ{w_plat}ep={delta_window:+.4f} below {plateau_min_delta:.4f} for {plateau_hits} windows"
            if delta_window is not None
            else "Plateau detected"
        )
    elif consec_leak >= leak_req:
        status = "BLUE_CHECK_LEAK"
        reasons.append(
            f"z_score={z_now:+.2f} > +{z_leak:.1f} for {consec_leak} consecutive epochs — verify no train/val leak"
        )
    else:
        reasons.append("Within expected trajectory corridor")

    exp_now = float(ens["expected_now"])
    exp_std = float(ens["expected_now_std"])

    result: dict[str, Any] = {
        "target_metric": target_metric,
        "epoch": t_now,
        "total_epochs": t_total,
        "stage": ens["stage"],
        "is_warmup": bool(is_warmup),
        "fact_now": round(fact_now, 6),
        "expected_now": round(exp_now, 6),
        "expected_band_low": round(max(0.0, exp_now - z_warn * exp_std), 6),
        "expected_band_high": round(min(1.0, exp_now + z_warn * exp_std), 6),
        "pred_final": round(pred_final, 6),
        "pred_final_std": round(pred_final_std, 6),
        "gate_min": round(gate_min, 6),
        "z_score": round(z_now, 4),
        "gate_reach_prob": round(p_gate, 4),
        "delta_window": round(delta_window, 6) if delta_window is not None else None,
        "roi_per_gpu_hour": round(roi_per_gpu_hour, 6) if roi_per_gpu_hour is not None else None,
        "overfitting_gap": overfitting_gap,
        "domain_drift": bool(domain_drift),
        "advisory_check": bool(advisory_check),
        "diagnostic_warnings": diagnostic_warnings,
        "status": status,
        "reasons": reasons,
    }

    if include_curves:
        finite_vl_pairs = [
            (int(rec.get("epoch", i)) + 1, val_losses[i])
            for i, rec in enumerate(epoch_records)
            if val_losses[i] is not None and math.isfinite(val_losses[i]) and val_losses[i] > 0.0  # type: ignore[operator,arg-type]
        ]
        loss_fit = (
            fit_power_law_loss(
                [p[0] for p in finite_vl_pairs],
                [float(p[1]) for p in finite_vl_pairs],  # type: ignore[arg-type]
                total_epochs=t_total,
            )
            if len(finite_vl_pairs) >= 4
            else None
        )
        result["curves"] = {
            "epochs": ens["epochs"],
            "prior_curve": ens["prior_curve"],
            "prior_std_curve": ens["prior_std_curve"],
            "ensemble_curve": ens["ensemble_curve"],
            "ensemble_std_curve": ens["ensemble_std_curve"],
            "observed_epochs": epochs_1based,
            "observed_values": [round(float(v), 6) for v in metric_vals],
            "model_weights": ens["model_weights"],
            "models": ens["models"],
            "val_loss_fit": loss_fit,
        }

    return result


# ---------------------------------------------------------------------------
# Rolling-Origin Backtesting on Completed Runs (Point #8)
# ---------------------------------------------------------------------------


_STOP_FLAG_STATUSES: frozenset[str] = frozenset(
    {"RED_UNDERPERFORM", "YELLOW_CHECK_GATE", "RED_DIVERGENCE"}
)


def _extract_target_metric_for_backtest(rec: Mapping[str, Any], target_metric: str) -> float | None:
    val = extract_metric_value(rec, target_metric)
    if val is None and target_metric != "score":
        val = extract_metric_value(rec, "score")
    if val is not None and math.isfinite(val):
        return float(val)
    return None


def backtest_run_forecast(
    epoch_records: Sequence[Mapping[str, Any]],
    phase_cfg: Mapping[str, Any],
    *,
    horizons: Sequence[float] = (0.25, 0.40, 0.60),
    thresholds: Mapping[str, Any] | None = None,
    total_epochs: int | None = None,
    is_transfer: bool | None = None,
) -> dict[str, Any] | None:
    """Evaluate rolling-origin forecast accuracy on hidden continuations of a completed run.

    For each fractional horizon ``h`` in ``horizons`` (``cut_n = max(1, round(h * T))``), runs
    :func:`evaluate_run_forecast` on ``epoch_records[:cut_n]`` and compares its final-epoch
    prediction against both the actual final metric and a naive last-point baseline.
    """
    if not epoch_records:
        return None

    target_metric = str(phase_cfg.get("target_metric", "miou_rare"))
    gate_min = float(phase_cfg.get("gate_min", 0.75))

    all_metrics = [_extract_target_metric_for_backtest(rec, target_metric) for rec in epoch_records]
    valid_metrics = [m for m in all_metrics if m is not None]
    if not valid_metrics:
        return None

    actual_final = float(valid_metrics[-1])
    actual_passed_gate = bool(actual_final >= gate_min)

    num_recs = len(epoch_records)
    last_ep1 = int(epoch_records[-1].get("epoch", num_recs - 1)) + 1
    t_total = int(total_epochs) if total_epochs is not None else max(num_recs, last_ep1)

    total_gh_raw = epoch_records[-1].get("gpu_hours_cum")
    total_gpu_hours: float | None = (
        float(total_gh_raw)
        if isinstance(total_gh_raw, (int, float)) and not isinstance(total_gh_raw, bool) and math.isfinite(float(total_gh_raw))
        else None
    )

    horizon_results: list[dict[str, Any]] = []
    for h_raw in horizons:
        h = float(h_raw)
        if not math.isfinite(h) or h <= 0.0:
            continue
        cut_n = max(1, min(num_recs, round(h * num_recs)))
        prefix = epoch_records[:cut_n]
        fc = evaluate_run_forecast(
            prefix,
            phase_cfg,
            thresholds=thresholds,
            total_epochs=t_total,
            is_transfer=is_transfer,
            include_curves=False,
        )
        if fc is None:
            continue

        cut_metrics = [m for m in all_metrics[:cut_n] if m is not None]
        naive_pred = float(cut_metrics[-1]) if cut_metrics else float(fc["fact_now"])
        pred_final = float(fc["pred_final"])
        pred_final_std = float(fc["pred_final_std"])

        ens_abs_err = abs(pred_final - actual_final)
        naive_abs_err = abs(naive_pred - actual_final)
        within_95_pi = bool(ens_abs_err <= 1.96 * pred_final_std)

        status = str(fc["status"])
        would_flag_stop = status in _STOP_FLAG_STATUSES
        false_stop = bool(would_flag_stop and actual_passed_gate)

        cut_gh_raw = prefix[-1].get("gpu_hours_cum")
        cut_gpu_hours: float | None = (
            float(cut_gh_raw)
            if isinstance(cut_gh_raw, (int, float)) and not isinstance(cut_gh_raw, bool) and math.isfinite(float(cut_gh_raw))
            else None
        )
        if would_flag_stop and not actual_passed_gate and total_gpu_hours is not None and cut_gpu_hours is not None:
            gpu_hours_saved = max(0.0, total_gpu_hours - cut_gpu_hours)
        else:
            gpu_hours_saved = 0.0

        horizon_results.append(
            {
                "horizon": round(h, 4),
                "cut_epoch": int(fc["epoch"]),
                "total_epochs": int(t_total),
                "stage": str(fc["stage"]),
                "status": status,
                "actual_final": round(actual_final, 6),
                "ensemble_pred": round(pred_final, 6),
                "ensemble_std": round(pred_final_std, 6),
                "ensemble_abs_err": round(ens_abs_err, 6),
                "naive_pred": round(naive_pred, 6),
                "naive_abs_err": round(naive_abs_err, 6),
                "within_95_pi": within_95_pi,
                "would_flag_stop": would_flag_stop,
                "actual_passed_gate": actual_passed_gate,
                "false_stop": false_stop,
                "gpu_hours_saved": round(gpu_hours_saved, 6),
            }
        )

    return {
        "target_metric": target_metric,
        "total_epochs": int(t_total),
        "actual_final": round(actual_final, 6),
        "gate_min": round(gate_min, 6),
        "actual_passed_gate": actual_passed_gate,
        "total_gpu_hours": round(total_gpu_hours, 6) if total_gpu_hours is not None else None,
        "horizons": horizon_results,
    }


def aggregate_backtest_reports(
    run_backtests: Sequence[Mapping[str, Any] | Sequence[Mapping[str, Any]] | None],
) -> dict[str, Any]:
    """Aggregate rolling-origin backtest metrics per horizon across multiple completed runs."""
    grouped: dict[float, list[Mapping[str, Any]]] = {}
    valid_run_count = 0

    for item in run_backtests:
        if item is None:
            continue
        rows: Sequence[Mapping[str, Any]]
        if isinstance(item, Mapping):
            raw_h = item.get("horizons")
            if isinstance(raw_h, Sequence) and not isinstance(raw_h, (str, bytes)):
                rows = [r for r in raw_h if isinstance(r, Mapping)]
            elif "horizon" in item:
                rows = [item]
            else:
                continue
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            rows = [r for r in item if isinstance(r, Mapping)]
        else:
            continue

        if not rows:
            continue
        valid_run_count += 1
        for row in rows:
            h_val = row.get("horizon")
            if h_val is None:
                continue
            h_key = round(float(h_val), 4)
            grouped.setdefault(h_key, []).append(row)

    summary_list: list[dict[str, Any]] = []
    by_horizon: dict[str, dict[str, Any]] = {}

    for h_key in sorted(grouped.keys()):
        rows = grouped[h_key]
        n = len(rows)
        ens_errs = [float(r["ensemble_abs_err"]) for r in rows if r.get("ensemble_abs_err") is not None]
        naive_errs = [float(r["naive_abs_err"]) for r in rows if r.get("naive_abs_err") is not None]
        pi95_hits = sum(1 for r in rows if bool(r.get("within_95_pi")))
        false_stops = sum(1 for r in rows if bool(r.get("false_stop")))
        passed_gate_count = sum(1 for r in rows if bool(r.get("actual_passed_gate")))
        total_saved = sum(float(r.get("gpu_hours_saved", 0.0) or 0.0) for r in rows)

        entry: dict[str, Any] = {
            "horizon": h_key,
            "num_runs": n,
            "ensemble_mae": round(float(sum(ens_errs) / len(ens_errs)), 6) if ens_errs else None,
            "naive_mae": round(float(sum(naive_errs) / len(naive_errs)), 6) if naive_errs else None,
            "pi95_coverage": round(float(pi95_hits / n), 4) if n > 0 else 0.0,
            "false_stop_count": int(false_stops),
            "false_stop_rate": round(float(false_stops / n), 4) if n > 0 else 0.0,
            "passed_gate_count": int(passed_gate_count),
            "false_stop_rate_on_passed": (
                round(float(false_stops / passed_gate_count), 4) if passed_gate_count > 0 else None
            ),
            "total_gpu_hours_saved": round(float(total_saved), 6),
        }
        summary_list.append(entry)
        by_horizon[f"{h_key:.2f}"] = entry

    return {
        "num_runs": int(valid_run_count),
        "horizons": summary_list,
        "by_horizon": by_horizon,
    }


# ---------------------------------------------------------------------------
# Macro-level Evolution Models (v6 -> v8.0)
# ---------------------------------------------------------------------------


def compute_error_reduction(
    m_prev: float,
    m_curr: float,
    *,
    e_floor: float = 0.05,
    lower_is_better: bool = False,
) -> float | None:
    """Compute factual residual error reduction ``r_i = (E_{k-1} - E_k) / (E_{k-1} - E_floor)``."""
    e_prev = float(m_prev) if lower_is_better else 1.0 - float(m_prev)
    e_curr = float(m_curr) if lower_is_better else 1.0 - float(m_curr)
    denom = e_prev - float(e_floor)
    if abs(denom) <= 1e-9:
        return None
    return float((e_prev - e_curr) / denom)


def project_error_reduction_budget(
    m0: float,
    planned_r_list: Sequence[float],
    *,
    e_floor: float = 0.05,
    lower_is_better: bool = False,
) -> list[dict[str, float]]:
    """Project planned residual error and metric values across ``k`` sequential upgrades."""
    e_prev = float(m0) if lower_is_better else 1.0 - float(m0)
    e_fl = float(e_floor)
    prod = 1.0
    steps: list[dict[str, float]] = [
        {
            "step": 0,
            "planned_r": 0.0,
            "error": round(e_prev, 6),
            "metric": round(e_prev if lower_is_better else 1.0 - e_prev, 6),
        }
    ]
    for idx, r_val in enumerate(planned_r_list, start=1):
        prod *= 1.0 - float(r_val)
        e_k = e_fl + (e_prev - e_fl) * prod
        m_k = e_k if lower_is_better else 1.0 - e_k
        steps.append(
            {
                "step": idx,
                "planned_r": round(float(r_val), 6),
                "error": round(float(e_k), 6),
                "metric": round(float(m_k), 6),
            }
        )
    return steps


def metric_to_logit(m: float, *, eps: float = 1e-6) -> float:
    """Convert bounded quality metric ``M in (0, 1)`` to additive logit scale ``ln(M / (1 - M))``."""
    p = min(max(float(m), eps), 1.0 - eps)
    return float(math.log(p / (1.0 - p)))


def logit_to_metric(logit_val: float) -> float:
    """Inverse of ``metric_to_logit``: ``1 / (1 + exp(-logit_val))``."""
    x = min(max(float(logit_val), -60.0), 60.0)
    return float(1.0 / (1.0 + math.exp(-x)))


def _parse_scaling_observations(
    observations: Sequence[Mapping[str, Any]],
    *,
    strict_open_unit_error: bool = False,
) -> list[dict[str, float]]:
    """Extract clean ``(num_params, num_samples, metric, error)`` tuples from observation mappings."""
    parsed: list[dict[str, float]] = []
    for obs in observations:
        n_v = obs.get("num_params") if obs.get("num_params") is not None else obs.get("n_params")
        d_v = obs.get("num_samples") if obs.get("num_samples") is not None else obs.get("n_samples")
        m_v = obs.get("metric")
        e_v = obs.get("error")
        if m_v is None and e_v is not None:
            m_v = 1.0 - float(e_v)
        if e_v is None and m_v is not None:
            e_v = 1.0 - float(m_v)
        if n_v is None or d_v is None or m_v is None or e_v is None:
            continue
        if any(isinstance(x, bool) for x in (n_v, d_v, m_v, e_v)):
            continue
        try:
            nf, df, mf, ef = float(n_v), float(d_v), float(m_v), float(e_v)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(nf) and math.isfinite(df) and math.isfinite(mf) and math.isfinite(ef)):
            continue
        if nf <= 0.0 or df <= 0.0:
            continue
        if strict_open_unit_error and not (0.0 < ef < 1.0):
            continue
        parsed.append({"num_params": nf, "num_samples": df, "metric": mf, "error": ef})
    return parsed


def compute_scaling_2x2_deltas(
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute observed 2x2 factorial scaling cells and marginal deltas along N and D (Point #9).

    Groups repeated seeds by ``(num_params, num_samples)``, calculates cell mean/std,
    measures observed marginal quality gains when scaling ``N`` at fixed ``D``
    (``delta_N_effects``) and scaling ``D`` at fixed ``N`` (``delta_D_effects``), and checks
    whether at least one complete 2x2 block (``>=2`` param sizes x ``>=2`` data sizes) exists.

    Note: equal relative error reduction along N or D does not prove equal engineering or
    compute effort.
    """
    valid = _parse_scaling_observations(observations, strict_open_unit_error=False)
    grouped: dict[tuple[float, float], list[dict[str, float]]] = {}
    for row in valid:
        key = (row["num_params"], row["num_samples"])
        grouped.setdefault(key, []).append(row)

    cells: list[dict[str, Any]] = []
    cell_map: dict[tuple[float, float], dict[str, Any]] = {}
    for n_val, d_val in sorted(grouped.keys()):
        bucket = grouped[(n_val, d_val)]
        m_arr = np.asarray([r["metric"] for r in bucket], dtype=np.float64)
        e_arr = np.asarray([r["error"] for r in bucket], dtype=np.float64)
        cell = {
            "num_params": n_val,
            "num_samples": d_val,
            "n_params": n_val,
            "n_samples": d_val,
            "count": len(bucket),
            "metric_mean": round(float(np.mean(m_arr)), 6),
            "metric_std": round(float(np.std(m_arr, ddof=0)), 6),
            "error_mean": round(float(np.mean(e_arr)), 6),
            "error_std": round(float(np.std(e_arr, ddof=0)), 6),
        }
        cells.append(cell)
        cell_map[(n_val, d_val)] = cell

    param_sizes = sorted({n for n, _ in cell_map})
    sample_sizes = sorted({d for _, d in cell_map})

    # Complete 2x2 check: at least one pair (n1 < n2) x (d1 < d2) with all 4 corners observed
    is_complete_2x2 = False
    if len(param_sizes) >= 2 and len(sample_sizes) >= 2:
        for i in range(len(param_sizes)):
            for j in range(i + 1, len(param_sizes)):
                n1, n2 = param_sizes[i], param_sizes[j]
                shared_d = [d for d in sample_sizes if (n1, d) in cell_map and (n2, d) in cell_map]
                if len(shared_d) >= 2:
                    is_complete_2x2 = True
                    break
            if is_complete_2x2:
                break

    delta_n_effects: list[dict[str, Any]] = []
    for d_val in sample_sizes:
        ns_at_d = sorted(n for (n, dd) in cell_map if dd == d_val)
        for idx in range(len(ns_at_d) - 1):
            n_small, n_large = ns_at_d[idx], ns_at_d[idx + 1]
            c_small = cell_map[(n_small, d_val)]
            c_large = cell_map[(n_large, d_val)]
            delta_n_effects.append(
                {
                    "fixed_num_samples": d_val,
                    "n_small": n_small,
                    "n_large": n_large,
                    "n_ratio": round(float(n_large / n_small), 4),
                    "metric_small": c_small["metric_mean"],
                    "metric_large": c_large["metric_mean"],
                    "delta_metric": round(float(c_large["metric_mean"] - c_small["metric_mean"]), 6),
                    "delta_error": round(float(c_large["error_mean"] - c_small["error_mean"]), 6),
                }
            )

    delta_d_effects: list[dict[str, Any]] = []
    for n_val in param_sizes:
        ds_at_n = sorted(d for (nn, d) in cell_map if nn == n_val)
        for idx in range(len(ds_at_n) - 1):
            d_small, d_large = ds_at_n[idx], ds_at_n[idx + 1]
            c_small = cell_map[(n_val, d_small)]
            c_large = cell_map[(n_val, d_large)]
            delta_d_effects.append(
                {
                    "fixed_num_params": n_val,
                    "d_small": d_small,
                    "d_large": d_large,
                    "d_ratio": round(float(d_large / d_small), 4),
                    "metric_small": c_small["metric_mean"],
                    "metric_large": c_large["metric_mean"],
                    "delta_metric": round(float(c_large["metric_mean"] - c_small["metric_mean"]), 6),
                    "delta_error": round(float(c_large["error_mean"] - c_small["error_mean"]), 6),
                }
            )

    mean_delta_n: float | None = (
        float(np.mean([e["delta_metric"] for e in delta_n_effects])) if delta_n_effects else None
    )
    mean_delta_d: float | None = (
        float(np.mean([e["delta_metric"] for e in delta_d_effects])) if delta_d_effects else None
    )

    return {
        "num_observations": len(valid),
        "num_cells": len(cells),
        "param_sizes": param_sizes,
        "sample_sizes": sample_sizes,
        "cells": cells,
        "delta_N_effects": delta_n_effects,
        "delta_D_effects": delta_d_effects,
        "mean_delta_N": round(mean_delta_n, 6) if mean_delta_n is not None else None,
        "mean_delta_D": round(mean_delta_d, 6) if mean_delta_d is not None else None,
        "mean_delta_error_N": round(-mean_delta_n, 6) if mean_delta_n is not None else None,
        "mean_delta_error_D": round(-mean_delta_d, 6) if mean_delta_d is not None else None,
        "is_complete_2x2": bool(is_complete_2x2),
        "effort_caveat": "Equal relative error reduction does not imply equal engineering or compute effort.",
    }


def fit_scaling_law_nd(
    observations: Sequence[Mapping[str, Any]],
    *,
    min_points: int = 6,
) -> dict[str, Any]:
    """Fit ``E(N, D) = E_inf + A * N^(-alpha_N) + B * D^(-alpha_D)`` with 2x2 factorial fallback.

    Each observation mapping should provide ``num_params`` (or ``n_params``) > 0,
    ``num_samples`` (or ``n_samples``) > 0, and either ``error`` (in (0, 1)) or ``metric``
    (converted via ``1 - metric``).

    Always returns observed ``factorial_2x2`` deltas via :func:`compute_scaling_2x2_deltas`.
    Requires at least ``min_points`` (default 6) valid observations and variation across
    ``>= 2`` distinct parameter counts and ``>= 2`` distinct sample sizes before fitting the
    5-parameter scaling law; otherwise returns ``{"status": "insufficient_data", ...}``.
    """
    valid_obs = _parse_scaling_observations(observations, strict_open_unit_error=True)
    factorial_2x2 = compute_scaling_2x2_deltas(valid_obs)

    ns = [row["num_params"] for row in valid_obs]
    ds = [row["num_samples"] for row in valid_obs]
    es = [row["error"] for row in valid_obs]
    num_cells = int(factorial_2x2["num_cells"])
    req_points = max(6, int(min_points))

    if len(es) < req_points or num_cells < req_points or len(set(ns)) < 2 or len(set(ds)) < 2:
        reason_parts: list[str] = []
        if num_cells < req_points:
            reason_parts.append(
                f"need at least {req_points} distinct (num_params, num_samples) design cells "
                f"to fit 5-parameter E(N, D) (got {num_cells} cells from {len(es)} observations)"
            )
        if len(set(ns)) < 2:
            reason_parts.append(f"need >= 2 distinct num_params values (got {len(set(ns))})")
        if len(set(ds)) < 2:
            reason_parts.append(f"need >= 2 distinct num_samples values (got {len(set(ds))})")
        return {
            "status": "insufficient_data",
            "reason": "; ".join(reason_parts),
            "num_points": len(es),
            "num_cells": num_cells,
            "min_points_required": req_points,
            "factorial_2x2": factorial_2x2,
        }

    n_arr = np.asarray(ns, dtype=np.float64)
    d_arr = np.asarray(ds, dtype=np.float64)
    e_arr = np.asarray(es, dtype=np.float64)

    n_ref = float(np.median(n_arr))
    d_ref = float(np.median(d_arr))
    n_norm = n_arr / n_ref
    d_norm = d_arr / d_ref

    e_min = float(np.min(e_arr))
    e_span = max(float(np.max(e_arr)) - e_min, 0.02)

    # Fit in normalized coordinates: E = E_inf + a_n * (N/N_ref)^(-alpha_n) + b_d * (D/D_ref)^(-alpha_d)
    x0 = np.array([max(0.01, e_min * 0.5), e_span * 0.5, 0.35, e_span * 0.5, 0.35], dtype=np.float64)
    lb = np.array([0.0, 1e-6, 0.05, 1e-6, 0.05], dtype=np.float64)
    ub = np.array([max(e_min * 0.99, 0.005), 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-7, ub - 1e-7)

    def _res(params: np.ndarray) -> np.ndarray:
        pred = params[0] + params[1] * np.power(n_norm, -params[2]) + params[3] * np.power(d_norm, -params[4])
        return pred - e_arr

    try:
        sol = least_squares(_res, x0=x0, bounds=(lb, ub), method="trf", max_nfev=400)
    except (ValueError, RuntimeError) as exc:
        return {
            "status": "fit_failed",
            "reason": f"Nonlinear least-squares fit failed: {exc}",
            "num_points": len(es),
            "min_points_required": req_points,
            "factorial_2x2": factorial_2x2,
        }

    e_inf, a_norm, alpha_n, b_norm, alpha_d = [float(v) for v in sol.x]
    pred = e_inf + a_norm * np.power(n_norm, -alpha_n) + b_norm * np.power(d_norm, -alpha_d)
    rmse = float(np.sqrt(np.mean((pred - e_arr) ** 2)))

    # Convert back to raw N, D coefficients: A = a_norm * N_ref^alpha_n, B = b_norm * D_ref^alpha_d
    a_raw = a_norm * (n_ref**alpha_n)
    b_raw = b_norm * (d_ref**alpha_d)

    # Frontier marginal log-sensitivities at largest (N, D)
    n_max = float(np.max(n_arr))
    d_max = float(np.max(d_arr))
    term_n = a_norm * ((n_max / n_ref) ** (-alpha_n))
    term_d = b_norm * ((d_max / d_ref) ** (-alpha_d))
    d_e_d_ln_n = -alpha_n * term_n
    d_e_d_ln_d = -alpha_d * term_d

    if abs(d_e_d_ln_d) > 1.3 * abs(d_e_d_ln_n):
        bottleneck = "scale_data"
    elif abs(d_e_d_ln_n) > 1.3 * abs(d_e_d_ln_d):
        bottleneck = "scale_model"
    else:
        bottleneck = "balanced"

    return {
        "status": "ok",
        "e_inf": round(e_inf, 6),
        "a": a_raw,
        "alpha_n": round(alpha_n, 4),
        "b": b_raw,
        "alpha_d": round(alpha_d, 4),
        "rmse": round(rmse, 6),
        "n_points": len(es),
        "num_points": len(es),
        "min_points_required": req_points,
        "frontier_n": n_max,
        "frontier_d": d_max,
        "d_error_d_ln_n": round(float(d_e_d_ln_n), 6),
        "d_error_d_ln_d": round(float(d_e_d_ln_d), 6),
        "bottleneck": bottleneck,
        "factorial_2x2": factorial_2x2,
    }


def compute_readiness_radar(
    metrics: Mapping[str, Any],
    radar_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the 5-axis Readiness Radar (``docs/MONITORING.md`` §5.2.3).

    Supports raw metric inputs:
      - ``miou_v6_core5``
      - ``miou_v7_extra8`` and ``overlap_pixel_f1``
      - ``geom_pair_f1`` and ``geom_stem_miou``
      - ``pred_box_cer`` (or ``oracle_cer`` / ``ocr_cer``)
      - ``sosna_score``
    """
    cfg = dict(radar_cfg) if radar_cfg else {}
    clip_min = float(cfg.get("clip_min", 0.0))
    clip_max = float(cfg.get("clip_max", 1.2))
    axes_cfg = cfg.get("axes") or [
        {"id": "v6_core", "label": "Базовый OMR (v6-core)", "weight": 0.25, "baseline": 0.68, "target": 0.85},
        {"id": "overlap_extra", "label": "Перекрытия и новые классы", "weight": 0.20, "baseline": 0.0, "target": 0.78},
        {"id": "geometry", "label": "Геометрия лиг/штилей (Head 2)", "weight": 0.20, "baseline": 0.0, "target": 0.82},
        {"id": "ocr", "label": "Встроенный OCR (Head 3)", "weight": 0.15, "baseline": 0.85, "target": 0.98},
        {"id": "real_e2e", "label": "Реальные сканы и Go E2E", "weight": 0.20, "baseline": 0.7439, "target": 0.92},
    ]

    def _f(key: str) -> float | None:
        v = metrics.get(key)
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    def _axis_raw(axis_id: str) -> float | None:
        if axis_id == "v6_core":
            return _f("miou_v6_core5")
        if axis_id == "overlap_extra":
            e8 = _f("miou_v7_extra8")
            ov = _f("overlap_pixel_f1")
            if e8 is not None and ov is not None:
                return 0.5 * e8 + 0.5 * ov
            return e8 if e8 is not None else ov
        if axis_id == "geometry":
            gp = _f("geom_pair_f1")
            gs = _f("geom_stem_miou")
            if gp is not None and gs is not None:
                return 0.6 * gp + 0.4 * gs
            return gp if gp is not None else gs
        if axis_id == "ocr":
            cer = _f("pred_box_cer")
            if cer is None:
                cer = _f("oracle_cer")
            if cer is None:
                cer = _f("ocr_cer")
            return (1.0 - cer) if cer is not None else None
        if axis_id == "real_e2e":
            return _f("sosna_score")
        return _f(axis_id)

    axes_out: list[dict[str, Any]] = []
    r_total = 0.0
    measured_weight = 0.0
    for ax in axes_cfg:
        aid = str(ax["id"])
        w = float(ax.get("weight", 0.2))
        base = float(ax.get("baseline", 0.0))
        target = float(ax.get("target", 1.0))
        raw_val = _axis_raw(aid)
        if raw_val is None or abs(target - base) <= 1e-9:
            score = 0.0
            measured = False
        else:
            score = float(min(max((raw_val - base) / (target - base), clip_min), clip_max))
            measured = True
            measured_weight += w
        r_total += w * score
        axes_out.append(
            {
                "id": aid,
                "label": str(ax.get("label", aid)),
                "weight": w,
                "baseline": base,
                "target": target,
                "raw_value": round(raw_val, 6) if raw_val is not None else None,
                "score": round(score, 4),
                "measured": measured,
            }
        )

    return {
        "r_total": round(float(r_total), 4),
        "measured_weight": round(float(measured_weight), 4),
        "axes": axes_out,
    }
