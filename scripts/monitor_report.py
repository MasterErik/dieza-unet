#!/usr/bin/env python3
"""Analytical monitoring report, trajectory forecasting, external watchdog, backtesting, ONNX baseline evaluator, and Go-eval importer (Stages M1-M3).

Usage examples:
    # 1. Generate interactive report.html + console traffic-light summary across runs/ (reads registry/ + legacy runs/registry.jsonl)
    python scripts/monitor_report.py --runs-dir runs --out runs/report.html

    # 2. Check heartbeat.json watchdog status across runs (exit 2 on alert with --watchdog-fail-on-alert)
    python scripts/monitor_report.py --runs-dir runs --check-watchdog --no-html

    # 3. Run rolling-origin forecast backtesting (25% / 40% / 60% vs naive last-point baseline)
    python scripts/monitor_report.py --runs-dir runs --backtest --out runs/report.html

    # 4. Retrospectively recompute rare mIoU on a custom subset of classes directly from raw_stats
    python scripts/monitor_report.py --runs-dir runs --recompute-rare-classes Sharp,Flat,Natural,Dot,Flag

    # 5. Record frozen val baseline for dieza-unet-v6.onnx (or any v7 ONNX) into registry/<run_id>.json
    python scripts/monitor_report.py \\
        --eval-onnx-baseline models/dieza-unet-v6.onnx \\
        --val-dir data/shards/val \\
        --baseline-out-dir runs/baseline_v6

    # 6. Record Go acceptance metrics, E2E MusicXML breakdown, and provenance into registry/<run_id>.json
    python scripts/monitor_report.py \\
        --record-go-eval --run-id dieza-unet-v6 --go-phase v6 \\
        --sosna-score 334/449 --sosna-p1-p3 334/334 --sosna-rhythm 25/25 \\
        --sosna-p4-offset "-2 semitones / 115 notes" --exact-measures 42/48 \\
        --slur-both-notes-f1 0.91 --probev36 36/36 --latency-ms 45.0 \\
        --weights-sha256 abc123 --reference-sha256 def456 \\
        --go-builder-version omr-engine@main --tiling-params "tile=768,overlap=128,blend=hann" \\
        --closed-tickets T-yo,T-slur --no-html
"""

from __future__ import annotations

import argparse
import html
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dieza_unet_v7.constants import V6_CLASSES, V7_CLASSES
from dieza_unet_v7.launch import sync_telemetry_from_remote, sync_telemetry_to_remote
from dieza_unet_v7.training.forecast import (
    DEFAULT_REGISTRY_DIR,
    DEFAULT_TRAJECTORIES_PATH,
    aggregate_backtest_reports,
    append_registry_entry,
    backtest_run_forecast,
    compute_error_reduction,
    compute_readiness_radar,
    compute_scaling_2x2_deltas,
    evaluate_run_forecast,
    extract_metric_value,
    fit_scaling_law_nd,
    load_expected_trajectories,
    load_registry,
    metric_to_logit,
    recompute_epoch_metrics,
    reconstruct_epoch_records_from_registry,
    record_training_run_to_registry,
    resolve_phase_config,
)
from dieza_unet_v7.training.metrics import (
    IoUAccumulator,
    composite_checkpoint_score,
    compute_metrics_from_raw_counts,
    compute_rare_miou,
    compute_v6_all23_miou,
    compute_v6_core5_miou,
    compute_v7_extra8_miou,
)
from dieza_unet_v7.training.monitoring import (
    LOG_SCHEMA_VERSION,
    METRIC_SCHEMA_VERSION,
    JsonlSink,
    check_run_watchdog,
    compute_dataset_fingerprint,
    get_git_metadata,
)

# ---------------------------------------------------------------------------
# Run Discovery & Loading
# ---------------------------------------------------------------------------


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    return obj


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _deduplicate_epochs(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep the latest entry per epoch index (handles Spot resume rewrites cleanly)."""
    by_ep: dict[int, dict[str, Any]] = {}
    order: list[int] = []
    for idx, rec in enumerate(records):
        ep = int(rec.get("epoch", idx))
        if ep not in by_ep:
            order.append(ep)
        by_ep[ep] = dict(rec)
    return [by_ep[ep] for ep in sorted(order)]


def discover_run_dirs(runs_dir: Path) -> list[Path]:
    """Find run directories under ``runs_dir`` containing canonical or legacy telemetry files."""
    if not runs_dir.is_dir():
        return []

    candidates: list[Path] = []
    marker_files = ("epochs.jsonl", "history.jsonl", "run_manifest.json", "heartbeat.json")

    if any((runs_dir / m).is_file() for m in marker_files):
        candidates.append(runs_dir)

    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if any((child / m).is_file() for m in marker_files):
            candidates.append(child)
            continue
        # Support 1 extra level of nesting (e.g. runs/phase1/v7_0_try1)
        for grand in sorted(child.iterdir()):
            if grand.is_dir() and any((grand / m).is_file() for m in marker_files):
                candidates.append(grand)

    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def _load_combined_registry(
    registry_arg: Path | None,
    runs_dir: Path,
    *,
    default_registry_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load registry entries from an explicit path or default ``registry/`` + legacy ``<runs_dir>/registry.jsonl``."""
    if registry_arg is not None:
        return load_registry(registry_arg)

    reg_dir = default_registry_dir if default_registry_dir is not None else DEFAULT_REGISTRY_DIR
    legacy_path = runs_dir / "registry.jsonl"

    tagged: list[tuple[str, int, int, dict[str, Any]]] = []
    if legacy_path.is_file():
        for idx, item in enumerate(load_registry(legacy_path)):
            ts = str(item.get("recorded_at_utc") or item.get("recorded_at") or "")
            tagged.append((ts, 0, idx, item))
    if reg_dir.exists():
        for idx, item in enumerate(load_registry(reg_dir)):
            ts = str(item.get("recorded_at_utc") or item.get("recorded_at") or "")
            tagged.append((ts, 1, idx, item))

    tagged.sort(key=lambda tup: (tup[0], tup[1], tup[2]))

    seen_keys: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for _, _, _, item in tagged:
        norm = {k: v for k, v in item.items() if k != "schema_version"}
        key = json.dumps(norm, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(item)
    return deduped


def load_run_bundle(
    run_dir: Path,
    *,
    train_stall_sec: float = 900.0,
    validate_stall_sec: float = 1800.0,
    sync_stale_sec: float = 3600.0,
) -> dict[str, Any]:
    """Load manifest, epochs (canonical or history.jsonl fallback), steps, alerts, and optional heartbeat watchdog."""
    manifest_path = run_dir / "run_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                manifest = obj
        except (OSError, json.JSONDecodeError):
            manifest = {}

    epochs_path = run_dir / "epochs.jsonl"
    history_path = run_dir / "history.jsonl"
    if epochs_path.is_file():
        epochs = _deduplicate_epochs(_read_jsonl(epochs_path))
        source_kind = "epochs.jsonl"
    elif history_path.is_file():
        epochs = _deduplicate_epochs(_read_jsonl(history_path))
        source_kind = "history.jsonl"
    else:
        epochs = []
        source_kind = "manifest_only"

    steps = _read_jsonl(run_dir / "steps.jsonl")
    alerts = _read_jsonl(run_dir / "alerts.jsonl")

    watchdog: dict[str, Any] | None = None
    if (run_dir / "heartbeat.json").is_file():
        watchdog = check_run_watchdog(
            run_dir,
            train_stall_sec=train_stall_sec,
            validate_stall_sec=validate_stall_sec,
            sync_stale_sec=sync_stale_sec,
        )

    created = manifest.get("created_at_utc")
    if not created:
        try:
            created = datetime.fromtimestamp(run_dir.stat().st_mtime, tz=UTC).isoformat()
        except OSError:
            created = ""

    resolved_run_id = str(
        manifest.get("run_id")
        or (watchdog.get("run_id") if isinstance(watchdog, Mapping) and watchdog.get("run_id") else None)
        or run_dir.name
    )

    return {
        "run_dir": str(run_dir),
        "run_id": resolved_run_id,
        "created_at_utc": str(created),
        "manifest": manifest,
        "epochs": epochs,
        "steps": steps,
        "alerts": alerts,
        "watchdog": watchdog,
        "source_kind": source_kind,
    }


def _format_duration_sec(sec: float | None) -> str:
    """Format an elapsed duration in seconds into a compact human-readable token (e.g. ``45s``, ``12m05s``, ``2h15m``)."""
    if sec is None or isinstance(sec, bool):
        return "-"
    try:
        val = float(sec)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(val):
        return "-"
    val = max(0.0, val)
    if val < 60.0:
        return f"{val:.0f}s"
    if val < 3600.0:
        mins, rem = divmod(round(val), 60)
        return f"{mins}m{rem:02d}s"
    hours, rem = divmod(round(val), 3600)
    mins = rem // 60
    return f"{hours}h{mins:02d}m"


def format_watchdog_table(results: Sequence[Mapping[str, Any]]) -> str:
    """Format external ``heartbeat.json`` watchdog inspection results as a clean console table."""
    lines: list[str] = []
    lines.append("=" * 108)
    lines.append("dieza-unet-v7+ External Watchdog Check (heartbeat.json)")
    lines.append("=" * 108)
    if not results:
        lines.append("No runs found.")
        lines.append("=" * 108)
        return "\n".join(lines)

    header = (
        f"{'RUN ID':<24} {'STATUS':<20} {'STATE':<12} "
        f"{'PROGRESS_AGE':>12} {'SYNC_AGE':>10}  {'SYNC_ERR'}"
    )
    lines.append(header)
    lines.append("-" * max(len(header), 108))

    alert_count = 0
    for item in results:
        rid = str(item.get("run_id") or "unnamed")[:24]
        status = str(item.get("status") or "UNKNOWN")[:20]
        state = str(item.get("state") or "-")[:12]
        prog_s = _format_duration_sec(item.get("progress_age_sec"))
        sync_s = _format_duration_sec(item.get("sync_age_sec"))
        sync_err = str(item.get("last_sync_error") or "-")
        if len(sync_err) > 40:
            sync_err = sync_err[:37] + "..."
        if item.get("is_alert"):
            alert_count += 1
        lines.append(
            f"{rid:<24} {status:<20} {state:<12} {prog_s:>12} {sync_s:>10}  {sync_err}"
        )
        reasons = item.get("reasons") or []
        if reasons:
            lines.append(f"    -> {'; '.join(str(r) for r in reasons)}")

    lines.append("-" * 108)
    lines.append(f"Checked {len(results)} run(s): {alert_count} alert(s)")
    lines.append("=" * 108)
    return "\n".join(lines)


def parse_backtest_horizons(raw: str | Sequence[float]) -> list[float]:
    """Parse comma-separated fractional backtest horizons in ``(0, 1]``."""
    tokens: Sequence[Any] = (
        [t.strip() for t in raw.split(",") if t.strip()]
        if isinstance(raw, str)
        else list(raw)
    )
    horizons: list[float] = []
    for tok in tokens:
        if isinstance(tok, bool):
            raise TypeError(f"Boolean is not a valid backtest horizon: {tok!r}")
        val = float(tok)
        if not math.isfinite(val) or val <= 0.0 or val > 1.0:
            raise ValueError(f"Backtest horizon must be in (0, 1], got {tok!r}")
        horizons.append(val)
    if not horizons:
        raise ValueError("At least one valid backtest horizon is required")
    return horizons


# ---------------------------------------------------------------------------
# Go Acceptance Importer (Stage M3)
# ---------------------------------------------------------------------------


def parse_score_or_fraction(raw: str | float) -> tuple[float, int | None, int | None]:
    """Parse a float score (e.g. ``"0.7439"``) or integer fraction (e.g. ``"334/449"``).

    Returns ``(value, passed, total)`` where ``passed`` and ``total`` are ``None`` for plain floats.
    Raises ``ValueError`` on invalid input, non-finite numbers, or zero/negative denominator,
    and ``TypeError`` on unsupported types (including ``bool``).
    """
    if isinstance(raw, bool):
        raise TypeError(f"Boolean is not a valid score or fraction: {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Score must be finite, got {raw!r}")
        return val, None, None
    if not isinstance(raw, str):
        raise TypeError(f"Unsupported score/fraction type: {type(raw).__name__}")

    s = raw.strip()
    if not s:
        raise ValueError("Empty score/fraction string")

    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid fraction format (expected 'passed/total'): {raw!r}")
        try:
            passed = int(parts[0].strip())
            total = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"Fraction numerator and denominator must be integers: {raw!r}") from exc
        if total <= 0:
            raise ValueError(f"Fraction denominator must be > 0, got {total} in {raw!r}")
        if passed < 0:
            raise ValueError(f"Fraction numerator must be >= 0, got {passed} in {raw!r}")
        return float(passed) / float(total), passed, total

    try:
        val = float(s)
    except ValueError as exc:
        raise ValueError(f"Invalid float score: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Score must be finite, got {raw!r}")
    return val, None, None


def _clean_optional_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned if cleaned else None


def _parse_finite_optional_float(raw: float | None, name: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError(f"{name} cannot be a boolean: {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return val


def record_go_eval_to_registry(
    registry_path: str | Path,
    *,
    run_id: str,
    sosna_score: str | float | None = None,
    sosna_p1_p3: str | float | None = None,
    sosna_rhythm: str | float | None = None,
    sosna_p4_offset: str | None = None,
    exact_measures: str | float | None = None,
    slur_both_notes_f1: float | None = None,
    probev36_pass: int | None = None,
    probev36_total: int | None = None,
    probev36_ratio: float | None = None,
    ort_max_abs_diff: float | None = None,
    int8_miou_delta: float | None = None,
    latency_ms: float | None = None,
    weights_sha256: str | None = None,
    reference_sha256: str | None = None,
    go_builder_version: str | None = None,
    tiling_params: str | None = None,
    closed_tickets: Sequence[str] | str = (),
    phase: str | None = None,
    change_tag: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Record Model-level ONNX parity + Go E2E MusicXML breakdown & provenance into registry."""
    clean_run_id = str(run_id).strip()
    if not clean_run_id:
        raise ValueError("run_id must be a non-empty string")

    sosna_val: float | None = None
    sosna_passed: int | None = None
    sosna_total: int | None = None
    if sosna_score is not None:
        sosna_val, sosna_passed, sosna_total = parse_score_or_fraction(sosna_score)

    p36_pass_int = int(probev36_pass) if probev36_pass is not None else None
    p36_total_int = int(probev36_total) if probev36_total is not None else None
    if p36_total_int is not None and p36_total_int <= 0:
        raise ValueError(f"probev36_total must be > 0, got {p36_total_int}")
    if p36_pass_int is not None and p36_pass_int < 0:
        raise ValueError(f"probev36_pass must be >= 0, got {p36_pass_int}")

    resolved_p36_ratio: float | None = None
    if p36_pass_int is not None and p36_total_int is not None:
        resolved_p36_ratio = float(p36_pass_int) / float(p36_total_int)
    elif probev36_ratio is not None:
        f_ratio = _parse_finite_optional_float(probev36_ratio, "probev36_ratio")
        resolved_p36_ratio = f_ratio

    ort_val = _parse_finite_optional_float(ort_max_abs_diff, "ort_max_abs_diff")
    int8_val = _parse_finite_optional_float(int8_miou_delta, "int8_miou_delta")
    lat_val = _parse_finite_optional_float(latency_ms, "latency_ms")
    slur_both_val = _parse_finite_optional_float(slur_both_notes_f1, "slur_both_notes_f1")

    e2e_musicxml: dict[str, Any] = {}
    if sosna_val is not None:
        e2e_musicxml["sosna_score"] = sosna_val
        if sosna_passed is not None and sosna_total is not None:
            e2e_musicxml["sosna_passed"] = sosna_passed
            e2e_musicxml["sosna_total"] = sosna_total

    for field_name, raw_val in (
        ("sosna_p1_p3", sosna_p1_p3),
        ("sosna_rhythm", sosna_rhythm),
        ("exact_measures", exact_measures),
    ):
        if raw_val is not None:
            f_val, f_pass, f_tot = parse_score_or_fraction(raw_val)
            e2e_musicxml[field_name] = f_val
            if f_pass is not None and f_tot is not None:
                e2e_musicxml[f"{field_name}_passed"] = f_pass
                e2e_musicxml[f"{field_name}_total"] = f_tot

    clean_p4_offset = _clean_optional_str(sosna_p4_offset)
    if clean_p4_offset is not None:
        e2e_musicxml["sosna_p4_offset"] = clean_p4_offset

    if slur_both_val is not None:
        e2e_musicxml["slur_both_notes_f1"] = slur_both_val

    if resolved_p36_ratio is not None:
        e2e_musicxml["probev36_ratio"] = resolved_p36_ratio
        if p36_pass_int is not None and p36_total_int is not None:
            e2e_musicxml["probev36_pass"] = p36_pass_int
            e2e_musicxml["probev36_total"] = p36_total_int

    provenance: dict[str, Any] = {}
    for prov_key, prov_raw in (
        ("weights_sha256", weights_sha256),
        ("reference_sha256", reference_sha256),
        ("go_builder_version", go_builder_version),
        ("tiling_params", tiling_params),
    ):
        cleaned_v = _clean_optional_str(prov_raw)
        if cleaned_v is not None:
            provenance[prov_key] = cleaned_v

    if isinstance(closed_tickets, str):
        tickets_list = list(dict.fromkeys(t.strip() for t in closed_tickets.split(",") if t.strip()))
    else:
        tickets_list = list(dict.fromkeys(str(t).strip() for t in closed_tickets if str(t).strip()))

    entry: dict[str, Any] = {
        "kind": "go_eval",
        "run_id": clean_run_id,
        "phase": phase,
        "change_tag": change_tag,
        "sosna_score": sosna_val,
        "probev36_pass": p36_pass_int,
        "probev36_total": p36_total_int,
        "probev36_ratio": resolved_p36_ratio,
        "ort_max_abs_diff": ort_val,
        "int8_miou_delta": int8_val,
        "latency_ms": lat_val,
        "closed_tickets": tickets_list,
        "notes": notes,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    if sosna_passed is not None and sosna_total is not None:
        entry["sosna_passed"] = sosna_passed
        entry["sosna_total"] = sosna_total
    if e2e_musicxml:
        entry["e2e_musicxml"] = e2e_musicxml
    if provenance:
        entry["provenance"] = provenance

    append_registry_entry(registry_path, entry)
    return entry


# ---------------------------------------------------------------------------
# Analysis Pipeline
# ---------------------------------------------------------------------------


def _extract_latest_metrics_summary(
    epoch_records: Sequence[Mapping[str, Any]],
    *,
    rare_classes_override: Sequence[str] | None = None,
    text_weight: float = 0.4,
) -> dict[str, Any]:
    if not epoch_records:
        return {}
    latest = epoch_records[-1]
    recomp = recompute_epoch_metrics(
        latest,
        rare_classes=rare_classes_override,
        text_weight=text_weight,
    )

    def _pick(key: str) -> float | None:
        if key in recomp and recomp[key] is not None:
            return float(recomp[key])
        return extract_metric_value(latest, key)

    phase_m = latest.get("phase_metrics") if isinstance(latest.get("phase_metrics"), Mapping) else {}
    val_m = latest.get("val") if isinstance(latest.get("val"), Mapping) else {}

    per_stratum: dict[str, float] | None = None
    raw_stats = latest.get("raw_stats") if isinstance(latest.get("raw_stats"), Mapping) else {}
    if rare_classes_override is not None and isinstance(raw_stats.get("per_stratum"), Mapping):
        per_stratum = {}
        for st, counts in raw_stats["per_stratum"].items():
            if isinstance(counts, Mapping):
                st_ious = {k: v["iou"] for k, v in compute_metrics_from_raw_counts(counts).items()}
                per_stratum[str(st)] = round(compute_rare_miou(st_ious, rare_classes=rare_classes_override), 6)
    elif isinstance(phase_m.get("per_stratum_miou_rare"), Mapping):
        per_stratum = {str(k): float(v) for k, v in phase_m["per_stratum_miou_rare"].items()}

    raw_score_val = extract_metric_value(latest, "raw_score")
    ema_gap_val = (
        float(val_m["ema_vs_raw_gap"])
        if isinstance(val_m.get("ema_vs_raw_gap"), (int, float))
        else extract_metric_value(latest, "ema_vs_raw_gap")
    )

    ocr_raw = raw_stats.get("ocr") if isinstance(raw_stats.get("ocr"), Mapping) else {}
    oracle_cer = _pick("oracle_cer")
    if oracle_cer is None:
        oracle_cer = extract_metric_value(latest, "cer")
    pred_box_cer = _pick("pred_box_cer")
    if pred_box_cer is None and isinstance(ocr_raw, Mapping):
        pb_tot = ocr_raw.get("pred_box_total_chars")
        pb_ed = ocr_raw.get("pred_box_char_edits")
        if isinstance(pb_tot, (int, float)) and pb_tot > 0 and isinstance(pb_ed, (int, float)):
            pred_box_cer = float(pb_ed) / float(pb_tot)

    box_f1 = _pick("box_f1")
    if box_f1 is None:
        box_f1 = _pick("pred_box_f1")

    ctc_blank_ratio = _pick("ctc_blank_ratio")
    if ctc_blank_ratio is None and isinstance(ocr_raw, Mapping):
        ctc_tot = ocr_raw.get("ctc_total_frames") if ocr_raw.get("ctc_total_frames") is not None else ocr_raw.get("total_steps")
        ctc_blk = ocr_raw.get("ctc_blank_frames") if ocr_raw.get("ctc_blank_frames") is not None else ocr_raw.get("blank_steps")
        if isinstance(ctc_tot, (int, float)) and ctc_tot > 0 and isinstance(ctc_blk, (int, float)):
            ctc_blank_ratio = float(ctc_blk) / float(ctc_tot)

    ctc_empty_pred_ratio = _pick("ctc_empty_pred_ratio")
    if ctc_empty_pred_ratio is None and isinstance(ocr_raw, Mapping):
        ep_cnt = ocr_raw.get("empty_preds")
        ng_cnt = ocr_raw.get("nonempty_gt_count")
        if isinstance(ep_cnt, (int, float)) and isinstance(ng_cnt, (int, float)) and ng_cnt > 0:
            ctc_empty_pred_ratio = float(ep_cnt) / float(ng_cnt)

    ctc_pred_gt_len_ratio = _pick("ctc_pred_gt_len_ratio")
    if ctc_pred_gt_len_ratio is None and isinstance(ocr_raw, Mapping):
        p_sum = ocr_raw.get("pred_char_sum")
        g_sum = ocr_raw.get("gt_char_sum")
        if isinstance(p_sum, (int, float)) and isinstance(g_sum, (int, float)) and g_sum > 0:
            ctc_pred_gt_len_ratio = float(p_sum) / float(g_sum)

    diacritic_acc = _pick("diacritic_acc")
    if diacritic_acc is None and isinstance(ocr_raw, Mapping):
        dia_tot = ocr_raw.get("diacritic_total")
        dia_ok = ocr_raw.get("diacritic_hits") if ocr_raw.get("diacritic_hits") is not None else ocr_raw.get("diacritic_correct")
        if isinstance(dia_tot, (int, float)) and dia_tot > 0 and isinstance(dia_ok, (int, float)):
            diacritic_acc = float(dia_ok) / float(dia_tot)

    ocr_detector_gap: float | None = (
        round(pred_box_cer - oracle_cer, 6)
        if pred_box_cer is not None and oracle_cer is not None
        else None
    )

    raw_top20: Any = latest.get("ocr_errors_top20")
    if raw_top20 is None and isinstance(phase_m, Mapping):
        raw_top20 = phase_m.get("ocr_errors_top20")
    if raw_top20 is None and oracle_cer != 0.0:
        for prev_rec in reversed(epoch_records[:-1]):
            cand = prev_rec.get("ocr_errors_top20")
            if cand is None and isinstance(prev_rec.get("phase_metrics"), Mapping):
                cand = prev_rec["phase_metrics"].get("ocr_errors_top20")
            if isinstance(cand, list):
                raw_top20 = cand
                break
            prev_cer = extract_metric_value(prev_rec, "oracle_cer")
            if prev_cer is None:
                prev_cer = extract_metric_value(prev_rec, "cer")
            if prev_cer == 0.0:
                break
    ocr_errors_top20: list[dict[str, Any]] | None = None
    if isinstance(raw_top20, list):
        ocr_errors_top20 = [dict(item) for item in raw_top20 if isinstance(item, Mapping)]

    return {
        "miou_v6_core5": _pick("miou_v6_core5"),
        "miou_v6_all23": _pick("miou_v6_all23"),
        "miou_rare": _pick("miou_rare"),
        "miou_v7_extra8": _pick("miou_v7_extra8"),
        "overlap_pixel_f1": _pick("overlap_pixel_f1"),
        "geom_endpoint_f1": _pick("geom_endpoint_f1"),
        "geom_pair_f1": _pick("geom_pair_f1"),
        "geom_offset_mae_px": _pick("geom_offset_mae_px"),
        "geom_stem_miou": _pick("geom_stem_miou"),
        "oracle_cer": oracle_cer,
        "oracle_wer": _pick("oracle_wer"),
        "pred_box_cer": pred_box_cer,
        "ocr_detector_gap": ocr_detector_gap,
        "box_f1": box_f1,
        "diacritic_acc": diacritic_acc,
        "ctc_blank_ratio": ctc_blank_ratio,
        "ctc_empty_pred_ratio": ctc_empty_pred_ratio,
        "ctc_pred_gt_len_ratio": ctc_pred_gt_len_ratio,
        "ocr_errors_top20": ocr_errors_top20,
        "score": _pick("score"),
        "raw_score": raw_score_val,
        "ema_vs_raw_gap": ema_gap_val,
        "val_loss": extract_metric_value(latest, "val_loss"),
        "train_loss": extract_metric_value(latest, "train_loss"),
        "per_class_metrics": recomp.get("per_class_metrics"),
        "class_ious": recomp.get("class_ious") or (
            dict(latest["class_ious"]) if isinstance(latest.get("class_ious"), Mapping) else None
        ),
        "per_stratum_miou_rare": per_stratum,
        "metric_schema_version": latest.get("metric_schema_version", 1),
    }


def _merge_go_eval_fields(
    latest_dst: dict[str, Any],
    go_eval_dst: dict[str, Any],
    reg: Mapping[str, Any],
) -> None:
    """Merge Go acceptance and ONNX parity fields onto target dicts (later entries win)."""
    if reg.get("sosna_score") is not None:
        val_s = float(reg["sosna_score"])
        latest_dst["sosna_score"] = val_s
        go_eval_dst["sosna_score"] = val_s
        if reg.get("sosna_passed") is not None and reg.get("sosna_total") is not None:
            latest_dst["sosna_passed"] = int(reg["sosna_passed"])
            latest_dst["sosna_total"] = int(reg["sosna_total"])
            go_eval_dst["sosna_passed"] = int(reg["sosna_passed"])
            go_eval_dst["sosna_total"] = int(reg["sosna_total"])
        else:
            latest_dst.pop("sosna_passed", None)
            latest_dst.pop("sosna_total", None)
            go_eval_dst.pop("sosna_passed", None)
            go_eval_dst.pop("sosna_total", None)
    else:
        for k in ("sosna_passed", "sosna_total"):
            if reg.get(k) is not None:
                val_i = int(reg[k])
                latest_dst[k] = val_i
                go_eval_dst[k] = val_i

    if reg.get("probev36_ratio") is not None:
        val_p = float(reg["probev36_ratio"])
        latest_dst["probev36_ratio"] = val_p
        go_eval_dst["probev36_ratio"] = val_p
        if reg.get("probev36_pass") is not None and reg.get("probev36_total") is not None:
            latest_dst["probev36_pass"] = int(reg["probev36_pass"])
            latest_dst["probev36_total"] = int(reg["probev36_total"])
            go_eval_dst["probev36_pass"] = int(reg["probev36_pass"])
            go_eval_dst["probev36_total"] = int(reg["probev36_total"])
        else:
            latest_dst.pop("probev36_pass", None)
            latest_dst.pop("probev36_total", None)
            go_eval_dst.pop("probev36_pass", None)
            go_eval_dst.pop("probev36_total", None)
    elif reg.get("probev36_pass") is not None and reg.get("probev36_total") is not None:
        p_pass = int(reg["probev36_pass"])
        p_tot = int(reg["probev36_total"])
        if p_tot > 0:
            ratio = float(p_pass) / float(p_tot)
            latest_dst["probev36_pass"] = p_pass
            latest_dst["probev36_total"] = p_tot
            latest_dst["probev36_ratio"] = ratio
            go_eval_dst["probev36_pass"] = p_pass
            go_eval_dst["probev36_total"] = p_tot
            go_eval_dst["probev36_ratio"] = ratio

    for float_key in ("ort_max_abs_diff", "int8_miou_delta", "latency_ms"):
        if reg.get(float_key) is not None:
            val_f = float(reg[float_key])
            latest_dst[float_key] = val_f
            go_eval_dst[float_key] = val_f

    raw_tickets = reg.get("closed_tickets")
    if isinstance(raw_tickets, Sequence) and not isinstance(raw_tickets, str):
        tickets = list(dict.fromkeys(str(t).strip() for t in raw_tickets if str(t).strip()))
        if tickets or "closed_tickets" not in go_eval_dst:
            latest_dst["closed_tickets"] = tickets
            go_eval_dst["closed_tickets"] = tickets
    elif isinstance(raw_tickets, str) and raw_tickets.strip():
        tickets = list(dict.fromkeys(t.strip() for t in raw_tickets.split(",") if t.strip()))
        latest_dst["closed_tickets"] = tickets
        go_eval_dst["closed_tickets"] = tickets

    if reg.get("kind") == "go_eval":
        if reg.get("notes") is not None:
            go_eval_dst["notes"] = str(reg["notes"])
        if reg.get("recorded_at_utc") is not None:
            go_eval_dst["recorded_at_utc"] = str(reg["recorded_at_utc"])

    # Merge E2E MusicXML breakdown sub-dict (Point #6)
    e2e_merged: dict[str, Any] = dict(go_eval_dst.get("e2e_musicxml") or {})
    src_e2e = reg.get("e2e_musicxml") if isinstance(reg.get("e2e_musicxml"), Mapping) else {}

    def _merge_fraction_pair(
        dst: dict[str, Any],
        src: Mapping[str, Any],
        score_k: str,
        pass_k: str,
        tot_k: str,
    ) -> None:
        if src.get(score_k) is not None:
            dst[score_k] = float(src[score_k])
            if src.get(pass_k) is not None and src.get(tot_k) is not None:
                dst[pass_k] = int(src[pass_k])
                dst[tot_k] = int(src[tot_k])
            else:
                dst.pop(pass_k, None)
                dst.pop(tot_k, None)
        elif src.get(pass_k) is not None and src.get(tot_k) is not None:
            p_i = int(src[pass_k])
            t_i = int(src[tot_k])
            if t_i > 0:
                dst[score_k] = float(p_i) / float(t_i)
                dst[pass_k] = p_i
                dst[tot_k] = t_i

    for sk, pk, tk in (
        ("sosna_score", "sosna_passed", "sosna_total"),
        ("sosna_p1_p3", "sosna_p1_p3_passed", "sosna_p1_p3_total"),
        ("sosna_rhythm", "sosna_rhythm_passed", "sosna_rhythm_total"),
        ("exact_measures", "exact_measures_passed", "exact_measures_total"),
        ("probev36_ratio", "probev36_pass", "probev36_total"),
    ):
        if sk in src_e2e or (pk in src_e2e and tk in src_e2e):
            _merge_fraction_pair(e2e_merged, src_e2e, sk, pk, tk)
        elif sk in reg or (pk in reg and tk in reg):
            _merge_fraction_pair(e2e_merged, reg, sk, pk, tk)

    p4_raw = src_e2e.get("sosna_p4_offset") if "sosna_p4_offset" in src_e2e else reg.get("sosna_p4_offset")
    p4_clean = _clean_optional_str(p4_raw)
    if p4_clean is not None:
        e2e_merged["sosna_p4_offset"] = p4_clean

    slur_raw = (
        src_e2e.get("slur_both_notes_f1")
        if "slur_both_notes_f1" in src_e2e
        else reg.get("slur_both_notes_f1")
    )
    if slur_raw is not None and not isinstance(slur_raw, bool):
        slur_f = float(slur_raw)
        if math.isfinite(slur_f):
            e2e_merged["slur_both_notes_f1"] = slur_f

    if e2e_merged:
        go_eval_dst["e2e_musicxml"] = e2e_merged
        latest_dst["e2e_musicxml"] = dict(e2e_merged)

    # Merge provenance sub-dict (Point #6)
    prov_merged: dict[str, Any] = dict(go_eval_dst.get("provenance") or {})
    src_prov = reg.get("provenance") if isinstance(reg.get("provenance"), Mapping) else {}
    for prov_k in ("weights_sha256", "reference_sha256", "go_builder_version", "tiling_params"):
        val_p = src_prov.get(prov_k) if prov_k in src_prov else reg.get(prov_k)
        clean_p = _clean_optional_str(val_p)
        if clean_p is not None:
            prov_merged[prov_k] = clean_p
    if prov_merged:
        go_eval_dst["provenance"] = prov_merged
        latest_dst["provenance"] = dict(prov_merged)


def _is_same_phase_warm_finetune(
    manifest: Mapping[str, Any],
    phase_cfg: Mapping[str, Any] | None,
) -> bool:
    """Return True when a run warm-starts ~all weights onto a phase whose prior assumes training from scratch."""
    if phase_cfg is None:
        return False
    parent_id = str(manifest.get("parent_run_id") or "").strip()
    tr_raw = manifest.get("transfer_ratio")
    try:
        transfer_ratio = float(tr_raw) if tr_raw is not None and not isinstance(tr_raw, bool) else None
    except (TypeError, ValueError):
        transfer_ratio = None
    init_mode = str(manifest.get("init_mode") or "").strip().lower()
    is_warm_full_transfer = (
        bool(parent_id)
        and transfer_ratio is not None
        and math.isfinite(transfer_ratio)
        and transfer_ratio >= 0.99
    ) or (
        init_mode in ("init_from", "finetune")
        and transfer_ratio is not None
        and math.isfinite(transfer_ratio)
        and transfer_ratio >= 0.99
    )
    if not is_warm_full_transfer:
        return False
    prior_cfg = phase_cfg.get("prior_curve") if isinstance(phase_cfg.get("prior_curve"), Mapping) else {}
    family = str(prior_cfg.get("family") or "").lower().strip()
    if family.endswith("_transfer"):
        return False
    m0_prior = float(prior_cfg.get("m0", 0.0))
    return m0_prior < 0.70


def analyze_runs(
    run_bundles: Sequence[Mapping[str, Any]],
    trajectories: Mapping[str, Any],
    *,
    registry_entries: Sequence[Mapping[str, Any]] = (),
    rare_classes_override: Sequence[str] | None = None,
    text_weight: float = 0.4,
    run_backtest: bool = False,
    backtest_horizons: Sequence[float] = (0.25, 0.40, 0.60),
) -> dict[str, Any]:
    """Run full micro + macro monitoring analysis across discovered runs and registry milestones."""
    thresholds = trajectories.get("thresholds") if isinstance(trajectories.get("thresholds"), Mapping) else {}
    e_floor_default = float(thresholds.get("e_floor_default", 0.05))

    # Reconstruct virtual run bundles for historical training runs recorded in registry/
    # when their local runs/<run_id>/ directory is absent (e.g. fresh machine after git pull).
    local_run_ids = {str(b.get("run_id") or "").strip() for b in run_bundles if str(b.get("run_id") or "").strip()}
    reg_training_by_id: dict[str, dict[str, Any]] = {}
    for reg in registry_entries:
        rid = str(reg.get("run_id") or "").strip()
        if not rid or rid in local_run_ids:
            continue
        is_tr = reg.get("kind") == "training_run" or (
            isinstance(reg.get("epoch_curve"), list) and len(reg["epoch_curve"]) > 0
        )
        if not is_tr:
            continue
        merged_tr = reg_training_by_id.setdefault(rid, {})
        for k, v in reg.items():
            if v is not None or k not in merged_tr:
                merged_tr[k] = v

    combined_bundles: list[Mapping[str, Any]] = list(run_bundles)
    for rid, tr_rec in reg_training_by_id.items():
        recon_epochs = reconstruct_epoch_records_from_registry(tr_rec)
        if not recon_epochs:
            continue
        tr_manifest: dict[str, Any] = {
            "run_id": rid,
            "phase": tr_rec.get("phase") or "unknown",
            "profile": tr_rec.get("profile") or "unknown",
            "experiment": tr_rec.get("experiment") or rid,
            "change_tag": tr_rec.get("change_tag"),
            "change_category": tr_rec.get("change_category") or "training",
            "notes": tr_rec.get("notes"),
            "parent_run_id": tr_rec.get("parent_run_id"),
            "init_mode": tr_rec.get("init_mode"),
            "transfer_ratio": tr_rec.get("transfer_ratio"),
            "epochs_planned": tr_rec.get("epochs_planned"),
            "git_sha": tr_rec.get("git_sha"),
            "num_params": tr_rec.get("num_params"),
            "num_train_samples": tr_rec.get("num_train_samples"),
            "metric_schema_version": tr_rec.get("metric_schema_version", 1),
            "created_at_utc": tr_rec.get("created_at_utc") or tr_rec.get("recorded_at_utc") or "",
        }
        combined_bundles.append(
            {
                "run_id": rid,
                "run_dir": f"registry/{rid}.json",
                "source": "registry",
                "created_at_utc": str(tr_manifest["created_at_utc"]),
                "manifest": tr_manifest,
                "epochs": recon_epochs,
                "steps": [],
                "alerts": [],
                "watchdog": None,
            }
        )

    sorted_bundles = sorted(combined_bundles, key=lambda b: (str(b.get("created_at_utc", "")), str(b.get("run_id", ""))))

    analyzed_runs: list[dict[str, Any]] = []
    per_run_backtests: list[dict[str, Any]] = []
    for bundle in sorted_bundles:
        manifest = dict(bundle.get("manifest") or {})
        epochs = list(bundle.get("epochs") or [])
        steps = list(bundle.get("steps") or [])
        alerts = list(bundle.get("alerts") or [])
        watchdog = dict(bundle["watchdog"]) if isinstance(bundle.get("watchdog"), Mapping) else None
        run_id = str(bundle.get("run_id") or "unnamed")
        phase_raw = str(manifest.get("phase") or "unknown")
        resolved_phase, phase_cfg = resolve_phase_config(phase_raw, trajectories)

        latest_metrics = _extract_latest_metrics_summary(
            epochs,
            rare_classes_override=rare_classes_override,
            text_weight=text_weight,
        )

        raw_planned = (epochs[-1].get("epochs_planned") if epochs else None) or manifest.get("epochs_planned")
        if isinstance(raw_planned, (int, float)) and not isinstance(raw_planned, bool) and int(raw_planned) > 0:
            resolved_total_epochs = int(raw_planned)
        else:
            resolved_total_epochs = int((phase_cfg or {}).get("total_epochs", len(epochs) or 1))

        is_baseline = str(manifest.get("change_category") or "").lower() == "baseline" or phase_raw.lower() == "v6"
        is_finetune = not is_baseline and _is_same_phase_warm_finetune(manifest, phase_cfg)
        finetune_note: str | None = None
        forecast: dict[str, Any] | None = None
        if epochs and phase_cfg is not None and not is_baseline and not is_finetune:
            forecast = evaluate_run_forecast(
                epochs,
                phase_cfg,
                thresholds=thresholds,
                total_epochs=resolved_total_epochs,
                is_transfer=(str(manifest.get("init_mode", "")) == "init_from"),
                include_curves=True,
                rare_classes_override=rare_classes_override,
            )
        elif is_finetune:
            tr_pct = float(manifest.get("transfer_ratio") or 1.0) * 100.0
            parent_lbl = str(manifest.get("parent_run_id") or "parent").strip()
            finetune_note = (
                f"Warm-start fine-tune (parent={parent_lbl}, transfer={tr_pct:.0f}%): "
                "from-scratch phase prior skipped"
            )

        diagnostic_warnings: list[str] = []
        if forecast is not None and isinstance(forecast.get("diagnostic_warnings"), list):
            diagnostic_warnings = [str(w) for w in forecast["diagnostic_warnings"] if str(w).strip()]
        elif epochs:
            last_fc = epochs[-1].get("forecast")
            if isinstance(last_fc, Mapping) and isinstance(last_fc.get("diagnostic_warnings"), list):
                diagnostic_warnings = [str(w) for w in last_fc["diagnostic_warnings"] if str(w).strip()]

        ft_diverged = False
        if is_finetune and epochs:
            last_tl = extract_metric_value(epochs[-1], "train_loss")
            last_vl = extract_metric_value(epochs[-1], "val_loss")
            last_rec = epochs[-1]
            nonfinite_abort = bool(last_rec.get("nonfinite_aborted")) or any(
                isinstance(last_rec.get(sk), Mapping) and bool(last_rec[sk].get("nonfinite_aborted"))
                for sk in ("train", "val")
            )
            ft_diverged = nonfinite_abort or any(
                v is not None and not math.isfinite(v) for v in (last_tl, last_vl)
            )
            if ft_diverged:
                finetune_note = "NaN/Inf or nonfinite_aborted detected in latest epoch"

        if is_baseline:
            run_status = "BASELINE"
        elif forecast is not None:
            run_status = str(forecast["status"])
        elif is_finetune:
            run_status = "RED_DIVERGENCE" if ft_diverged else "FINETUNE"
        else:
            run_status = "NO_PHASE"

        run_bt: dict[str, Any] | None = None
        if run_backtest and not is_baseline and not is_finetune and phase_cfg is not None and len(epochs) >= 4:
            bt_res = backtest_run_forecast(
                epochs,
                phase_cfg,
                horizons=backtest_horizons,
                thresholds=thresholds,
                total_epochs=resolved_total_epochs,
                is_transfer=(str(manifest.get("init_mode", "")) == "init_from"),
            )
            if bt_res is not None:
                run_bt = {
                    "run_id": run_id,
                    "phase": resolved_phase or phase_raw,
                    **bt_res,
                }
                per_run_backtests.append(run_bt)

        # Build compact per-epoch series for interactive Plotly charts
        ep_nums = [int(r.get("epoch", i)) + 1 for i, r in enumerate(epochs)]
        train_loss_series = [extract_metric_value(r, "train_loss") for r in epochs]
        val_loss_series = [extract_metric_value(r, "val_loss") for r in epochs]
        v6_core5_series = []
        rare_series = []
        raw_score_series = []
        ema_gap_series = []
        canary_ent_series = []
        canary_unc_series = []
        canary_stab_series = []
        canary_fg_series = []

        for r in epochs:
            if rare_classes_override is not None and isinstance(r.get("raw_stats"), Mapping):
                rc = recompute_epoch_metrics(r, rare_classes=rare_classes_override, text_weight=text_weight)
                v6_core5_series.append(rc.get("miou_v6_core5"))
                rare_series.append(rc.get("miou_rare"))
            else:
                v6_core5_series.append(extract_metric_value(r, "miou_v6_core5"))
                rare_series.append(extract_metric_value(r, "miou_rare"))
            raw_score_series.append(extract_metric_value(r, "raw_score"))
            ema_gap_series.append(extract_metric_value(r, "ema_vs_raw_gap"))
            canary_ent_series.append(extract_metric_value(r, "canary.mean_entropy"))
            canary_unc_series.append(extract_metric_value(r, "canary.uncertain_frac"))
            stab_v = extract_metric_value(r, "canary.epoch_stability_iou")
            if stab_v is None:
                stab_v = extract_metric_value(r, "canary.stability_iou")
            canary_stab_series.append(stab_v)
            fg_v = extract_metric_value(r, "canary.mean_fg_fraction")
            if fg_v is None:
                fg_v = extract_metric_value(r, "canary.fg_fraction")
            canary_fg_series.append(fg_v)

        # Compact step telemetry series (downsample gracefully if huge)
        step_stride = max(1, len(steps) // 400) if steps else 1
        sampled_steps = steps[::step_stride]
        step_series = {
            "global_step": [int(s.get("global_step", i)) for i, s in enumerate(sampled_steps)],
            "loss": [s.get("loss") for s in sampled_steps],
            "lr": [s.get("lr") for s in sampled_steps],
            "grad_clip_rate": [s.get("grad_clip_rate") for s in sampled_steps],
            "data_wait_ratio": [s.get("data_wait_ratio") for s in sampled_steps],
            "ema_param_delta": [s.get("ema_param_delta") for s in sampled_steps],
            "step_time_ms": [s.get("step_time_ms") for s in sampled_steps],
            "grad_norm": {
                grp: [
                    (s.get("grad_norm") or {}).get(grp) if isinstance(s.get("grad_norm"), Mapping) else None
                    for s in sampled_steps
                ]
                for grp in ("total", "encoder", "decoder", "omr", "geom", "text")
            },
            "loss_share": {
                k: [
                    (s.get("loss_share") or {}).get(k) if isinstance(s.get("loss_share"), Mapping) else None
                    for s in sampled_steps
                ]
                for k in ("omr", "ds", "geom", "text")
            },
        }

        analyzed_runs.append(
            {
                "run_id": run_id,
                "run_dir": bundle.get("run_dir"),
                "source": str(bundle.get("source") or "run"),
                "created_at_utc": bundle.get("created_at_utc"),
                "phase": resolved_phase or phase_raw,
                "phase_raw": phase_raw,
                "is_baseline": is_baseline,
                "is_finetune": is_finetune,
                "status": run_status,
                "status_note": finetune_note,
                "experiment": manifest.get("experiment") or run_id,
                "profile": manifest.get("profile") or "unknown",
                "change_tag": manifest.get("change_tag"),
                "change_category": manifest.get("change_category"),
                "notes": manifest.get("notes"),
                "parent_run_id": manifest.get("parent_run_id"),
                "init_mode": manifest.get("init_mode"),
                "git_sha": manifest.get("git_sha"),
                "num_params": manifest.get("num_params"),
                "num_train_samples": manifest.get("num_train_samples"),
                "epochs_completed": len(epochs),
                "total_epochs": resolved_total_epochs,
                "planned_err": (phase_cfg or {}).get("error_reduction_plan"),
                "e_floor": float((phase_cfg or {}).get("e_floor", e_floor_default)),
                "latest": latest_metrics,
                "go_eval": {},
                "alerts": alerts,
                "watchdog": watchdog,
                "diagnostic_warnings": diagnostic_warnings,
                "forecast": forecast,
                "backtest": run_bt,
                "series": {
                    "epochs": ep_nums,
                    "train_loss": train_loss_series,
                    "val_loss": val_loss_series,
                    "miou_v6_core5": v6_core5_series,
                    "miou_rare": rare_series,
                    "raw_score": raw_score_series,
                    "ema_vs_raw_gap": ema_gap_series,
                    "canary_entropy": canary_ent_series,
                    "canary_uncertain_frac": canary_unc_series,
                    "canary_stability_iou": canary_stab_series,
                    "canary_fg_fraction": canary_fg_series,
                },
                "step_series": step_series,
            }
        )

    # Merge registry milestones & Go-eval records onto local runs or external macro nodes (deduplicated by run_id)
    loaded_by_id: dict[str, dict[str, Any]] = {r["run_id"]: r for r in analyzed_runs}
    external_by_id: dict[str, dict[str, Any]] = {}
    macro_nodes: list[dict[str, Any]] = []

    for reg in registry_entries:
        rid = str(reg.get("run_id") or "").strip()
        if rid and rid in loaded_by_id:
            ar = loaded_by_id[rid]
            _merge_go_eval_fields(ar["latest"], ar["go_eval"], reg)
            continue

        anchor = reg.get("anchor") if isinstance(reg.get("anchor"), Mapping) else {}
        ext_id = rid or f"registry_{len(external_by_id) + 1}"
        if ext_id in external_by_id:
            node = external_by_id[ext_id]
            for m_key, src_val in (
                ("miou_v6_core5", anchor.get("miou_v6_core5") if anchor else reg.get("miou_v6_core5")),
                ("miou_v6_all23", anchor.get("miou_v6_all23") if anchor else reg.get("miou_v6_all23")),
                ("miou_rare", reg.get("miou_rare")),
                ("score", reg.get("score")),
            ):
                if src_val is not None:
                    node[m_key] = src_val
            if reg.get("phase"):
                node["phase"] = str(reg["phase"])
            if reg.get("change_tag"):
                node["change_tag"] = str(reg["change_tag"])
            if reg.get("change_category"):
                node["change_category"] = str(reg["change_category"])
                if str(reg["change_category"]).lower() == "baseline":
                    node["status"] = "BASELINE"
            if not node.get("created_at_utc") and reg.get("recorded_at_utc"):
                node["created_at_utc"] = str(reg["recorded_at_utc"])
            _merge_go_eval_fields(node["extra_metrics"], node["go_eval"], reg)
            continue

        is_go_only = reg.get("kind") == "go_eval"
        is_training_reg = reg.get("kind") == "training_run"
        phase_str = str(reg.get("phase") or "baseline")
        looks_baseline = (
            str(reg.get("change_category") or "").lower() == "baseline"
            or phase_str.lower() in ("v6", "baseline")
            or ("v6" in ext_id.lower() and not is_training_reg)
            or ("baseline" in ext_id.lower() and not is_training_reg)
        )
        fc_sum = reg.get("forecast_summary") if isinstance(reg.get("forecast_summary"), Mapping) else {}
        if is_training_reg and not looks_baseline:
            default_cat = "training"
            default_status = str(fc_sum.get("status") or "RECORDED")
        else:
            default_cat = "baseline" if (looks_baseline or not is_go_only) else "go_eval"
            default_status = "BASELINE" if (looks_baseline or not is_go_only) else "GO_EVAL"

        extra_m = dict(reg)
        go_ev: dict[str, Any] = {}
        _merge_go_eval_fields(extra_m, go_ev, reg)
        node = {
            "run_id": ext_id,
            "created_at_utc": str(reg.get("recorded_at_utc") or ""),
            "phase": phase_str,
            "change_tag": reg.get("change_tag") or reg.get("label") or ("go-eval" if is_go_only else "registry"),
            "change_category": reg.get("change_category") or default_cat,
            "metric_schema_version": reg.get("metric_schema_version", 1),
            "miou_v6_core5": anchor.get("miou_v6_core5") if anchor else reg.get("miou_v6_core5"),
            "miou_v6_all23": anchor.get("miou_v6_all23") if anchor else reg.get("miou_v6_all23"),
            "miou_rare": reg.get("miou_rare"),
            "score": reg.get("score"),
            "planned_err": None,
            "e_floor": e_floor_default,
            "status": default_status,
            "source": "registry",
            "go_eval": go_ev,
            "extra_metrics": extra_m,
        }
        external_by_id[ext_id] = node
        macro_nodes.append(node)

    for ar in analyzed_runs:
        lat = ar["latest"]
        fc = ar["forecast"]
        macro_nodes.append(
            {
                "run_id": ar["run_id"],
                "created_at_utc": str(ar.get("created_at_utc") or ""),
                "phase": ar["phase"],
                "change_tag": ar.get("change_tag") or ar["phase"],
                "change_category": ar.get("change_category") or ("baseline" if ar["is_baseline"] else "training"),
                "metric_schema_version": lat.get("metric_schema_version", 1),
                "miou_v6_core5": lat.get("miou_v6_core5"),
                "miou_v6_all23": lat.get("miou_v6_all23"),
                "miou_rare": lat.get("miou_rare"),
                "score": lat.get("score"),
                "planned_err": ar.get("planned_err"),
                "e_floor": ar.get("e_floor", e_floor_default),
                "status": str(ar.get("status") or ("BASELINE" if ar["is_baseline"] else (fc["status"] if fc else "NO_PHASE"))),
                "source": "run",
                "go_eval": dict(ar.get("go_eval") or {}),
                "extra_metrics": lat,
            }
        )

    # Sort macro timeline: baselines first (by created_at), then chronological training runs
    macro_nodes.sort(
        key=lambda n: (
            0 if str(n.get("change_category", "")).lower() == "baseline" or str(n.get("phase", "")).lower() == "v6" else 1,
            str(n.get("created_at_utc") or ""),
            str(n.get("run_id") or ""),
        )
    )

    # Compute sequential Error-Reduction r_i^fact and additive delta_logit along the macro chain
    prev_core5: float | None = None
    prev_schema: Any = None
    for idx, node in enumerate(macro_nodes):
        curr_core5 = node.get("miou_v6_core5")
        err_fact: float | None = None
        delta_logit: float | None = None
        if curr_core5 is not None and prev_core5 is not None:
            err_fact = compute_error_reduction(
                float(prev_core5),
                float(curr_core5),
                e_floor=float(node.get("e_floor", e_floor_default)),
            )
            delta_logit = round(metric_to_logit(float(curr_core5)) - metric_to_logit(float(prev_core5)), 4)
        node["step_idx"] = idx
        node["error_reduction_fact"] = round(err_fact, 4) if err_fact is not None else None
        node["delta_logit"] = delta_logit
        node["formula_changed"] = bool(
            prev_schema is not None and node.get("metric_schema_version") != prev_schema
        )
        if curr_core5 is not None:
            prev_core5 = float(curr_core5)
        prev_schema = node.get("metric_schema_version")

    # Propagate macro ERR back into analyzed_runs for convenient console summary
    err_by_id = {n["run_id"]: n["error_reduction_fact"] for n in macro_nodes}
    for ar in analyzed_runs:
        ar["error_reduction_fact"] = err_by_id.get(ar["run_id"])

    # Scaling law E(N, D) across runs (local + registry-reconstructed + registry-only milestones)
    scaling_obs: list[dict[str, float]] = []
    scaling_seen_ids: set[str] = set()
    for ar in analyzed_runs:
        n_p = ar.get("num_params")
        d_s = ar.get("num_train_samples")
        m_v = ar["latest"].get("miou_v6_core5")
        if m_v is None:
            m_v = ar["latest"].get("miou_rare")
        if n_p and d_s and m_v is not None:
            scaling_obs.append({"n_params": float(n_p), "n_samples": float(d_s), "metric": float(m_v)})
            scaling_seen_ids.add(str(ar["run_id"]))
    for node in external_by_id.values():
        nid = str(node["run_id"])
        if nid in scaling_seen_ids:
            continue
        em = node.get("extra_metrics") if isinstance(node.get("extra_metrics"), Mapping) else {}
        n_p = em.get("num_params")
        d_s = em.get("num_train_samples")
        m_v = node.get("miou_v6_core5") if node.get("miou_v6_core5") is not None else node.get("miou_rare")
        if n_p and d_s and m_v is not None:
            scaling_obs.append({"n_params": float(n_p), "n_samples": float(d_s), "metric": float(m_v)})
            scaling_seen_ids.add(nid)
    scaling_law = fit_scaling_law_nd(scaling_obs)
    scaling_2x2 = (
        dict(scaling_law["factorial_2x2"])
        if isinstance(scaling_law, Mapping) and isinstance(scaling_law.get("factorial_2x2"), Mapping)
        else compute_scaling_2x2_deltas(scaling_obs)
    )

    # 5-Axis Readiness Radar on the latest non-baseline run (or latest node overall)
    radar_cfg = dict(trajectories.get("readiness_radar") or {})
    # If a measured v6 baseline exists, dynamically calibrate axis 0 baseline to its actual val score
    v6_nodes = [
        n for n in macro_nodes
        if str(n.get("phase", "")).lower() == "v6" and n.get("miou_v6_core5") is not None
    ]
    if v6_nodes and isinstance(radar_cfg.get("axes"), list):
        v6_m = float(v6_nodes[-1]["miou_v6_core5"])
        calibrated_axes = []
        for ax in radar_cfg["axes"]:
            ax_copy = dict(ax)
            if ax_copy.get("id") == "v6_core":
                ax_copy["baseline"] = round(v6_m, 4)
            calibrated_axes.append(ax_copy)
        radar_cfg["axes"] = calibrated_axes

    radar_source_metrics: dict[str, Any] = {}
    radar_run_id: str | None = None
    non_base_runs = [ar for ar in analyzed_runs if not ar["is_baseline"] and ar["epochs_completed"] > 0]
    known_phase_runs = [
        ar for ar in non_base_runs
        if str(ar.get("phase") or "").strip().lower() not in ("", "unknown")
    ]
    if known_phase_runs:
        target_ar = known_phase_runs[-1]
        radar_run_id = target_ar["run_id"]
        radar_source_metrics = dict(target_ar["latest"])
    elif non_base_runs:
        target_ar = non_base_runs[-1]
        radar_run_id = target_ar["run_id"]
        radar_source_metrics = dict(target_ar["latest"])
    elif macro_nodes:
        radar_run_id = macro_nodes[-1]["run_id"]
        radar_source_metrics = dict(macro_nodes[-1].get("extra_metrics") or {})

    readiness_radar = compute_readiness_radar(radar_source_metrics, radar_cfg)
    readiness_radar["run_id"] = radar_run_id

    report_out: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "recomputed_rare_classes": list(rare_classes_override) if rare_classes_override is not None else None,
        "text_weight": float(text_weight),
        "runs": analyzed_runs,
        "macro_timeline": macro_nodes,
        "scaling_law": scaling_law,
        "scaling_2x2": scaling_2x2,
        "scaling_points_count": len(scaling_obs),
        "readiness_radar": readiness_radar,
    }
    if run_backtest:
        agg_bt = aggregate_backtest_reports(per_run_backtests)
        report_out["backtest"] = {
            "horizons_requested": [round(float(h), 4) for h in backtest_horizons],
            "num_runs": agg_bt["num_runs"],
            "horizons": agg_bt["horizons"],
            "by_horizon": agg_bt["by_horizon"],
            "per_run": per_run_backtests,
        }
    return report_out


# ---------------------------------------------------------------------------
# Console Traffic-Light Formatter
# ---------------------------------------------------------------------------


def _format_fraction_metric(
    src: Mapping[str, Any],
    score_k: str,
    pass_k: str,
    tot_k: str,
    label: str,
) -> str | None:
    val = src.get(score_k)
    p_v, t_v = src.get(pass_k), src.get(tot_k)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        if p_v is not None and t_v is not None:
            return f"{label}={float(val):.4f} ({int(p_v)}/{int(t_v)})"
        return f"{label}={float(val):.4f}"
    if p_v is not None and t_v is not None and int(t_v) > 0:
        f_v = float(int(p_v)) / float(int(t_v))
        return f"{label}={f_v:.4f} ({int(p_v)}/{int(t_v)})"
    return None


def _format_go_eval_inline(meta: Mapping[str, Any] | None) -> str:
    """Format compact single-line Model vs MusicXML E2E and provenance summary for console output."""
    if not isinstance(meta, Mapping):
        return ""

    e2e = meta.get("e2e_musicxml") if isinstance(meta.get("e2e_musicxml"), Mapping) else {}
    prov = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}

    model_parts: list[str] = []
    ort_d = meta.get("ort_max_abs_diff")
    if isinstance(ort_d, (int, float)) and not isinstance(ort_d, bool) and math.isfinite(float(ort_d)):
        model_parts.append(f"ort_diff={float(ort_d):.2e}")
    int8_d = meta.get("int8_miou_delta")
    if isinstance(int8_d, (int, float)) and not isinstance(int8_d, bool) and math.isfinite(float(int8_d)):
        model_parts.append(f"int8_delta={float(int8_d):+.4f}")
    lat_ms = meta.get("latency_ms")
    if isinstance(lat_ms, (int, float)) and not isinstance(lat_ms, bool) and math.isfinite(float(lat_ms)):
        model_parts.append(f"latency={float(lat_ms):.1f}ms")

    e2e_parts: list[str] = []
    sosna_txt = _format_fraction_metric(meta, "sosna_score", "sosna_passed", "sosna_total", "sosna")
    if sosna_txt is None:
        sosna_txt = _format_fraction_metric(e2e, "sosna_score", "sosna_passed", "sosna_total", "sosna")
    if sosna_txt is not None:
        e2e_parts.append(sosna_txt)

    for label, sk, pk, tk in (
        ("p1_p3", "sosna_p1_p3", "sosna_p1_p3_passed", "sosna_p1_p3_total"),
        ("rhythm", "sosna_rhythm", "sosna_rhythm_passed", "sosna_rhythm_total"),
        ("exact_measures", "exact_measures", "exact_measures_passed", "exact_measures_total"),
    ):
        txt = _format_fraction_metric(e2e, sk, pk, tk, label) or _format_fraction_metric(meta, sk, pk, tk, label)
        if txt is not None:
            e2e_parts.append(txt)

    p4_off = _clean_optional_str(e2e.get("sosna_p4_offset") or meta.get("sosna_p4_offset"))
    if p4_off is not None:
        e2e_parts.append(f"p4_offset={p4_off}")

    slur_f1 = e2e.get("slur_both_notes_f1") if "slur_both_notes_f1" in e2e else meta.get("slur_both_notes_f1")
    if isinstance(slur_f1, (int, float)) and not isinstance(slur_f1, bool) and math.isfinite(float(slur_f1)):
        e2e_parts.append(f"slur_both_f1={float(slur_f1):.4f}")

    p36_r = meta.get("probev36_ratio") if meta.get("probev36_ratio") is not None else e2e.get("probev36_ratio")
    p36_p = meta.get("probev36_pass") if meta.get("probev36_pass") is not None else e2e.get("probev36_pass")
    p36_t = meta.get("probev36_total") if meta.get("probev36_total") is not None else e2e.get("probev36_total")
    if p36_p is not None and p36_t is not None:
        e2e_parts.append(f"probev36={int(p36_p)}/{int(p36_t)}")
    elif isinstance(p36_r, (int, float)) and not isinstance(p36_r, bool) and math.isfinite(float(p36_r)):
        e2e_parts.append(f"probev36={float(p36_r):.3f}")

    tickets = meta.get("closed_tickets")
    if isinstance(tickets, Sequence) and not isinstance(tickets, str) and len(tickets) > 0:
        e2e_parts.append("tickets=" + ",".join(str(t) for t in tickets))

    prov_parts: list[str] = []
    for p_lbl, p_key in (
        ("weights", "weights_sha256"),
        ("ref", "reference_sha256"),
        ("go", "go_builder_version"),
        ("tiling", "tiling_params"),
    ):
        p_val = _clean_optional_str(prov.get(p_key) or meta.get(p_key))
        if p_val is not None:
            prov_parts.append(f"{p_lbl}={p_val}")

    groups: list[str] = []
    if model_parts:
        groups.append("Model: " + " ".join(model_parts))
    if e2e_parts:
        groups.append("E2E: " + " ".join(e2e_parts))
    if prov_parts:
        groups.append("Prov: " + " ".join(prov_parts))
    return " | ".join(groups)


def format_backtest_table(backtest: Mapping[str, Any]) -> str:
    """Format aggregated rolling-origin backtest metrics into a concise console table."""
    num_runs = int(backtest.get("num_runs", 0))
    horizons = list(backtest.get("horizons") or [])
    lines: list[str] = []
    lines.append(f"Rolling-Origin Forecast Backtest ({num_runs} eligible run(s))")
    if not horizons:
        lines.append("  No eligible runs with >= 4 epochs and known phase config.")
        return "\n".join(lines)

    header = (
        f"{'HORIZON':<10} {'RUNS':>5} {'ENS_MAE':>10} {'NAIVE_MAE':>10} "
        f"{'PI95_COV':>10} {'FALSE_STOPS':>14} {'GPU_H_SAVED':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in horizons:
        h_val = float(row.get("horizon", 0.0))
        h_lbl = f"{h_val * 100:.0f}% ({h_val:.2f})"
        n_r = int(row.get("num_runs", 0))
        ens_mae = row.get("ensemble_mae")
        naive_mae = row.get("naive_mae")
        cov = float(row.get("pi95_coverage", 0.0))
        fs_cnt = int(row.get("false_stop_count", 0))
        fs_rate = float(row.get("false_stop_rate", 0.0))
        saved = float(row.get("total_gpu_hours_saved", 0.0))
        ens_s = f"{float(ens_mae):.4f}" if isinstance(ens_mae, (int, float)) else "-"
        naive_s = f"{float(naive_mae):.4f}" if isinstance(naive_mae, (int, float)) else "-"
        fs_s = f"{fs_cnt} ({fs_rate * 100:.1f}%)"
        lines.append(
            f"{h_lbl:<10} {n_r:>5} {ens_s:>10} {naive_s:>10} "
            f"{cov * 100:>9.1f}% {fs_s:>14} {saved:>12.2f}"
        )
    return "\n".join(lines)


def _format_alert_brief(alert: Mapping[str, Any]) -> str:
    """Format one alert entry from ``alerts.jsonl`` into a concise string."""
    level = str(alert.get("severity") or alert.get("level") or "ALERT").upper()
    event = str(
        alert.get("event_type")
        or alert.get("event")
        or alert.get("kind")
        or alert.get("status")
        or alert.get("type")
        or ""
    )
    msg = alert.get("message") or alert.get("reason") or alert.get("summary") or alert.get("text")
    if msg is None and isinstance(alert.get("reasons"), list):
        msg = "; ".join(str(x) for x in alert["reasons"])
    head = f"[{level}] {event}".strip() if event else f"[{level}]"
    return f"{head}: {msg}" if msg else head


def format_console_summary(report: Mapping[str, Any]) -> str:
    """Format a compact ASCII/UTF-8 console table with traffic-light verdicts."""
    runs = report.get("runs") or []
    macro = report.get("macro_timeline") or []
    lines: list[str] = []
    lines.append("=" * 108)
    lines.append("dieza-unet-v7+ Monitoring & Trajectory Forecast Summary")
    if report.get("recomputed_rare_classes"):
        lines.append(f"Retrospective recompute rare_classes: {', '.join(report['recomputed_rare_classes'])}")
    lines.append("=" * 108)

    if not runs:
        lines.append("No runs found.")
        ext_go_lines = [
            f"  [go-eval] {n['run_id']}: {_format_go_eval_inline(n.get('go_eval') or n.get('extra_metrics'))}"
            for n in macro
            if n.get("source") == "registry"
            and _format_go_eval_inline(n.get("go_eval") or n.get("extra_metrics"))
        ]
        if ext_go_lines:
            lines.extend(ext_go_lines)
        bt = report.get("backtest")
        if isinstance(bt, Mapping):
            lines.append("-" * 108)
            lines.append(format_backtest_table(bt))
        lines.append("=" * 108)
        return "\n".join(lines)

    header = (
        f"{'RUN ID':<24} {'PHASE':<7} {'EP':<7} {'METRIC':<13} "
        f"{'FACT':>7} {'PLAN':>7} {'PRED_END':>13} {'Z':>6} {'P_GATE':>7} {'ERR':>6} {'STATUS':<19}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    def _fmt(v: float | None, fmt: str = ".4f") -> str:
        return format(v, fmt) if v is not None else "-"

    for r in runs:
        fc = r.get("forecast")
        lat = r.get("latest") or {}
        ep_str = f"{r['epochs_completed']}/{r['total_epochs']}" if not r.get("is_baseline") else "base"
        if fc is not None:
            m_name = str(fc["target_metric"])[:13]
            fact_s = _fmt(fc.get("fact_now"))
            plan_s = _fmt(fc.get("expected_now"))
            pred_s = f"{fc['pred_final']:.3f}±{fc['pred_final_std']:.3f}"
            z_s = f"{fc['z_score']:+.2f}"
            p_s = f"{fc['gate_reach_prob'] * 100:5.1f}%"
            status_s = str(fc["status"])
        else:
            m_name = "v6_core5"
            fact_s = _fmt(lat.get("miou_v6_core5"))
            plan_s = "-"
            pred_s = "-"
            z_s = "-"
            p_s = "-"
            status_s = str(r.get("status") or ("BASELINE" if r.get("is_baseline") else "NO_PHASE"))

        err_v = r.get("error_reduction_fact")
        err_s = f"{err_v * 100:+5.1f}%" if err_v is not None else "-"
        lines.append(
            f"{str(r['run_id'])[:24]:<24} {str(r['phase'])[:7]:<7} {ep_str:<7} {m_name:<13} "
            f"{fact_s:>7} {plan_s:>7} {pred_s:>13} {z_s:>6} {p_s:>7} {err_s:>6} {status_s:<19}"
        )
        if fc and fc.get("reasons"):
            prefix = "[недостаточно данных] " if status_s == "WARMUP" else ""
            lines.append(f"    -> {prefix}{'; '.join(fc['reasons'])}")
        elif r.get("status_note"):
            lines.append(f"    -> {r['status_note']}")
        diag_warns = r.get("diagnostic_warnings") or (fc.get("diagnostic_warnings") if fc else None) or []
        if diag_warns:
            lines.append(f"    [diagnostic] {'; '.join(str(w) for w in diag_warns)}")
        wd = r.get("watchdog")
        if isinstance(wd, Mapping) and wd.get("status"):
            wd_parts = [
                f"{wd['status']}",
                f"state={wd.get('state') or '-'}",
                f"progress={_format_duration_sec(wd.get('progress_age_sec'))}",
                f"sync={_format_duration_sec(wd.get('sync_age_sec'))}",
            ]
            if wd.get("last_sync_error"):
                wd_parts.append(f"sync_err={wd['last_sync_error']}")
            lines.append(f"    [watchdog] {' '.join(wd_parts)}")
        go_inline = _format_go_eval_inline(r.get("go_eval") or lat)
        if go_inline:
            lines.append(f"    [go-eval] {go_inline}")
        run_alerts = r.get("alerts") or []
        if run_alerts:
            latest_alert = _format_alert_brief(run_alerts[-1])
            lines.append(f"    [alerts] {len(run_alerts)} fired (latest: {latest_alert})")

    ext_go_lines = [
        f"Go-Eval [{n['run_id']}]: {_format_go_eval_inline(n.get('go_eval') or n.get('extra_metrics'))}"
        for n in macro
        if n.get("source") == "registry"
        and _format_go_eval_inline(n.get("go_eval") or n.get("extra_metrics"))
    ]
    if ext_go_lines:
        lines.append("-" * 108)
        lines.extend(ext_go_lines)

    radar = report.get("readiness_radar") or {}
    if radar.get("run_id"):
        lines.append("-" * 108)
        axes_brief = ", ".join(
            f"{ax['id']}={ax['score']:.2f}" + ("" if ax["measured"] else "*")
            for ax in radar.get("axes", [])
        )
        lines.append(
            f"Readiness Radar [{radar['run_id']}]: R_total={radar.get('r_total', 0.0):.3f} "
            f"({axes_brief}; * = not yet measured)"
        )

    bt = report.get("backtest")
    if isinstance(bt, Mapping):
        lines.append("-" * 108)
        lines.append(format_backtest_table(bt))

    sc = report.get("scaling_law")
    f2x2 = (
        sc.get("factorial_2x2")
        if isinstance(sc, Mapping) and isinstance(sc.get("factorial_2x2"), Mapping)
        else report.get("scaling_2x2")
    )
    if isinstance(sc, Mapping):
        sc_status = str(sc.get("status") or ("ok" if "e_inf" in sc else "insufficient_data"))
        if sc_status == "ok":
            n_pts = int(sc.get("n_points", sc.get("num_points", 0)))
            lines.append(
                f"Scaling Law E(N,D) [{n_pts} runs]: E_inf={sc['e_inf']:.4f}, "
                f"alpha_N={sc['alpha_n']:.2f}, alpha_D={sc['alpha_d']:.2f}, "
                f"bottleneck={sc['bottleneck']} (dE/dlnN={sc['d_error_d_ln_n']:+.4f}, dE/dlnD={sc['d_error_d_ln_d']:+.4f})"
            )
        else:
            n_pts = int(sc.get("num_points", report.get("scaling_points_count", 0)))
            min_req = int(sc.get("min_points_required", 6))
            if n_pts > 0:
                lines.append(
                    f"Scaling Law E(N,D): {sc_status} ({n_pts}/{min_req} points — {sc.get('reason') or 'need more N×D diversity'})"
                )
    if isinstance(f2x2, Mapping) and (f2x2.get("delta_N_effects") or f2x2.get("delta_D_effects")):
        dn_s = (
            f"{float(f2x2['mean_delta_N']):+.4f}"
            if isinstance(f2x2.get("mean_delta_N"), (int, float))
            else "-"
        )
        dd_s = (
            f"{float(f2x2['mean_delta_D']):+.4f}"
            if isinstance(f2x2.get("mean_delta_D"), (int, float))
            else "-"
        )
        lines.append(
            f"Scaling 2x2 Observed [{f2x2.get('num_observations', 0)} obs, {f2x2.get('num_cells', 0)} cells, "
            f"complete={bool(f2x2.get('is_complete_2x2'))}]: delta_N={dn_s}, delta_D={dd_s}"
        )
    lines.append("=" * 108)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standalone Interactive HTML Report Generator (Plotly.js + Static Fallback)
# ---------------------------------------------------------------------------

_STATUS_BADGE_STYLE: dict[str, tuple[str, str]] = {
    "WARMUP": ("#e2e8f0", "#475569"),
    "GREEN": ("#dcfce7", "#166534"),
    "BLUE_CHECK_LEAK": ("#dbeafe", "#1e40af"),
    "YELLOW_DIAGNOSTIC": ("#fef3c7", "#92400e"),
    "YELLOW_CHECK_GATE": ("#ffedd5", "#c2410c"),
    "YELLOW_PLATEAU": ("#fef9c3", "#854d0e"),
    "YELLOW_DOMAIN_DRIFT": ("#ffedd5", "#9a3412"),
    "RED_UNDERPERFORM": ("#fee2e2", "#991b1b"),
    "RED_DIVERGENCE": ("#fecaca", "#7f1d1d"),
    "BASELINE": ("#e2e8f0", "#334155"),
    "FINETUNE": ("#ede9fe", "#5b21b6"),
    "GO_EVAL": ("#e0e7ff", "#3730a3"),
    "NO_PHASE": ("#f1f5f9", "#475569"),
}

_STATUS_BADGE_META: dict[str, tuple[str, str]] = {
    "WARMUP": ("WARMUP · недостаточно данных", "Стадия прогрева: недостаточно эпох для адаптивного прогноза"),
    "FINETUNE": ("FINETUNE", "Дообучение с готовых весов: априорная кривая обучения с нуля пропущена"),
    "YELLOW_DIAGNOSTIC": ("YELLOW_DIAGNOSTIC", "Диагностическое предупреждение (требует проверки, не авария)"),
    "YELLOW_CHECK_GATE": ("YELLOW_CHECK_GATE", "Рекомендательный запрос на проверку (advisory gate check)"),
}


def _status_badge_html(status: str) -> str:
    bg, fg = _STATUS_BADGE_STYLE.get(status, ("#f1f5f9", "#334155"))
    display_lbl, title_txt = _STATUS_BADGE_META.get(status, (status, ""))
    title_attr = f' title="{html.escape(title_txt)}"' if title_txt else ""
    return (
        f'<span class="badge" style="background:{bg};color:{fg};"{title_attr}>'
        f"{html.escape(display_lbl)}</span>"
    )


def _watchdog_badge_html(watchdog: Mapping[str, Any] | None) -> str:
    """Render concise Heartbeat/Sync badges for a run card when ``heartbeat.json`` is present."""
    if not isinstance(watchdog, Mapping) or not watchdog.get("status"):
        return ""
    status = str(watchdog["status"])
    state = str(watchdog.get("state") or "—")
    prog_age = _format_duration_sec(watchdog.get("progress_age_sec"))

    if status.startswith("ALERT_") or status == "INVALID_HEARTBEAT":
        hb_cls = "badge-err"
    elif status.startswith("WARN_"):
        hb_cls = "badge-warn"
    elif status in ("OK", "FINISHED"):
        hb_cls = "badge-ok"
    else:
        hb_cls = "badge-neutral"

    pills: list[str] = [
        (
            f"<span class='badge {hb_cls}'>Heartbeat: {html.escape(status)} "
            f"({html.escape(state)}, {html.escape(prog_age)})</span>"
        )
    ]

    sync_age_sec = watchdog.get("sync_age_sec")
    sync_fails = int(watchdog.get("sync_consecutive_failures") or 0)
    sync_err = watchdog.get("last_sync_error")
    sync_ep = watchdog.get("last_synced_ckpt_epoch")
    sync_step = watchdog.get("last_synced_ckpt_step")
    sync_ok = int(watchdog.get("sync_ok_count") or 0)

    if sync_age_sec is not None or sync_fails > 0 or sync_err or sync_ok > 0:
        if status == "ALERT_SYNC_STALE" or sync_fails >= 3:
            s_cls = "badge-err"
        elif sync_fails > 0 or status == "WARN_SYNC_FAILING":
            s_cls = "badge-warn"
        else:
            s_cls = "badge-ok"
        s_bits: list[str] = []
        if sync_ep is not None and sync_step is not None:
            s_bits.append(f"ep {int(sync_ep) + 1}/step {int(sync_step)}")
        elif sync_step is not None:
            s_bits.append(f"step {int(sync_step)}")
        if sync_age_sec is not None:
            s_bits.append(f"{_format_duration_sec(sync_age_sec)} ago")
        if sync_fails > 0:
            s_bits.append(f"fail×{sync_fails}")
        if sync_err:
            s_bits.append(str(sync_err)[:48])
        sync_label = ", ".join(s_bits) if s_bits else "synced"
        pills.append(f"<span class='badge {s_cls}'>Sync: {html.escape(sync_label)}</span>")

    return f"<div class='watchdog-badges'>{' '.join(pills)}</div>"


def _go_eval_badges_html(meta: Mapping[str, Any] | None) -> str:
    """Render separated HTML pill badges for Model (ONNX), MusicXML E2E breakdown, and provenance."""
    if not isinstance(meta, Mapping):
        return ""

    e2e = meta.get("e2e_musicxml") if isinstance(meta.get("e2e_musicxml"), Mapping) else {}
    prov = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}

    model_pills: list[str] = []
    ort_d = meta.get("ort_max_abs_diff")
    if isinstance(ort_d, (int, float)) and not isinstance(ort_d, bool) and math.isfinite(float(ort_d)):
        ort_cls = "badge-ok" if float(ort_d) < 1e-4 else "badge-err"
        model_pills.append(f"<span class='badge {ort_cls}'>ort_diff={float(ort_d):.2e}</span>")

    int8_d = meta.get("int8_miou_delta")
    if isinstance(int8_d, (int, float)) and not isinstance(int8_d, bool) and math.isfinite(float(int8_d)):
        i8_cls = "badge-ok" if float(int8_d) >= -0.005 else "badge-warn"
        model_pills.append(f"<span class='badge {i8_cls}'>int8_Δ={float(int8_d):+.4f}</span>")

    lat_ms = meta.get("latency_ms")
    if isinstance(lat_ms, (int, float)) and not isinstance(lat_ms, bool) and math.isfinite(float(lat_ms)):
        model_pills.append(f"<span class='badge badge-go'>latency={float(lat_ms):.1f}ms</span>")

    e2e_pills: list[str] = []
    sosna = meta.get("sosna_score") if meta.get("sosna_score") is not None else e2e.get("sosna_score")
    if isinstance(sosna, (int, float)) and not isinstance(sosna, bool) and math.isfinite(float(sosna)):
        sp = meta.get("sosna_passed") if meta.get("sosna_passed") is not None else e2e.get("sosna_passed")
        st = meta.get("sosna_total") if meta.get("sosna_total") is not None else e2e.get("sosna_total")
        lbl = f"sosna={float(sosna):.4f} ({int(sp)}/{int(st)})" if (sp is not None and st is not None) else f"sosna={float(sosna):.4f}"
        cls = "badge-ok" if float(sosna) >= 0.92 else "badge-go"
        e2e_pills.append(f"<span class='badge {cls}'>{html.escape(lbl)}</span>")

    for lbl_k, sk, pk, tk, ok_thr in (
        ("P1–P3", "sosna_p1_p3", "sosna_p1_p3_passed", "sosna_p1_p3_total", 0.99),
        ("rhythm", "sosna_rhythm", "sosna_rhythm_passed", "sosna_rhythm_total", 0.99),
        ("exact_measures", "exact_measures", "exact_measures_passed", "exact_measures_total", 0.90),
    ):
        raw_s = e2e.get(sk) if sk in e2e else meta.get(sk)
        if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and math.isfinite(float(raw_s)):
            rp = e2e.get(pk) if pk in e2e else meta.get(pk)
            rt = e2e.get(tk) if tk in e2e else meta.get(tk)
            txt = f"{lbl_k}={float(raw_s):.4f} ({int(rp)}/{int(rt)})" if (rp is not None and rt is not None) else f"{lbl_k}={float(raw_s):.4f}"
            cls = "badge-ok" if float(raw_s) >= ok_thr else "badge-go"
            e2e_pills.append(f"<span class='badge {cls}'>{html.escape(txt)}</span>")

    p4_off = _clean_optional_str(e2e.get("sosna_p4_offset") or meta.get("sosna_p4_offset"))
    if p4_off is not None:
        e2e_pills.append(f"<span class='badge badge-warn'>P4 offset: {html.escape(p4_off)}</span>")

    slur_f1 = e2e.get("slur_both_notes_f1") if "slur_both_notes_f1" in e2e else meta.get("slur_both_notes_f1")
    if isinstance(slur_f1, (int, float)) and not isinstance(slur_f1, bool) and math.isfinite(float(slur_f1)):
        s_cls = "badge-ok" if float(slur_f1) >= 0.85 else "badge-go"
        e2e_pills.append(f"<span class='badge {s_cls}'>slur_both_f1={float(slur_f1):.4f}</span>")

    p36_p = meta.get("probev36_pass") if meta.get("probev36_pass") is not None else e2e.get("probev36_pass")
    p36_t = meta.get("probev36_total") if meta.get("probev36_total") is not None else e2e.get("probev36_total")
    p36_r = meta.get("probev36_ratio") if meta.get("probev36_ratio") is not None else e2e.get("probev36_ratio")
    if p36_p is not None and p36_t is not None:
        e2e_pills.append(f"<span class='badge badge-go'>probev36={int(p36_p)}/{int(p36_t)}</span>")
    elif isinstance(p36_r, (int, float)) and not isinstance(p36_r, bool) and math.isfinite(float(p36_r)):
        e2e_pills.append(f"<span class='badge badge-go'>probev36={float(p36_r):.3f}</span>")

    tickets = meta.get("closed_tickets")
    if isinstance(tickets, Sequence) and not isinstance(tickets, str) and len(tickets) > 0:
        t_str = ", ".join(str(t) for t in tickets)
        e2e_pills.append(f"<span class='badge badge-ok'>tickets: {html.escape(t_str)}</span>")

    prov_items: list[str] = []
    for p_lbl, p_key in (
        ("weights_sha256", "weights_sha256"),
        ("reference_sha256", "reference_sha256"),
        ("go_builder", "go_builder_version"),
        ("tiling", "tiling_params"),
    ):
        p_val = _clean_optional_str(prov.get(p_key) or meta.get(p_key))
        if p_val is not None:
            prov_items.append(f"<span class='prov-item'>{html.escape(p_lbl)}=<code>{html.escape(p_val)}</code></span>")

    blocks: list[str] = []
    if model_pills:
        blocks.append(
            "<div class='go-group'><span class='go-group-lbl'>Model (ONNX):</span> "
            + " ".join(model_pills)
            + "</div>"
        )
    if e2e_pills:
        blocks.append(
            "<div class='go-group'><span class='go-group-lbl'>MusicXML E2E:</span> "
            + " ".join(e2e_pills)
            + "</div>"
        )
    if prov_items:
        blocks.append(
            "<div class='go-group go-provenance'><span class='go-group-lbl'>Provenance:</span> "
            + " ".join(prov_items)
            + "</div>"
        )
    return "".join(blocks)


def _format_compact_scale(val: float) -> str:
    if val >= 1_000_000.0:
        return f"{val / 1_000_000.0:.2f}M"
    if val >= 1_000.0:
        return f"{val / 1_000.0:.1f}k"
    return f"{val:.0f}"


def _render_scaling_section_html(report: Mapping[str, Any]) -> str:
    """Render Scaling Law E(N, D) status + Observed 2×2 Factorial scaling table (Point #9)."""
    scaling = report.get("scaling_law")
    f2x2 = (
        scaling.get("factorial_2x2")
        if isinstance(scaling, Mapping) and isinstance(scaling.get("factorial_2x2"), Mapping)
        else report.get("scaling_2x2")
    )
    sc_status = (
        str(scaling.get("status") or ("ok" if "e_inf" in scaling else "insufficient_data"))
        if isinstance(scaling, Mapping)
        else "insufficient_data"
    )

    if isinstance(scaling, Mapping) and sc_status == "ok":
        n_pts = int(scaling.get("n_points", scaling.get("num_points", 0)))
        fit_summary_html = (
            f"<p>5-параметрический фит по <strong>{n_pts}</strong> прогонам (RMSE={scaling['rmse']:.4f}): "
            f"<code>E_inf={scaling['e_inf']:.4f}</code>, "
            f"<code>alpha_N={scaling['alpha_n']:.3f}</code>, "
            f"<code>alpha_D={scaling['alpha_d']:.3f}</code></p>"
            f"<p>Чувствительность на фронте (N={_format_compact_scale(float(scaling['frontier_n']))}, "
            f"D={_format_compact_scale(float(scaling['frontier_d']))}): "
            f"<code>∂E/∂ln N = {scaling['d_error_d_ln_n']:+.4f}</code> vs "
            f"<code>∂E/∂ln D = {scaling['d_error_d_ln_d']:+.4f}</code> → "
            f"<strong>Рекомендация: {html.escape(str(scaling['bottleneck']))}</strong></p>"
        )
    else:
        n_pts = (
            int(scaling.get("num_points", report.get("scaling_points_count", 0)))
            if isinstance(scaling, Mapping)
            else int(report.get("scaling_points_count", 0))
        )
        min_req = int(scaling.get("min_points_required", 6)) if isinstance(scaling, Mapping) else 6
        reason_txt = (
            str(scaling.get("reason") or "")
            if isinstance(scaling, Mapping)
            else ""
        )
        reason_part = f" ({html.escape(reason_txt)})" if reason_txt else ""
        fit_summary_html = (
            f"<p class='muted'>5-параметрический фит E(N, D): "
            f"<span class='badge badge-neutral'>{html.escape(sc_status)}</span> — "
            f"собрано <strong>{n_pts}</strong> из <strong>{min_req}</strong> точек{reason_part}.</p>"
        )

    f2x2_html = ""
    if isinstance(f2x2, Mapping) and (
        f2x2.get("cells") or f2x2.get("delta_N_effects") or f2x2.get("delta_D_effects")
    ):
        is_complete = bool(f2x2.get("is_complete_2x2"))
        mean_dn = f2x2.get("mean_delta_N")
        mean_dd = f2x2.get("mean_delta_D")
        kpi_pills: list[str] = [
            (
                f"<span class='badge {'badge-ok' if is_complete else 'badge-neutral'}'>"
                f"{'Complete 2×2 grid' if is_complete else 'Partial N×D grid'}</span>"
            ),
            f"<span class='kpi-pill'><code>observations</code>: <strong>{int(f2x2.get('num_observations', 0))}</strong></span>",
            f"<span class='kpi-pill'><code>cells</code>: <strong>{int(f2x2.get('num_cells', 0))}</strong></span>",
        ]
        if isinstance(mean_dn, (int, float)) and math.isfinite(float(mean_dn)):
            kpi_pills.append(
                f"<span class='kpi-pill'><code>mean delta_N</code>: <strong>{float(mean_dn):+.4f}</strong></span>"
            )
        if isinstance(mean_dd, (int, float)) and math.isfinite(float(mean_dd)):
            kpi_pills.append(
                f"<span class='kpi-pill'><code>mean delta_D</code>: <strong>{float(mean_dd):+.4f}</strong></span>"
            )

        cells_rows: list[str] = []
        for c in f2x2.get("cells") or []:
            cells_rows.append(
                "<tr>"
                f"<td class='num'>{_format_compact_scale(float(c['num_params']))}</td>"
                f"<td class='num'>{_format_compact_scale(float(c['num_samples']))}</td>"
                f"<td class='num'>{int(c.get('count', 1))}</td>"
                f"<td class='num'>{float(c['metric_mean']):.4f} ± {float(c.get('metric_std', 0.0)):.4f}</td>"
                f"<td class='num'>{float(c['error_mean']):.4f} ± {float(c.get('error_std', 0.0)):.4f}</td>"
                "</tr>"
            )

        delta_rows: list[str] = []
        for e in f2x2.get("delta_N_effects") or []:
            delta_rows.append(
                "<tr>"
                "<td><span class='badge badge-go'>delta_N</span></td>"
                f"<td>N: {_format_compact_scale(float(e['n_small']))} → {_format_compact_scale(float(e['n_large']))} "
                f"({float(e['n_ratio']):.2f}×) @ D={_format_compact_scale(float(e['fixed_num_samples']))}</td>"
                f"<td class='num'>{float(e['metric_small']):.4f} → {float(e['metric_large']):.4f}</td>"
                f"<td class='num'><strong>{float(e['delta_metric']):+.4f}</strong></td>"
                f"<td class='num'>{float(e['delta_error']):+.4f}</td>"
                "</tr>"
            )
        for e in f2x2.get("delta_D_effects") or []:
            delta_rows.append(
                "<tr>"
                "<td><span class='badge badge-ok'>delta_D</span></td>"
                f"<td>D: {_format_compact_scale(float(e['d_small']))} → {_format_compact_scale(float(e['d_large']))} "
                f"({float(e['d_ratio']):.2f}×) @ N={_format_compact_scale(float(e['fixed_num_params']))}</td>"
                f"<td class='num'>{float(e['metric_small']):.4f} → {float(e['metric_large']):.4f}</td>"
                f"<td class='num'><strong>{float(e['delta_metric']):+.4f}</strong></td>"
                f"<td class='num'>{float(e['delta_error']):+.4f}</td>"
                "</tr>"
            )

        cells_tbl = (
            "<div class='subcard'><h4>Наблюдаемые ячейки (N × D)</h4>"
            "<table class='tbl compact'><thead><tr>"
            "<th class='num'>N (params)</th><th class='num'>D (samples)</th><th class='num'>Runs</th>"
            "<th class='num'>Metric mean ± std</th><th class='num'>Error mean ± std</th>"
            f"</tr></thead><tbody>{''.join(cells_rows)}</tbody></table></div>"
            if cells_rows
            else ""
        )
        deltas_tbl = (
            "<div class='subcard'><h4>Наблюдаемые разности 2×2 (delta_N vs delta_D)</h4>"
            "<table class='tbl compact'><thead><tr>"
            "<th>Ось</th><th>Сравнение</th><th class='num'>Metric</th>"
            "<th class='num'>ΔMetric</th><th class='num'>ΔError</th>"
            f"</tr></thead><tbody>{''.join(delta_rows)}</tbody></table></div>"
            if delta_rows
            else ""
        )
        caveat = str(
            f2x2.get("effort_caveat")
            or "Equal relative error reduction does not imply equal engineering or compute effort."
        )
        f2x2_html = (
            f"<div class='kpi-strip'>{''.join(kpi_pills)}</div>"
            f"<div class='grid-2'>{cells_tbl}{deltas_tbl}</div>"
            f"<p class='muted' style='margin-top:8px;'>Примечание: одинаковая доля снятой ошибки вдоль N и D не доказывает "
            f"одинаковую инженерную или вычислительную трудоёмкость ({html.escape(caveat)}).</p>"
        )

    return (
        "<section class='card' id='scaling-panel'>"
        "<h3>Закон масштабирования E(N, D) и наблюдаемая матрица 2×2 (delta_N / delta_D)</h3>"
        f"{fit_summary_html}"
        f"{f2x2_html}"
        "</section>"
    )


def _render_backtest_section_html(report: Mapping[str, Any]) -> str:
    """Render Backtest Evaluation panel in ``report.html`` when ``--backtest`` data is present."""
    bt = report.get("backtest")
    if not isinstance(bt, Mapping):
        return ""

    num_runs = int(bt.get("num_runs", 0))
    horizons = list(bt.get("horizons") or [])
    per_run = list(bt.get("per_run") or [])

    if not horizons:
        return (
            "<section class='card' id='backtest-panel'>"
            "<h2>Backtest Evaluation (Rolling-Origin Forecast)</h2>"
            "<p class='muted'>Нет завершённых прогонов с ≥ 4 эпохами и известной фазой для бэктестинга.</p>"
            "</section>"
        )

    agg_rows: list[str] = []
    for row in horizons:
        h_val = float(row.get("horizon", 0.0))
        ens_mae = row.get("ensemble_mae")
        naive_mae = row.get("naive_mae")
        gain_txt = "—"
        if isinstance(ens_mae, (int, float)) and isinstance(naive_mae, (int, float)):
            diff = float(naive_mae) - float(ens_mae)
            gain_txt = f"{diff:+.4f}"
        cov = float(row.get("pi95_coverage", 0.0))
        fs_cnt = int(row.get("false_stop_count", 0))
        fs_rate = float(row.get("false_stop_rate", 0.0))
        saved = float(row.get("total_gpu_hours_saved", 0.0))
        agg_rows.append(
            "<tr>"
            f"<td><strong>{h_val * 100:.0f}%</strong> <span class='muted'>({h_val:.2f})</span></td>"
            f"<td class='num'>{int(row.get('num_runs', 0))}</td>"
            f"<td class='num'>{_fmt_opt(ens_mae)}</td>"
            f"<td class='num'>{_fmt_opt(naive_mae)}</td>"
            f"<td class='num'>{gain_txt}</td>"
            f"<td class='num'>{cov * 100:.1f}%</td>"
            f"<td class='num'>{fs_cnt} ({fs_rate * 100:.1f}%)</td>"
            f"<td class='num'>{saved:.2f}</td>"
            "</tr>"
        )

    detail_rows: list[str] = []
    for run_bt in per_run:
        rid = html.escape(str(run_bt.get("run_id") or "unnamed"))
        ph = html.escape(str(run_bt.get("phase") or ""))
        for hr in run_bt.get("horizons") or []:
            h_v = float(hr.get("horizon", 0.0))
            in_pi = "yes" if hr.get("within_95_pi") else "no"
            fs_lbl = "YES" if hr.get("false_stop") else "no"
            detail_rows.append(
                "<tr>"
                f"<td><code>{rid}</code></td>"
                f"<td>{ph}</td>"
                f"<td class='num'>{h_v * 100:.0f}% (ep {int(hr.get('cut_epoch', 0))}/{int(hr.get('total_epochs', 0))})</td>"
                f"<td>{html.escape(str(hr.get('stage') or ''))}</td>"
                f"<td>{_status_badge_html(str(hr.get('status') or 'NO_PHASE'))}</td>"
                f"<td class='num'>{_fmt_opt(hr.get('actual_final'))}</td>"
                f"<td class='num'>{_fmt_opt(hr.get('ensemble_pred'))} ± {_fmt_opt(hr.get('ensemble_std'), digits=3)}</td>"
                f"<td class='num'>{_fmt_opt(hr.get('naive_pred'))}</td>"
                f"<td class='num'>{_fmt_opt(hr.get('ensemble_abs_err'))}</td>"
                f"<td class='num'>{_fmt_opt(hr.get('naive_abs_err'))}</td>"
                f"<td class='num'>{in_pi}</td>"
                f"<td class='num'>{fs_lbl}</td>"
                f"<td class='num'>{float(hr.get('gpu_hours_saved', 0.0)):.2f}</td>"
                "</tr>"
            )

    details_html = (
        "<details class='subcard'>"
        f"<summary><strong>Детализация бэктеста по прогонам ({len(detail_rows)} срезов)</strong></summary>"
        "<div class='tbl-scroll'><table class='tbl compact'><thead><tr>"
        "<th>Run ID</th><th>Фаза</th><th class='num'>Горизонт</th><th>Стадия</th><th>Статус</th>"
        "<th class='num'>Actual</th><th class='num'>Ens Pred</th><th class='num'>Naive Pred</th>"
        "<th class='num'>Ens Err</th><th class='num'>Naive Err</th>"
        "<th class='num'>In PI95</th><th class='num'>False Stop</th><th class='num'>GPU-h Saved</th>"
        f"</tr></thead><tbody>{''.join(detail_rows)}</tbody></table></div></details>"
        if detail_rows
        else ""
    )

    return (
        "<section class='card' id='backtest-panel'>"
        "<h2>Backtest Evaluation (Rolling-Origin Forecast vs Naive Baseline)</h2>"
        f"<p class='muted'>Оценено прогонов (≥ 4 эпох): <strong>{num_runs}</strong></p>"
        "<div class='grid-2'>"
        "<div class='subcard'>"
        "<h4>Агрегированные метрики по горизонтам</h4>"
        "<div class='tbl-scroll'><table class='tbl compact'><thead><tr>"
        "<th>Horizon</th><th class='num'>Runs</th><th class='num'>ens_MAE</th><th class='num'>naive_MAE</th>"
        "<th class='num'>MAE gain</th><th class='num'>PI95_cov</th>"
        "<th class='num'>false_stops</th><th class='num'>gpu_h_saved</th>"
        f"</tr></thead><tbody>{''.join(agg_rows)}</tbody></table></div>"
        "</div>"
        "<div class='subcard'>"
        "<h4>MAE ансамбля vs наивный прогноз по последней точке</h4>"
        "<div id='chart-backtest-mae' class='plot-sm'></div>"
        "</div>"
        "</div>"
        f"{details_html}"
        "</section>"
    )


def _alert_level_badge_html(level: str) -> str:
    lvl = level.upper()
    if any(k in lvl for k in ("CRIT", "ERR", "RED", "FATAL")):
        cls = "badge-err"
    elif any(k in lvl for k in ("WARN", "YELLOW")):
        cls = "badge-warn"
    else:
        cls = "badge-go"
    return f"<span class='badge {cls}'>{html.escape(lvl)}</span>"


def _fmt_opt(val: float | None, digits: int = 4, pct: bool = False, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if pct:
        prefix = "+" if signed and val > 0 else ""
        return f"{prefix}{val * 100:.1f}%"
    prefix = "+" if signed and val > 0 else ""
    return f"{prefix}{val:.{digits}f}"


def render_html_report(report: Mapping[str, Any]) -> str:
    """Render a standalone interactive HTML report (Plotly.js via CDN + complete static tables)."""
    runs = list(report.get("runs") or [])
    macro = list(report.get("macro_timeline") or [])
    radar = dict(report.get("readiness_radar") or {})
    generated_at = html.escape(str(report.get("generated_at_utc") or ""))

    # Summary table rows
    summary_rows_html: list[str] = []
    for r in runs:
        fc = r.get("forecast")
        lat = r.get("latest") or {}
        status = str(r.get("status") or ("BASELINE" if r.get("is_baseline") else (fc["status"] if fc else "NO_PHASE")))
        ep_txt = "baseline" if r.get("is_baseline") else f"{r['epochs_completed']} / {r['total_epochs']}"
        target_name = html.escape(str(fc["target_metric"])) if fc else "miou_v6_core5"
        fact_txt = _fmt_opt(fc["fact_now"] if fc else lat.get("miou_v6_core5"))
        plan_txt = _fmt_opt(fc["expected_now"]) if fc else "—"
        pred_txt = (
            f"{fc['pred_final']:.4f} ± {fc['pred_final_std']:.4f}"
            if fc is not None
            else "—"
        )
        z_txt = _fmt_opt(fc["z_score"], digits=2, signed=True) if fc else "—"
        pg_txt = _fmt_opt(fc["gate_reach_prob"], pct=True) if fc else "—"
        roi_txt = _fmt_opt(fc.get("roi_per_gpu_hour"), digits=4, signed=True) if fc else "—"
        err_txt = _fmt_opt(r.get("error_reduction_fact"), pct=True, signed=True)
        ema_gap_txt = _fmt_opt(lat.get("ema_vs_raw_gap"), digits=4, signed=True)
        reasons_txt = (
            html.escape("; ".join(fc.get("reasons", [])))
            if fc
            else html.escape(str(r.get("status_note") or r.get("notes") or "—"))
        )
        change_txt = html.escape(str(r.get("change_tag") or "—"))

        summary_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(r['run_id']))}</strong><br><span class='muted'>{change_txt}</span></td>"
            f"<td>{html.escape(str(r['phase']))}</td>"
            f"<td>{ep_txt}</td>"
            f"<td><code>{target_name}</code></td>"
            f"<td class='num'>{fact_txt}</td>"
            f"<td class='num'>{plan_txt}</td>"
            f"<td class='num'>{pred_txt}</td>"
            f"<td class='num'>{z_txt}</td>"
            f"<td class='num'>{pg_txt}</td>"
            f"<td class='num'>{roi_txt}</td>"
            f"<td class='num'>{err_txt}</td>"
            f"<td class='num'>{ema_gap_txt}</td>"
            f"<td>{_status_badge_html(status)}<br><span class='muted'>{reasons_txt}</span></td>"
            "</tr>"
        )

    # Macro Error-Reduction table rows
    macro_rows_html: list[str] = []
    for n in macro:
        formula_badge = " <span class='tag-warn'>Δ_formula</span>" if n.get("formula_changed") else ""
        go_badges = _go_eval_badges_html(n.get("go_eval") or n.get("extra_metrics")) or "<span class='muted'>—</span>"
        macro_rows_html.append(
            "<tr>"
            f"<td>{n['step_idx']}</td>"
            f"<td><strong>{html.escape(str(n['run_id']))}</strong>{formula_badge}</td>"
            f"<td>{html.escape(str(n['phase']))}</td>"
            f"<td><code>{html.escape(str(n.get('change_tag') or '—'))}</code> "
            f"<span class='muted'>({html.escape(str(n.get('change_category') or ''))})</span></td>"
            f"<td class='num'>{_fmt_opt(n.get('miou_v6_core5'))}</td>"
            f"<td class='num'>{_fmt_opt(n.get('miou_v6_all23'))}</td>"
            f"<td class='num'>{_fmt_opt(n.get('miou_rare'))}</td>"
            f"<td class='num'>{_fmt_opt(n.get('error_reduction_fact'), pct=True, signed=True)}</td>"
            f"<td class='num'>{_fmt_opt(n.get('planned_err'), pct=True)}</td>"
            f"<td class='num'>{_fmt_opt(n.get('delta_logit'), digits=3, signed=True)}</td>"
            f"<td><div class='go-badges'>{go_badges}</div></td>"
            f"<td>{_status_badge_html(str(n.get('status') or 'NO_PHASE'))}</td>"
            "</tr>"
        )

    # Readiness radar table rows
    radar_rows_html: list[str] = []
    for ax in radar.get("axes", []):
        m_flag = "" if ax.get("measured") else " <span class='muted'>(не измерено)</span>"
        radar_rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(ax['label']))}{m_flag}</td>"
            f"<td class='num'>{ax['weight']:.2f}</td>"
            f"<td class='num'>{ax['baseline']:.4f}</td>"
            f"<td class='num'>{ax['target']:.4f}</td>"
            f"<td class='num'>{_fmt_opt(ax.get('raw_value'))}</td>"
            f"<td class='num'><strong>{ax['score']:.3f}</strong></td>"
            "</tr>"
        )

    scaling_html = _render_scaling_section_html(report)
    backtest_html = _render_backtest_section_html(report)

    # Per-run sections (charts + static per-class / per-stratum tables)
    run_sections_html: list[str] = []
    for idx, r in enumerate(runs):
        lat = r.get("latest") or {}
        fc = r.get("forecast")
        status = str(r.get("status") or ("BASELINE" if r.get("is_baseline") else (fc["status"] if fc else "NO_PHASE")))
        rid_esc = html.escape(str(r["run_id"]))

        # Per-stratum table if available
        strata = lat.get("per_stratum_miou_rare")
        stratum_html = ""
        if isinstance(strata, Mapping) and strata:
            st_cells = "".join(
                f"<tr><td>{html.escape(str(k))}</td><td class='num'>{float(v):.4f}</td></tr>"
                for k, v in strata.items()
            )
            stratum_html = (
                "<div class='subcard'>"
                "<h4>Разбивка по стратам PDMX (mIoU_rare)</h4>"
                f"<div id='chart-stratum-{idx}' class='plot-sm'></div>"
                f"<table class='tbl compact'><thead><tr><th>Страта</th><th>mIoU_rare</th></tr></thead>"
                f"<tbody>{st_cells}</tbody></table></div>"
            )

        # Per-class table if available
        per_cls = lat.get("per_class_metrics")
        per_cls_html = ""
        if isinstance(per_cls, Mapping) and per_cls:
            cls_rows = "".join(
                "<tr>"
                f"<td>{html.escape(str(cname))}</td>"
                f"<td class='num'>{float(cm.get('iou', 0.0)):.4f}</td>"
                f"<td class='num'>{float(cm.get('precision', 0.0)):.4f}</td>"
                f"<td class='num'>{float(cm.get('recall', 0.0)):.4f}</td>"
                f"<td class='num'>{float(cm.get('f1', 0.0)):.4f}</td>"
                "</tr>"
                for cname, cm in per_cls.items()
            )
            per_cls_html = (
                "<details class='subcard' open>"
                "<summary><strong>Метрики по классам OMR (пересчитано из raw_stats TP/FP/FN)</strong></summary>"
                f"<div id='chart-classes-{idx}' class='plot-md'></div>"
                "<table class='tbl compact'><thead><tr><th>Класс</th><th>IoU</th><th>Precision</th>"
                f"<th>Recall</th><th>F1</th></tr></thead><tbody>{cls_rows}</tbody></table>"
                "</details>"
            )

        charts_grid = ""
        if not r.get("is_baseline") and r.get("epochs_completed", 0) > 0:
            charts_grid = (
                "<div class='grid-2'>"
                f"<div class='subcard'><h4>Кривая потерь и Power-Law фит</h4><div id='chart-loss-{idx}' class='plot-md'></div></div>"
                f"<div class='subcard'><h4>Траектория метрики и MAP-прогноз ансамбля</h4><div id='chart-fc-{idx}' class='plot-md'></div></div>"
                "</div>"
            )
            if r.get("step_series", {}).get("global_step"):
                charts_grid += (
                    "<div class='grid-2'>"
                    f"<div class='subcard'><h4>Нормы градиентов по головам (steps.jsonl)</h4><div id='chart-grad-{idx}' class='plot-sm'></div></div>"
                    f"<div class='subcard'><h4>Доли лоссов и data_wait_ratio</h4><div id='chart-opt-{idx}' class='plot-sm'></div></div>"
                    "</div>"
                )

        # Canary Real-Scan Health chart (whenever any canary points exist)
        ser = r.get("series") or {}
        canary_keys = ("canary_entropy", "canary_uncertain_frac", "canary_stability_iou", "canary_fg_fraction")
        has_canary = any(any(v is not None for v in (ser.get(k) or ())) for k in canary_keys)
        canary_html = ""
        if has_canary:
            def _last_non_null(arr: Sequence[Any] | None) -> float | None:
                if not arr:
                    return None
                for v in reversed(arr):
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        return float(v)
                return None

            c_pills: list[str] = []
            for lbl, key in (
                ("mean_entropy", "canary_entropy"),
                ("uncertain_frac", "canary_uncertain_frac"),
                ("epoch_stability_iou", "canary_stability_iou"),
                ("mean_fg_fraction", "canary_fg_fraction"),
            ):
                lv = _last_non_null(ser.get(key))
                if lv is not None:
                    c_pills.append(f"<span class='kpi-pill'><code>{lbl}</code>: <strong>{lv:.4f}</strong></span>")
            canary_html = (
                "<div class='subcard'>"
                "<h4>Canary Real-Scan Health (holdout сканы без разметки)</h4>"
                f"<div class='kpi-strip'>{''.join(c_pills)}</div>"
                f"<div id='chart-canary-{idx}' class='plot-sm'></div>"
                "</div>"
            )

        # OCR Diagnostics & Top-20 Worst Words subcard (whenever OCR metrics or ocr_errors_top20 exist)
        ocr_errors = lat.get("ocr_errors_top20")
        ocr_metric_keys = (
            "oracle_cer",
            "pred_box_cer",
            "ocr_detector_gap",
            "box_f1",
            "diacritic_acc",
            "ctc_blank_ratio",
            "ctc_empty_pred_ratio",
            "ctc_pred_gt_len_ratio",
        )
        has_ocr = any(lat.get(k) is not None for k in ocr_metric_keys) or (
            isinstance(ocr_errors, list) and len(ocr_errors) > 0
        )
        ocr_html = ""
        if has_ocr:
            empty_pred_val = lat.get("ctc_empty_pred_ratio")
            oracle_cer_val = lat.get("oracle_cer")
            ctc_corroborated = (
                (isinstance(empty_pred_val, (int, float)) and float(empty_pred_val) >= 0.50)
                or (isinstance(oracle_cer_val, (int, float)) and float(oracle_cer_val) >= 0.85)
            )
            ocr_kpis: list[str] = []
            for lbl, key, signed in (
                ("oracle_cer", "oracle_cer", False),
                ("pred_box_cer", "pred_box_cer", False),
                ("ocr_detector_gap", "ocr_detector_gap", True),
                ("box_f1", "box_f1", False),
                ("diacritic_acc", "diacritic_acc", False),
                ("ctc_blank_ratio", "ctc_blank_ratio", False),
                ("ctc_empty_pred_ratio", "ctc_empty_pred_ratio", False),
                ("ctc_pred_gt_len_ratio", "ctc_pred_gt_len_ratio", False),
            ):
                val = lat.get(key)
                if val is not None:
                    warn_cls = ""
                    if key == "ocr_detector_gap" and float(val) > 0.03:
                        warn_cls = " kpi-warn"
                    elif key == "ctc_blank_ratio" and float(val) > 0.95:
                        warn_cls = " kpi-err" if ctc_corroborated else " kpi-warn"
                    elif key == "ctc_empty_pred_ratio":
                        if float(val) >= 0.50:
                            warn_cls = " kpi-err"
                        elif float(val) >= 0.20:
                            warn_cls = " kpi-warn"
                    elif (
                        (key == "ctc_pred_gt_len_ratio" and (float(val) < 0.50 or float(val) > 1.50))
                        or (key == "diacritic_acc" and float(val) < 0.99)
                    ):
                        warn_cls = " kpi-warn"
                    ocr_kpis.append(
                        f"<span class='kpi-pill{warn_cls}'><code>{lbl}</code>: "
                        f"<strong>{_fmt_opt(float(val), signed=signed)}</strong></span>"
                    )
            err_table_html = ""
            if isinstance(ocr_errors, list) and len(ocr_errors) > 0:
                err_rows: list[str] = []
                for item in ocr_errors:
                    if not isinstance(item, Mapping):
                        continue
                    gt_val = item.get("gt")
                    if gt_val is None:
                        gt_val = item.get("target", "")
                    pred_val = item.get("pred")
                    if pred_val is None:
                        pred_val = item.get("prediction", "")
                    edits_val = item.get("edits")
                    if edits_val is None:
                        edits_val = item.get("char_edits")
                    cer_val = item.get("cer")
                    edits_txt = str(int(edits_val)) if isinstance(edits_val, (int, float)) else "—"
                    cer_txt = _fmt_opt(float(cer_val)) if isinstance(cer_val, (int, float)) else "—"
                    err_rows.append(
                        "<tr>"
                        f"<td><code>{html.escape(str(gt_val))}</code></td>"
                        f"<td><code>{html.escape(str(pred_val))}</code></td>"
                        f"<td class='num'>{edits_txt}</td>"
                        f"<td class='num'>{cer_txt}</td>"
                        "</tr>"
                    )
                err_table_html = (
                    "<table class='tbl compact'>"
                    "<thead><tr><th>GT</th><th>Pred</th><th class='num'>Edits</th><th class='num'>CER</th></tr></thead>"
                    f"<tbody>{''.join(err_rows)}</tbody></table>"
                )
            ocr_html = (
                "<div class='subcard'>"
                "<h4>OCR Diagnostics &amp; Top-20 Worst Words</h4>"
                f"<div class='kpi-strip'>{''.join(ocr_kpis)}</div>"
                f"{err_table_html}"
                "</div>"
            )

        # Alerts subcard (when alerts.jsonl is non-empty)
        run_alerts = r.get("alerts") or []
        alerts_html = ""
        if run_alerts:
            alert_rows: list[str] = []
            for al in run_alerts:
                if not isinstance(al, Mapping):
                    continue
                ts = str(
                    al.get("timestamp_utc")
                    or al.get("recorded_at_utc")
                    or al.get("timestamp")
                    or al.get("ts")
                    or "—"
                )
                lvl = str(al.get("severity") or al.get("level") or "ALERT").upper()
                ev = str(
                    al.get("event_type")
                    or al.get("event")
                    or al.get("kind")
                    or al.get("status")
                    or al.get("type")
                    or "—"
                )
                ep_v = al.get("epoch")
                ep_disp = (
                    ep_v + 1
                    if isinstance(ep_v, int) and not isinstance(ep_v, bool)
                    else ep_v
                )
                st_v = al.get("global_step") if al.get("global_step") is not None else al.get("step")
                if ep_disp is not None and st_v is not None:
                    loc = f"ep {ep_disp} / step {st_v}"
                elif ep_disp is not None:
                    loc = f"ep {ep_disp}"
                elif st_v is not None:
                    loc = f"step {st_v}"
                else:
                    loc = "—"
                msg = al.get("message") or al.get("reason") or al.get("summary") or al.get("text")
                if msg is None and isinstance(al.get("reasons"), list):
                    msg = "; ".join(str(x) for x in al["reasons"])
                msg_txt = html.escape(str(msg)) if msg is not None else "—"
                alert_rows.append(
                    "<tr>"
                    f"<td class='muted'>{html.escape(ts)}</td>"
                    f"<td>{_alert_level_badge_html(lvl)}</td>"
                    f"<td><code>{html.escape(ev)}</code></td>"
                    f"<td>{html.escape(loc)}</td>"
                    f"<td>{msg_txt}</td>"
                    "</tr>"
                )
            alerts_html = (
                "<div class='subcard subcard-alert'>"
                f"<h4>Alerts ({len(alert_rows)})</h4>"
                "<table class='tbl compact'>"
                "<thead><tr><th>Время</th><th>Уровень</th><th>Событие</th><th>Эпоха / Шаг</th><th>Сообщение</th></tr></thead>"
                f"<tbody>{''.join(alert_rows)}</tbody></table>"
                "</div>"
            )

        # Diagnostic warnings subcard (Point #7: non-fatal warnings distinct from RED_DIVERGENCE alerts)
        diag_warnings = r.get("diagnostic_warnings") or (fc.get("diagnostic_warnings") if fc else None) or []
        diag_html = ""
        if diag_warnings:
            diag_items = "".join(f"<li>{html.escape(str(w))}</li>" for w in diag_warnings)
            diag_html = (
                "<div class='subcard subcard-warn'>"
                f"<h4>Diagnostic Warnings ({len(diag_warnings)})</h4>"
                f"<ul class='diag-list'>{diag_items}</ul>"
                "</div>"
            )

        run_watchdog_html = _watchdog_badge_html(r.get("watchdog"))
        run_go_badges = _go_eval_badges_html(r.get("go_eval") or lat)
        run_go_html = f"<div class='go-badges'>{run_go_badges}</div>" if run_go_badges else ""

        run_sections_html.append(
            f"<section class='card run-card' id='run-{idx}'>"
            f"<div class='run-head'><h3>{rid_esc} <span class='muted'>({html.escape(str(r['phase']))})</span></h3>"
            f"{_status_badge_html(status)}</div>"
            f"{run_watchdog_html}"
            f"{run_go_html}"
            f"<p class='muted'>experiment={html.escape(str(r.get('experiment') or ''))} | "
            f"git={html.escape(str(r.get('git_sha') or 'n/a'))} | "
            f"init={html.escape(str(r.get('init_mode') or 'n/a'))} | "
            f"parent={html.escape(str(r.get('parent_run_id') or 'none'))} | "
            f"v6_core5={_fmt_opt(lat.get('miou_v6_core5'))} | "
            f"v6_all23={_fmt_opt(lat.get('miou_v6_all23'))} | "
            f"overlap_f1={_fmt_opt(lat.get('overlap_pixel_f1'))} | "
            f"ema_gap={_fmt_opt(lat.get('ema_vs_raw_gap'), signed=True)}</p>"
            f"{diag_html}"
            f"{alerts_html}"
            f"{charts_grid}"
            f"{canary_html}"
            f"{ocr_html}"
            f"{stratum_html}"
            f"{per_cls_html}"
            "</section>"
        )

    # Escape </script> safely inside embedded JSON payload and forbid literal NaN/Infinity
    payload_json = json.dumps(_json_safe(report), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    recomp_banner = ""
    if report.get("recomputed_rare_classes"):
        recomp_banner = (
            "<div class='banner'>Ретроспективный пересчёт <code>miou_rare</code> из сырых <code>TP/FP/FN</code> по классам: "
            f"<code>{html.escape(', '.join(report['recomputed_rare_classes']))}</code></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>dieza-unet-v7+ Monitoring &amp; Forecast Report</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" defer></script>
  <style>
    :root {{
      --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0;
      --text: #0f172a; --muted: #64748b; --accent: #2563eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px 28px 60px; background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1380px; margin: 0 auto; }}
    header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }}
    h1 {{ margin: 0; font-size: 1.65rem; }}
    h2 {{ margin: 24px 0 12px; font-size: 1.25rem; }}
    h3 {{ margin: 0 0 10px; font-size: 1.1rem; }}
    h4 {{ margin: 0 0 8px; font-size: 0.95rem; color: #334155; }}
    .muted {{ color: var(--muted); font-size: 0.86rem; }}
    .banner {{
      background: #eff6ff; border: 1px solid #bfdbfe; color: #1e3a8a;
      padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; font-size: 0.92rem;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .subcard {{
      background: #fcfdff; border: 1px solid var(--border); border-radius: 8px;
      padding: 12px 14px; margin-top: 12px;
    }}
    .run-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; }}
    .plot-md {{ width: 100%; height: 340px; }}
    .plot-sm {{ width: 100%; height: 260px; }}
    .tbl {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }}
    .tbl th, .tbl td {{ border-bottom: 1px solid var(--border); padding: 7px 8px; text-align: left; vertical-align: top; }}
    .tbl th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    .tbl.compact th, .tbl.compact td {{ padding: 4px 8px; font-size: 0.83rem; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    .badge {{
      display: inline-block; padding: 2px 9px; border-radius: 999px;
      font-size: 0.78rem; font-weight: 700; letter-spacing: 0.02em; white-space: nowrap;
    }}
    .badge-go {{ background: #e0e7ff; color: #3730a3; }}
    .badge-ok {{ background: #dcfce7; color: #166534; }}
    .badge-warn {{ background: #fef3c7; color: #92400e; }}
    .badge-err {{ background: #fee2e2; color: #991b1b; }}
    .badge-neutral {{ background: #e2e8f0; color: #475569; }}
    .go-badges {{ display: flex; flex-direction: column; gap: 4px; margin: 6px 0 4px; }}
    .go-group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }}
    .go-group-lbl {{ font-size: 0.76rem; font-weight: 600; color: #475569; margin-right: 2px; }}
    .go-provenance {{ font-size: 0.78rem; color: #475569; }}
    .prov-item {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 5px; padding: 1px 6px; }}
    .watchdog-badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 4px; }}
    .kpi-strip {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 10px; font-size: 0.85rem; }}
    .kpi-pill {{ background: #f1f5f9; border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }}
    .kpi-warn {{ background: #fef9c3; border-color: #fde047; color: #854d0e; }}
    .kpi-err {{ background: #fee2e2; border-color: #fca5a5; color: #991b1b; }}
    .subcard-alert {{ border-color: #fca5a5; background: #fffbfb; }}
    .subcard-warn {{ border-color: #fcd34d; background: #fffdf2; }}
    .diag-list {{ margin: 4px 0 0 18px; padding: 0; font-size: 0.86rem; color: #92400e; }}
    .tag-warn {{
      display: inline-block; background: #fef3c7; color: #92400e;
      font-size: 0.72rem; padding: 1px 6px; border-radius: 4px; margin-left: 4px;
    }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.85em; }}
    .tbl-scroll {{ overflow-x: auto; }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>dieza-unet-v7+ — Мониторинг обучения и прогноз траектории</h1>
      <div class="muted">Сгенерировано: {generated_at} | Прогонов: {len(runs)} | Точек макро-таймлайна: {len(macro)}</div>
    </div>
  </header>
  {recomp_banner}

  <section class="card">
    <h2>1. Сводка прогонов и светофор здоровья</h2>
    <div class="tbl-scroll">
      <table class="tbl">
        <thead>
          <tr>
            <th>Run ID / Тег</th><th>Фаза</th><th>Эпоха</th><th>Метрика</th>
            <th class="num">Факт</th><th class="num">План</th><th class="num">Прогноз финал</th>
            <th class="num">Z</th><th class="num">P_gate</th><th class="num">ROI/h</th>
            <th class="num">ERR (r)</th><th class="num">EMA gap</th><th>Статус и диагностика</th>
          </tr>
        </thead>
        <tbody>
          {"".join(summary_rows_html) if summary_rows_html else "<tr><td colspan='13' class='muted'>Нет данных прогонов</td></tr>"}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>2. Макро-эволюция версий (v6 → v8.0), Changepoints и Readiness Radar</h2>
    <div class="grid-2">
      <div class="subcard">
        <h4>Якорная траектория по релизам (v6-core5 / v6-all23 + Changepoints)</h4>
        <div id="chart-macro-timeline" class="plot-md"></div>
      </div>
      <div class="subcard">
        <h4>5-осевой радар зрелости (R_total = {radar.get('r_total', 0.0):.3f})</h4>
        <div id="chart-radar" class="plot-md"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="subcard">
        <h4>Бюджет сокращения ошибки (ERR факт vs план) и Δlogit</h4>
        <div id="chart-err" class="plot-sm"></div>
      </div>
      <div class="subcard">
        <h4>Оси Readiness Radar [{html.escape(str(radar.get('run_id') or 'n/a'))}]</h4>
        <table class="tbl compact">
          <thead><tr><th>Ось</th><th class="num">Вес</th><th class="num">v6 base</th><th class="num">Цель</th><th class="num">Факт</th><th class="num">s_j</th></tr></thead>
          <tbody>{"".join(radar_rows_html)}</tbody>
        </table>
      </div>
    </div>
    <div class="tbl-scroll" style="margin-top:12px;">
      <table class="tbl compact">
        <thead>
          <tr>
            <th>#</th><th>Run / Веха</th><th>Фаза</th><th>Изменение</th>
            <th class="num">v6_core5</th><th class="num">v6_all23</th><th class="num">miou_rare</th>
            <th class="num">ERR факт</th><th class="num">ERR план</th><th class="num">Δlogit</th><th>Go-приёмка / ONNX</th><th>Статус</th>
          </tr>
        </thead>
        <tbody>{"".join(macro_rows_html)}</tbody>
      </table>
    </div>
  </section>

  {scaling_html}

  {backtest_html}

  <h2>3. Детализация по прогонам</h2>
  {"".join(run_sections_html)}
</div>

<script id="report-data" type="application/json">{payload_json}</script>
<script>
window.addEventListener('DOMContentLoaded', () => {{
  const data = JSON.parse(document.getElementById('report-data').textContent);
  if (typeof Plotly === 'undefined') {{
    document.querySelectorAll('.plot-md,.plot-sm').forEach(el => {{
      el.innerHTML = '<div class="muted" style="padding:16px;">Plotly CDN недоступен (оффлайн-режим): все метрики показаны в таблицах ниже.</div>';
    }});
    return;
  }}
  const baseLayout = {{
    margin: {{ t: 20, r: 20, b: 42, l: 52 }},
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#ffffff',
    legend: {{ orientation: 'h', y: -0.22 }},
    font: {{ family: '-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif', size: 12 }}
  }};
  const cfg = {{ responsive: true, displaylogo: false }};

  // 1. Macro timeline with vertical changepoint markers
  const macro = data.macro_timeline || [];
  if (macro.length > 0) {{
    const labels = macro.map(n => n.run_id);
    const shapes = [];
    const annots = [];
    macro.forEach((n, i) => {{
      if (i > 0) {{
        shapes.push({{
          type: 'line', x0: labels[i], x1: labels[i], y0: 0, y1: 1, yref: 'paper',
          line: {{ color: n.formula_changed ? '#d97706' : '#94a3b8', width: 1.2, dash: 'dot' }}
        }});
        annots.push({{
          x: labels[i], y: 1.0, yref: 'paper', text: n.change_tag || n.phase,
          showarrow: false, yanchor: 'bottom', font: {{ size: 10, color: n.formula_changed ? '#b45309' : '#475569' }}
        }});
      }}
    }});
    Plotly.newPlot('chart-macro-timeline', [
      {{ x: labels, y: macro.map(n => n.miou_v6_core5), name: 'mIoU v6_core5 (якорь)', mode: 'lines+markers', line: {{ color: '#2563eb', width: 2.5 }} }},
      {{ x: labels, y: macro.map(n => n.miou_v6_all23), name: 'mIoU v6_all23', mode: 'lines+markers', line: {{ color: '#0ea5e9', dash: 'dash' }} }},
      {{ x: labels, y: macro.map(n => n.miou_rare), name: 'mIoU rare', mode: 'lines+markers', line: {{ color: '#16a34a' }} }}
    ], {{ ...baseLayout, yaxis: {{ range: [0, 1.02], title: 'Metric' }}, shapes, annotations: annots }}, cfg);

    // Error-Reduction bar chart
    const errNodes = macro.filter(n => n.error_reduction_fact !== null || n.planned_err !== null);
    if (errNodes.length > 0) {{
      Plotly.newPlot('chart-err', [
        {{ x: errNodes.map(n => n.run_id), y: errNodes.map(n => n.error_reduction_fact !== null ? +(n.error_reduction_fact * 100).toFixed(1) : null), name: 'ERR факт (%)', type: 'bar', marker: {{ color: '#2563eb' }} }},
        {{ x: errNodes.map(n => n.run_id), y: errNodes.map(n => n.planned_err !== null ? +(n.planned_err * 100).toFixed(1) : null), name: 'ERR план (%)', type: 'bar', marker: {{ color: '#cbd5e1' }} }}
      ], {{ ...baseLayout, barmode: 'group', yaxis: {{ title: 'Снято ошибки (%)' }} }}, cfg);
    }}
  }}

  // 2. Readiness Radar
  const axes = (data.readiness_radar && data.readiness_radar.axes) || [];
  if (axes.length > 0) {{
    const theta = axes.map(a => a.label).concat([axes[0].label]);
    const vals = axes.map(a => a.score).concat([axes[0].score]);
    const target = axes.map(() => 1.0).concat([1.0]);
    Plotly.newPlot('chart-radar', [
      {{ type: 'scatterpolar', r: target, theta, name: 'Цель v8.0 (1.0)', line: {{ color: '#94a3b8', dash: 'dot' }} }},
      {{ type: 'scatterpolar', r: vals, theta, fill: 'toself', name: data.readiness_radar.run_id || 'Текущий', line: {{ color: '#2563eb' }}, fillcolor: 'rgba(37,99,235,0.2)' }}
    ], {{
      margin: {{ t: 28, r: 40, b: 28, l: 40 }},
      polar: {{ radialaxis: {{ visible: true, range: [0, 1.2] }} }},
      legend: {{ orientation: 'h', y: -0.15 }}
    }}, cfg);
  }}

  // 2b. Backtest Evaluation MAE bar chart
  const bt = data.backtest;
  const btEl = document.getElementById('chart-backtest-mae');
  if (btEl && bt && Array.isArray(bt.horizons) && bt.horizons.length > 0) {{
    const hLabels = bt.horizons.map(h => `${{Math.round(h.horizon * 100)}}%`);
    Plotly.newPlot(btEl, [
      {{ x: hLabels, y: bt.horizons.map(h => h.ensemble_mae), name: 'Ensemble MAE', type: 'bar', marker: {{ color: '#2563eb' }} }},
      {{ x: hLabels, y: bt.horizons.map(h => h.naive_mae), name: 'Naive Last-Point MAE', type: 'bar', marker: {{ color: '#94a3b8' }} }}
    ], {{ ...baseLayout, barmode: 'group', xaxis: {{ title: 'Horizon' }}, yaxis: {{ title: 'MAE (lower is better)' }} }}, cfg);
  }}

  // 3. Per-run charts
  (data.runs || []).forEach((run, idx) => {{
    const ser = run.series || {{}};
    const fc = run.forecast;
    const lossEl = document.getElementById(`chart-loss-${{idx}}`);
    if (lossEl && ser.epochs && ser.epochs.length > 0) {{
      const traces = [
        {{ x: ser.epochs, y: ser.train_loss, name: 'train_loss', mode: 'lines+markers', line: {{ color: '#64748b' }} }},
        {{ x: ser.epochs, y: ser.val_loss, name: 'val_loss', mode: 'lines+markers', line: {{ color: '#ef4444', width: 2.2 }} }}
      ];
      const lf = fc && fc.curves && fc.curves.val_loss_fit;
      if (lf) {{
        traces.push({{ x: lf.epochs, y: lf.curve, name: `Power-Law fit (α=${{lf.params.alpha}})`, mode: 'lines', line: {{ color: '#f97316', dash: 'dash' }} }});
      }}
      Plotly.newPlot(lossEl, traces, {{ ...baseLayout, xaxis: {{ title: 'Epoch' }}, yaxis: {{ title: 'Loss' }} }}, cfg);
    }}

    const fcEl = document.getElementById(`chart-fc-${{idx}}`);
    if (fcEl && fc && fc.curves) {{
      const c = fc.curves;
      const hi = c.ensemble_curve.map((v, i) => Math.min(1.0, v + 1.5 * c.ensemble_std_curve[i]));
      const lo = c.ensemble_curve.map((v, i) => Math.max(0.0, v - 1.5 * c.ensemble_std_curve[i]));
      Plotly.newPlot(fcEl, [
        {{ x: c.epochs, y: hi, mode: 'lines', line: {{ width: 0 }}, showlegend: false, hoverinfo: 'skip' }},
        {{ x: c.epochs, y: lo, mode: 'lines', fill: 'tonexty', fillcolor: 'rgba(37,99,235,0.14)', line: {{ width: 0 }}, name: '±1.5σ коридор' }},
        {{ x: c.epochs, y: c.prior_curve, mode: 'lines', name: 'План (prior)', line: {{ color: '#94a3b8', dash: 'dot' }} }},
        {{ x: c.epochs, y: c.ensemble_curve, mode: 'lines', name: `MAP ансамбль (${{fc.stage}})`, line: {{ color: '#2563eb', width: 2.2 }} }},
        {{ x: c.observed_epochs, y: c.observed_values, mode: 'lines+markers', name: `Факт (${{fc.target_metric}})`, line: {{ color: '#16a34a', width: 2.5 }} }},
        {{ x: [c.epochs[0], c.epochs[c.epochs.length - 1]], y: [fc.gate_min, fc.gate_min], mode: 'lines', name: `Gate (${{fc.gate_min}})`, line: {{ color: '#dc2626', dash: 'dash' }} }}
      ], {{ ...baseLayout, xaxis: {{ title: 'Epoch' }}, yaxis: {{ range: [0, 1.02], title: fc.target_metric }} }}, cfg);
    }} else if (fcEl && ser.epochs && ser.epochs.length > 0) {{
      Plotly.newPlot(fcEl, [
        {{ x: ser.epochs, y: ser.miou_v6_core5, name: 'miou_v6_core5', mode: 'lines+markers' }},
        {{ x: ser.epochs, y: ser.miou_rare, name: 'miou_rare', mode: 'lines+markers' }}
      ], {{ ...baseLayout, xaxis: {{ title: 'Epoch' }}, yaxis: {{ range: [0, 1.02] }} }}, cfg);
    }}

    const gradEl = document.getElementById(`chart-grad-${{idx}}`);
    const st = run.step_series || {{}};
    if (gradEl && st.global_step && st.global_step.length > 0) {{
      const gTraces = Object.entries(st.grad_norm || {{}})
        .filter(([, vals]) => vals.some(v => v !== null && v > 0))
        .map(([k, vals]) => ({{ x: st.global_step, y: vals, name: k, mode: 'lines' }}));
      Plotly.newPlot(gradEl, gTraces, {{ ...baseLayout, xaxis: {{ title: 'Step' }}, yaxis: {{ title: 'Grad L2 norm' }} }}, cfg);
    }}

    const optEl = document.getElementById(`chart-opt-${{idx}}`);
    if (optEl && st.global_step && st.global_step.length > 0) {{
      const oTraces = [
        {{ x: st.global_step, y: st.data_wait_ratio, name: 'data_wait_ratio', mode: 'lines' }},
        {{ x: st.global_step, y: st.grad_clip_rate, name: 'grad_clip_rate', mode: 'lines' }},
        {{ x: st.global_step, y: st.ema_param_delta, name: 'ema_param_delta', mode: 'lines' }}
      ];
      Plotly.newPlot(optEl, oTraces, {{ ...baseLayout, xaxis: {{ title: 'Step' }}, yaxis: {{ title: 'Ratio / Delta' }} }}, cfg);
    }}

    const canEl = document.getElementById(`chart-canary-${{idx}}`);
    if (canEl && ser.epochs && ser.epochs.length > 0) {{
      const mkTrace = (arr, name, opts) => {{
        const xs = [], ys = [];
        (arr || []).forEach((v, i) => {{
          if (v !== null && v !== undefined) {{
            xs.push(ser.epochs[i]);
            ys.push(v);
          }}
        }});
        return xs.length > 0 ? {{ x: xs, y: ys, name, mode: 'lines+markers', ...opts }} : null;
      }};
      const cTraces = [
        mkTrace(ser.canary_entropy, 'mean_entropy', {{ line: {{ color: '#ef4444', width: 2 }} }}),
        mkTrace(ser.canary_uncertain_frac, 'uncertain_frac', {{ line: {{ color: '#f59e0b', width: 2 }} }}),
        mkTrace(ser.canary_stability_iou, 'epoch_stability_iou', {{ yaxis: 'y2', line: {{ color: '#16a34a', width: 2 }} }}),
        mkTrace(ser.canary_fg_fraction, 'mean_fg_fraction', {{ line: {{ color: '#64748b', dash: 'dot' }} }})
      ].filter(Boolean);
      if (cTraces.length > 0) {{
        const hasStab = cTraces.some(t => t.yaxis === 'y2');
        const cLayout = {{
          ...baseLayout,
          margin: {{ t: 20, r: hasStab ? 54 : 20, b: 42, l: 52 }},
          xaxis: {{ title: 'Epoch' }},
          yaxis: {{ title: 'Entropy / Uncertain' }}
        }};
        if (hasStab) {{
          cLayout.yaxis2 = {{ title: 'Stability IoU', overlaying: 'y', side: 'right', range: [0, 1.05] }};
        }}
        Plotly.newPlot(canEl, cTraces, cLayout, cfg);
      }}
    }}

    const strEl = document.getElementById(`chart-stratum-${{idx}}`);
    const strata = run.latest && run.latest.per_stratum_miou_rare;
    if (strEl && strata && Object.keys(strata).length > 0) {{
      Plotly.newPlot(strEl, [
        {{ x: Object.keys(strata), y: Object.values(strata), type: 'bar', marker: {{ color: '#0ea5e9' }} }}
      ], {{ ...baseLayout, yaxis: {{ range: [0, 1.02], title: 'mIoU_rare' }} }}, cfg);
    }}

    const clsEl = document.getElementById(`chart-classes-${{idx}}`);
    const pcls = run.latest && run.latest.per_class_metrics;
    if (clsEl && pcls && Object.keys(pcls).length > 0) {{
      const cNames = Object.keys(pcls);
      Plotly.newPlot(clsEl, [
        {{ x: cNames, y: cNames.map(c => pcls[c].iou), name: 'IoU', type: 'bar', marker: {{ color: '#2563eb' }} }},
        {{ x: cNames, y: cNames.map(c => pcls[c].precision), name: 'Precision', type: 'bar', marker: {{ color: '#10b981' }} }},
        {{ x: cNames, y: cNames.map(c => pcls[c].recall), name: 'Recall', type: 'bar', marker: {{ color: '#f59e0b' }} }}
      ], {{ ...baseLayout, barmode: 'group', yaxis: {{ range: [0, 1.02] }}, xaxis: {{ tickangle: -35 }} }}, cfg);
    }}
  }});
}});
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Frozen Val ONNX Baseline Evaluation (e.g. dieza-unet-v6.onnx -> registry.jsonl)
# ---------------------------------------------------------------------------


def evaluate_onnx_baseline_on_val(
    onnx_path: str | Path,
    val_dir: str | Path,
    out_dir: str | Path,
    *,
    registry_path: str | Path | None = None,
    phase_label: str | None = None,
    activation: str = "auto",
    tile_size: int = 768,
    overlap: int = 128,
    blend: str = "hann",
    max_pages: int | None = None,
    change_tag: str = "baseline-onnx",
    notes: str | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen ONNX model (v6 or v7) on val ``.tar`` shards and persist canonical telemetry."""
    import torch

    from dieza_unet_v7.data.dataset import read_webdataset_shard
    from dieza_unet_v7.data.masks import decode_multilabel_u32, project_u32_to_v6_u8
    from dieza_unet_v7.export.baseline_eval import TiledOnnxSegmenter

    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_file}")
    val_root = Path(val_dir)
    tar_files = sorted(val_root.glob("*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"No .tar shards found in --val-dir {val_root}")

    # Probe output channel count first when activation == "auto"
    probe_seg = TiledOnnxSegmenter(
        onnx_file,
        tile_size=tile_size,
        overlap=overlap,
        blend=blend,  # type: ignore[arg-type]
        activation="softmax" if activation == "auto" else activation,  # type: ignore[arg-type]
    )
    n_classes = int(probe_seg.num_classes or len(V6_CLASSES))
    resolved_act = (
        ("sigmoid" if n_classes >= len(V7_CLASSES) else "softmax")
        if activation == "auto"
        else str(activation).lower()
    )
    if resolved_act != probe_seg.activation:
        seg = TiledOnnxSegmenter(
            onnx_file,
            tile_size=tile_size,
            overlap=overlap,
            blend=blend,  # type: ignore[arg-type]
            activation=resolved_act,  # type: ignore[arg-type]
        )
    else:
        seg = probe_seg

    multilabel = resolved_act == "sigmoid"
    resolved_phase = phase_label or ("v6" if n_classes == len(V6_CLASSES) and not multilabel else "v7.5")

    iou_acc = IoUAccumulator(
        num_classes=n_classes,
        multilabel=multilabel,
        track_v6_fold=True,
        track_overlap=multilabel,
    )
    stratum_accs: dict[str, IoUAccumulator] = {}
    stratum_counts: dict[str, int] = {}

    pages_evaluated = 0
    total_infer_ms = 0.0
    t_wall0 = time.perf_counter()

    for tar_fp in tar_files:
        if max_pages is not None and pages_evaluated >= max_pages:
            break
        for sample in read_webdataset_shard(tar_fp):
            if max_pages is not None and pages_evaluated >= max_pages:
                break
            img = sample["image"]
            mask_u32 = sample["mask_u32"]
            meta = sample.get("meta") or {}

            res = seg.predict(img)
            total_infer_ms += float(res.get("timing_ms", 0.0))

            if multilabel:
                pred_t = torch.from_numpy(res["probs"]).unsqueeze(0)  # [1, C, H, W]
                tgt_np = decode_multilabel_u32(mask_u32, num_classes=n_classes)
                tgt_t = torch.from_numpy(tgt_np).unsqueeze(0)
            else:
                pred_t = torch.from_numpy(res["pred_classes"].astype(np.int64)).unsqueeze(0)  # [1, H, W]
                tgt_np = project_u32_to_v6_u8(mask_u32).astype(np.int64)
                tgt_t = torch.from_numpy(tgt_np).unsqueeze(0)

            iou_acc.update(pred_t, tgt_t)

            st_raw = str(meta.get("stratum") or "").strip().lower()
            if st_raw and st_raw not in ("unknown", "none"):
                st_acc = stratum_accs.get(st_raw)
                if st_acc is None:
                    st_acc = IoUAccumulator(
                        num_classes=n_classes,
                        multilabel=multilabel,
                        track_v6_fold=False,
                        track_overlap=False,
                    )
                    stratum_accs[st_raw] = st_acc
                st_acc.update(pred_t, tgt_t)
                stratum_counts[st_raw] = stratum_counts.get(st_raw, 0) + 1

            pages_evaluated += 1

    if pages_evaluated == 0:
        raise RuntimeError(f"No valid samples found in {val_root}")

    elapsed_sec = time.perf_counter() - t_wall0
    mean_latency_ms = total_infer_ms / max(1, pages_evaluated)

    class_ious = iou_acc.compute()
    miou_rare = compute_rare_miou(class_ious)
    v6_fold_ious = iou_acc.compute_v6_fold_ious()
    miou_v6_core5 = compute_v6_core5_miou(v6_fold_ious if v6_fold_ious else class_ious)
    miou_v6_all23 = compute_v6_all23_miou(v6_fold_ious if v6_fold_ious else class_ious)
    miou_v7_extra8 = compute_v7_extra8_miou(class_ious)
    overlap_pixel_f1 = iou_acc.compute_overlap_f1()
    score = composite_checkpoint_score(miou_rare, None)

    per_stratum_miou = (
        {st: round(compute_rare_miou(acc.compute()), 6) for st, acc in sorted(stratum_accs.items())}
        if stratum_accs
        else None
    )
    per_stratum_raw = (
        {st: acc.compute_raw_counts() for st, acc in sorted(stratum_accs.items())}
        if stratum_accs
        else None
    )

    out_root = Path(out_dir)
    sink = JsonlSink(out_root)
    val_fp = compute_dataset_fingerprint(val_root)
    now_utc = datetime.now(UTC).isoformat()

    manifest = {
        "schema_version": LOG_SCHEMA_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "run_id": out_root.name,
        "created_at_utc": now_utc,
        "updated_at_utc": now_utc,
        "experiment": f"baseline_{onnx_file.stem}",
        "phase": resolved_phase,
        "profile": "onnx_baseline",
        "environment": "local",
        "device": "onnxruntime_cpu",
        "precision": "float32",
        "num_classes": n_classes,
        "activation": resolved_act,
        "onnx_path": str(onnx_file),
        "tile_size": int(tile_size),
        "overlap": int(overlap),
        "blend": str(blend),
        "pages_evaluated": int(pages_evaluated),
        "val_fingerprint": val_fp,
        "init_mode": "onnx_baseline",
        "change_tag": change_tag,
        "change_category": "baseline",
        "notes": notes or f"Frozen val baseline for {onnx_file.name} ({pages_evaluated} pages, blend={blend})",
        **get_git_metadata(),
    }
    sink.log_manifest(manifest)

    epoch_record = {
        "schema_version": LOG_SCHEMA_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "epoch": 0,
        "global_step": 0,
        "lr": 0.0,
        "elapsed_sec": round(elapsed_sec, 3),
        "gpu_hours_cum": 0.0,
        "train": None,
        "val": {
            "loss": None,
            "score": score,
            "latency_ms_per_page": round(mean_latency_ms, 2),
        },
        "anchor": {
            "miou_v6_core5": miou_v6_core5,
            "miou_v6_all23": miou_v6_all23,
        },
        "phase_metrics": {
            "miou_rare": miou_rare,
            "miou_v7_extra8": miou_v7_extra8,
            "overlap_pixel_f1": overlap_pixel_f1,
            "per_stratum_miou_rare": per_stratum_miou,
            "per_stratum_counts": dict(sorted(stratum_counts.items())) if stratum_counts else None,
        },
        "class_ious": class_ious,
        "raw_stats": {
            "per_class": iou_acc.compute_raw_counts(),
            "v6_fold_per_class": iou_acc.compute_v6_fold_raw_counts(),
            "overlap": iou_acc.compute_overlap_raw_counts(),
            "per_stratum": per_stratum_raw,
            "geom": None,
            "ocr": None,
        },
        "canary": None,
        "forecast": None,
    }
    # Overwrite epochs.jsonl cleanly for deterministic baseline re-runs
    sink.epochs_path.write_text(json.dumps(epoch_record, ensure_ascii=False) + "\n", encoding="utf-8")

    registry_entry = {
        "run_id": manifest["run_id"],
        "phase": resolved_phase,
        "change_tag": change_tag,
        "change_category": "baseline",
        "onnx_path": str(onnx_file),
        "val_fingerprint": val_fp,
        "pages_evaluated": int(pages_evaluated),
        "blend": str(blend),
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "anchor": {
            "miou_v6_core5": round(miou_v6_core5, 6),
            "miou_v6_all23": round(miou_v6_all23, 6),
        },
        "miou_rare": round(miou_rare, 6),
        "miou_v7_extra8": round(miou_v7_extra8, 6) if miou_v7_extra8 is not None else None,
        "overlap_pixel_f1": round(overlap_pixel_f1, 6) if overlap_pixel_f1 is not None else None,
        "score": round(score, 6),
        "latency_ms": round(mean_latency_ms, 2),
        "out_dir": str(out_root),
    }
    if registry_path is not None:
        append_registry_entry(registry_path, registry_entry)

    return {
        "manifest": manifest,
        "epoch_record": epoch_record,
        "registry_entry": registry_entry,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze dieza-unet-v7+ training runs, forecast trajectories, and evaluate ONNX baselines."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory containing training run subdirectories (default: runs)",
    )
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        default=None,
        help="Explicit run directory to include (repeatable; overrides --runs-dir discovery)",
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=DEFAULT_TRAJECTORIES_PATH,
        help="Path to expected_trajectories.yaml",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Path to per-run registry directory (default: registry/) or legacy .jsonl file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output HTML report path (default: <runs-dir>/report.html)",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip HTML report generation and print console summary only",
    )
    parser.add_argument(
        "--json-summary",
        type=Path,
        default=None,
        help="Optional path to write full machine-readable analysis JSON",
    )
    parser.add_argument(
        "--recompute-rare-classes",
        type=str,
        default=None,
        help="Comma-separated class names to retrospectively recompute miou_rare from raw_stats",
    )
    parser.add_argument(
        "--text-weight",
        type=float,
        default=0.4,
        help="OCR weight for retrospective composite score recomputation (default: 0.4)",
    )
    parser.add_argument(
        "--open-in-pane",
        action="store_true",
        help="Open generated HTML report in a Pane browser split tab (requires runpane)",
    )

    # External watchdog mode (Point #3)
    parser.add_argument(
        "--check-watchdog",
        action="store_true",
        help="Inspect heartbeat.json across discovered runs and print external watchdog table",
    )
    parser.add_argument(
        "--train-stall-sec",
        type=float,
        default=900.0,
        help="Watchdog stall threshold in seconds for active training states (default: 900.0)",
    )
    parser.add_argument(
        "--validate-stall-sec",
        type=float,
        default=1800.0,
        help="Watchdog stall threshold in seconds for slow validate/canary states (default: 1800.0)",
    )
    parser.add_argument(
        "--sync-stale-sec",
        type=float,
        default=3600.0,
        help="Watchdog stale threshold in seconds for remote checkpoint sync (default: 3600.0)",
    )
    parser.add_argument(
        "--watchdog-fail-on-alert",
        action="store_true",
        help="Exit with code 2 from --check-watchdog when any run has is_alert=True",
    )

    # Rolling-origin forecast backtesting mode (Point #8)
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run rolling-origin forecast backtesting on runs with >= 4 epochs",
    )
    parser.add_argument(
        "--backtest-horizons",
        type=str,
        default="0.25,0.40,0.60",
        help="Comma-separated fractional horizons for --backtest (default: 0.25,0.40,0.60)",
    )

    # Frozen ONNX baseline mode
    parser.add_argument(
        "--eval-onnx-baseline",
        type=Path,
        default=None,
        help="Evaluate a frozen ONNX model (e.g. models/dieza-unet-v6.onnx) on --val-dir and record baseline",
    )
    parser.add_argument("--val-dir", type=Path, default=None, help="Directory of frozen val .tar shards")
    parser.add_argument(
        "--baseline-out-dir",
        type=Path,
        default=None,
        help="Output run directory for ONNX baseline artifacts (default: <runs-dir>/baseline_<stem>)",
    )
    parser.add_argument("--baseline-phase", type=str, default=None, help="Override phase label (default: v6/v7.5)")
    parser.add_argument("--activation", type=str, default="auto", choices=("auto", "softmax", "sigmoid"))
    parser.add_argument("--tile-size", type=int, default=768)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--blend", type=str, default="hann", choices=("hann", "mean"))
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page cap for quick baseline checks")
    parser.add_argument("--change-tag", type=str, default=None)
    parser.add_argument("--change-category", type=str, default=None)
    parser.add_argument("--notes", type=str, default=None)

    # Cross-machine evolution persistence & lightweight telemetry sync
    parser.add_argument(
        "--record-run",
        type=Path,
        default=None,
        help="Record a completed training run directory (scalar metrics + compact epoch_curve) into registry/<run_id>.json",
    )
    parser.add_argument(
        "--pull-telemetry",
        type=str,
        default=None,
        help="Pull lightweight telemetry (JSON/JSONL + tb/ + dvclive/, no .pt or canary PNGs) from gs://bucket/runs or shared dir into --runs-dir",
    )
    parser.add_argument(
        "--push-telemetry",
        type=str,
        default=None,
        help="Push lightweight telemetry (JSON/JSONL + tb/ + dvclive/, no .pt or canary PNGs) from --runs-dir to gs://bucket/runs or shared dir",
    )
    parser.add_argument(
        "--sync-run-id",
        type=str,
        action="append",
        default=None,
        help="Optional run_id filter for --pull-telemetry / --push-telemetry (repeatable)",
    )

    # Go acceptance importer mode (Stage M3 / Point #6)
    parser.add_argument(
        "--record-go-eval",
        action="store_true",
        help="Record Model-level ONNX parity + Go E2E MusicXML breakdown & provenance into registry",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Run identifier for --record-go-eval")
    parser.add_argument("--go-phase", type=str, default=None, help="Optional phase label for --record-go-eval")
    parser.add_argument(
        "--sosna-score",
        type=str,
        default=None,
        help="Sosna raw acceptance score as float (e.g. 0.7439) or fraction (e.g. 334/449)",
    )
    parser.add_argument(
        "--sosna-p1-p3",
        type=str,
        default=None,
        help="Sosna P1-P3 breakdown score as float or fraction (e.g. 334/334)",
    )
    parser.add_argument(
        "--sosna-rhythm",
        type=str,
        default=None,
        help="Sosna rhythm accuracy as float or fraction (e.g. 25/25)",
    )
    parser.add_argument(
        "--sosna-p4-offset",
        type=str,
        default=None,
        help="Sosna P4 systematic pitch offset note (e.g. '-2 semitones / 115 notes')",
    )
    parser.add_argument(
        "--exact-measures",
        type=str,
        default=None,
        help="Exact measures accuracy as float or fraction (e.g. 42/48)",
    )
    parser.add_argument(
        "--slur-both-notes-f1",
        type=float,
        default=None,
        help="Dual-notehead slur verification F1 (both start and stop noteheads verified)",
    )
    parser.add_argument(
        "--probev36",
        type=str,
        default=None,
        help="probev36 acceptance score as fraction (e.g. 36/36) or ratio (e.g. 0.95)",
    )
    parser.add_argument(
        "--ort-max-abs-diff",
        type=float,
        default=None,
        help="PyTorch vs ONNX Runtime max abs diff",
    )
    parser.add_argument(
        "--int8-miou-delta",
        type=float,
        default=None,
        help="INT8 vs FP32 mIoU delta",
    )
    parser.add_argument(
        "--latency-ms",
        type=float,
        default=None,
        help="Inference / Go E2E latency in ms/page",
    )
    parser.add_argument(
        "--weights-sha256",
        type=str,
        default=None,
        help="SHA-256 hash of evaluated ONNX weights (provenance)",
    )
    parser.add_argument(
        "--reference-sha256",
        type=str,
        default=None,
        help="SHA-256 hash of reference MusicXML or benchmark manifest (provenance)",
    )
    parser.add_argument(
        "--go-builder-version",
        type=str,
        default=None,
        help="Go builder commit/version string e.g. omr-engine@<sha> (provenance)",
    )
    parser.add_argument(
        "--tiling-params",
        type=str,
        default=None,
        help="Tiling & blending parameters e.g. 'tile=768,overlap=128,blend=hann' (provenance)",
    )
    parser.add_argument(
        "--closed-tickets",
        type=str,
        default=None,
        help="Comma-separated list of closed tickets (e.g. T-yo,T-slur)",
    )
    return parser.parse_args(argv)


def _open_in_pane(html_path: Path, title: str = "dieza-unet Monitoring Report") -> None:
    uri = html_path.resolve().as_uri()
    try:
        subprocess.run(
            ["runpane", "panels", "open", "--url", uri, "--title", title, "--source", "agent", "--yes", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    registry_write_path = args.registry if args.registry is not None else DEFAULT_REGISTRY_DIR

    if args.push_telemetry:
        push_res = sync_telemetry_to_remote(
            args.runs_dir,
            args.push_telemetry,
            run_ids=args.sync_run_id,
        )
        print(
            f"[telemetry-push] {push_res['local']} -> {push_res['remote']} | "
            f"runs={len(push_res['runs'])} synced={push_res['files_synced']} skipped={push_res['files_skipped']}",
            flush=True,
        )
        if (
            args.no_html
            and args.out is None
            and args.json_summary is None
            and not args.check_watchdog
            and not args.record_go_eval
            and args.record_run is None
            and args.eval_onnx_baseline is None
            and not args.backtest
            and not args.pull_telemetry
        ):
            return 0

    if args.pull_telemetry:
        pull_res = sync_telemetry_from_remote(
            args.pull_telemetry,
            args.runs_dir,
            run_ids=args.sync_run_id,
        )
        print(
            f"[telemetry-pull] {pull_res['remote']} -> {pull_res['local']} | "
            f"runs={len(pull_res['runs'])} synced={pull_res['files_synced']} skipped={pull_res['files_skipped']}",
            flush=True,
        )
        if (
            args.no_html
            and args.out is None
            and args.json_summary is None
            and not args.check_watchdog
            and not args.record_go_eval
            and args.record_run is None
            and args.eval_onnx_baseline is None
            and not args.backtest
        ):
            return 0

    if args.record_run is not None:
        reg_file, reg_entry = record_training_run_to_registry(
            args.record_run,
            registry_write_path,
            run_id=args.run_id.strip() if args.run_id and args.run_id.strip() else None,
            change_tag=args.change_tag,
            change_category=args.change_category,
            notes=args.notes,
        )
        core5 = (reg_entry.get("anchor") or {}).get("miou_v6_core5")
        core5_s = f"{float(core5):.4f}" if isinstance(core5, (int, float)) else "-"
        print(
            f"[record-run] {reg_entry['run_id']} ({reg_entry['phase']}, "
            f"{reg_entry['epochs_completed']}/{reg_entry['epochs_planned']} ep, "
            f"v6_core5={core5_s}, curve_pts={len(reg_entry.get('epoch_curve') or ())}) -> {reg_file}",
            flush=True,
        )
        if (
            args.no_html
            and args.out is None
            and args.json_summary is None
            and not args.check_watchdog
            and not args.record_go_eval
            and args.eval_onnx_baseline is None
            and not args.backtest
        ):
            return 0

    watchdog_results: list[dict[str, Any]] | None = None
    watchdog_exit_code = 0
    if args.check_watchdog:
        wd_run_dirs = list(args.run) if args.run else discover_run_dirs(args.runs_dir)
        watchdog_results = [
            check_run_watchdog(
                d,
                train_stall_sec=args.train_stall_sec,
                validate_stall_sec=args.validate_stall_sec,
                sync_stale_sec=args.sync_stale_sec,
            )
            for d in wd_run_dirs
        ]
        print(format_watchdog_table(watchdog_results), flush=True)
        if args.watchdog_fail_on_alert and any(bool(w.get("is_alert")) for w in watchdog_results):
            watchdog_exit_code = 2
        if (
            args.no_html
            and args.out is None
            and args.json_summary is None
            and not args.record_go_eval
            and args.eval_onnx_baseline is None
            and not args.backtest
        ):
            return watchdog_exit_code

    if args.record_go_eval:
        if not args.run_id or not args.run_id.strip():
            raise ValueError("--run-id is required with --record-go-eval")
        p36_pass: int | None = None
        p36_total: int | None = None
        p36_ratio: float | None = None
        if args.probev36 is not None:
            p36_ratio, p36_pass, p36_total = parse_score_or_fraction(args.probev36)
        tickets = (
            [t.strip() for t in args.closed_tickets.split(",") if t.strip()]
            if args.closed_tickets
            else ()
        )
        go_entry = record_go_eval_to_registry(
            registry_write_path,
            run_id=args.run_id.strip(),
            sosna_score=args.sosna_score,
            sosna_p1_p3=args.sosna_p1_p3,
            sosna_rhythm=args.sosna_rhythm,
            sosna_p4_offset=args.sosna_p4_offset,
            exact_measures=args.exact_measures,
            slur_both_notes_f1=args.slur_both_notes_f1,
            probev36_pass=p36_pass,
            probev36_total=p36_total,
            probev36_ratio=p36_ratio,
            ort_max_abs_diff=args.ort_max_abs_diff,
            int8_miou_delta=args.int8_miou_delta,
            latency_ms=args.latency_ms,
            weights_sha256=args.weights_sha256,
            reference_sha256=args.reference_sha256,
            go_builder_version=args.go_builder_version,
            tiling_params=args.tiling_params,
            closed_tickets=tickets,
            phase=args.go_phase,
            change_tag=args.change_tag,
            notes=args.notes,
        )
        brief = _format_go_eval_inline(go_entry) or "recorded"
        phase_part = f" ({go_entry['phase']})" if go_entry.get("phase") else ""
        print(f"[go-eval] {go_entry['run_id']}{phase_part}: {brief} -> {registry_write_path}", flush=True)
        if args.out is None and args.no_html and args.json_summary is None and not args.backtest:
            return watchdog_exit_code

    if args.eval_onnx_baseline is not None:
        if args.val_dir is None:
            raise ValueError("--val-dir is required with --eval-onnx-baseline")
        base_out = (
            args.baseline_out_dir
            if args.baseline_out_dir is not None
            else (args.runs_dir / f"baseline_{args.eval_onnx_baseline.stem}")
        )
        res = evaluate_onnx_baseline_on_val(
            onnx_path=args.eval_onnx_baseline,
            val_dir=args.val_dir,
            out_dir=base_out,
            registry_path=registry_write_path,
            phase_label=args.baseline_phase,
            activation=args.activation,
            tile_size=args.tile_size,
            overlap=args.overlap,
            blend=args.blend,
            max_pages=args.max_pages,
            change_tag=args.change_tag or "baseline-onnx",
            notes=args.notes,
        )
        reg = res["registry_entry"]
        print(
            f"[baseline] {reg['run_id']} ({reg['phase']}): "
            f"v6_core5={reg['anchor']['miou_v6_core5']:.4f} "
            f"v6_all23={reg['anchor']['miou_v6_all23']:.4f} "
            f"miou_rare={reg['miou_rare']:.4f} "
            f"latency={reg['latency_ms']:.1f}ms/page ({reg['pages_evaluated']} pages) -> {registry_write_path}",
            flush=True,
        )
        if args.out is None and args.no_html and args.json_summary is None and not args.backtest:
            return watchdog_exit_code

    trajectories = load_expected_trajectories(args.trajectories)
    run_dirs = list(args.run) if args.run else discover_run_dirs(args.runs_dir)
    bundles = [
        load_run_bundle(
            d,
            train_stall_sec=args.train_stall_sec,
            validate_stall_sec=args.validate_stall_sec,
            sync_stale_sec=args.sync_stale_sec,
        )
        for d in run_dirs
    ]
    registry_entries = _load_combined_registry(args.registry, args.runs_dir)

    rare_override = (
        [c.strip() for c in args.recompute_rare_classes.split(",") if c.strip()]
        if args.recompute_rare_classes
        else None
    )
    bt_horizons = (
        parse_backtest_horizons(args.backtest_horizons)
        if args.backtest
        else (0.25, 0.40, 0.60)
    )

    report = analyze_runs(
        bundles,
        trajectories,
        registry_entries=registry_entries,
        rare_classes_override=rare_override,
        text_weight=args.text_weight,
        run_backtest=args.backtest,
        backtest_horizons=bt_horizons,
    )
    if watchdog_results is not None:
        report["watchdog"] = watchdog_results

    print(format_console_summary(report), flush=True)

    if args.json_summary is not None:
        args.json_summary.parent.mkdir(parents=True, exist_ok=True)
        args.json_summary.write_text(
            json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if not args.no_html:
        out_html = args.out if args.out is not None else (args.runs_dir / "report.html")
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_html_report(report), encoding="utf-8")
        print(f"[report] Wrote interactive HTML report: {out_html}", flush=True)
        if args.open_in_pane:
            _open_in_pane(out_html)

    return watchdog_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
