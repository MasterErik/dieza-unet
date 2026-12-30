#!/usr/bin/env python3
"""Analytical monitoring report, trajectory forecasting, and ONNX baseline evaluator (Stage M2).

Usage examples:
    # 1. Generate interactive report.html + console traffic-light summary across runs/
    python scripts/monitor_report.py --runs-dir runs --out runs/report.html

    # 2. Retrospectively recompute rare mIoU on a custom subset of classes directly from raw_stats
    python scripts/monitor_report.py --runs-dir runs --recompute-rare-classes Sharp,Flat,Natural,Dot,Flag

    # 3. Record frozen val baseline for dieza-unet-v6.onnx (or any v7 ONNX) into runs/registry.jsonl
    python scripts/monitor_report.py \\
        --eval-onnx-baseline models/dieza-unet-v6.onnx \\
        --val-dir data/shards/val \\
        --baseline-out-dir runs/baseline_v6 \\
        --registry runs/registry.jsonl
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
from dieza_unet_v7.training.forecast import (
    DEFAULT_TRAJECTORIES_PATH,
    append_registry_entry,
    compute_error_reduction,
    compute_readiness_radar,
    evaluate_run_forecast,
    extract_metric_value,
    fit_scaling_law_nd,
    load_expected_trajectories,
    load_registry,
    metric_to_logit,
    recompute_epoch_metrics,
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
    compute_dataset_fingerprint,
    get_git_metadata,
)

# ---------------------------------------------------------------------------
# Run Discovery & Loading
# ---------------------------------------------------------------------------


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
    marker_files = ("epochs.jsonl", "history.jsonl", "run_manifest.json")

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


def load_run_bundle(run_dir: Path) -> dict[str, Any]:
    """Load manifest, epochs (canonical or history.jsonl fallback), and steps for one run."""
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

    created = manifest.get("created_at_utc")
    if not created:
        try:
            created = datetime.fromtimestamp(run_dir.stat().st_mtime, tz=UTC).isoformat()
        except OSError:
            created = ""

    return {
        "run_dir": str(run_dir),
        "run_id": str(manifest.get("run_id") or run_dir.name),
        "created_at_utc": str(created),
        "manifest": manifest,
        "epochs": epochs,
        "steps": steps,
        "source_kind": source_kind,
    }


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
        "oracle_cer": _pick("oracle_cer"),
        "oracle_wer": _pick("oracle_wer"),
        "pred_box_cer": extract_metric_value(latest, "phase_metrics.pred_box_cer"),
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


def analyze_runs(
    run_bundles: Sequence[Mapping[str, Any]],
    trajectories: Mapping[str, Any],
    *,
    registry_entries: Sequence[Mapping[str, Any]] = (),
    rare_classes_override: Sequence[str] | None = None,
    text_weight: float = 0.4,
) -> dict[str, Any]:
    """Run full micro + macro monitoring analysis across discovered runs and registry milestones."""
    thresholds = trajectories.get("thresholds") if isinstance(trajectories.get("thresholds"), Mapping) else {}
    e_floor_default = float(thresholds.get("e_floor_default", 0.05))
    sorted_bundles = sorted(run_bundles, key=lambda b: (str(b.get("created_at_utc", "")), str(b.get("run_id", ""))))

    analyzed_runs: list[dict[str, Any]] = []
    for bundle in sorted_bundles:
        manifest = dict(bundle.get("manifest") or {})
        epochs = list(bundle.get("epochs") or [])
        steps = list(bundle.get("steps") or [])
        run_id = str(bundle.get("run_id") or "unnamed")
        phase_raw = str(manifest.get("phase") or "unknown")
        resolved_phase, phase_cfg = resolve_phase_config(phase_raw, trajectories)

        latest_metrics = _extract_latest_metrics_summary(
            epochs,
            rare_classes_override=rare_classes_override,
            text_weight=text_weight,
        )

        is_baseline = str(manifest.get("change_category") or "").lower() == "baseline" or phase_raw.lower() == "v6"
        forecast: dict[str, Any] | None = None
        if epochs and phase_cfg is not None and not is_baseline:
            forecast = evaluate_run_forecast(
                epochs,
                phase_cfg,
                thresholds=thresholds,
                is_transfer=(str(manifest.get("init_mode", "")) == "init_from"),
                include_curves=True,
                rare_classes_override=rare_classes_override,
            )

        # Build compact per-epoch series for interactive Plotly charts
        ep_nums = [int(r.get("epoch", i)) + 1 for i, r in enumerate(epochs)]
        train_loss_series = [extract_metric_value(r, "train_loss") for r in epochs]
        val_loss_series = [extract_metric_value(r, "val_loss") for r in epochs]
        v6_core5_series = []
        rare_series = []
        raw_score_series = []
        ema_gap_series = []
        canary_ent_series = []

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
                "created_at_utc": bundle.get("created_at_utc"),
                "phase": resolved_phase or phase_raw,
                "phase_raw": phase_raw,
                "is_baseline": is_baseline,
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
                "total_epochs": int((phase_cfg or {}).get("total_epochs", len(epochs) or 1)),
                "planned_err": (phase_cfg or {}).get("error_reduction_plan"),
                "e_floor": float((phase_cfg or {}).get("e_floor", e_floor_default)),
                "latest": latest_metrics,
                "forecast": forecast,
                "series": {
                    "epochs": ep_nums,
                    "train_loss": train_loss_series,
                    "val_loss": val_loss_series,
                    "miou_v6_core5": v6_core5_series,
                    "miou_rare": rare_series,
                    "raw_score": raw_score_series,
                    "ema_vs_raw_gap": ema_gap_series,
                    "canary_entropy": canary_ent_series,
                },
                "step_series": step_series,
            }
        )

    # Merge external registry milestones not already represented by a loaded run_id
    loaded_ids = {r["run_id"] for r in analyzed_runs}
    macro_nodes: list[dict[str, Any]] = []

    for reg in registry_entries:
        rid = str(reg.get("run_id") or "")
        if rid and rid in loaded_ids:
            # Attach optional external metrics (like sosna_score / latency_ms) onto the matching analyzed run
            for ar in analyzed_runs:
                if ar["run_id"] == rid:
                    for extra_k in ("sosna_score", "latency_ms", "ort_max_abs_diff", "int8_miou_delta"):
                        if reg.get(extra_k) is not None:
                            ar["latest"][extra_k] = reg[extra_k]
            continue
        anchor = reg.get("anchor") if isinstance(reg.get("anchor"), Mapping) else {}
        macro_nodes.append(
            {
                "run_id": rid or f"registry_{len(macro_nodes) + 1}",
                "created_at_utc": str(reg.get("recorded_at_utc") or ""),
                "phase": str(reg.get("phase") or "baseline"),
                "change_tag": reg.get("change_tag") or reg.get("label") or "registry",
                "change_category": reg.get("change_category") or "baseline",
                "metric_schema_version": reg.get("metric_schema_version", 1),
                "miou_v6_core5": anchor.get("miou_v6_core5") if anchor else reg.get("miou_v6_core5"),
                "miou_v6_all23": anchor.get("miou_v6_all23") if anchor else reg.get("miou_v6_all23"),
                "miou_rare": reg.get("miou_rare"),
                "score": reg.get("score"),
                "planned_err": None,
                "e_floor": e_floor_default,
                "status": "BASELINE",
                "source": "registry",
                "extra_metrics": dict(reg),
            }
        )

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
                "status": "BASELINE" if ar["is_baseline"] else (fc["status"] if fc else "NO_PHASE"),
                "source": "run",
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

    # Scaling law E(N, D) across runs with both num_params and num_train_samples
    scaling_obs: list[dict[str, float]] = []
    for ar in analyzed_runs:
        n_p = ar.get("num_params")
        d_s = ar.get("num_train_samples")
        m_v = ar["latest"].get("miou_v6_core5")
        if m_v is None:
            m_v = ar["latest"].get("miou_rare")
        if n_p and d_s and m_v is not None:
            scaling_obs.append({"n_params": float(n_p), "n_samples": float(d_s), "metric": float(m_v)})
    scaling_law = fit_scaling_law_nd(scaling_obs)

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
    if non_base_runs:
        target_ar = non_base_runs[-1]
        radar_run_id = target_ar["run_id"]
        radar_source_metrics = dict(target_ar["latest"])
    elif macro_nodes:
        radar_run_id = macro_nodes[-1]["run_id"]
        radar_source_metrics = dict(macro_nodes[-1].get("extra_metrics") or {})

    readiness_radar = compute_readiness_radar(radar_source_metrics, radar_cfg)
    readiness_radar["run_id"] = radar_run_id

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "recomputed_rare_classes": list(rare_classes_override) if rare_classes_override is not None else None,
        "text_weight": float(text_weight),
        "runs": analyzed_runs,
        "macro_timeline": macro_nodes,
        "scaling_law": scaling_law,
        "scaling_points_count": len(scaling_obs),
        "readiness_radar": readiness_radar,
    }


# ---------------------------------------------------------------------------
# Console Traffic-Light Formatter
# ---------------------------------------------------------------------------


def format_console_summary(report: Mapping[str, Any]) -> str:
    """Format a compact ASCII/UTF-8 console table with traffic-light verdicts."""
    runs = report.get("runs") or []
    lines: list[str] = []
    lines.append("=" * 108)
    lines.append("dieza-unet-v7+ Monitoring & Trajectory Forecast Summary")
    if report.get("recomputed_rare_classes"):
        lines.append(f"Retrospective recompute rare_classes: {', '.join(report['recomputed_rare_classes'])}")
    lines.append("=" * 108)

    if not runs:
        lines.append("No runs found.")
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
            status_s = "BASELINE" if r.get("is_baseline") else "NO_PHASE"

        err_v = r.get("error_reduction_fact")
        err_s = f"{err_v * 100:+5.1f}%" if err_v is not None else "-"
        lines.append(
            f"{str(r['run_id'])[:24]:<24} {str(r['phase'])[:7]:<7} {ep_str:<7} {m_name:<13} "
            f"{fact_s:>7} {plan_s:>7} {pred_s:>13} {z_s:>6} {p_s:>7} {err_s:>6} {status_s:<19}"
        )
        if fc and fc.get("reasons"):
            lines.append(f"    -> {'; '.join(fc['reasons'])}")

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

    sc = report.get("scaling_law")
    if sc is not None:
        lines.append(
            f"Scaling Law E(N,D) [{sc['n_points']} runs]: E_inf={sc['e_inf']:.4f}, "
            f"alpha_N={sc['alpha_n']:.2f}, alpha_D={sc['alpha_d']:.2f}, "
            f"bottleneck={sc['bottleneck']} (dE/dlnN={sc['d_error_d_ln_n']:+.4f}, dE/dlnD={sc['d_error_d_ln_d']:+.4f})"
        )
    lines.append("=" * 108)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standalone Interactive HTML Report Generator (Plotly.js + Static Fallback)
# ---------------------------------------------------------------------------

_STATUS_BADGE_STYLE: dict[str, tuple[str, str]] = {
    "GREEN": ("#dcfce7", "#166534"),
    "BLUE_CHECK_LEAK": ("#dbeafe", "#1e40af"),
    "YELLOW_PLATEAU": ("#fef9c3", "#854d0e"),
    "YELLOW_DOMAIN_DRIFT": ("#ffedd5", "#9a3412"),
    "RED_UNDERPERFORM": ("#fee2e2", "#991b1b"),
    "RED_DIVERGENCE": ("#fecaca", "#7f1d1d"),
    "BASELINE": ("#e2e8f0", "#334155"),
    "NO_PHASE": ("#f1f5f9", "#475569"),
}


def _status_badge_html(status: str) -> str:
    bg, fg = _STATUS_BADGE_STYLE.get(status, ("#f1f5f9", "#334155"))
    return (
        f'<span class="badge" style="background:{bg};color:{fg};">'
        f"{html.escape(status)}</span>"
    )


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
    scaling = report.get("scaling_law")
    generated_at = html.escape(str(report.get("generated_at_utc") or ""))

    # Summary table rows
    summary_rows_html: list[str] = []
    for r in runs:
        fc = r.get("forecast")
        lat = r.get("latest") or {}
        status = "BASELINE" if r.get("is_baseline") else (fc["status"] if fc else "NO_PHASE")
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
        reasons_txt = html.escape("; ".join(fc.get("reasons", []))) if fc else html.escape(str(r.get("notes") or "—"))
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

    if scaling is not None:
        scaling_html = (
            "<div class='card'>"
            "<h3>Закон масштабирования E(N, D)</h3>"
            f"<p>Подогнан по <strong>{scaling['n_points']}</strong> прогонам (RMSE={scaling['rmse']:.4f}): "
            f"<code>E_inf={scaling['e_inf']:.4f}</code>, "
            f"<code>alpha_N={scaling['alpha_n']:.3f}</code>, "
            f"<code>alpha_D={scaling['alpha_d']:.3f}</code></p>"
            f"<p>Чувствительность на фронте (N={scaling['frontier_n']:.0f}, D={scaling['frontier_d']:.0f}): "
            f"<code>∂E/∂ln N = {scaling['d_error_d_ln_n']:+.4f}</code> vs "
            f"<code>∂E/∂ln D = {scaling['d_error_d_ln_d']:+.4f}</code> → "
            f"<strong>Рекомендация: {html.escape(str(scaling['bottleneck']))}</strong></p>"
            "</div>"
        )
    else:
        n_sc = int(report.get("scaling_points_count", 0))
        scaling_html = (
            "<div class='card'>"
            "<h3>Закон масштабирования E(N, D)</h3>"
            f"<p class='muted'>Недостаточно разнообразных прогонов для фита E(N, D): "
            f"собрано {n_sc} точек (нужно ≥ 4 с разными N и D).</p>"
            "</div>"
        )

    # Per-run sections (charts + static per-class / per-stratum tables)
    run_sections_html: list[str] = []
    for idx, r in enumerate(runs):
        lat = r.get("latest") or {}
        fc = r.get("forecast")
        status = "BASELINE" if r.get("is_baseline") else (fc["status"] if fc else "NO_PHASE")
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

        run_sections_html.append(
            f"<section class='card run-card' id='run-{idx}'>"
            f"<div class='run-head'><h3>{rid_esc} <span class='muted'>({html.escape(str(r['phase']))})</span></h3>"
            f"{_status_badge_html(status)}</div>"
            f"<p class='muted'>experiment={html.escape(str(r.get('experiment') or ''))} | "
            f"git={html.escape(str(r.get('git_sha') or 'n/a'))} | "
            f"init={html.escape(str(r.get('init_mode') or 'n/a'))} | "
            f"parent={html.escape(str(r.get('parent_run_id') or 'none'))} | "
            f"v6_core5={_fmt_opt(lat.get('miou_v6_core5'))} | "
            f"v6_all23={_fmt_opt(lat.get('miou_v6_all23'))} | "
            f"overlap_f1={_fmt_opt(lat.get('overlap_pixel_f1'))} | "
            f"ema_gap={_fmt_opt(lat.get('ema_vs_raw_gap'), signed=True)}</p>"
            f"{charts_grid}"
            f"{stratum_html}"
            f"{per_cls_html}"
            "</section>"
        )

    # Escape </script> safely inside embedded JSON payload
    payload_json = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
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
            <th class="num">ERR факт</th><th class="num">ERR план</th><th class="num">Δlogit</th><th>Статус</th>
          </tr>
        </thead>
        <tbody>{"".join(macro_rows_html)}</tbody>
      </table>
    </div>
  </section>

  {scaling_html}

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
        help="Path to runs/registry.jsonl (defaults to <runs-dir>/registry.jsonl)",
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
    parser.add_argument("--change-tag", type=str, default="baseline-onnx")
    parser.add_argument("--notes", type=str, default=None)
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
    registry_path = args.registry if args.registry is not None else (args.runs_dir / "registry.jsonl")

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
            registry_path=registry_path,
            phase_label=args.baseline_phase,
            activation=args.activation,
            tile_size=args.tile_size,
            overlap=args.overlap,
            blend=args.blend,
            max_pages=args.max_pages,
            change_tag=args.change_tag,
            notes=args.notes,
        )
        reg = res["registry_entry"]
        print(
            f"[baseline] {reg['run_id']} ({reg['phase']}): "
            f"v6_core5={reg['anchor']['miou_v6_core5']:.4f} "
            f"v6_all23={reg['anchor']['miou_v6_all23']:.4f} "
            f"miou_rare={reg['miou_rare']:.4f} "
            f"latency={reg['latency_ms']:.1f}ms/page ({reg['pages_evaluated']} pages) -> {registry_path}",
            flush=True,
        )
        if args.out is None and args.no_html:
            return 0

    trajectories = load_expected_trajectories(args.trajectories)
    run_dirs = list(args.run) if args.run else discover_run_dirs(args.runs_dir)
    bundles = [load_run_bundle(d) for d in run_dirs]
    registry_entries = load_registry(registry_path)

    rare_override = (
        [c.strip() for c in args.recompute_rare_classes.split(",") if c.strip()]
        if args.recompute_rare_classes
        else None
    )

    report = analyze_runs(
        bundles,
        trajectories,
        registry_entries=registry_entries,
        rare_classes_override=rare_override,
        text_weight=args.text_weight,
    )

    print(format_console_summary(report), flush=True)

    if args.json_summary is not None:
        args.json_summary.parent.mkdir(parents=True, exist_ok=True)
        args.json_summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.no_html:
        out_html = args.out if args.out is not None else (args.runs_dir / "report.html")
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_html_report(report), encoding="utf-8")
        print(f"[report] Wrote interactive HTML report: {out_html}", flush=True)
        if args.open_in_pane:
            _open_in_pane(out_html)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
