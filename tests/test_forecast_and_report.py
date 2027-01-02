"""Tests for Stage M2 monitoring: trajectory forecasting, macro models, per-stratum breakdown, and monitor_report CLI."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from dieza_unet_v7.constants import V6_CLASSES
from dieza_unet_v7.training import (
    DEFAULT_TRAJECTORIES_PATH,
    DiezaTrainer,
    append_registry_entry,
    apply_transfer_dip,
    compute_error_reduction,
    compute_readiness_radar,
    eval_inverse_power,
    eval_mmf,
    eval_power_law_loss,
    eval_prior_curve,
    eval_weibull,
    evaluate_run_forecast,
    fit_forecast_ensemble,
    fit_power_law_loss,
    fit_scaling_law_nd,
    gate_reach_probability,
    load_expected_trajectories,
    load_registry,
    logit_to_metric,
    metric_to_logit,
    project_error_reduction_budget,
    recompute_epoch_metrics,
    resolve_phase_config,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_monitor_report_module():
    script_path = _REPO_ROOT / "scripts" / "monitor_report.py"
    spec = importlib.util.spec_from_file_location("monitor_report_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["monitor_report_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Micro curve families & prior config
# ---------------------------------------------------------------------------


def test_expected_trajectories_yaml_loads_and_resolves_phases() -> None:
    traj = load_expected_trajectories(DEFAULT_TRAJECTORIES_PATH)
    assert traj["schema_version"] == 1
    assert "phases" in traj
    assert "readiness_radar" in traj

    for raw_phase, expected_key in (
        ("v7.0", "v7.0"),
        ("v7_0", "v7.0"),
        ("phase_1", "v7.0"),
        ("v7.5", "v7.5"),
        ("v7.5a", "v7.5a"),
        ("v7.5b", "v7.5b"),
        ("v7.8", "v7.8"),
        ("v8.0", "v8.0"),
    ):
        key, cfg = resolve_phase_config(raw_phase, traj)
        assert key == expected_key
        assert cfg is not None
        y = eval_prior_curve(np.arange(1, 21), cfg["prior_curve"])
        assert y.shape == (20,)
        assert np.all(np.isfinite(y))
        assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_micro_curve_mathematical_properties() -> None:
    t = np.array([0.0, 1.0, 5.0, 10.0, 40.0])

    # Power-law loss decreases monotonically toward l_inf
    loss = eval_power_law_loss(t, l_inf=0.12, a=0.80, t0=1.0, alpha=0.55)
    assert np.all(np.diff(loss) < 0.0)
    assert float(loss[-1]) > 0.12

    # All 3 quality curves start at m0 at t=0 and grow monotonically toward m_max
    for fn in (eval_inverse_power, eval_weibull, eval_mmf):
        y = fn(t, 0.25, 0.85, 10.0, 1.2)
        assert abs(float(y[0]) - 0.25) < 1e-6
        assert np.all(np.diff(y) > 0.0)
        assert float(y[-1]) < 0.85

    # Transfer dip peaks at t == tau_dip with exact amplitude dip
    base = np.full(5, 0.70)
    t_dip = np.array([0.0, 1.0, 2.5, 5.0, 15.0])
    dipped = apply_transfer_dip(base, t_dip, dip=0.04, tau_dip=2.5)
    assert abs(float(dipped[0]) - 0.70) < 1e-6
    assert abs(float(dipped[2]) - 0.66) < 1e-6
    assert float(dipped[2]) < float(dipped[1]) and float(dipped[2]) < float(dipped[3])


def test_fit_power_law_loss_recovers_curve() -> None:
    epochs = np.arange(1, 21, dtype=np.float64)
    true_losses = eval_power_law_loss(epochs, l_inf=0.10, a=0.90, t0=1.5, alpha=0.55)
    fit = fit_power_law_loss(epochs, true_losses, total_epochs=40)
    assert fit is not None
    assert fit["rmse"] < 1e-3
    assert len(fit["curve"]) == 40
    assert fit["curve"][-1] < float(true_losses[-1])


# ---------------------------------------------------------------------------
# 2. MAP Ensemble & Health Traffic-Light Statuses
# ---------------------------------------------------------------------------


def test_map_ensemble_warmup_and_adaptive_extrapolation() -> None:
    traj = load_expected_trajectories()
    _, v70 = resolve_phase_config("v7.0", traj)
    assert v70 is not None
    # Synthetic runs below follow this curve; the calibrated one in the YAML is checked separately (U-35)
    v70 = {**v70, "prior_curve": {
        "family": "weibull", "m0": 0.25, "m_max": 0.85, "m_max_prior_std": 0.06, "tau": 10.0, "gamma": 1.15,
    }}

    # Warmup stage (<= 6 epochs for warmup_epochs=3)
    ep_warm = np.arange(1, 5, dtype=np.float64)
    vals_warm = eval_weibull(ep_warm, 0.25, 0.85, 10.0, 1.15)
    res_warm = fit_forecast_ensemble(ep_warm, vals_warm, total_epochs=40, phase_cfg=v70)
    assert res_warm["stage"] == "warmup"
    assert res_warm["models"] == {}

    # Adaptive stage: generate noisy observations from true asymptote 0.83 up to epoch 16
    rng = np.random.default_rng(7)
    ep_obs = np.arange(1, 17, dtype=np.float64)
    true_curve = eval_weibull(np.arange(1, 41, dtype=np.float64), 0.24, 0.83, 9.5, 1.15)
    noisy_obs = np.clip(true_curve[:16] + rng.normal(0.0, 0.004, size=16), 0.0, 1.0)

    res_adapt = fit_forecast_ensemble(ep_obs, noisy_obs, total_epochs=40, phase_cfg=v70)
    assert res_adapt["stage"] == "adaptive"
    assert set(res_adapt["model_weights"].keys()) == {"inverse_power", "weibull", "mmf"}
    assert abs(sum(res_adapt["model_weights"].values()) - 1.0) < 1e-3
    assert abs(res_adapt["pred_final"] - float(true_curve[-1])) < 0.04
    assert res_adapt["pred_final_std"] > 0.003

    p_gate = gate_reach_probability(res_adapt["pred_final"], res_adapt["pred_final_std"], 0.78)
    assert p_gate > 0.65


def _make_epoch_records(
    values: list[float],
    *,
    train_losses: list[float] | None = None,
    val_losses: list[float] | None = None,
    gpu_hours_step: float = 0.5,
    canary_entropies: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, v in enumerate(values):
        tl = train_losses[idx] if train_losses is not None else max(0.05, 1.0 / (idx + 2))
        vl = val_losses[idx] if val_losses is not None else tl + 0.03
        canary = (
            {"mean_entropy": canary_entropies[idx + 1]}
            if canary_entropies and (idx + 1) in canary_entropies
            else None
        )
        recs.append(
            {
                "epoch": idx,
                "gpu_hours_cum": round((idx + 1) * gpu_hours_step, 4),
                "train": {"loss": tl},
                "val": {"loss": vl, "score": v},
                "anchor": {"miou_v6_core5": v, "miou_v6_all23": min(0.99, v + 0.05)},
                "phase_metrics": {"miou_rare": v},
                "canary": canary,
            }
        )
    return recs


def test_health_traffic_light_all_statuses() -> None:
    traj = load_expected_trajectories()
    _, v70 = resolve_phase_config("v7.0", traj)
    assert v70 is not None
    thr = traj["thresholds"]

    # GREEN: follows prior closely
    ep15 = np.arange(1, 16, dtype=np.float64)
    plan15 = eval_prior_curve(ep15, v70["prior_curve"]).tolist()
    fc_green = evaluate_run_forecast(_make_epoch_records(plan15), v70, thresholds=thr)
    assert fc_green is not None and fc_green["status"] == "GREEN"

    # BLUE_CHECK_LEAK: far above prior (+3.5 sigma) for >= 3 consecutive epochs
    leak_vals = [min(0.99, v + 0.22) for v in plan15[:8]]
    fc_leak = evaluate_run_forecast(_make_epoch_records(leak_vals), v70, thresholds=thr)
    assert fc_leak is not None and fc_leak["status"] == "BLUE_CHECK_LEAK"

    # RED_UNDERPERFORM: persistently below prior
    bad_vals = [max(0.05, v - 0.25) for v in plan15]
    fc_red = evaluate_run_forecast(_make_epoch_records(bad_vals), v70, thresholds=thr)
    assert fc_red is not None and fc_red["status"] == "RED_UNDERPERFORM"

    # WARMUP: during warmup epochs (<= t_warm=6 for v7.0), non-divergent status is WARMUP
    fc_warm = evaluate_run_forecast(_make_epoch_records(plan15[:4]), v70, thresholds=thr)
    assert fc_warm is not None
    assert fc_warm["is_warmup"] is True
    assert fc_warm["status"] == "WARMUP"

    # YELLOW_DIAGNOSTIC: finite val_loss spikes > 25% over last 2 epochs (post-warmup, Point #7)
    vl_spike = [0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.45, 0.65]
    fc_diag = evaluate_run_forecast(
        _make_epoch_records(plan15[:8], val_losses=vl_spike),
        v70,
        thresholds=thr,
    )
    assert fc_diag is not None
    assert fc_diag["status"] == "YELLOW_DIAGNOSTIC"
    assert any("val_loss spiked" in w for w in fc_diag["diagnostic_warnings"])

    # RED_DIVERGENCE: hard NaN/Inf loss triggers crash-level divergence
    vl_nan = [0.60, 0.50, 0.42, 0.40, 0.45, float("nan")]
    fc_div = evaluate_run_forecast(
        _make_epoch_records(plan15[:6], val_losses=vl_nan),
        v70,
        thresholds=thr,
    )
    assert fc_div is not None and fc_div["status"] == "RED_DIVERGENCE"

    # YELLOW_PLATEAU: >50% progress (26/40 epochs), flat metric within prior band for 2 windows
    ep26 = np.arange(1, 27, dtype=np.float64)
    plat_vals = eval_prior_curve(ep26, v70["prior_curve"]).tolist()
    flat_level = plat_vals[16]
    for i in range(17, 26):
        plat_vals[i] = flat_level + 0.0001 * (i - 16)
    fc_plat = evaluate_run_forecast(_make_epoch_records(plat_vals), v70, thresholds=thr)
    assert fc_plat is not None and fc_plat["status"] == "YELLOW_PLATEAU"

    # YELLOW_DOMAIN_DRIFT: val_loss improves while canary entropy rises > 0.01 twice consecutively
    vl_down = [0.55 - 0.015 * i for i in range(15)]
    canary_up = {5: 0.05, 10: 0.08, 15: 0.12}
    fc_drift = evaluate_run_forecast(
        _make_epoch_records(plan15, val_losses=vl_down, canary_entropies=canary_up),
        v70,
        thresholds=thr,
    )
    assert fc_drift is not None
    assert fc_drift["domain_drift"] is True
    assert fc_drift["status"] == "YELLOW_DOMAIN_DRIFT"


# ---------------------------------------------------------------------------
# 3. Retrospective Recomputation & Macro Models
# ---------------------------------------------------------------------------


def test_retrospective_recompute_from_raw_stats() -> None:
    record = {
        "raw_stats": {
            "per_class": {
                "BG": {"tp": 900, "fp": 10, "fn": 10},
                "Sharp": {"tp": 80, "fp": 10, "fn": 10},   # IoU = 80/100 = 0.80
                "Flat": {"tp": 60, "fp": 20, "fn": 20},    # IoU = 60/100 = 0.60
                "Dot": {"tp": 90, "fp": 5, "fn": 5},       # IoU = 90/100 = 0.90
            },
            "v6_fold_per_class": {
                "Sharp": {"tp": 80, "fp": 10, "fn": 10},
                "Flat": {"tp": 60, "fp": 20, "fn": 20},
            },
            "overlap": {"tp": 50, "fp": 25, "fn": 25},     # F1 = 100/150 = 2/3
            "geom": {
                "ep_tp": 40,
                "ep_fp": 10,
                "ep_fn": 10,
                "pair_tp": 30,
                "pair_fp": 10,
                "pair_fn": 10,
                "offset_abs_sum_px": 90.0,
                "offset_count": 45,
                "stem_up_tp": 80,
                "stem_up_fp": 10,
                "stem_up_fn": 10,
                "stem_down_tp": 60,
                "stem_down_fp": 20,
                "stem_down_fn": 20,
            },
            "ocr": {"char_edits": 2, "total_chars": 100, "word_edits": 1, "total_words": 20},
        }
    }

    recomp = recompute_epoch_metrics(record, rare_classes=("Sharp", "Flat"), text_weight=0.4)
    assert abs(recomp["miou_rare"] - 0.70) < 1e-6
    assert abs(recomp["miou_v6_core5"] - 0.70) < 1e-6
    assert abs(recomp["overlap_pixel_f1"] - (2.0 / 3.0)) < 1e-6
    assert abs(recomp["geom_endpoint_f1"] - 0.80) < 1e-6
    assert abs(recomp["geom_pair_f1"] - 0.75) < 1e-6
    assert abs(recomp["geom_offset_mae_px"] - 2.0) < 1e-6
    assert abs(recomp["geom_stem_miou"] - 0.70) < 1e-6
    assert abs(recomp["oracle_cer"] - 0.02) < 1e-6
    # score = 0.6 * 0.70 + 0.4 * (1 - 0.02) = 0.42 + 0.392 = 0.812
    assert abs(recomp["score"] - 0.812) < 1e-6

    # Recompute with a different rare class list ("Sharp", "Dot") -> mean(0.80, 0.90) = 0.85
    recomp2 = recompute_epoch_metrics(record, rare_classes=("Sharp", "Dot"), text_weight=0.5)
    assert abs(recomp2["miou_rare"] - 0.85) < 1e-6
    assert abs(recomp2["score"] - (0.5 * 0.85 + 0.5 * 0.98)) < 1e-6


def test_macro_error_reduction_logit_scaling_and_radar() -> None:
    # Error-Reduction matches docs/MONITORING.md §4.2 worked example: 0.68 -> 0.761 with E_floor=0.05 -> r=0.30
    r = compute_error_reduction(0.68, 0.761, e_floor=0.05)
    assert r is not None and abs(r - 0.30) < 1e-6

    proj = project_error_reduction_budget(0.68, [0.30, 0.35], e_floor=0.05)
    assert len(proj) == 3
    assert abs(proj[1]["metric"] - 0.761) < 1e-5
    assert proj[2]["metric"] > proj[1]["metric"]

    # Logit roundtrip
    for m in (0.12, 0.50, 0.761, 0.985):
        assert abs(logit_to_metric(metric_to_logit(m)) - m) < 1e-9

    # Scaling Law E(N, D) recovers data-bottlenecked synthetic surface
    obs = []
    for n_p in (10_000_000, 20_000_000, 40_000_000):
        for d_s in (1_000, 4_000, 12_000):
            err = 0.05 + 0.02 * ((n_p / 10_000_000) ** -0.20) + 0.25 * ((d_s / 1_000) ** -0.45)
            obs.append({"n_params": n_p, "n_samples": d_s, "error": err})
    sc = fit_scaling_law_nd(obs)
    assert sc is not None
    assert sc["rmse"] < 1e-3
    assert sc["bottleneck"] == "scale_data"
    assert abs(sc["e_inf"] - 0.05) < 0.01

    # Readiness Radar clipping and weighting
    traj = load_expected_trajectories()
    radar = compute_readiness_radar(
        {
            "miou_v6_core5": 0.85,      # exact target -> s=1.0
            "miou_v7_extra8": 0.78,
            "overlap_pixel_f1": 0.78,   # exact target -> s=1.0
            "geom_pair_f1": 0.82,
            "geom_stem_miou": 0.82,     # exact target -> s=1.0
            "pred_box_cer": 0.02,       # 1 - 0.02 = 0.98 -> s=1.0
            "sosna_score": 0.92,        # exact target -> s=1.0
        },
        traj["readiness_radar"],
    )
    assert abs(radar["r_total"] - 1.0) < 1e-4
    assert abs(radar["measured_weight"] - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# 4. Per-Stratum PDMX & Periodic EMA-vs-Raw Gap in DiezaTrainer
# ---------------------------------------------------------------------------


class _TinySegModel(nn.Module):
    def __init__(self, num_classes: int = 24) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.omr_head = nn.Conv2d(8, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.omr_head(torch.relu(self.encoder(x)))}


def test_trainer_per_stratum_ema_gap_and_live_forecast(tmp_path: Path) -> None:
    torch.manual_seed(0)
    h = w = 16
    num_classes = 24

    def _make_batch(strata: list[str]) -> dict[str, Any]:
        b = len(strata)
        imgs = torch.rand(b, 1, h, w)
        masks = torch.zeros(b, h, w, dtype=torch.long)
        masks[:, 2:6, 2:6] = 9   # Sharp
        masks[:, 8:12, 8:12] = 10  # Flat
        return {"image": imgs, "mask": masks, "strata": strata}

    train_batches = [_make_batch(["choral", "keyboard"]), _make_batch(["complex", "other"])]
    val_batches = [_make_batch(["choral", "keyboard"]), _make_batch(["choral", "complex"])]

    cfg = {
        "experiment": "dieza_unet_v7_0_base",
        "phase": 1,
        "profile": "base",
        "model": {"num_classes": num_classes, "activation": "softmax"},
        "train": {"epochs": 2, "lr": 1e-2, "precision": "fp32", "ema_decay": 0.5},
        "loss": {"ce_weight": 1.0, "focal_tversky_weight": 0.0, "deep_supervision_weight": 0.0},
    }

    trainer = DiezaTrainer(
        model=_TinySegModel(num_classes),
        cfg=cfg,
        train_loader=train_batches,
        val_loader=val_batches,
        out_dir=tmp_path / "run_v70",
        device="cpu",
        enable_tensorboard=False,
        raw_val_every=1,
    )
    trainer.fit(epochs=2)
    trainer.close()

    # Model should remain usable and restore training mode properly after raw validation
    epochs_lines = (tmp_path / "run_v70" / "epochs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(epochs_lines) == 2
    rec = json.loads(epochs_lines[-1])

    # Per-stratum breakdown present in phase_metrics & raw_stats
    strata_miou = rec["phase_metrics"]["per_stratum_miou_rare"]
    assert set(strata_miou.keys()) == {"choral", "complex", "keyboard"}
    assert rec["phase_metrics"]["per_stratum_counts"] == {"choral": 2, "complex": 1, "keyboard": 1}
    assert set(rec["raw_stats"]["per_stratum"].keys()) == {"choral", "complex", "keyboard"}

    # Periodic ema_vs_raw_gap logged
    assert rec["val"]["raw_score"] is not None
    assert rec["val"]["ema_vs_raw_gap"] is not None
    assert abs(rec["val"]["ema_vs_raw_gap"] - (rec["val"]["score"] - rec["val"]["raw_score"])) < 1e-5

    # Live online forecast attached automatically from default expected_trajectories.yaml
    fc = rec["forecast"]
    assert fc is not None
    assert fc["target_metric"] == "miou_v6_core5"
    assert fc["stage"] == "warmup"
    assert fc["is_warmup"] is True
    assert fc["status"] == "WARMUP"

    # Manifest captures num_params for Scaling Law analysis
    manifest = json.loads((tmp_path / "run_v70" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_params"] > 0


def test_dataset_propagates_stratum_from_webdataset_shard(tmp_path: Path) -> None:
    from dieza_unet_v7.data.dataset import ChoralOmrDataset, choral_collate_fn, write_webdataset_shard

    h = w = 64
    samples = []
    for idx, st in enumerate(("choral", "keyboard")):
        img = np.full((h, w), 255, dtype=np.uint8)
        mask_u32 = np.ones((h, w), dtype=np.uint32)
        mask_u32[10:20, 10:20] = np.uint32(1 << 9)  # Sharp
        samples.append(
            {
                "key": f"p_{idx:03d}",
                "image": img,
                "mask_u32": mask_u32,
                "meta": {"stratum": st},
            }
        )
    tar_path = write_webdataset_shard(tmp_path / "val-000000.tar", samples)
    ds = ChoralOmrDataset(tar_path, tile_size=64, rare_crop_prob=0.0, multilabel=False, augment=False)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=choral_collate_fn)
    batch = next(iter(loader))
    assert batch["strata"] == ["choral", "keyboard"]


# ---------------------------------------------------------------------------
# 5. monitor_report.py CLI End-to-End (Report HTML + ONNX Baseline Evaluator)
# ---------------------------------------------------------------------------


def test_monitor_report_cli_end_to_end_multi_run_and_html(tmp_path: Path) -> None:
    mr = _load_monitor_report_module()
    runs_dir = tmp_path / "runs"

    # Seed a v6 baseline in registry.jsonl
    reg_path = runs_dir / "registry.jsonl"
    append_registry_entry(
        reg_path,
        {
            "run_id": "baseline_v6",
            "phase": "v6",
            "change_tag": "dieza-unet-v6",
            "change_category": "baseline",
            "anchor": {"miou_v6_core5": 0.68, "miou_v6_all23": 0.78},
            "miou_rare": 0.68,
            "score": 0.68,
        },
    )
    assert len(load_registry(reg_path)) == 1

    # Create synthetic v7.0 run with 12 epochs + steps.jsonl + raw_stats + per_stratum
    r1 = runs_dir / "run_01_v7_0"
    r1.mkdir(parents=True)
    (r1 / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "run_01_v7_0",
                "created_at_utc": "2026-04-01T10:00:00+00:00",
                "experiment": "dieza_unet_v7_0_base",
                "phase": "v7.0",
                "profile": "base",
                "change_tag": "v7.0-dropin",
                "change_category": "architecture",
                "num_params": 16_000_000,
                "num_train_samples": 4000,
            }
        ),
        encoding="utf-8",
    )
    ep_lines: list[str] = []
    for ep in range(12):
        m_val = float(eval_weibull(ep + 1, 0.25, 0.84, 9.5, 1.15))
        tp_sharp = round(1000 * m_val)
        fp_sharp = max(1, (1000 - tp_sharp) // 2)
        fn_sharp = max(1, 1000 - tp_sharp - fp_sharp)
        ep_lines.append(
            json.dumps(
                {
                    "schema_version": 1,
                    "metric_schema_version": 1,
                    "epoch": ep,
                    "global_step": (ep + 1) * 50,
                    "lr": 3e-4 * (0.95**ep),
                    "gpu_hours_cum": round((ep + 1) * 0.25, 4),
                    "train": {"loss": round(0.75 * ((ep + 2) ** -0.45), 5)},
                    "val": {
                        "loss": round(0.80 * ((ep + 2) ** -0.43), 5),
                        "score": m_val,
                        "raw_score": m_val - 0.005,
                        "ema_vs_raw_gap": 0.005,
                    },
                    "anchor": {"miou_v6_core5": m_val, "miou_v6_all23": min(0.98, m_val + 0.06)},
                    "phase_metrics": {
                        "miou_rare": m_val,
                        "per_stratum_miou_rare": {"choral": m_val + 0.01, "keyboard": m_val - 0.01},
                    },
                    "raw_stats": {
                        "per_class": {
                            "Sharp": {"tp": tp_sharp, "fp": fp_sharp, "fn": fn_sharp},
                            "Flat": {"tp": tp_sharp - 20, "fp": fp_sharp + 10, "fn": fn_sharp + 10},
                        },
                        "v6_fold_per_class": {
                            "Sharp": {"tp": tp_sharp, "fp": fp_sharp, "fn": fn_sharp},
                            "Flat": {"tp": tp_sharp - 20, "fp": fp_sharp + 10, "fn": fn_sharp + 10},
                        },
                    },
                }
            )
        )
    (r1 / "epochs.jsonl").write_text("\n".join(ep_lines) + "\n", encoding="utf-8")
    (r1 / "steps.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "epoch": i // 2,
                    "global_step": (i + 1) * 25,
                    "loss": 0.5 / (i + 1),
                    "lr": 3e-4,
                    "grad_clip_rate": 0.04,
                    "data_wait_ratio": 0.12,
                    "ema_param_delta": 0.01,
                    "grad_norm": {"total": 1.2, "encoder": 0.8, "omr": 0.5},
                    "loss_share": {"omr": 0.85, "ds": 0.15, "geom": 0.0, "text": 0.0},
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )

    out_html = tmp_path / "report.html"
    out_json = tmp_path / "summary.json"
    rc = mr.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--registry",
            str(reg_path),
            "--out",
            str(out_html),
            "--json-summary",
            str(out_json),
            "--recompute-rare-classes",
            "Sharp,Flat",
        ]
    )
    assert rc == 0
    assert out_html.is_file()
    assert out_json.is_file()

    html_text = out_html.read_text(encoding="utf-8")
    assert "run_01_v7_0" in html_text
    assert "baseline_v6" in html_text
    assert "Plotly.newPlot" in html_text
    assert "chart-macro-timeline" in html_text
    assert "chart-radar" in html_text

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["recomputed_rare_classes"] == ["Sharp", "Flat"]
    assert len(summary["macro_timeline"]) == 2
    assert summary["runs"][0]["forecast"]["stage"] == "adaptive"
    assert summary["runs"][0]["error_reduction_fact"] is not None
    assert math.isfinite(summary["readiness_radar"]["r_total"])


def test_monitor_report_onnx_baseline_eval_on_synthetic_val_shard(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from dieza_unet_v7.data.dataset import write_webdataset_shard

    mr = _load_monitor_report_module()

    # Export a tiny 24-class ONNX model (matching v6 softmax interface)
    model = _TinySegModel(num_classes=len(V6_CLASSES)).eval()
    onnx_path = tmp_path / "tiny_v6.onnx"
    dummy = torch.randn(1, 1, 64, 64)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
        dynamo=False,
    )

    val_dir = tmp_path / "val_shards"
    samples = []
    for i, st in enumerate(("choral", "keyboard")):
        img = np.full((64, 64), 240, dtype=np.uint8)
        img[10:25, 10:25] = 20
        mask_u32 = np.ones((64, 64), dtype=np.uint32)
        mask_u32[10:25, 10:25] = np.uint32(1 << 9)  # Sharp
        samples.append({"key": f"val_{i:03d}", "image": img, "mask_u32": mask_u32, "meta": {"stratum": st}})
    write_webdataset_shard(val_dir / "val-000000.tar", samples)

    runs_dir = tmp_path / "runs"
    reg_path = runs_dir / "registry.jsonl"
    out_html = runs_dir / "report.html"
    rc = mr.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--eval-onnx-baseline",
            str(onnx_path),
            "--val-dir",
            str(val_dir),
            "--registry",
            str(reg_path),
            "--tile-size",
            "64",
            "--overlap",
            "16",
            "--out",
            str(out_html),
        ]
    )
    assert rc == 0
    assert (runs_dir / "baseline_tiny_v6" / "run_manifest.json").is_file()
    assert (runs_dir / "baseline_tiny_v6" / "epochs.jsonl").is_file()
    assert reg_path.is_file()
    assert out_html.is_file()

    reg_entries = load_registry(reg_path)
    assert len(reg_entries) == 1
    assert reg_entries[0]["phase"] == "v6"
    assert reg_entries[0]["pages_evaluated"] == 2
    assert "miou_v6_core5" in reg_entries[0]["anchor"]

    ep = json.loads((runs_dir / "baseline_tiny_v6" / "epochs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(ep["phase_metrics"]["per_stratum_miou_rare"].keys()) == {"choral", "keyboard"}


def test_monitor_report_finetune_epochs_planned_and_radar_selection() -> None:
    mr = _load_monitor_report_module()
    traj = load_expected_trajectories()

    ft_epochs = _make_epoch_records([0.94] * 10)
    ft_epochs[-1]["epochs_planned"] = 10
    ft_bundle = {
        "run_id": "v7_0_ft",
        "run_dir": "runs/v7_0_ft",
        "created_at_utc": "2027-01-02T01:00:00+00:00",
        "manifest": {
            "run_id": "v7_0_ft",
            "phase": "v7.0",
            "init_mode": "resume",
            "parent_run_id": "runs",
            "transfer_ratio": 1.0,
            "epochs_planned": 10,
        },
        "epochs": ft_epochs,
        "steps": [],
        "alerts": [],
        "watchdog": None,
    }

    nan_epochs = _make_epoch_records([0.94] * 3, val_losses=[0.01, 0.01, float("nan")])
    nan_ft_bundle = {
        "run_id": "v7_0_ft_nan",
        "run_dir": "runs/v7_0_ft_nan",
        "created_at_utc": "2027-01-02T00:30:00+00:00",
        "manifest": {
            "run_id": "v7_0_ft_nan",
            "phase": "v7.0",
            "init_mode": "resume",
            "parent_run_id": "runs",
            "transfer_ratio": 1.0,
            "epochs_planned": 10,
        },
        "epochs": nan_epochs,
        "steps": [],
        "alerts": [],
        "watchdog": None,
    }

    scratch_vals = eval_prior_curve(np.arange(1, 13, dtype=np.float64), traj["phases"]["v7.0"]["prior_curve"]).tolist()
    scratch_bundle = {
        "run_id": "v7_0_scratch",
        "run_dir": "runs/v7_0_scratch",
        "created_at_utc": "2027-01-01T00:00:00+00:00",
        "manifest": {
            "run_id": "v7_0_scratch",
            "phase": "v7.0",
            "init_mode": "resume",
            "parent_run_id": None,
            "transfer_ratio": None,
            "epochs_planned": 12,
        },
        "epochs": _make_epoch_records(scratch_vals),
        "steps": [],
        "alerts": [],
        "watchdog": None,
    }

    smoke_unknown = {
        "run_id": "v7_8_smoke",
        "run_dir": "runs/real_pdmx_smoke/v7_8",
        "created_at_utc": "2027-01-03T00:00:00+00:00",
        "manifest": {"run_id": "v7_8_smoke", "phase": "unknown"},
        "epochs": _make_epoch_records([0.0]),
        "steps": [],
        "alerts": [],
        "watchdog": None,
    }

    # Registry-reconstructed fine-tune should preserve epochs_planned & transfer_ratio
    reg_entries = [
        {
            "kind": "training_run",
            "run_id": "v7_0_dots_reg",
            "phase": "v7.0",
            "init_mode": "resume",
            "parent_run_id": "runs",
            "transfer_ratio": 1.0,
            "epochs_planned": 10,
            "created_at_utc": "2027-01-02T02:00:00+00:00",
            "epoch_curve": [
                {"epoch": i, "train_loss": 0.04, "val_loss": 0.01, "miou_v6_core5": 0.93, "score": 0.93}
                for i in range(6)
            ],
        }
    ]

    report = mr.analyze_runs(
        [ft_bundle, nan_ft_bundle, scratch_bundle, smoke_unknown],
        traj,
        registry_entries=reg_entries,
        run_backtest=True,
    )
    by_id = {r["run_id"]: r for r in report["runs"]}

    assert by_id["v7_0_ft"]["status"] == "FINETUNE"
    assert by_id["v7_0_ft"]["forecast"] is None
    assert by_id["v7_0_ft"]["total_epochs"] == 10
    assert by_id["v7_0_ft"]["backtest"] is None

    assert by_id["v7_0_dots_reg"]["status"] == "FINETUNE"
    assert by_id["v7_0_dots_reg"]["forecast"] is None
    assert by_id["v7_0_dots_reg"]["total_epochs"] == 10

    assert by_id["v7_0_ft_nan"]["status"] == "RED_DIVERGENCE"

    assert by_id["v7_0_scratch"]["is_finetune"] is False
    assert by_id["v7_0_scratch"]["forecast"] is not None
    assert by_id["v7_0_scratch"]["total_epochs"] == 12
    assert report["backtest"]["num_runs"] == 1

    # Readiness radar skips later unknown-phase smoke stub
    assert report["readiness_radar"]["run_id"] == "v7_0_dots_reg"

    # Transfer-prior phases (e.g. v7.5 weibull_transfer) keep forecasting enabled
    assert mr._is_same_phase_warm_finetune(
        {"parent_run_id": "v7_0", "transfer_ratio": 1.0, "init_mode": "init_from"},
        traj["phases"]["v7.5"],
    ) is False



def test_v70_prior_matches_finished_run_and_still_flags_leak() -> None:
    """U-35: the v7.0 prior follows the finished run, so only an implausibly good run raises the leak alarm."""
    traj = load_expected_trajectories()
    root = Path(__file__).resolve().parents[1]
    curve = json.loads((root / "registry" / "v7_0_base.json").read_text(encoding="utf-8"))["epoch_curve"]
    real = [float(e["miou_v6_core5"]) for e in curve]

    def statuses(values: list[float]) -> set[str]:
        return {
            evaluate_run_forecast(
                _make_epoch_records(values[:n]), traj["phases"]["v7.0"], thresholds=traj["thresholds"], total_epochs=40
            )["status"]
            for n in range(3, len(values) + 1)
        }

    assert "BLUE_CHECK_LEAK" not in statuses(real)
    assert "BLUE_CHECK_LEAK" in statuses([*real[:2], *[0.995] * 10])
