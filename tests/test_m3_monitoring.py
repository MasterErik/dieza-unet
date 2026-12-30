"""Unit and integration tests for Stage M3 monitoring.

Covers:
  1. OCR diagnostic metrics (DIACRITIC_CHARS, compute_diacritic_accuracy,
     compute_ctc_blank_ratio, collect_worst_ocr_examples) and retrospective
     recompute_epoch_metrics from raw_stats["ocr"].
  2. DVCLiveSink (graceful no-op + scalar-only forwarding with fake Live double)
     and AlertSink (alerts.jsonl, deduplication, privacy sanitization, fault-tolerant
     webhook delivery, and MetricsLogger.notify_event).
  3. _make_holdout_canary_callback (uncertain_frac & cross-epoch epoch_stability_iou).
  4. DiezaTrainer end-to-end M3 OCR diagnostics and SIGTERM alert emission.
  5. scripts/monitor_report.py --record-go-eval, Readiness Radar axis 5 (real_e2e),
     and M3 HTML/console rendering (OCR top-20, canary stability, alerts, Go badges).
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dieza_unet_v7.constants import CHORAL_ALPHABET, V7_CLASSES
from dieza_unet_v7.training import (
    DIACRITIC_CHARS,
    AlertSink,
    DiezaTrainer,
    DVCLiveSink,
    MetricsLogger,
    collect_worst_ocr_examples,
    compute_ctc_blank_ratio,
    compute_diacritic_accuracy,
    load_registry,
    recompute_epoch_metrics,
)
from dieza_unet_v7.training.forecast import eval_weibull


def _load_script_module(script_rel: str, module_name: str):
    script_path = REPO_ROOT / script_rel
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Stage M3 OCR Diagnostic Metrics & Retrospective Recomputation
# ---------------------------------------------------------------------------


def test_diacritic_accuracy_exact_partial_dp_alignment_and_none() -> None:
    # Verify key Russian, Church Slavonic, and European choral diacritics are covered
    for ch in ("ё", "Ё", "й", "Й", "ѣ", "Ѣ", "і", "І", "ѳ", "Ѳ", "ѵ", "Ѵ", "ł", "ù", "ü"):
        assert ch in DIACRITIC_CHARS

    # Exact match on Cyrillic & Church Slavonic words (6 diacritics total)
    gts = ["Поётъ", "Вѣра", "Аллилуія", "Ѳеодоръ", "Мѵро", "май"]
    assert compute_diacritic_accuracy(gts, gts) == pytest.approx(1.0)
    exact_counts = compute_diacritic_accuracy(gts, gts, return_counts=True)
    assert isinstance(exact_counts, dict)
    assert exact_counts == {
        "diacritic_acc": pytest.approx(1.0),
        "diacritic_hits": 6,
        "diacritic_total": 6,
    }

    # Insertions before later diacritics MUST stay aligned via Levenshtein DP backtrace
    assert compute_diacritic_accuracy(["XXабвёдй"], ["абвёдй"]) == pytest.approx(1.0)

    # Deletion earlier in the word + 1 diacritic substitution (ѣ -> е) while і and ё match => 2/3
    partial = compute_diacritic_accuracy(
        ["сятыявераіё"],
        ["святыявѣраіё"],
        return_counts=True,
    )
    assert isinstance(partial, dict)
    assert partial["diacritic_hits"] == 2
    assert partial["diacritic_total"] == 3
    assert partial["diacritic_acc"] == pytest.approx(2.0 / 3.0)

    # Direct substitution of a diacritic glyph (ё -> е) => 0.0
    assert compute_diacritic_accuracy(["поетъ"], ["поётъ"]) == pytest.approx(0.0)

    # No diacritics in GT -> None
    assert compute_diacritic_accuracy(["хор", "слава"], ["хоръ", "слава"]) is None
    none_counts = compute_diacritic_accuracy(["хор"], ["хоръ"], return_counts=True)
    assert none_counts == {"diacritic_acc": None, "diacritic_hits": 0, "diacritic_total": 0}
    assert compute_diacritic_accuracy([], []) is None

    with pytest.raises(ValueError):
        compute_diacritic_accuracy(["а"], ["а", "б"])


def test_ctc_blank_ratio_masking_collapse_and_counts() -> None:
    # Build [N=2, T=8, V=5] logits where blank_id=0
    logits = torch.full((2, 8, 5), -5.0, dtype=torch.float32)
    # Row 0 (valid len 4): [blank, c1, blank, c2 | pad: blank x4]
    for t_i, cid in enumerate((0, 1, 0, 2, 0, 0, 0, 0)):
        logits[0, t_i, cid] = 5.0
    # Row 1 (valid len 6): [c1, c2, blank, c3, c4, c1 | pad: blank x2]
    for t_i, cid in enumerate((1, 2, 0, 3, 4, 1, 0, 0)):
        logits[1, t_i, cid] = 5.0

    # Full unmasked length: (6 + 3) / 16 = 9 / 16 = 0.5625
    unmasked = compute_ctc_blank_ratio(logits)
    assert isinstance(unmasked, float)
    assert unmasked == pytest.approx(9.0 / 16.0)

    # Masked with input_lengths=[4, 6]: (2 + 1) / (4 + 6) = 3 / 10 = 0.30
    masked_t = compute_ctc_blank_ratio(
        logits,
        input_lengths=torch.tensor([4, 6], dtype=torch.long),
        return_counts=True,
    )
    assert isinstance(masked_t, dict)
    assert masked_t["blank_steps"] == 3
    assert masked_t["total_steps"] == 10
    assert masked_t["ctc_blank_ratio"] == pytest.approx(0.30)

    # Sequence input_lengths produces identical result
    masked_seq = compute_ctc_blank_ratio(logits, input_lengths=[4, 6])
    assert masked_seq == pytest.approx(0.30)

    # Collapse detection (> 0.95): 98 blank timesteps out of 100
    collapsed = torch.full((2, 50, 5), -5.0, dtype=torch.float32)
    collapsed[:, :, 0] = 5.0
    collapsed[0, 10, 0] = -5.0
    collapsed[0, 10, 2] = 5.0
    collapsed[1, 20, 0] = -5.0
    collapsed[1, 20, 3] = 5.0
    collapse_ratio = compute_ctc_blank_ratio(collapsed)
    assert isinstance(collapse_ratio, float)
    assert collapse_ratio == pytest.approx(0.98)
    assert collapse_ratio > 0.95

    # Empty batch edge case
    empty_res = compute_ctc_blank_ratio(torch.zeros((0, 8, 5)), return_counts=True)
    assert empty_res == {"ctc_blank_ratio": 0.0, "blank_steps": 0, "total_steps": 0}

    with pytest.raises(ValueError):
        compute_ctc_blank_ratio(torch.zeros((4, 5)))
    with pytest.raises(ValueError):
        compute_ctc_blank_ratio(logits, input_lengths=[4])


def test_collect_worst_ocr_examples_excludes_exact_sorts_and_truncates() -> None:
    gts = [
        "хоръ",       # exact match -> excluded
        "аб",         # 1 edit / 2 = 0.50 (edits=1)
        "абвг",       # 2 edits / 4 = 0.50 (edits=2, beats edits=1 on tie)
        "вѣра",       # 1 edit / 4 = 0.25
        "ёлка",       # 4 edits / 4 = 1.00
        "поётъ",      # 2 edits / 5 = 0.40
    ]
    preds = [
        "хоръ",
        "аX",
        "абXX",
        "вера",
        "",
        "поет",
    ]

    all_err = collect_worst_ocr_examples(preds, gts, top_k=20)
    assert len(all_err) == 5
    assert all(item["gt"] != "хоръ" for item in all_err)
    assert [item["gt"] for item in all_err] == ["ёлка", "абвг", "аб", "поётъ", "вѣра"]
    assert all_err[0] == {
        "gt": "ёлка",
        "pred": "",
        "char_edits": 4,
        "len_gt": 4,
        "cer": 1.0,
    }
    assert all_err[1]["char_edits"] == 2 and all_err[2]["char_edits"] == 1

    top2 = collect_worst_ocr_examples(preds, gts, top_k=2)
    assert [item["gt"] for item in top2] == ["ёлка", "абвг"]
    assert collect_worst_ocr_examples(preds, gts, top_k=0) == []

    with pytest.raises(ValueError):
        collect_worst_ocr_examples(["a"], ["a", "b"])


def test_recompute_epoch_metrics_diacritic_and_ctc_blank() -> None:
    rec_full = {
        "raw_stats": {
            "per_class": {"Sharp": {"tp": 80, "fp": 10, "fn": 10}},
            "ocr": {
                "char_edits": 5,
                "total_chars": 100,
                "word_edits": 2,
                "total_words": 20,
                "diacritic_hits": 18,
                "diacritic_total": 20,
                "blank_steps": 75,
                "total_steps": 100,
            },
        }
    }
    recomp = recompute_epoch_metrics(rec_full, rare_classes=("Sharp",))
    assert recomp["oracle_cer"] == pytest.approx(0.05)
    assert recomp["oracle_wer"] == pytest.approx(0.10)
    assert recomp["diacritic_acc"] == pytest.approx(0.90)
    assert recomp["ctc_blank_ratio"] == pytest.approx(0.75)

    # Only blank counts present -> recomputes ctc_blank_ratio without fabricating oracle_cer
    rec_blank_only = {
        "raw_stats": {
            "ocr": {
                "blank_steps": 48,
                "total_steps": 50,
                "diacritic_hits": 0,
                "diacritic_total": 0,
            }
        }
    }
    recomp2 = recompute_epoch_metrics(rec_blank_only)
    assert recomp2["ctc_blank_ratio"] == pytest.approx(0.96)
    assert "oracle_cer" not in recomp2
    assert "diacritic_acc" not in recomp2


# ---------------------------------------------------------------------------
# 2. DVCLiveSink, AlertSink, Privacy Sanitization & MetricsLogger
# ---------------------------------------------------------------------------


def test_dvclive_sink_disabled_and_missing_package_graceful_noop(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disabled sink is an inactive no-op and never creates directories
    off_dir = tmp_path / "dvclive_off"
    sink_off = DVCLiveSink(off_dir, enabled=False)
    assert sink_off.active is False
    sink_off.log_manifest({"experiment": "v7_8", "phase": "v7.8"})
    sink_off.log_step({"global_step": 1, "loss": 0.5})
    sink_off.log_epoch({"epoch": 0, "train": {"loss": 0.5}})
    sink_off.flush()
    sink_off.close()
    assert not off_dir.exists()

    # Missing dvclive package gracefully falls back to inactive no-op
    monkeypatch.setitem(sys.modules, "dvclive", None)
    miss_dir = tmp_path / "dvclive_missing"
    sink_miss = DVCLiveSink(miss_dir, enabled=True)
    assert sink_miss.active is False
    sink_miss.log_manifest({"experiment": "v7_8"})
    sink_miss.log_epoch({"epoch": 0, "val": {"score": 0.7}})
    sink_miss.close()
    assert not miss_dir.exists()


def test_dvclive_sink_forwarding_with_fake_live(tmp_path: pathlib.Path) -> None:
    class _FakeLive:
        def __init__(self) -> None:
            self.params: dict[str, Any] = {}
            self.metrics: list[tuple[str, float]] = []
            self.next_step_calls = 0
            self.flush_calls = 0
            self.end_calls = 0

        def log_params(self, params: dict[str, Any]) -> None:
            self.params.update(params)

        def log_metric(self, name: str, val: float) -> None:
            self.metrics.append((name, val))

        def next_step(self) -> None:
            self.next_step_calls += 1

        def flush(self) -> None:
            self.flush_calls += 1

        def end(self) -> None:
            self.end_calls += 1

    fake_live = _FakeLive()
    sink = DVCLiveSink(tmp_path / "dvclive", enabled=True, live=fake_live)
    assert sink.active is True

    sink.log_manifest(
        {
            "experiment": "dieza_unet_v7_8_multitask_large",
            "phase": "v7.8",
            "profile": "large",
            "activation": "sigmoid",
            "num_classes": 32,
            "num_params": 12_345_678,
            "init_mode": "init_from",
            "change_tag": "add-ocr",
            "change_category": "head",
            "git_sha": "abc123def456",
            "config_hash": "sha256:deadbeef",
            # Non-allowlisted / sensitive paths MUST NOT be forwarded
            "init_source_path": "/private/holdout/weights.pt",
            "config_path": "C:/secret/config.yaml",
            "notes": "private copyrighted note",
        }
    )
    assert fake_live.params["phase"] == "v7.8"
    assert fake_live.params["num_classes"] == 32
    assert fake_live.params["num_params"] == 12_345_678
    assert "init_source_path" not in fake_live.params
    assert "config_path" not in fake_live.params
    assert "notes" not in fake_live.params

    # log_step is a deliberate no-op
    sink.log_step({"global_step": 1, "loss": 0.42})
    assert fake_live.metrics == []
    assert fake_live.next_step_calls == 0

    sink.log_epoch(
        {
            "epoch": 0,
            "lr": 3e-4,
            "elapsed_sec": 12.5,
            "gpu_hours_cum": 0.0035,
            "train": {"loss": 0.45, "loss_nan": float("nan")},
            "val": {"loss": 0.38, "score": 0.81},
            "anchor": {"miou_v6_core5": 0.79, "miou_v6_all23": 0.84},
            "phase_metrics": {
                "miou_rare": 0.77,
                "geom_pair_f1": 0.72,
                "oracle_cer": 0.04,
                "pred_box_cer": 0.06,
                "box_f1": 0.91,
                "diacritic_acc": 0.98,
                "ctc_blank_ratio": 0.61,
                "per_stratum_miou_rare": {"choral": 0.80, "keyboard": 0.74},
                "ignored_bool": True,
                "ignored_str": "secret",
            },
            "canary": {
                "mean_entropy": 0.07,
                "uncertain_frac": 0.04,
                "epoch_stability_iou": 0.93,
                "scan_path": "/private/holdout/page1.png",
                "raw_bytes": b"\x89PNG",
            },
            "forecast": {
                "status": "GREEN",
                "expected_now": 0.76,
                "pred_final": 0.86,
                "pred_final_std": 0.02,
                "z_score": 0.4,
                "gate_reach_prob": 0.85,
                "roi_per_gpu_hour": 0.015,
                "overfitting_gap": 0.03,
            },
        }
    )

    logged = dict(fake_live.metrics)
    assert logged["train/loss"] == pytest.approx(0.45)
    assert "train/loss_nan" not in logged
    assert logged["val/score"] == pytest.approx(0.81)
    assert logged["anchor/miou_v6_core5"] == pytest.approx(0.79)
    assert logged["phase/miou_rare"] == pytest.approx(0.77)
    assert logged["geom/pair_f1"] == pytest.approx(0.72)
    assert logged["ocr/oracle_cer"] == pytest.approx(0.04)
    assert logged["ocr/pred_box_cer"] == pytest.approx(0.06)
    assert logged["ocr/box_f1"] == pytest.approx(0.91)
    assert logged["ocr/diacritic_acc"] == pytest.approx(0.98)
    assert logged["ocr/ctc_blank_ratio"] == pytest.approx(0.61)
    assert logged["stratum/choral"] == pytest.approx(0.80)
    assert logged["canary/uncertain_frac"] == pytest.approx(0.04)
    assert logged["canary/epoch_stability_iou"] == pytest.approx(0.93)
    assert "canary/scan_path" not in logged
    assert "canary/raw_bytes" not in logged
    assert logged["forecast/z_score"] == pytest.approx(0.4)
    assert logged["forecast/gate_reach_prob"] == pytest.approx(0.85)
    assert fake_live.next_step_calls == 1

    sink.flush()
    sink.close()
    sink.close()  # idempotent
    assert fake_live.flush_calls == 1
    assert fake_live.end_calls == 1
    assert sink.active is False


def test_alert_sink_triggers_dedup_privacy_and_webhook_isolation(tmp_path: pathlib.Path) -> None:
    sent_webhooks: list[tuple[str, dict[str, Any], float]] = []

    def _capture_sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        sent_webhooks.append((url, payload, timeout))

    sink = AlertSink(
        tmp_path,
        enabled=True,
        webhook_url="https://hooks.example.test/alerts",
        webhook_timeout_sec=2.5,
        http_sender=_capture_sender,
    )
    sink.log_manifest({"run_id": "run_m3_alert", "phase": "v7.8"})

    # 1. nan_step deduplicated per epoch
    sink.log_step({"epoch": 0, "global_step": 10, "nan_skipped": 1, "loss": 0.5, "lr": 1e-4})
    sink.log_step({"epoch": 0, "global_step": 20, "nan_skipped": 2, "loss": 0.5, "lr": 1e-4})
    sink.log_step({"epoch": 1, "global_step": 30, "nan_skipped": 1, "loss": 0.6, "lr": 1e-4})

    # 2. Forecast statuses: GREEN ignored; RED_DIVERGENCE & RED_UNDERPERFORM fire & deduplicate per epoch
    sink.log_epoch({"epoch": 0, "global_step": 25, "train": {"loss": 0.4}, "val": {"loss": 0.42}, "forecast": {"status": "GREEN"}})
    sink.log_epoch(
        {
            "epoch": 1,
            "global_step": 50,
            "train": {"loss": 0.5},
            "val": {"loss": 1.2, "score": 0.4},
            "forecast": {
                "status": "RED_DIVERGENCE",
                "target_metric": "score",
                "z_score": -3.1,
                "gate_reach_prob": 0.02,
            },
        }
    )
    # Duplicate (epoch=1, RED_DIVERGENCE) must NOT re-emit
    sink.log_epoch(
        {
            "epoch": 1,
            "global_step": 50,
            "train": {"loss": 0.5},
            "val": {"loss": 1.2, "score": 0.4},
            "forecast": {"status": "RED_DIVERGENCE", "target_metric": "score", "z_score": -3.1},
        }
    )
    sink.log_epoch(
        {
            "epoch": 2,
            "global_step": 75,
            "train": {"loss": 0.4},
            "val": {"loss": 0.5, "score": 0.35},
            "forecast": {
                "status": "RED_UNDERPERFORM",
                "target_metric": "score",
                "z_score": -2.4,
                "gate_reach_prob": 0.05,
            },
        }
    )
    sink.log_epoch(
        {
            "epoch": 2,
            "global_step": 75,
            "train": {"loss": 0.4},
            "val": {"loss": 0.45, "score": 0.72},
            "forecast": {
                "status": "YELLOW_DOMAIN_DRIFT",
                "target_metric": "score",
                "z_score": -0.2,
                "gate_reach_prob": 0.55,
            },
        }
    )
    # Non-finite loss alert
    sink.log_epoch(
        {
            "epoch": 3,
            "global_step": 100,
            "train": {"loss": float("nan")},
            "val": {"loss": 0.5},
            "lr": 1e-4,
        }
    )

    # 3. notify_event("sigterm", ...) with deliberately unsafe private fields that MUST be stripped
    evt = sink.notify_event(
        "sigterm",
        "Preempted by Spot VM",
        {
            "epoch": 3,
            "global_step": 101,
            "miou_rare": 0.77,
            "reason_code": "spot_preempt",
            # Privacy-prohibited fields:
            "holdout_path": "C:/private/holdout/choir_scan_01.png",
            "image_bytes": b"\x89PNG\r\n\x1a\nsecret",
            "lyrics": "Copyrighted choral lyrics line",
            "scan_file": pathlib.Path("/mnt/holdout/page_01.tif"),
            "webhook_url": "https://hooks.secret/token123",
            "sneaky_path_val": "C:\\Users\\secret\\scan.png",
            "sneaky_uri_val": "gs://private-bucket/holdout/page.tar",
            "nested_container": {"raw": [1, 2, 3]},
        },
    )
    assert evt is not None

    records = [
        json.loads(line)
        for line in (tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    event_types = [r["event_type"] for r in records]
    assert event_types == [
        "NAN_STEP",
        "NAN_STEP",
        "RED_DIVERGENCE",
        "RED_UNDERPERFORM",
        "YELLOW_DOMAIN_DRIFT",
        "NONFINITE_LOSS",
        "sigterm",
    ]
    assert len(sent_webhooks) == len(records)

    # Verify strict scalar-only privacy on every single webhook payload
    for url, wh_payload, timeout in sent_webhooks:
        assert url == "https://hooks.example.test/alerts"
        assert timeout == pytest.approx(2.5)
        raw_json = json.dumps(wh_payload, ensure_ascii=False)
        for forbidden in ("choir_scan", "Copyrighted", "page_01.tif", "token123", "private-bucket", "Users\\secret"):
            assert forbidden not in raw_json
        scalars = wh_payload["scalars"]
        assert isinstance(scalars, dict)
        for k, v in scalars.items():
            assert isinstance(k, str)
            assert v is None or isinstance(v, (str, int, float, bool))

    sig_scalars = sent_webhooks[-1][1]["scalars"]
    assert sig_scalars == {
        "epoch": 3,
        "global_step": 101,
        "miou_rare": pytest.approx(0.77),
        "reason_code": "spot_preempt",
    }

    # 4. Webhook exceptions MUST NEVER crash training
    def _exploding_sender(url: str, payload: dict[str, Any], timeout: float) -> None:
        raise RuntimeError("Simulated webhook outage")

    err_dir = tmp_path / "webhook_err"
    err_sink = AlertSink(
        err_dir,
        enabled=True,
        webhook_url="https://hooks.example.test/down",
        http_sender=_exploding_sender,
    )
    err_sink.log_step({"epoch": 0, "global_step": 5, "nan_skipped": 1})
    err_sink.log_epoch({"epoch": 0, "global_step": 10, "forecast": {"status": "RED_DIVERGENCE"}})
    res_sig = err_sink.notify_event("sigterm", "Preempted while webhook down", {"epoch": 0})
    assert res_sig is not None
    err_lines = [
        json.loads(line)
        for line in (err_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["event_type"] for r in err_lines] == ["NAN_STEP", "RED_DIVERGENCE", "sigterm"]

    # 5. MetricsLogger.create_default wires dvclive_sink, alert_sink, and notify_event
    mlog_dir = tmp_path / "default_logger"
    mlog = MetricsLogger.create_default(
        mlog_dir,
        enable_tensorboard=False,
        enable_dvclive=False,
        enable_alerts=True,
    )
    assert mlog.dvclive_sink is not None and mlog.dvclive_sink.active is False
    assert mlog.alert_sink is not None and mlog.alert_sink.enabled is True
    mlog.notify_event("sigterm", "graceful stop", {"epoch": 1, "global_step": 9})
    mlog.close()
    assert (mlog_dir / "alerts.jsonl").is_file()


# ---------------------------------------------------------------------------
# 3. Holdout Canary Callback (uncertain_frac & epoch_stability_iou)
# ---------------------------------------------------------------------------


class _SimpleCanaryModel(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, num_classes, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.conv(x)}


@pytest.mark.parametrize("activation,num_classes", [("softmax", 24), ("sigmoid", 32)])
def test_holdout_canary_callback_uncertain_frac_and_stability_iou(
    tmp_path: pathlib.Path,
    activation: str,
    num_classes: int,
) -> None:
    train_cli = _load_script_module("scripts/train.py", "train_cli_m3_test")

    holdout_dir = tmp_path / f"holdout_{activation}"
    holdout_dir.mkdir(parents=True)
    for idx in range(2):
        arr = np.full((64, 64), 240, dtype=np.uint8)
        arr[12 + idx * 4 : 16 + idx * 4, 6:58] = 25
        arr[28:42, 20 + idx * 8 : 34 + idx * 8] = 40
        Image.fromarray(arr, mode="L").save(holdout_dir / f"scan_{idx:02d}.png")

    cfg = {
        "model": {"activation": activation, "num_classes": num_classes},
        "data": {"tile_size": 64},
    }
    canary_cb = train_cli._make_holdout_canary_callback(holdout_dir, cfg)

    torch.manual_seed(11)
    model = _SimpleCanaryModel(num_classes)
    # Bias class 1 slightly positive so non-empty foreground & moderate uncertainty appear
    with torch.no_grad():
        model.conv.weight.mul_(0.5)
        model.conv.bias.zero_()
        model.conv.bias[1] = 0.25 if activation == "sigmoid" else 0.5

    out_dir = tmp_path / f"out_{activation}"
    res1 = canary_cb(model, 0, out_dir, {})
    assert res1["num_scans"] == 2
    assert res1["mean_entropy"] >= 0.0
    assert 0.0 <= res1["uncertain_frac"] <= 1.0
    assert 0.0 <= res1["mean_fg_fraction"] <= 1.0
    assert res1["epoch_stability_iou"] is None
    # Privacy check: return payload contains ONLY scalar metrics (no scan paths)
    assert set(res1.keys()) == {
        "num_scans",
        "mean_entropy",
        "uncertain_frac",
        "epoch_stability_iou",
        "mean_fg_fraction",
    }
    assert (out_dir / "canary" / "epoch_001" / "scan_00.png").is_file()
    assert (out_dir / "canary" / "epoch_001" / "scan_01.png").is_file()

    # Second call with identical weights -> epoch_stability_iou == 1.0
    res2 = canary_cb(model, 1, out_dir, {})
    assert 0.0 <= res2["uncertain_frac"] <= 1.0
    assert isinstance(res2["epoch_stability_iou"], float)
    assert res2["epoch_stability_iou"] == pytest.approx(1.0)

    # Third call after changing weights strongly -> foreground changes -> stability_iou in [0, 1)
    with torch.no_grad():
        model.conv.weight.neg_()
        model.conv.bias.fill_(-3.0)
        model.conv.bias[0] = 4.0
    res3 = canary_cb(model, 2, out_dir, {})
    assert isinstance(res3["epoch_stability_iou"], float)
    assert 0.0 <= res3["epoch_stability_iou"] < 1.0


# ---------------------------------------------------------------------------
# 4. End-to-End DiezaTrainer M3 OCR Diagnostics & SIGTERM Alert
# ---------------------------------------------------------------------------


class _MiniVisionTextModel(nn.Module):
    """Tiny vision + CTC text model emitting controlled non-degenerate char_logits."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU())
        self.omr_head = nn.Conv2d(8, len(V7_CLASSES), 1)
        self.text_head = nn.Linear(8, len(CHORAL_ALPHABET))
        self.register_buffer("pattern_bias", self._build_pattern_bias())

    @staticmethod
    def _build_pattern_bias() -> torch.Tensor:
        # 10 timesteps predicting a mix of blanks + 'в', 'е', 'р', 'а', 'ё'
        # so ctc_blank_ratio is in (0, 1), diacritic_acc is defined, and OCR errors exist.
        c2i = {ch: i for i, ch in enumerate(CHORAL_ALPHABET)}
        seq = [0, c2i["в"], 0, c2i["е"], 0, c2i["р"], 0, c2i["а"], 0, c2i["ё"]]
        bias = torch.full((10, len(CHORAL_ALPHABET)), -4.0, dtype=torch.float32)
        for t_i, cid in enumerate(seq):
            bias[t_i, cid] = 6.0
        return bias

    def forward(self, x: torch.Tensor, boxes: torch.Tensor | None = None) -> dict[str, Any]:
        h = self.encoder(x)
        out: dict[str, Any] = {"logits": self.omr_head(h)}
        if boxes is not None and boxes.numel() > 0:
            pooled = h.mean(dim=(2, 3))
            b_idx = boxes[:, 0].long().clamp(0, x.shape[0] - 1)
            base = self.text_head(pooled[b_idx]).unsqueeze(1).expand(-1, 10, -1)
            out["char_logits"] = base * 0.05 + self.pattern_bias.unsqueeze(0)
            out["text_input_lengths"] = torch.full(
                (boxes.shape[0],), 10, dtype=torch.long, device=x.device
            )
        return out


class _MiniTextDataset(Dataset):
    _WORDS = ("вѣраё", "поётъ", "ёлка", "май")

    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, Any]:
        h = w = 16
        mask = torch.zeros(len(V7_CLASSES), h, w)
        mask[0] = 1.0
        mask[9, 2:6, 2:6] = 1.0
        mask[0, 2:6, 2:6] = 0.0
        return {
            "image": torch.rand(1, h, w),
            "mask": mask,
            "boxes": torch.tensor([[0.0, 2.0, 2.0, 14.0, 12.0]], dtype=torch.float32),
            "text_targets": [self._WORDS[idx % len(self._WORDS)]],
        }


def _mini_text_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    boxes, texts = [], []
    for i, it in enumerate(items):
        b = it["boxes"].clone()
        b[:, 0] = float(i)
        boxes.append(b)
        texts.extend(it["text_targets"])
    return {
        "image": torch.stack([it["image"] for it in items]),
        "mask": torch.stack([it["mask"] for it in items]),
        "boxes": torch.cat(boxes, dim=0),
        "text_targets": texts,
    }


def test_trainer_e2e_ocr_diagnostics_and_sigterm_alert(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(42)
    cfg = {
        "experiment": "dieza_unet_v7_8_multitask_large",
        "phase": 3,
        "profile": "large",
        "model": {"num_classes": 32, "activation": "sigmoid", "geom_head": False, "text_head": True},
        "train": {
            "precision": "fp32",
            "epochs": 3,
            "batch_size": 2,
            "lr": 1e-4,
            "ema_decay": 0.9,
            "text_loss_weight": 0.5,
        },
    }
    ds = _MiniTextDataset()
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_mini_text_collate)
    out_dir = tmp_path / "run_m3_e2e"

    trainer = DiezaTrainer(
        model=_MiniVisionTextModel(),
        cfg=cfg,
        train_loader=loader,
        val_loader=loader,
        out_dir=out_dir,
        device="cpu",
        enable_tensorboard=False,
        enable_dvclive=False,
        enable_alerts=True,
    )
    summary = trainer.fit(epochs=1, max_train_steps=2, max_val_steps=2)
    assert summary["interrupted"] is False

    ep_lines = [
        json.loads(line)
        for line in (out_dir / "epochs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ep_lines) == 1
    ep0 = ep_lines[0]

    # Verify M3 OCR diagnostics persisted into phase_metrics, raw_stats["ocr"], and ocr_errors_top20
    pm = ep0["phase_metrics"]
    ocr_raw = ep0["raw_stats"]["ocr"]
    assert isinstance(pm["ctc_blank_ratio"], float)
    assert 0.0 < pm["ctc_blank_ratio"] < 1.0
    assert isinstance(pm["diacritic_acc"], float)
    assert 0.0 <= pm["diacritic_acc"] <= 1.0
    assert ocr_raw["total_steps"] == 4 * 10
    assert ocr_raw["blank_steps"] == 4 * 5
    assert pm["ctc_blank_ratio"] == pytest.approx(0.5)
    assert ocr_raw["diacritic_total"] > 0
    assert pm["diacritic_acc"] == pytest.approx(ocr_raw["diacritic_hits"] / ocr_raw["diacritic_total"])

    top20 = ep0["ocr_errors_top20"]
    assert isinstance(top20, list) and len(top20) > 0
    assert all(item["char_edits"] > 0 for item in top20)
    sort_keys = [(item["cer"], item["char_edits"], item["gt"]) for item in top20]
    assert sort_keys == sorted(sort_keys, reverse=True)

    # Retrospective recomputation reproduces M3 OCR metrics identically
    recomp = recompute_epoch_metrics(ep0)
    assert recomp["ctc_blank_ratio"] == pytest.approx(pm["ctc_blank_ratio"])
    assert recomp["diacritic_acc"] == pytest.approx(pm["diacritic_acc"])

    # Trigger mid-epoch SIGTERM stop on epoch 2 and verify a single sigterm alert lands in alerts.jsonl
    class _StopAfterFirstBatch:
        def __init__(self, inner: DataLoader, tr: DiezaTrainer) -> None:
            self._inner = inner
            self._tr = tr

        def __len__(self) -> int:
            return len(self._inner)

        def __iter__(self):
            for idx, batch in enumerate(self._inner):
                yield batch
                if idx == 0:
                    self._tr.request_stop()

    trainer.start_epoch = 1
    trainer.train_loader = _StopAfterFirstBatch(loader, trainer)
    stop_summary = trainer.fit(epochs=3, max_train_steps=2, max_val_steps=2)
    trainer.close()

    assert stop_summary["interrupted"] is True
    alerts = [
        json.loads(line)
        for line in (out_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sigterm_alerts = [a for a in alerts if a["event_type"] == "sigterm"]
    assert len(sigterm_alerts) == 1
    assert sigterm_alerts[0]["severity"] == "WARNING"
    assert sigterm_alerts[0]["epoch"] == 1
    assert sigterm_alerts[0]["global_step"] == trainer.global_step


def test_train_cli_m3_flags_parsing(tmp_path: pathlib.Path) -> None:
    train_cli = _load_script_module("scripts/train.py", "train_cli_m3_flags")
    args = train_cli.parse_args(
        [
            "--config",
            "configs/v7_0_base_dropin.yaml",
            "--out-dir",
            str(tmp_path / "out"),
            "--smoke-synthetic",
            "--dvclive",
            "--alert-webhook",
            "https://hooks.example.test/m3",
            "--no-alerts",
        ]
    )
    assert args.dvclive is True
    assert args.alert_webhook == "https://hooks.example.test/m3"
    assert args.no_alerts is True


# ---------------------------------------------------------------------------
# 5. monitor_report.py --record-go-eval, Readiness Radar Axis 5 & M3 HTML
# ---------------------------------------------------------------------------


def test_parse_score_or_fraction_valid_and_invalid() -> None:
    mr = _load_script_module("scripts/monitor_report.py", "monitor_report_m3_parse")

    val, passed, total = mr.parse_score_or_fraction("334/449")
    assert val == pytest.approx(334.0 / 449.0)
    assert passed == 334 and total == 449

    assert mr.parse_score_or_fraction("0.7439") == (pytest.approx(0.7439), None, None)
    assert mr.parse_score_or_fraction(0.92) == (pytest.approx(0.92), None, None)

    for bad in ("", "not-a-number", "10/0", "10/-5", "-1/10", "1/2/3", "nan", "inf"):
        with pytest.raises(ValueError):
            mr.parse_score_or_fraction(bad)
    with pytest.raises(TypeError):
        mr.parse_score_or_fraction(True)


def test_monitor_report_record_go_eval_radar_axis5_and_m3_html(tmp_path: pathlib.Path) -> None:
    mr = _load_script_module("scripts/monitor_report.py", "monitor_report_m3_cli")
    runs_dir = tmp_path / "runs"
    run_id = "run_v78_m3"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)

    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "created_at_utc": "2026-04-15T12:00:00+00:00",
                "experiment": "dieza_unet_v7_8_multitask_large",
                "phase": "v7.8",
                "profile": "large",
                "change_tag": "v7.8-choral-ocr",
                "change_category": "head",
                "num_params": 28_000_000,
                "num_train_samples": 12_000,
            }
        ),
        encoding="utf-8",
    )

    ep_lines: list[str] = []
    for ep in range(8):
        m_val = float(eval_weibull(ep + 1, 0.45, 0.90, 14.0, 1.20))
        tp_s = round(1000 * m_val)
        fp_s = max(1, (1000 - tp_s) // 2)
        fn_s = max(1, 1000 - tp_s - fp_s)
        ep_lines.append(
            json.dumps(
                {
                    "schema_version": 1,
                    "metric_schema_version": 1,
                    "epoch": ep,
                    "global_step": (ep + 1) * 100,
                    "lr": 3e-4 * (0.96**ep),
                    "gpu_hours_cum": round((ep + 1) * 0.4, 4),
                    "train": {"loss": round(0.65 * ((ep + 2) ** -0.4), 5)},
                    "val": {"loss": round(0.70 * ((ep + 2) ** -0.38), 5), "score": m_val},
                    "anchor": {
                        "miou_v6_core5": min(0.95, m_val + 0.02),
                        "miou_v6_all23": min(0.98, m_val + 0.06),
                    },
                    "phase_metrics": {
                        "miou_rare": m_val,
                        "miou_v7_extra8": 0.72,
                        "overlap_pixel_f1": 0.74,
                        "geom_pair_f1": 0.76,
                        "geom_stem_miou": 0.80,
                        "oracle_cer": 0.03,
                        "pred_box_cer": 0.055,
                        "box_f1": 0.91,
                        "diacritic_acc": 0.985,
                        "ctc_blank_ratio": 0.62,
                    },
                    "raw_stats": {
                        "per_class": {"Sharp": {"tp": tp_s, "fp": fp_s, "fn": fn_s}},
                        "v6_fold_per_class": {"Sharp": {"tp": tp_s, "fp": fp_s, "fn": fn_s}},
                    },
                    "ocr_errors_top20": [
                        {"gt": "поётъ", "pred": "поет", "char_edits": 2, "len_gt": 5, "cer": 0.40},
                        {"gt": "Вѣра", "pred": "Вера", "char_edits": 1, "len_gt": 4, "cer": 0.25},
                    ],
                    "canary": {
                        "num_scans": 4,
                        "mean_entropy": round(0.10 - 0.005 * ep, 4),
                        "uncertain_frac": round(0.08 - 0.004 * ep, 4),
                        "epoch_stability_iou": None if ep == 0 else round(0.85 + 0.015 * ep, 4),
                        "mean_fg_fraction": 0.14,
                    },
                }
            )
        )
    (run_dir / "epochs.jsonl").write_text("\n".join(ep_lines) + "\n", encoding="utf-8")

    # Populate alerts.jsonl through AlertSink so integration matches production format
    alert_sink = AlertSink(run_dir, enabled=True)
    alert_sink.log_manifest({"run_id": run_id, "phase": "v7.8"})
    alert_sink.log_step({"epoch": 2, "global_step": 250, "nan_skipped": 1, "loss": 0.4})
    alert_sink.notify_event("sigterm", "Preempted by Spot VM", {"epoch": 7, "global_step": 800})

    out_html = tmp_path / "report.html"
    out_json = tmp_path / "summary.json"
    reg_dir = tmp_path / "registry"

    rc = mr.main(
        [
            "--record-go-eval",
            "--run-id",
            run_id,
            "--go-phase",
            "v7.8",
            "--sosna-score",
            "334/449",
            "--probev36",
            "35/36",
            "--ort-max-abs-diff",
            "4.2e-5",
            "--int8-miou-delta",
            "-0.004",
            "--latency-ms",
            "142.5",
            "--closed-tickets",
            "T-yo,T-slur",
            "--runs-dir",
            str(runs_dir),
            "--registry",
            str(reg_dir),
            "--out",
            str(out_html),
            "--json-summary",
            str(out_json),
        ]
    )
    assert rc == 0
    assert (reg_dir / f"{run_id}.json").is_file()
    assert out_html.is_file()
    assert out_json.is_file()

    # 1. Registry entry recorded accurately
    reg_entries = load_registry(reg_dir)
    assert len(reg_entries) == 1
    e0 = reg_entries[0]
    assert e0["kind"] == "go_eval"
    assert e0["run_id"] == run_id
    assert e0["sosna_score"] == pytest.approx(334.0 / 449.0)
    assert e0["sosna_passed"] == 334 and e0["sosna_total"] == 449
    assert e0["probev36_pass"] == 35 and e0["probev36_total"] == 36
    assert e0["probev36_ratio"] == pytest.approx(35.0 / 36.0)
    assert e0["ort_max_abs_diff"] == pytest.approx(4.2e-5)
    assert e0["int8_miou_delta"] == pytest.approx(-0.004)
    assert e0["latency_ms"] == pytest.approx(142.5)
    assert e0["closed_tickets"] == ["T-yo", "T-slur"]

    # 2. Merged summary & Readiness Radar 5th axis (real_e2e)
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(summary["runs"]) == 1
    run_info = summary["runs"][0]
    assert run_info["go_eval"]["sosna_score"] == pytest.approx(334.0 / 449.0)
    assert run_info["latest"]["ocr_detector_gap"] == pytest.approx(0.025)
    assert run_info["latest"]["diacritic_acc"] == pytest.approx(0.985)
    assert run_info["latest"]["ctc_blank_ratio"] == pytest.approx(0.62)
    assert len(run_info["alerts"]) == 2

    axes_by_id = {ax["id"]: ax for ax in summary["readiness_radar"]["axes"]}
    real_e2e = axes_by_id["real_e2e"]
    assert real_e2e["measured"] is True
    assert real_e2e["raw_value"] == pytest.approx(334.0 / 449.0)
    assert summary["readiness_radar"]["measured_weight"] == pytest.approx(1.0)

    # 3. HTML report contains OCR top-20 table, canary stability chart, alerts panel & Go badges
    html_text = out_html.read_text(encoding="utf-8")
    assert "OCR Diagnostics" in html_text
    assert "поётъ" in html_text and "Вѣра" in html_text
    assert "ocr_detector_gap" in html_text
    assert "diacritic_acc" in html_text
    assert "ctc_blank_ratio" in html_text
    assert "Canary Real-Scan Health" in html_text
    assert "chart-canary-0" in html_text
    assert "uncertain_frac" in html_text
    assert "epoch_stability_iou" in html_text
    assert "Alerts (2)" in html_text
    assert "NAN_STEP" in html_text and "sigterm" in html_text
    assert "ep 3 / step 250" in html_text
    assert "ep 8 / step 800" in html_text
    assert "ep 2 / step 250" not in html_text
    assert "ep 7 / step 800" not in html_text
    assert "334/449" in html_text
    assert "probev36=35/36" in html_text
    assert "ort_diff=4.20e-05" in html_text
    assert "int8_Δ=-0.0040" in html_text
    assert "latency=142.5ms" in html_text
    assert "tickets: T-yo, T-slur" in html_text

    # 4. Console summary prints [go-eval] and [alerts]
    console_txt = mr.format_console_summary(summary)
    assert "[go-eval]" in console_txt
    assert "334/449" in console_txt
    assert "[alerts] 2 fired" in console_txt

    # 5. Later Go-eval record overrides earlier score on the same run_id and raises real_e2e radar score
    rc_no_html = mr.main(
        [
            "--record-go-eval",
            "--run-id",
            run_id,
            "--sosna-score",
            "410/449",
            "--runs-dir",
            str(runs_dir),
            "--registry",
            str(reg_dir),
            "--no-html",
        ]
    )
    assert rc_no_html == 0

    out_json2 = tmp_path / "summary2.json"
    rc2 = mr.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--registry",
            str(reg_dir),
            "--no-html",
            "--json-summary",
            str(out_json2),
        ]
    )
    assert rc2 == 0
    summary2 = json.loads(out_json2.read_text(encoding="utf-8"))
    axes2 = {ax["id"]: ax for ax in summary2["readiness_radar"]["axes"]}
    assert axes2["real_e2e"]["measured"] is True
    assert axes2["real_e2e"]["raw_value"] == pytest.approx(410.0 / 449.0)
    assert axes2["real_e2e"]["score"] > 0.90


def test_zero_ocr_errors_no_stale_top20_and_alert_epoch_1based(tmp_path: pathlib.Path) -> None:
    """Verify 0-error OCR stores [] (not None), never backfills stale errors, and alerts show 1-based epochs."""
    torch.manual_seed(7)
    cfg = {
        "experiment": "dieza_unet_v7_8_multitask_large",
        "phase": 3,
        "profile": "large",
        "model": {"num_classes": 32, "activation": "sigmoid", "geom_head": False, "text_head": True},
        "train": {"precision": "fp32", "epochs": 1, "batch_size": 2, "lr": 1e-4, "ema_decay": 0.9},
    }

    class _PerfectTextDataset(_MiniTextDataset):
        _WORDS = ("вераё",)

    class _NoTextDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, Any]:
            h = w = 16
            mask = torch.zeros(len(V7_CLASSES), h, w)
            mask[0] = 1.0
            return {"image": torch.rand(1, h, w), "mask": mask}

    perfect_loader = DataLoader(_PerfectTextDataset(), batch_size=2, shuffle=False, collate_fn=_mini_text_collate)
    no_text_loader = DataLoader(_NoTextDataset(), batch_size=2, shuffle=False)

    trainer = DiezaTrainer(
        model=_MiniVisionTextModel(),
        cfg=cfg,
        train_loader=perfect_loader,
        val_loader=perfect_loader,
        out_dir=tmp_path / "run_perfect_ocr",
        device="cpu",
        enable_tensorboard=False,
        enable_dvclive=False,
        enable_alerts=False,
    )
    perfect_val = trainer.validate(max_steps=2)
    assert perfect_val["cer"] == pytest.approx(0.0)
    assert perfect_val["ocr_errors_top20"] == []

    trainer.val_loader = no_text_loader
    no_ocr_val = trainer.validate(max_steps=1)
    trainer.close()
    assert no_ocr_val["cer"] is None
    assert no_ocr_val["ocr_errors_top20"] is None

    # Now check monitor_report.py backfill and HTML rendering for both new ([]) and legacy (None + cer==0.0)
    mr = _load_script_module("scripts/monitor_report.py", "monitor_report_m3_zero_ocr")
    ep_with_err = {
        "schema_version": 1,
        "metric_schema_version": 1,
        "epoch": 0,
        "global_step": 100,
        "train": {"loss": 0.4},
        "val": {"loss": 0.35, "score": 0.70},
        "anchor": {"miou_v6_core5": 0.75, "miou_v6_all23": 0.80},
        "phase_metrics": {"miou_rare": 0.70, "oracle_cer": 0.25},
        "ocr_errors_top20": [
            {"gt": "старая_ошибка", "pred": "ошипка", "char_edits": 3, "len_gt": 13, "cer": 0.2308}
        ],
    }
    ep_zero_list = {
        "schema_version": 1,
        "metric_schema_version": 1,
        "epoch": 1,
        "global_step": 200,
        "train": {"loss": 0.2},
        "val": {"loss": 0.18, "score": 0.90},
        "anchor": {"miou_v6_core5": 0.85, "miou_v6_all23": 0.88},
        "phase_metrics": {"miou_rare": 0.85, "oracle_cer": 0.0},
        "ocr_errors_top20": [],
    }
    ep_zero_legacy_none = {**ep_zero_list, "ocr_errors_top20": None}

    sum_new = mr._extract_latest_metrics_summary([ep_with_err, ep_zero_list])
    assert sum_new["oracle_cer"] == pytest.approx(0.0)
    assert sum_new["ocr_errors_top20"] == []

    sum_legacy = mr._extract_latest_metrics_summary([ep_with_err, ep_zero_legacy_none])
    assert sum_legacy["oracle_cer"] == pytest.approx(0.0)
    assert sum_legacy["ocr_errors_top20"] is None

    # End-to-end HTML check: no stale word rendered, and epoch-0 alert renders as "ep 1" (not "ep 0")
    runs_dir = tmp_path / "runs_zero_ocr"
    run_dir = runs_dir / "run_clean"
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"run_id": "run_clean", "phase": "v7.8", "experiment": "exp"}),
        encoding="utf-8",
    )
    (run_dir / "epochs.jsonl").write_text(
        json.dumps(ep_with_err, ensure_ascii=False) + "\n" + json.dumps(ep_zero_legacy_none) + "\n",
        encoding="utf-8",
    )
    (run_dir / "alerts.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp_utc": "2026-04-15T12:00:00+00:00",
                        "severity": "WARNING",
                        "event_type": "NAN_STEP",
                        "epoch": 0,
                        "global_step": 10,
                        "message": "Skipped 1 NaN/Inf optimizer step(s) at epoch 1 (step 10)",
                    }
                ),
                json.dumps(
                    {
                        "timestamp_utc": "2026-04-15T12:05:00+00:00",
                        "severity": "CRITICAL",
                        "event_type": "RED_ALERT",
                        "epoch": 0,
                        "message": "Alert on first epoch without step",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_html = tmp_path / "zero_ocr_report.html"
    assert (
        mr.main(
            [
                "--runs-dir",
                str(runs_dir),
                "--registry",
                str(tmp_path / "empty_registry"),
                "--out",
                str(out_html),
            ]
        )
        == 0
    )
    html_txt = out_html.read_text(encoding="utf-8")
    assert "oracle_cer" in html_txt
    assert "старая_ошибка" not in html_txt
    assert "<td>ep 1 / step 10</td>" in html_txt
    assert "<td>ep 1</td>" in html_txt
    assert "ep 0" not in html_txt
