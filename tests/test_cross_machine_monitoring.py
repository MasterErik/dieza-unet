"""Tests for cross-machine monitoring persistence:
- Git-backed training run evolution snapshots in ``registry/<run_id>.json``
- Fresh-machine reconstruction of curves, forecasts, backtest, scaling, and Readiness Radar
- Lightweight telemetry sync (``tb/``, ``*.jsonl``, ``*.json``) excluding weights and copyrighted scans.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import monitor_report as mr

from dieza_unet_v7.launch import (
    is_lightweight_telemetry_relpath,
    sync_telemetry_from_remote,
    sync_telemetry_to_remote,
)
from dieza_unet_v7.training.forecast import (
    append_registry_entry,
    load_expected_trajectories,
    load_registry,
    reconstruct_epoch_records_from_registry,
    record_training_run_to_registry,
)


def _create_fake_training_run(
    run_dir: Path,
    *,
    run_id: str,
    phase: str = "v7.0",
    num_epochs: int = 10,
    num_params: int = 15_914_656,
    num_train_samples: int = 8000,
    start_core5: float = 0.45,
    end_core5: float = 0.78,
    with_extra8: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "metric_schema_version": 1,
        "run_id": run_id,
        "attempt_id": 1,
        "created_at_utc": "2026-12-31T10:00:00+00:00",
        "experiment": f"dieza_{phase}",
        "phase": phase,
        "profile": "base" if num_params < 25_000_000 else "large",
        "environment": "local_64gb",
        "device": "cuda",
        "precision": "bf16",
        "num_classes": 32 if with_extra8 else 24,
        "num_params": num_params,
        "num_train_samples": num_train_samples,
        "activation": "sigmoid" if with_extra8 else "softmax",
        "geom_head": False,
        "text_head": False,
        "git_sha": "1da6078226d2",
        "git_branch": "main",
        "git_dirty": False,
        "config_path": r"C:\Users\SecretUser\private\configs\v7_0_base_dropin.yaml",
        "config_hash": "sha256:deadbeef",
        "dataset_fingerprint": "shards:80:abcdef1234567890",
        "val_fingerprint": "shards:1:813d58b193aca8e4",
        "init_mode": "scratch",
        "init_source_path": r"C:\Users\SecretUser\private\secret_ckpt.pt",
        "change_tag": f"{phase}-milestone",
        "change_category": "architecture",
        "notes": f"Training run {run_id}",
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    epoch_lines: list[str] = []
    for ep in range(num_epochs):
        frac = ep / max(1, num_epochs - 1)
        core5 = round(start_core5 + (end_core5 - start_core5) * frac, 5)
        all23 = round(min(0.95, core5 + 0.08), 5)
        t_loss = round(1.8 - 1.1 * frac, 5)
        v_loss = round(1.6 - 0.9 * frac, 5)
        pm: dict[str, Any] = {
            "miou_rare": core5,
            "per_stratum_miou_rare": {"choral": round(core5 - 0.02, 4), "keyboard": round(core5 + 0.02, 4)},
            "ocr_errors_top20": [{"gt": "Confidential lyric text", "pred": "xxx", "edits": 10, "cer": 0.9}],
        }
        if with_extra8:
            pm["miou_v7_extra8"] = round(0.50 + 0.22 * frac, 5)
            pm["overlap_pixel_f1"] = round(0.42 + 0.28 * frac, 5)
        rec = {
            "schema_version": 1,
            "metric_schema_version": 1,
            "run_id": run_id,
            "attempt_id": 1,
            "epoch": ep,
            "epochs_planned": 40,
            "epochs_completed": ep + 1,
            "global_step": (ep + 1) * 100,
            "gpu_hours_cum": round((ep + 1) * 0.25, 4),
            "train": {"loss": t_loss},
            "val": {"loss": v_loss, "score": core5, "raw_score": round(core5 - 0.005, 5), "ema_vs_raw_gap": 0.005},
            "anchor": {"miou_v6_core5": core5, "miou_v6_all23": all23},
            "phase_metrics": pm,
            "raw_stats": {"per_class": {"Sharp": {"tp": 100, "fp": 10, "fn": 15}}},
            "canary": {
                "mean_entropy": round(0.12 - 0.04 * frac, 5),
                "uncertain_frac": round(0.05 - 0.02 * frac, 5),
                "epoch_stability_iou": round(0.85 + 0.08 * frac, 5),
                "mean_fg_fraction": 0.11,
            },
            "forecast": {
                "status": "GREEN",
                "stage": "adaptive" if ep >= 6 else "warmup",
                "target_metric": "miou_v6_core5",
                "expected_now": round(core5 - 0.01, 4),
                "pred_final": round(min(0.92, end_core5 + 0.06), 4),
                "pred_final_std": 0.02,
                "z_score": 0.35,
                "gate_reach_prob": 0.88,
            },
        }
        epoch_lines.append(json.dumps(rec))
    (run_dir / "epochs.jsonl").write_text("\n".join(epoch_lines) + "\n", encoding="utf-8")
    return run_dir


def test_record_training_run_to_registry_privacy_and_compact_curve(tmp_path: Path) -> None:
    run_dir = _create_fake_training_run(tmp_path / "runs" / "v7_0_base_r1", run_id="v7_0_base_r1")
    reg_dir = tmp_path / "registry"

    reg_file, entry = record_training_run_to_registry(run_dir, reg_dir)
    assert reg_file == reg_dir / "v7_0_base_r1.json"
    assert reg_file.is_file()

    raw_text = reg_file.read_text(encoding="utf-8")
    # Privacy invariants: never persist local drive/user paths, raw_stats, or OCR lyric snippets
    assert "SecretUser" not in raw_text
    assert "secret_ckpt.pt" not in raw_text
    assert "Confidential lyric text" not in raw_text
    assert "raw_stats" not in raw_text
    assert entry["config_path"] == "configs/v7_0_base_dropin.yaml"
    assert entry["kind"] == "training_run"
    assert entry["epochs_completed"] == 10
    assert len(entry["epoch_curve"]) == 10
    assert entry["anchor"]["miou_v6_core5"] == pytest.approx(0.78, abs=1e-4)

    # Reconstructed epoch records preserve loss, anchor, phase metrics, and canary series
    recon = reconstruct_epoch_records_from_registry(entry)
    assert len(recon) == 10
    assert recon[0]["anchor"]["miou_v6_core5"] == pytest.approx(0.45, abs=1e-4)
    assert recon[-1]["anchor"]["miou_v6_core5"] == pytest.approx(0.78, abs=1e-4)
    assert recon[-1]["phase_metrics"]["per_stratum_miou_rare"]["choral"] == pytest.approx(0.76, abs=1e-4)
    assert recon[-1]["canary"]["mean_entropy"] == pytest.approx(0.08, abs=1e-4)

    # Merging a subsequent Go-eval into the same run_id preserves both entries cleanly
    mr.record_go_eval_to_registry(
        reg_dir,
        run_id="v7_0_base_r1",
        sosna_score="400/449",
        exact_measures="46/48",
        phase="v7.0",
    )
    loaded = load_registry(reg_dir)
    assert len(loaded) == 2
    assert {e["kind"] for e in loaded} == {"training_run", "go_eval"}


def test_fresh_machine_report_reconstructs_evolution_from_registry_only(tmp_path: Path) -> None:
    src_runs = tmp_path / "machine_a_runs"
    reg_dir = tmp_path / "registry"

    # Record v6 baseline + two training runs from Machine A into Git registry/
    append_registry_entry(
        reg_dir,
        {
            "kind": "onnx_baseline",
            "run_id": "dieza-unet-v6",
            "phase": "v6",
            "change_tag": "baseline-v6",
            "change_category": "baseline",
            "recorded_at_utc": "2026-12-30T10:00:00+00:00",
            "anchor": {"miou_v6_core5": 0.4425, "miou_v6_all23": 0.5360},
            "miou_rare": 0.4425,
            "sosna_score": 0.7439,
        },
    )
    r1 = _create_fake_training_run(
        src_runs / "v7_0_base_8k",
        run_id="v7_0_base_8k",
        phase="v7.0",
        num_epochs=10,
        num_params=15_914_656,
        num_train_samples=8000,
        start_core5=0.46,
        end_core5=0.76,
    )
    r2 = _create_fake_training_run(
        src_runs / "v7_5a_large_12k",
        run_id="v7_5a_large_12k",
        phase="v7.5a",
        num_epochs=10,
        num_params=41_200_000,
        num_train_samples=12000,
        start_core5=0.60,
        end_core5=0.83,
        with_extra8=True,
    )
    record_training_run_to_registry(r1, reg_dir)
    record_training_run_to_registry(r2, reg_dir)

    # Simulate Machine B: completely empty runs/, ONLY Git-tracked registry/ exists
    trajectories = load_expected_trajectories()
    registry_entries = load_registry(reg_dir)
    report = mr.analyze_runs(
        [],
        trajectories,
        registry_entries=registry_entries,
        run_backtest=True,
    )

    assert len(report["runs"]) == 2
    assert {r["run_id"] for r in report["runs"]} == {"v7_0_base_8k", "v7_5a_large_12k"}
    assert all(r["source"] == "registry" for r in report["runs"])
    assert all(r["forecast"] is not None for r in report["runs"])

    # Macro evolution timeline has v6 -> v7.0 -> v7.5a with sequential ERR and delta_logit
    timeline_ids = [n["run_id"] for n in report["macro_timeline"]]
    assert timeline_ids == ["dieza-unet-v6", "v7_0_base_8k", "v7_5a_large_12k"]
    assert report["macro_timeline"][1]["error_reduction_fact"] is not None
    assert report["macro_timeline"][1]["error_reduction_fact"] > 0.5
    assert report["macro_timeline"][2]["delta_logit"] > 0

    # Scaling law points & rolling-origin backtest work from registry alone
    assert report["scaling_points_count"] == 2
    assert report["backtest"]["num_runs"] == 2

    # Readiness Radar tracks the latest recorded training run
    assert report["readiness_radar"]["run_id"] == "v7_5a_large_12k"
    assert report["readiness_radar"]["r_total"] > 0.0

    # Console & HTML render cleanly without "No runs found."
    console = mr.format_console_summary(report)
    assert "No runs found." not in console
    assert "v7_0_base_8k" in console
    assert "v7_5a_large_12k" in console

    html_doc = mr.render_html_report(report)
    assert "v7_0_base_8k" in html_doc
    assert "v7_5a_large_12k" in html_doc
    assert "chart-fc-0" in html_doc


def test_is_lightweight_telemetry_relpath_strict_allowlist() -> None:
    # Allowed lightweight telemetry
    assert is_lightweight_telemetry_relpath("run_manifest.json")
    assert is_lightweight_telemetry_relpath("heartbeat.json")
    assert is_lightweight_telemetry_relpath("epochs.jsonl")
    assert is_lightweight_telemetry_relpath("steps.jsonl")
    assert is_lightweight_telemetry_relpath("alerts.jsonl")
    assert is_lightweight_telemetry_relpath("tb/events.out.tfevents.12345.host.1.0")
    assert is_lightweight_telemetry_relpath("dvclive/metrics.json")

    # Blocked heavy weights, staging files, copyrighted scan renders, traversal
    assert not is_lightweight_telemetry_relpath("best.pt")
    assert not is_lightweight_telemetry_relpath("last.pt")
    assert not is_lightweight_telemetry_relpath("exports/dieza-v7-vision.onnx")
    assert not is_lightweight_telemetry_relpath("canary/epoch_005_viskov.png")
    assert not is_lightweight_telemetry_relpath("visuals/epoch_005.png")
    assert not is_lightweight_telemetry_relpath("epochs.jsonl.upload_stage.1")
    assert not is_lightweight_telemetry_relpath("tb/plot.png")
    assert not is_lightweight_telemetry_relpath("../secret.json")


def test_lightweight_telemetry_sync_local_mirror_excludes_weights_and_scans(tmp_path: Path) -> None:
    machine_a = tmp_path / "machine_a_runs"
    shared_remote = tmp_path / "shared_mirror"
    machine_b = tmp_path / "machine_b_runs"

    run_a = machine_a / "v7_0_gpu64"
    (run_a / "tb").mkdir(parents=True)
    (run_a / "dvclive").mkdir(parents=True)
    (run_a / "canary").mkdir(parents=True)
    (run_a / "visuals").mkdir(parents=True)

    (run_a / "run_manifest.json").write_text('{"run_id": "v7_0_gpu64", "phase": "v7.0"}\n', encoding="utf-8")
    (run_a / "epochs.jsonl").write_text('{"epoch": 0, "val": {"loss": 1.2}}\n', encoding="utf-8")
    (run_a / "steps.jsonl").write_text('{"global_step": 1, "loss": 1.5}\n', encoding="utf-8")
    (run_a / "heartbeat.json").write_text('{"state": "finished"}\n', encoding="utf-8")
    (run_a / "alerts.jsonl").write_text('{"event_type": "INFO"}\n', encoding="utf-8")
    (run_a / "tb" / "events.out.tfevents.1").write_bytes(b"tfevents-binary-payload")
    (run_a / "dvclive" / "metrics.json").write_text('{"score": 0.75}\n', encoding="utf-8")

    # Files that MUST NOT be synced
    (run_a / "best.pt").write_bytes(b"huge-checkpoint-weights")
    (run_a / "last.pt").write_bytes(b"huge-checkpoint-weights")
    (run_a / "model.onnx").write_bytes(b"onnx-weights")
    (run_a / "canary" / "copyrighted_scan.png").write_bytes(b"secret-scan-png")
    (run_a / "visuals" / "epoch_001.png").write_bytes(b"visual-overlay-png")
    (run_a / "epochs.jsonl.upload_stage.1").write_text("temp", encoding="utf-8")

    push_res = sync_telemetry_to_remote(machine_a, shared_remote)
    assert push_res["runs"] == ["v7_0_gpu64"]
    assert push_res["files_synced"] == 7
    assert not (shared_remote / "v7_0_gpu64" / "best.pt").exists()
    assert not (shared_remote / "v7_0_gpu64" / "canary" / "copyrighted_scan.png").exists()
    assert not (shared_remote / "v7_0_gpu64" / "visuals" / "epoch_001.png").exists()
    assert (shared_remote / "v7_0_gpu64" / "tb" / "events.out.tfevents.1").is_file()

    # Incremental push skips unchanged files
    push_again = sync_telemetry_to_remote(machine_a, shared_remote)
    assert push_again["files_synced"] == 0
    assert push_again["files_skipped"] == 7

    # Pull on Machine B restores all lightweight telemetry + TensorBoard events
    pull_res = sync_telemetry_from_remote(shared_remote, machine_b)
    assert pull_res["runs"] == ["v7_0_gpu64"]
    assert pull_res["files_synced"] == 7
    assert (machine_b / "v7_0_gpu64" / "tb" / "events.out.tfevents.1").read_bytes() == b"tfevents-binary-payload"
    assert (machine_b / "v7_0_gpu64" / "epochs.jsonl").is_file()
    assert not (machine_b / "v7_0_gpu64" / "best.pt").exists()

    # Incremental pull skips unchanged files
    pull_again = sync_telemetry_from_remote(shared_remote, machine_b)
    assert pull_again["files_synced"] == 0
    assert pull_again["files_skipped"] == 7


def test_lightweight_telemetry_sync_gcs_mock(tmp_path: Path) -> None:
    store: dict[str, bytes] = {}
    now = datetime.now(UTC)

    class _FakeBlob:
        def __init__(self, name: str) -> None:
            self.name = name
            self.updated = now

        @property
        def size(self) -> int:
            return len(store.get(self.name, b""))

        def upload_from_filename(self, filename: str, timeout: float | None = None) -> None:
            _ = timeout
            store[self.name] = Path(filename).read_bytes()

        def download_to_filename(self, filename: str) -> None:
            Path(filename).write_bytes(store[self.name])

    class _FakeBucket:
        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(name)

        def list_blobs(self, prefix: str = "") -> list[_FakeBlob]:
            return [_FakeBlob(k) for k in sorted(store) if k.startswith(prefix)]

    class _FakeClient:
        def bucket(self, name: str) -> _FakeBucket:
            _ = name
            return _FakeBucket()

    fake_client = _FakeClient()

    # Seed GCS with both allowed telemetry and disallowed weights/scans
    store["runs/v7_5a_vertex/best.pt"] = b"weights"
    store["runs/v7_5a_vertex/canary/private.png"] = b"scan"

    local_a = tmp_path / "local_a"
    (local_a / "v7_5a_vertex" / "tb").mkdir(parents=True)
    (local_a / "v7_5a_vertex" / "epochs.jsonl").write_text('{"epoch": 0}\n', encoding="utf-8")
    (local_a / "v7_5a_vertex" / "tb" / "events.out.tfevents.9").write_bytes(b"ev9")
    (local_a / "v7_5a_vertex" / "last.pt").write_bytes(b"big")

    push_res = sync_telemetry_to_remote(local_a, "gs://dieza-bucket/runs", gcs_client=fake_client)
    assert push_res["files_synced"] == 2
    assert "runs/v7_5a_vertex/last.pt" not in store
    assert "runs/v7_5a_vertex/tb/events.out.tfevents.9" in store

    local_b = tmp_path / "local_b"
    pull_res = sync_telemetry_from_remote("gs://dieza-bucket/runs", local_b, gcs_client=fake_client)
    assert pull_res["runs"] == ["v7_5a_vertex"]
    assert pull_res["files_synced"] == 2
    assert (local_b / "v7_5a_vertex" / "tb" / "events.out.tfevents.9").read_bytes() == b"ev9"
    assert not (local_b / "v7_5a_vertex" / "best.pt").exists()
    assert not (local_b / "v7_5a_vertex" / "canary" / "private.png").exists()


def test_cli_record_run_and_telemetry_push_pull(tmp_path: Path) -> None:
    runs_a = tmp_path / "runs_a"
    run_dir = _create_fake_training_run(runs_a / "v7_0_cli_run", run_id="v7_0_cli_run", num_epochs=6)
    (run_dir / "tb").mkdir()
    (run_dir / "tb" / "events.out.tfevents.42").write_bytes(b"tb42")
    (run_dir / "best.pt").write_bytes(b"ckpt")

    reg_dir = tmp_path / "registry"
    mirror = tmp_path / "mirror"
    runs_b = tmp_path / "runs_b"
    out_html = tmp_path / "fresh_report.html"

    # 1. Record run into Git registry/ via CLI
    rc1 = mr.main(
        [
            "--record-run",
            str(run_dir),
            "--registry",
            str(reg_dir),
            "--no-html",
        ]
    )
    assert rc1 == 0
    assert (reg_dir / "v7_0_cli_run.json").is_file()

    # 2. Push lightweight telemetry from Machine A to mirror
    rc2 = mr.main(
        [
            "--runs-dir",
            str(runs_a),
            "--push-telemetry",
            str(mirror),
            "--no-html",
        ]
    )
    assert rc2 == 0
    assert (mirror / "v7_0_cli_run" / "tb" / "events.out.tfevents.42").is_file()
    assert not (mirror / "v7_0_cli_run" / "best.pt").exists()

    # 3. Pull lightweight telemetry on Machine B + generate HTML report
    rc3 = mr.main(
        [
            "--runs-dir",
            str(runs_b),
            "--registry",
            str(reg_dir),
            "--pull-telemetry",
            str(mirror),
            "--backtest",
            "--out",
            str(out_html),
        ]
    )
    assert rc3 == 0
    assert (runs_b / "v7_0_cli_run" / "tb" / "events.out.tfevents.42").is_file()
    assert out_html.is_file()
    assert "v7_0_cli_run" in out_html.read_text(encoding="utf-8")
