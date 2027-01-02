"""Comprehensive regression tests covering all 10 monitoring review invariants (docs/MONITORING.md §6).

Points covered:
  1. prepare_pdmx.py shard resume integrity (2 scores x 3 pages, shard_size=4; interrupt
     after shard write, interrupt between .tar write and state log append, stale ok=True
     vs ok=False reconciliation, atomic .tar.tmp writes).
  2. trainer.py & monitoring.py counters (early SIGTERM epochs_completed < epochs_planned,
     attempt_id increment on resume, NaN/Inf overflow skipping EMA & global_step while
     incrementing microbatch_step & skipped_steps, steps.jsonl/epochs.jsonl provenance).
  3. HeartbeatTracker, check_run_watchdog, and GCSCheckpointSyncer failure observability
     into HeartbeatTracker + AlertSink without crashing training.
  4. Retrospective recomputation raw_stats completeness & boundaries (§3.1).
  5. Permutation & batch-size invariance in DiezaTrainer.validate() across OMR, 8-ch
     geometry, and OCR metrics + Nikolai's 1/1 vs 0/99 micro-aggregation counterexample.
  6. monitor_report.py --record-go-eval Model vs MusicXML E2E breakdown, provenance,
     Readiness Radar Axis 5, console output, and HTML rendering.
  7. Crash vs diagnostic separation (1-char word on 32 timesteps NOT CTC collapse; true
     collapse & +30% finite val_loss spike -> YELLOW_DIAGNOSTIC; NaN/Inf -> RED_DIVERGENCE;
     non-finite checkpoint guard preserving valid last.pt & best.pt and aborting cleanly).
  8. Warmup status (v8.0 10-epoch run at epoch 4), advisory YELLOW_CHECK_GATE vs strict
     RED_UNDERPERFORM, and rolling-origin forecast backtesting (25%/40%/60%).
  9. Scaling law E(N, D) 2x2 factorial deltas & >=6-point guard.
 10. Per-run registry/<run_id>.json storage, aggregation, legacy .jsonl compatibility,
     and git check-ignore verification that registry/ is not ignored by .gitignore.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dieza_unet_v7.constants import CHORAL_ALPHABET, TARGET_INTERLINE, V7_CLASSES
from dieza_unet_v7.data.dataset import read_webdataset_shard
from dieza_unet_v7.launch import GCSCheckpointSyncer
from dieza_unet_v7.training import (
    AlertSink,
    DiezaTrainer,
    GeometryAccumulator,
    HeartbeatTracker,
    aggregate_backtest_reports,
    append_registry_entry,
    backtest_run_forecast,
    check_run_watchdog,
    compute_cer_wer,
    compute_ctc_blank_ratio,
    compute_ctc_empty_pred_ratio,
    compute_scaling_2x2_deltas,
    ctc_greedy_decode,
    eval_prior_curve,
    eval_weibull,
    evaluate_run_forecast,
    fit_scaling_law_nd,
    load_expected_trajectories,
    load_registry,
    recompute_epoch_metrics,
    resolve_phase_config,
)


def _load_script_module(script_rel: str, module_name: str):
    script_path = REPO_ROOT / script_rel
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Point #1: prepare_pdmx.py shard resume integrity & atomic .tar.tmp writes
# ---------------------------------------------------------------------------


class _SimulatedInterrupt(RuntimeError):
    """Deterministic crash injected to test shard-build resume safety."""


def _make_fake_mxl_tar_and_manifest(
    root: Path,
    score_specs: list[tuple[str, str]],
) -> tuple[Path, Path]:
    """Create a synthetic manifest.csv and mxl.tar.gz matching ``score_specs = [(song_id, split), ...]``."""
    tar_gz = root / "mxl.tar.gz"
    rows: list[dict[str, str]] = []
    with tarfile.open(tar_gz, "w:gz") as tf:
        for idx, (song_id, split) in enumerate(score_specs):
            rel_mxl = f"mxl/{idx}/{song_id}.mxl"
            payload = f"FAKE-MXL-{song_id}".encode()
            info = tarfile.TarInfo(name=rel_mxl)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
            rows.append({"song_id": song_id, "mxl": rel_mxl, "split": split, "stratum": "choral"})
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest, tar_gz


def _make_fake_render_worker(pages_per_score: int = 3, fail_ids: set[str] | None = None):
    """Return a deterministic fake ``_render_score_worker`` generating lightweight 3-page scores."""
    fail_set = fail_ids or set()
    called_score_ids: list[str] = []

    def _worker(task: tuple[Any, ...]) -> tuple[str, str, list[dict[str, Any]], str | None]:
        _mxl_bytes, score_id, split_name = task[0], str(task[1]), str(task[2])
        called_score_ids.append(score_id)
        if score_id in fail_set or any(score_id.startswith(f"{fid}_") for fid in fail_set):
            return score_id, split_name, [], "Simulated Verovio native crash"
        samples: list[dict[str, Any]] = []
        for p in range(1, pages_per_score + 1):
            img = np.full((16, 16), 240 - p * 10, dtype=np.uint8)
            mask_u32 = np.ones((16, 16), dtype=np.uint32)
            mask_u32[2:5, 2:5] = np.uint32(1 << 9)  # Sharp
            samples.append(
                {
                    "key": f"{score_id}_p{p:03d}",
                    "image": img,
                    "mask_u32": mask_u32,
                    "meta": {"score_id": score_id, "page_idx": p, "split": split_name},
                }
            )
        return score_id, split_name, samples, None

    return _worker, called_score_ids


def _collect_all_shard_keys(out_dir: Path, split: str = "train") -> list[str]:
    keys: list[str] = []
    sp_dir = out_dir / split
    if not sp_dir.is_dir():
        return keys
    for tar_fp in sorted(sp_dir.glob(f"{split}-*.tar")):
        for sample in read_webdataset_shard(tar_fp):
            keys.append(str(sample["key"]))
    return keys


def test_point1_prepare_pdmx_interrupt_after_first_shard_resume_exact_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point #1 Scenario 1A: 2 scores x 3 pages, shard_size=4 + interrupt right after first shard."""
    pm = _load_script_module("scripts/prepare_pdmx.py", "prepare_pdmx_p1a")
    manifest, mxl_tar = _make_fake_mxl_tar_and_manifest(
        tmp_path,
        [("scoreA", "train"), ("scoreB", "train")],
    )
    out_dir = tmp_path / "shards_1a"

    worker, _ = _make_fake_render_worker(pages_per_score=3)
    monkeypatch.setattr(pm, "_render_score_worker", worker)

    # First verify clean single-pass: rendered_pages == persisted_pages == 6, 0 .tmp leftovers
    clean_out = tmp_path / "shards_1a_clean"
    summary_clean = pm.build_pdmx_shards(
        manifest,
        mxl_tar,
        clean_out,
        shard_size=4,
        workers=1,
        resume=True,
    )
    assert summary_clean["total_rendered_pages"] == 6
    assert summary_clean["total_persisted_pages"] == 6
    clean_keys = _collect_all_shard_keys(clean_out, "train")
    assert len(clean_keys) == 6
    assert len(set(clean_keys)) == 6
    assert list(clean_out.rglob("*.tmp")) == []

    # Scenario 1A-i: 2 scores x 3 pages, shard_size=4; interrupt immediately after first shard + state write
    orig_append = pm._append_jsonl_records
    crash_fired = {"done": False}

    def _interrupt_after_first_commit(state_path: Path, records: list[dict[str, Any]]) -> None:
        orig_append(state_path, records)
        if not crash_fired["done"]:
            crash_fired["done"] = True
            raise _SimulatedInterrupt("Crash right after first shard commit")

    monkeypatch.setattr(pm, "_append_jsonl_records", _interrupt_after_first_commit)
    with pytest.raises(_SimulatedInterrupt):
        pm.build_pdmx_shards(manifest, mxl_tar, out_dir, shard_size=4, workers=1, resume=True)

    # Restore normal state append and resume
    monkeypatch.setattr(pm, "_append_jsonl_records", orig_append)
    resumed_summary = pm.build_pdmx_shards(
        manifest,
        mxl_tar,
        out_dir,
        shard_size=4,
        workers=1,
        resume=True,
    )
    keys_1a = _collect_all_shard_keys(out_dir, "train")
    assert len(keys_1a) == 6, f"Expected 6 pages, got {keys_1a}"
    assert len(set(keys_1a)) == 6, f"Duplicate pages detected: {keys_1a}"
    assert resumed_summary["total_persisted_pages"] == 6
    assert list(out_dir.rglob("*.tmp")) == []

    # Scenario 1A-ii: interrupt after shard 0 when scoreB still remains (shard_size=3 -> 2 shards)
    out_dir_2 = tmp_path / "shards_1a_two_shards"
    worker2, called2 = _make_fake_render_worker(pages_per_score=3)
    monkeypatch.setattr(pm, "_render_score_worker", worker2)
    crash2 = {"done": False}

    def _interrupt_after_shard0(state_path: Path, records: list[dict[str, Any]]) -> None:
        orig_append(state_path, records)
        if not crash2["done"]:
            crash2["done"] = True
            raise _SimulatedInterrupt("Crash right after shard 0 (scoreA)")

    monkeypatch.setattr(pm, "_append_jsonl_records", _interrupt_after_shard0)
    with pytest.raises(_SimulatedInterrupt):
        pm.build_pdmx_shards(manifest, mxl_tar, out_dir_2, shard_size=3, workers=1, resume=True)

    assert len(_collect_all_shard_keys(out_dir_2, "train")) == 3

    monkeypatch.setattr(pm, "_append_jsonl_records", orig_append)
    sum_resumed_2 = pm.build_pdmx_shards(
        manifest,
        mxl_tar,
        out_dir_2,
        shard_size=3,
        workers=1,
        resume=True,
    )
    keys_2 = _collect_all_shard_keys(out_dir_2, "train")
    assert len(keys_2) == 6
    assert len(set(keys_2)) == 6
    assert sum_resumed_2["total_rendered_pages"] == 3  # Only scoreB rendered on resume
    assert sum_resumed_2["total_persisted_pages"] == 6
    assert sum_resumed_2["skipped_resumed"] == 1
    assert len(called2) == 2  # scoreA once in run 1 + scoreB once in run 2
    assert list(out_dir_2.rglob("*.tmp")) == []


def test_point1_prepare_pdmx_interrupt_between_tar_and_state_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point #1 Scenario 1B: crash between writing .tar shard and appending completed_scores.jsonl."""
    pm = _load_script_module("scripts/prepare_pdmx.py", "prepare_pdmx_p1b")
    manifest, mxl_tar = _make_fake_mxl_tar_and_manifest(
        tmp_path,
        [("scoreA", "train"), ("scoreB", "train")],
    )
    out_dir = tmp_path / "shards_1b"

    worker, called = _make_fake_render_worker(pages_per_score=3)
    monkeypatch.setattr(pm, "_render_score_worker", worker)

    orig_append = pm._append_jsonl_records

    def _crash_before_state_append(state_path: Path, records: list[dict[str, Any]]) -> None:
        raise _SimulatedInterrupt("Crash after .tar write, before state JSONL append")

    monkeypatch.setattr(pm, "_append_jsonl_records", _crash_before_state_append)
    with pytest.raises(_SimulatedInterrupt):
        pm.build_pdmx_shards(manifest, mxl_tar, out_dir, shard_size=4, workers=1, resume=True)

    # Shard .tar exists on disk, while completed_scores.jsonl is absent/empty
    assert (out_dir / "train" / "train-000000.tar").is_file()
    state_path = out_dir / "completed_scores.jsonl"
    assert not state_path.exists() or state_path.read_text(encoding="utf-8").strip() == ""
    assert len(called) == 2

    # Resume reconciles from closed .tar shards, backfills state, and creates 0 duplicates
    monkeypatch.setattr(pm, "_append_jsonl_records", orig_append)
    called_before_resume = len(called)
    summary = pm.build_pdmx_shards(manifest, mxl_tar, out_dir, shard_size=4, workers=1, resume=True)

    keys = _collect_all_shard_keys(out_dir, "train")
    assert len(keys) == 6
    assert len(set(keys)) == 6
    assert summary["total_persisted_pages"] == 6
    assert summary["reconciled_from_shards"] == 2
    assert summary["succeeded_scores"] == 2
    assert summary["total_rendered_pages"] == 0
    assert len(called) == called_before_resume  # Neither score re-rendered!
    assert state_path.is_file()
    state_lines = [json.loads(ln) for ln in state_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(state_lines) == 2
    assert all(rec["ok"] is True and rec.get("reconciled") is True for rec in state_lines)
    assert list(out_dir.rglob("*.tmp")) == []


def test_point1_prepare_pdmx_stale_ok_true_rerendered_and_ok_false_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point #1 Scenario 1C & atomic .tar.tmp: stale ok=True re-rendered; ok=False stays skipped."""
    pm = _load_script_module("scripts/prepare_pdmx.py", "prepare_pdmx_p1c")
    manifest, mxl_tar = _make_fake_mxl_tar_and_manifest(
        tmp_path,
        [("scoreA", "train"), ("scoreB", "train"), ("scoreCrash", "train")],
    )
    out_dir = tmp_path / "shards_1c"

    # Seed shard 0 containing ONLY scoreA_0 (3 pages)
    worker_seed, _ = _make_fake_render_worker(pages_per_score=3)
    _, _, score_a_samples, _ = worker_seed((b"", "scoreA_0", "train"))
    pm.write_webdataset_shard(out_dir / "train" / "train-000000.tar", score_a_samples)

    # Also drop a stale leftover .tar.tmp file to verify _inspect_existing_shards ignores it
    stale_tmp = out_dir / "train" / "train-000001.tar.tmp"
    stale_tmp.write_bytes(b"CORRUPT PARTIAL WRITE")

    # Seed completed_scores.jsonl with:
    #   - scoreA_0: ok=True (actually present on disk)
    #   - scoreB_1: ok=True (STALE — NOT present in any closed .tar!)
    #   - scoreCrash_2: ok=False (known crash — MUST stay skipped!)
    state_path = out_dir / "completed_scores.jsonl"
    pm._append_jsonl_records(
        state_path,
        [
            {"score_id": "scoreA_0", "split": "train", "ok": True, "pages": 3, "shard": "train/train-000000.tar"},
            {"score_id": "scoreB_1", "split": "train", "ok": True, "pages": 3, "shard": "train/train-000000.tar"},
            {"score_id": "scoreCrash_2", "split": "train", "ok": False, "pages": 0},
        ],
    )

    worker_run, called = _make_fake_render_worker(pages_per_score=3)
    monkeypatch.setattr(pm, "_render_score_worker", worker_run)

    summary = pm.build_pdmx_shards(manifest, mxl_tar, out_dir, shard_size=4, workers=1, resume=True)

    # Only scoreB_1 should have been re-rendered; scoreA_0 and scoreCrash_2 were skipped
    assert called == ["scoreB_1"]
    assert summary["stale_state_records"] == 1
    assert summary["skipped_resumed"] == 2  # scoreA_0 + scoreCrash_2
    assert summary["total_rendered_pages"] == 3
    assert summary["total_persisted_pages"] == 6

    keys = _collect_all_shard_keys(out_dir, "train")
    assert len(keys) == 6
    assert len(set(keys)) == 6
    assert all(k.startswith(("scoreA_0_p", "scoreB_1_p")) for k in keys)

    # Also test partial-shard recovery (4 pages on disk: 3 of scoreA + 1 of scoreB, state claims scoreB=3)
    partial_dir = tmp_path / "shards_1c_partial"
    _, _, score_b_samples, _ = worker_seed((b"", "scoreB_1", "train"))
    pm.write_webdataset_shard(
        partial_dir / "train" / "train-000000.tar",
        score_a_samples + score_b_samples[:1],
    )
    pm._append_jsonl_records(
        partial_dir / "completed_scores.jsonl",
        [
            {"score_id": "scoreA_0", "split": "train", "ok": True, "pages": 3, "shard": "train/train-000000.tar"},
            {"score_id": "scoreB_1", "split": "train", "ok": True, "pages": 3, "shard": "train/train-000000.tar"},
            {"score_id": "scoreCrash_2", "split": "train", "ok": False, "pages": 0},
        ],
    )
    worker_partial, called_partial = _make_fake_render_worker(pages_per_score=3)
    monkeypatch.setattr(pm, "_render_score_worker", worker_partial)
    sum_partial = pm.build_pdmx_shards(manifest, mxl_tar, partial_dir, shard_size=4, workers=1, resume=True)
    assert called_partial == ["scoreB_1"]
    assert sum_partial["stale_state_records"] == 1
    assert sum_partial["total_persisted_pages"] == 6
    partial_keys = _collect_all_shard_keys(partial_dir, "train")
    assert len(partial_keys) == 6
    assert len(set(partial_keys)) == 6

    # Verify atomic write cleans up .tar.tmp on mid-write failure without leaving corrupt .tar
    atomic_target = tmp_path / "atomic_fail" / "train-000000.tar"

    def _boom_raw(path: Path, samples: Any) -> Path:
        Path(path).write_bytes(b"half-written")
        raise OSError("Simulated disk full mid-tar write")

    monkeypatch.setattr(pm, "_write_webdataset_shard_raw", _boom_raw)
    with pytest.raises(OSError, match="Simulated disk full"):
        pm.write_webdataset_shard(atomic_target, score_a_samples)
    assert not atomic_target.exists()
    assert not atomic_target.with_name(f"{atomic_target.name}.tmp").exists()


# ---------------------------------------------------------------------------
# Point #2: trainer.py & monitoring.py counters, SIGTERM, attempt_id, overflow
# ---------------------------------------------------------------------------


class _SimpleSegModel(nn.Module):
    def __init__(self, num_classes: int = 24) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.omr_head = nn.Conv2d(8, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.omr_head(torch.relu(self.encoder(x)))}


def _make_simple_seg_batches(num_batches: int = 2, batch_size: int = 2, size: int = 16) -> list[dict[str, Any]]:
    torch.manual_seed(123)
    batches: list[dict[str, Any]] = []
    for _ in range(num_batches):
        imgs = torch.rand(batch_size, 1, size, size)
        masks = torch.zeros(batch_size, size, size, dtype=torch.long)
        masks[:, 2:6, 2:6] = 9   # Sharp
        masks[:, 8:12, 8:12] = 10  # Flat
        batches.append({"image": imgs, "mask": masks})
    return batches


def _simple_v70_cfg(epochs: int = 5) -> dict[str, Any]:
    return {
        "experiment": "dieza_unet_v7_0_base",
        "phase": 1,
        "profile": "base",
        "model": {"num_classes": 24, "activation": "softmax"},
        "train": {
            "epochs": epochs,
            "lr": 1e-3,
            "precision": "fp32",
            "ema_decay": 0.5,
            "focal_weight": 1.0,
            "tversky_weight": 0.0,
        },
    }


def test_point2_sigterm_epochs_completed_attempt_id_and_jsonl_provenance(tmp_path: Path) -> None:
    """Point #2: SIGTERM returns accurate epochs_completed < epochs_planned, attempt_id increments on resume."""
    batches = _make_simple_seg_batches(num_batches=2, batch_size=2)

    # Case A: interrupted mid-epoch 0 of 5 -> epochs_completed == 0
    out_ep0 = tmp_path / "run_interrupt_ep0"

    class _StopInEpochLoader:
        def __init__(self, inner: list[dict[str, Any]], tr: DiezaTrainer, stop_on_call: int) -> None:
            self._inner = inner
            self._tr = tr
            self._stop_on_call = stop_on_call
            self._calls = 0

        def __len__(self) -> int:
            return len(self._inner)

        def __iter__(self):
            self._calls += 1
            for idx, batch in enumerate(self._inner):
                yield batch
                if self._calls == self._stop_on_call and idx == 0:
                    self._tr.request_stop()

    tr0 = DiezaTrainer(
        model=_SimpleSegModel(),
        cfg=_simple_v70_cfg(epochs=5),
        train_loader=batches,
        val_loader=batches,
        out_dir=out_ep0,
        device="cpu",
        enable_tensorboard=False,
        enable_alerts=True,
        step_log_every=1,
    )
    tr0.train_loader = _StopInEpochLoader(batches, tr0, stop_on_call=1)
    sum0 = tr0.fit(epochs=5)
    tr0.close()

    assert sum0["interrupted"] is True
    assert sum0["epochs_planned"] == 5
    assert sum0["epochs_completed"] == 0
    assert sum0["epochs_completed_this_attempt"] == 0
    assert sum0["attempt_id"] == 1

    # Case B: interrupted mid-epoch 1 of 5 -> epochs_completed == 1, then resume -> attempt_id == 2
    out_ep1 = tmp_path / "run_interrupt_ep1"
    tr1 = DiezaTrainer(
        model=_SimpleSegModel(),
        cfg=_simple_v70_cfg(epochs=5),
        train_loader=batches,
        val_loader=batches,
        out_dir=out_ep1,
        device="cpu",
        enable_tensorboard=False,
        enable_alerts=True,
        step_log_every=1,
    )
    tr1.train_loader = _StopInEpochLoader(batches, tr1, stop_on_call=2)
    sum1 = tr1.fit(epochs=5)
    tr1.close()

    assert sum1["interrupted"] is True
    assert sum1["epochs_planned"] == 5
    assert sum1["epochs_completed"] == 1
    assert sum1["epochs_completed_this_attempt"] == 1
    assert sum1["attempt_id"] == 1

    # Resume attempt 2 to completion
    tr2 = DiezaTrainer(
        model=_SimpleSegModel(),
        cfg=_simple_v70_cfg(epochs=5),
        train_loader=batches,
        val_loader=batches,
        out_dir=out_ep1,
        device="cpu",
        enable_tensorboard=False,
        enable_alerts=True,
        step_log_every=1,
    )
    tr2.resume_from(out_ep1 / "last.pt")
    assert tr2.attempt_id == 2
    sum2 = tr2.fit(epochs=5)
    tr2.close()

    assert sum2["interrupted"] is False
    assert sum2["attempt_id"] == 2
    assert sum2["epochs_planned"] == 5
    assert sum2["epochs_completed"] == 5
    assert sum2["epochs_completed_this_attempt"] == 4

    # Verify steps.jsonl & epochs.jsonl contain run_id, attempt_id, timestamp_utc, microbatch_step
    for fname in ("steps.jsonl", "epochs.jsonl"):
        rows = [
            json.loads(line)
            for line in (out_ep1 / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) >= 2
        attempts_seen = set()
        for row in rows:
            assert row["run_id"] == "run_interrupt_ep1"
            assert isinstance(row["attempt_id"], int) and row["attempt_id"] >= 1
            attempts_seen.add(row["attempt_id"])
            assert isinstance(row["timestamp_utc"], str) and len(row["timestamp_utc"]) > 10
            parsed_dt = datetime.fromisoformat(row["timestamp_utc"])
            assert parsed_dt.tzinfo is not None
            assert isinstance(row["microbatch_step"], int) and row["microbatch_step"] >= 1
        assert attempts_seen == {1, 2}


def test_point2_nan_inf_overflow_skips_ema_and_global_step_increments_microbatch_and_skipped(
    tmp_path: Path,
) -> None:
    """Point #2: Forced NaN/Inf gradient overflow skips EMA & global_step, increments skipped & microbatch."""
    batches = _make_simple_seg_batches(num_batches=1, batch_size=2)
    trainer = DiezaTrainer(
        model=_SimpleSegModel(),
        cfg=_simple_v70_cfg(epochs=1),
        train_loader=batches,
        val_loader=batches,
        out_dir=tmp_path / "run_overflow",
        device="cpu",
        enable_tensorboard=False,
        enable_alerts=False,
        step_log_every=1,
    )

    # First perform one valid step so EMA & global_step advance to 1
    out = trainer.model(batches[0]["image"])
    loss = trainer.criterion(out, batches[0])["loss"]
    loss.backward()
    trainer.microbatch_step += 1
    ok_info = trainer._optimizer_step()
    assert ok_info["step_skipped"] is False
    assert trainer.global_step == 1
    assert trainer.ema.num_updates == 1
    assert trainer.skipped_steps == 0
    assert trainer.microbatch_step == 1

    # Snapshot EMA weights before forced overflow
    ema_before = {k: v.detach().clone() for k, v in trainer.ema.module.state_dict().items()}

    # Inject NaN gradient directly and invoke _optimizer_step()
    out2 = trainer.model(batches[0]["image"])
    trainer.criterion(out2, batches[0])["loss"].backward()
    first_param = next(trainer.model.parameters())
    assert first_param.grad is not None
    first_param.grad.fill_(float("nan"))
    trainer.microbatch_step += 1
    nan_info = trainer._optimizer_step()

    assert nan_info["step_skipped"] is True
    assert nan_info["nan_skipped"] == 1
    assert trainer.global_step == 1          # MUST NOT increment
    assert trainer.ema.num_updates == 1      # MUST NOT increment
    assert trainer.skipped_steps == 1        # MUST increment
    assert trainer.microbatch_step == 2      # MUST increment
    for k, prev_t in ema_before.items():
        assert torch.equal(trainer.ema.module.state_dict()[k], prev_t)

    # Also test Inf gradient through full train_epoch()
    def _inject_inf_hook(grad: torch.Tensor) -> torch.Tensor:
        return torch.full_like(grad, float("inf"))

    handle = first_param.register_hook(_inject_inf_hook)
    try:
        trainer.train_epoch(epoch=0, max_steps=1)
    finally:
        handle.remove()
        trainer.close()

    assert trainer.global_step == 1          # Still 1
    assert trainer.ema.num_updates == 1      # Still 1
    assert trainer.skipped_steps == 2        # Incremented to 2
    assert trainer.microbatch_step == 3      # Incremented to 3


# ---------------------------------------------------------------------------
# Point #3: HeartbeatTracker, check_run_watchdog, GCSCheckpointSyncer
# ---------------------------------------------------------------------------


def test_point3_heartbeat_tracker_and_external_watchdog_states(tmp_path: Path) -> None:
    """Point #3: HeartbeatTracker atomic writes + check_run_watchdog state discrimination."""
    base_time = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    now_holder = {"dt": base_time, "mono": 100.0}

    run_dir = tmp_path / "run_hb"
    hb = HeartbeatTracker(
        run_dir,
        run_id="run_hb",
        attempt_id=1,
        min_write_interval_sec=10.0,
        clock=lambda: now_holder["mono"],
        now_fn=lambda: now_holder["dt"],
    )
    assert hb.heartbeat_path.is_file()
    assert not hb.heartbeat_path.with_name("heartbeat.json.tmp").exists()

    # Transition init -> train and record a successful sync
    now_holder["dt"] = base_time + timedelta(seconds=30)
    now_holder["mono"] = 130.0
    hb.update(state="train", epoch=1, global_step=50, microbatch_step=52)
    hb.record_sync_result(ok=True, epoch=1, global_step=50)

    # Fresh train heartbeat -> OK
    wd_ok = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(seconds=120),
    )
    assert wd_ok["status"] == "OK"
    assert wd_ok["is_alert"] is False
    assert wd_ok["sync_ok_count"] == 1
    assert wd_ok["last_synced_ckpt_step"] == 50

    # Train stall (> 900s) -> ALERT_STALLED
    wd_train_stall = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(seconds=30 + 1000),
    )
    assert wd_train_stall["status"] == "ALERT_STALLED"
    assert wd_train_stall["is_alert"] is True

    # Validate state between train_stall_sec (900) and validate_stall_sec (1800) -> WARN_SLOW_VALIDATE (NOT ALERT_STALLED)
    now_holder["dt"] = base_time + timedelta(seconds=100)
    now_holder["mono"] = 200.0
    hb.update(state="validate", epoch=1, global_step=50, microbatch_step=52)
    wd_slow_val = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(seconds=100 + 1200),
    )
    assert wd_slow_val["status"] == "WARN_SLOW_VALIDATE"
    assert wd_slow_val["is_alert"] is False

    # Validate exceeding validate_stall_sec (1800) -> ALERT_STALLED
    wd_val_stall = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(seconds=100 + 2000),
    )
    assert wd_val_stall["status"] == "ALERT_STALLED"
    assert wd_val_stall["is_alert"] is True

    # Sync failing while training progresses -> WARN_SYNC_FAILING
    now_holder["dt"] = base_time + timedelta(seconds=300)
    now_holder["mono"] = 400.0
    hb.update(state="train", epoch=2, global_step=80, microbatch_step=82)
    hb.record_sync_result(ok=False, epoch=2, global_step=80, error=RuntimeError("503 from gs://priv/secret.pt"))
    wd_sync_fail = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(seconds=360),
    )
    assert wd_sync_fail["status"] == "WARN_SYNC_FAILING"
    assert wd_sync_fail["is_alert"] is False
    assert wd_sync_fail["sync_consecutive_failures"] == 1
    assert "priv/secret" not in str(wd_sync_fail["last_sync_error"])

    # Sync stale (> 3600s since last_synced_ckpt_utc at t=+30s) while train progress is fresh -> ALERT_SYNC_STALE
    now_holder["dt"] = base_time + timedelta(seconds=4000)
    now_holder["mono"] = 4100.0
    hb.update(state="train", epoch=3, global_step=120, microbatch_step=125)
    wd_sync_stale = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(seconds=4030),
    )
    assert wd_sync_stale["status"] == "ALERT_SYNC_STALE"
    assert wd_sync_stale["is_alert"] is True

    # Terminal finished state stays FINISHED (not an alert) even hours later
    now_holder["dt"] = base_time + timedelta(seconds=4100)
    now_holder["mono"] = 4200.0
    hb.update(state="finished", epoch=3, global_step=120, microbatch_step=125)
    wd_done = check_run_watchdog(
        run_dir,
        train_stall_sec=900.0,
        validate_stall_sec=1800.0,
        sync_stale_sec=3600.0,
        now_utc=base_time + timedelta(days=2),
    )
    assert wd_done["status"] == "FINISHED"
    assert wd_done["is_alert"] is False
    assert list(run_dir.glob("*.tmp")) == []


def test_point3_gcs_syncer_failure_surfaces_to_heartbeat_and_alerts_without_crashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point #3: GCSCheckpointSyncer surfaces sync failures into HeartbeatTracker + AlertSink safely."""
    batches = _make_simple_seg_batches(num_batches=1, batch_size=2)
    run_dir = tmp_path / "run_sync_fail"
    remote_dir = tmp_path / "remote_mirror"
    webhooks: list[dict[str, Any]] = []

    trainer = DiezaTrainer(
        model=_SimpleSegModel(),
        cfg=_simple_v70_cfg(epochs=2),
        train_loader=batches,
        val_loader=batches,
        out_dir=run_dir,
        device="cpu",
        enable_tensorboard=False,
        enable_alerts=True,
    )
    assert trainer.metrics_logger.alert_sink is not None
    trainer.metrics_logger.alert_sink.webhook_url = "https://hooks.example.test/sync"
    trainer.metrics_logger.alert_sink._http_sender = lambda _u, payload, _t: webhooks.append(payload)

    syncer = GCSCheckpointSyncer(remote_dir, on_sync_result=trainer.record_remote_sync)
    orig_upload = syncer.upload_file
    fail_mode = {"fail": True}

    def _flaky_upload(local_path: str | Path, rel_name: str | None = None) -> None:
        if fail_mode["fail"]:
            raise RuntimeError("GCS 503 uploading C:\\private\\holdout\\scan.png to gs://secret-bucket/run")
        orig_upload(local_path, rel_name=rel_name)

    monkeypatch.setattr(syncer, "upload_file", _flaky_upload)

    def _ckpt_cb(last_path: Path, is_best: bool, epoch: int, _rec: dict[str, Any]) -> None:
        syncer.sync_checkpoint_async(
            last_path,
            is_best=is_best,
            epoch=epoch,
            global_step=trainer.global_step,
        )
        # Wait deterministically without crashing training
        syncer.flush(timeout_sec=5.0)
        # Flip to healthy before epoch 1 finishes
        fail_mode["fail"] = False

    trainer.checkpoint_callback = _ckpt_cb
    summary = trainer.fit(epochs=2)
    syncer.close(timeout_sec=5.0)
    trainer.close()

    # Training completed cleanly despite epoch 0 sync outage!
    assert summary["epochs_completed"] == 2
    assert summary["interrupted"] is False

    # Syncer recovered on epoch 1 after recording failure on epoch 0
    sync_status = syncer.get_sync_status()
    assert sync_status["sync_ok_count"] == 1
    assert sync_status["consecutive_failures"] == 0
    assert (remote_dir / "last.pt").is_file()

    # AlertSink emitted sanitized sync_failed alert on epoch 0 (no private paths or buckets)
    alerts = [
        json.loads(line)
        for line in (run_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sync_alerts = [a for a in alerts if a["event_type"] == "sync_failed"]
    assert len(sync_alerts) == 1
    raw_alert_str = json.dumps(sync_alerts[0], ensure_ascii=False)
    assert "holdout" not in raw_alert_str
    assert "secret-bucket" not in raw_alert_str
    assert len(webhooks) >= 1

    # Heartbeat reflects recovered sync state and terminal finished state
    hb_data = json.loads((run_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb_data["state"] == "finished"
    assert hb_data["sync_ok_count"] == 1
    assert hb_data["sync_consecutive_failures"] == 0
    assert hb_data["last_synced_ckpt_epoch"] == 1


# ---------------------------------------------------------------------------
# Point #4 & Point #5: Raw stats recomputation + Permutation & batch-size invariance
# ---------------------------------------------------------------------------


class _DeterministicMultiTaskModel(nn.Module):
    """Per-sample deterministic multi-task model (OMR 32-ch + Geom 8-ch + OCR CTC) with zero cross-sample leakage."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.c2i = {ch: i for i, ch in enumerate(CHORAL_ALPHABET)}
        # 6 distinct per-sample text prediction templates (varying blanks, empty preds, diacritics)
        self._box_patterns: list[list[int]] = [
            [0, self.c2i["в"], 0, self.c2i["ѣ"], 0, self.c2i["р"], 0, self.c2i["а"], 0, 0],  # "вѣра"
            [0, self.c2i["п"], 0, self.c2i["о"], 0, self.c2i["е"], 0, self.c2i["т"], 0, 0],  # "поет" (missed ё)
            [0] * 10,                                                                          # "" (empty pred!)
            [0, self.c2i["ё"], 0, self.c2i["л"], 0, self.c2i["к"], 0, self.c2i["а"], 0, 0],  # "ёлка"
            [0, self.c2i["м"], 0, self.c2i["а"], 0, self.c2i["й"], 0, 0, 0, 0],              # "май"
            [0, self.c2i["х"], 0, self.c2i["о"], 0, self.c2i["р"], 0, 0, 0, 0],              # "хор"
        ]

    def forward(self, x: torch.Tensor, boxes: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, _, h, w = x.shape
        device = x.device
        # Sample ID encoded deterministically in pixel (0, 0) of each image
        sample_ids = torch.round(x[:, 0, 0, 0] * 10.0).long().tolist()

        omr_logits = torch.full((b, len(V7_CLASSES), h, w), -4.0, device=device)
        omr_logits[:, 0] = 4.0
        geom_logits = torch.full((b, 8, h, w), -5.0, device=device)

        for bi, sid in enumerate(sample_ids):
            # OMR predictions vary sharply by sample ID (mixing TP, FP, FN across rare classes & overlaps)
            omr_logits[bi, 9, 4:10, 4:10] = 4.0 if sid % 2 == 0 else -4.0    # Sharp
            omr_logits[bi, 10, 12:18, 12:18] = 4.0 if sid % 3 != 0 else -4.0  # Flat
            omr_logits[bi, 12, 4:10, 4:10] = 4.0 if sid in (0, 1, 4) else -4.0  # Dot (overlaps Sharp)
            omr_logits[bi, 0, 4:10, 4:10] = -4.0

            # Geometry predictions:
            # Start endpoint peak at (6, 6), end endpoint peak at (20, 20)
            if sid in (0, 2, 4):
                # Accurate start & end peaks + offsets
                geom_logits[bi, 0, 6, 6] = 5.0
                geom_logits[bi, 1, 20, 20] = 5.0
                geom_logits[bi, 2, 6, 6] = 0.5 + 0.05 * sid
                geom_logits[bi, 3, 6, 6] = -0.2
                geom_logits[bi, 4, 20, 20] = -0.5
                geom_logits[bi, 5, 20, 20] = 0.3
            elif sid == 1:
                # Only start peak predicted (end missed -> FN), plus 1 FP peak at (26, 26)
                geom_logits[bi, 0, 6, 6] = 5.0
                geom_logits[bi, 0, 26, 26] = 5.0
                geom_logits[bi, 2, 6, 6] = 2.0  # wrong offset -> pair miss!
                geom_logits[bi, 3, 6, 6] = 2.0
            else:
                # Miss both endpoints completely (0 TP, 2 FN)
                pass

            # Stems (ch 6 = up, ch 7 = down)
            if sid % 2 == 0:
                geom_logits[bi, 6, 2:10, 14:16] = 4.0
            if sid % 3 == 0:
                geom_logits[bi, 7, 14:22, 14:16] = 4.0

        out: dict[str, torch.Tensor] = {
            "logits": omr_logits + self.dummy_param * 0.0,
            "geom": geom_logits + self.dummy_param * 0.0,
        }

        if boxes is not None and boxes.numel() > 0:
            n_boxes = int(boxes.shape[0])
            char_logits = torch.full((n_boxes, 10, len(CHORAL_ALPHABET)), -5.0, device=device)
            in_lengths = torch.zeros((n_boxes,), dtype=torch.long, device=device)
            for row_i in range(n_boxes):
                bi = int(boxes[row_i, 0].item())
                sid = sample_ids[bi]
                box_slot = round(float(boxes[row_i, 1].item())) % 2
                pat_idx = (sid + box_slot) % len(self._box_patterns)
                seq = self._box_patterns[pat_idx]
                valid_len = 8 if box_slot == 0 else 10
                in_lengths[row_i] = valid_len
                for t_i, cid in enumerate(seq):
                    char_logits[row_i, t_i, cid] = 5.0
            out["char_logits"] = char_logits + self.dummy_param * 0.0
            out["text_input_lengths"] = in_lengths

        return out


class _HeterogeneousMultiTaskDataset(Dataset):
    """6-sample validation dataset with OMR masks, 8-ch geometry, and choral OCR boxes/targets."""

    _WORDS = ("вѣра", "поётъ", "ёлка", "май", "хоръ", "свѣтъ")

    def __init__(self, order: list[int], variable_counts: bool = False) -> None:
        self.order = list(order)
        self.variable_counts = variable_counts

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid = self.order[idx]
        h = w = 32
        img = torch.full((1, h, w), 0.9, dtype=torch.float32)
        img[0, 0, 0] = float(sid) / 10.0

        mask = torch.zeros(len(V7_CLASSES), h, w, dtype=torch.float32)
        mask[0] = 1.0
        # Rare classes + overlap zone
        mask[9, 4:10, 4:10] = 1.0   # Sharp
        mask[12, 4:10, 4:10] = 1.0  # Dot overlapping Sharp
        mask[0, 4:10, 4:10] = 0.0
        if sid % 2 == 0:
            mask[10, 12:18, 12:18] = 1.0  # Flat
            mask[0, 12:18, 12:18] = 0.0

        # 8-ch geometry GT
        geom = torch.zeros(8, h, w, dtype=torch.float32)
        geom_mask = torch.zeros(2, h, w, dtype=torch.float32)
        geom[0, 6, 6] = 1.0
        geom[1, 20, 20] = 1.0
        geom[2, 6, 6] = 0.5
        geom[3, 6, 6] = -0.2
        geom[4, 20, 20] = -0.5
        geom[5, 20, 20] = 0.3
        geom_mask[0, 6, 6] = 1.0
        geom_mask[1, 20, 20] = 1.0
        if self.variable_counts and sid == 5:
            # Extra GT endpoints on sample 5 for variable-count stress test
            geom[0, 10, 10] = 1.0
            geom[0, 14, 14] = 1.0
            geom_mask[0, 10, 10] = 1.0
            geom_mask[0, 14, 14] = 1.0
        geom[6, 2:10, 14:16] = 1.0
        geom[7, 14:22, 14:16] = 1.0

        n_boxes = (1 + (sid % 3)) if self.variable_counts else 2
        boxes = torch.tensor(
            [[0.0, float(k), 2.0, float(k + 8), 10.0] for k in range(n_boxes)],
            dtype=torch.float32,
        )
        texts = [self._WORDS[(sid + k) % len(self._WORDS)] for k in range(n_boxes)]
        return {
            "image": img,
            "mask": mask,
            "geom": geom,
            "geom_mask": geom_mask,
            "has_geom_gt": torch.tensor(True),
            "boxes": boxes,
            "text_targets": texts,
            "stratum": "choral" if sid % 2 == 0 else "keyboard",
        }


def _multitask_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    boxes, texts = [], []
    for i, it in enumerate(items):
        b = it["boxes"].clone()
        b[:, 0] = float(i)
        boxes.append(b)
        texts.extend(it["text_targets"])
    return {
        "image": torch.stack([it["image"] for it in items]),
        "mask": torch.stack([it["mask"] for it in items]),
        "geom": torch.stack([it["geom"] for it in items]),
        "geom_mask": torch.stack([it["geom_mask"] for it in items]),
        "has_geom_gt": torch.stack([it["has_geom_gt"] for it in items]),
        "boxes": torch.cat(boxes, dim=0),
        "text_targets": texts,
        "strata": [it["stratum"] for it in items],
    }


def test_point4_and_point5_permutation_batch_size_invariance_and_raw_recompute(tmp_path: Path) -> None:
    """Points #4 & #5: Exact permutation & batch-size invariance + raw_stats recomputation parity."""
    cfg = {
        "experiment": "dieza_unet_v7_8_multitask_large",
        "phase": 3,
        "profile": "large",
        "model": {"num_classes": 32, "activation": "sigmoid", "geom_head": True, "text_head": True},
        "train": {
            "epochs": 1,
            "lr": 1e-4,
            "precision": "fp32",
            "focal_weight": 1.0,
            "tversky_weight": 0.0,
            "geom_loss_weight": 0.5,
            "text_loss_weight": 0.8,
        },
    }

    configs_to_compare = [
        ("bs1_orig", 1, [0, 1, 2, 3, 4, 5]),
        ("bs2_shuf", 2, [3, 0, 5, 2, 1, 4]),
        ("bs3_rev", 3, [5, 4, 3, 2, 1, 0]),
    ]

    results: dict[str, dict[str, Any]] = {}
    for tag, bs, order in configs_to_compare:
        ds = _HeterogeneousMultiTaskDataset(order, variable_counts=False)
        loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=_multitask_collate)
        tr = DiezaTrainer(
            model=_DeterministicMultiTaskModel(),
            cfg=cfg,
            train_loader=loader,
            val_loader=loader,
            out_dir=tmp_path / tag,
            device="cpu",
            enable_tensorboard=False,
            enable_alerts=False,
        )
        results[tag] = tr.validate()
        tr.close()

    checked_keys = (
        "val_loss",
        "miou_rare",
        "miou_v6_core5",
        "geom_endpoint_f1",
        "geom_pair_f1",
        "geom_offset_mae_px",
        "geom_stem_miou",
        "cer",
        "wer",
        "diacritic_acc",
        "ctc_blank_ratio",
        "ctc_empty_pred_ratio",
    )

    ref = results["bs1_orig"]
    for key in checked_keys:
        assert ref[key] is not None, f"Metric {key} unexpectedly None"
        assert math.isfinite(float(ref[key]))

    for tag in ("bs2_shuf", "bs3_rev"):
        other = results[tag]
        for key in checked_keys:
            assert abs(float(other[key]) - float(ref[key])) < 1e-5, (
                f"Invariance violation for {key} ({tag}): {other[key]} vs {ref[key]}"
            )

    # Point #4: raw_stats retrospective recomputation reproduces all corpus metrics identically
    fake_epoch_rec = {"raw_stats": ref["raw_stats"]}
    recomp = recompute_epoch_metrics(fake_epoch_rec)
    assert recomp["miou_rare"] == pytest.approx(ref["miou_rare"], abs=1e-6)
    assert recomp["miou_v6_core5"] == pytest.approx(ref["miou_v6_core5"], abs=1e-6)
    assert recomp["geom_endpoint_f1"] == pytest.approx(ref["geom_endpoint_f1"], abs=1e-6)
    assert recomp["geom_pair_f1"] == pytest.approx(ref["geom_pair_f1"], abs=1e-6)
    assert recomp["geom_offset_mae_px"] == pytest.approx(ref["geom_offset_mae_px"], abs=1e-4)
    assert recomp["geom_stem_miou"] == pytest.approx(ref["geom_stem_miou"], abs=1e-6)
    assert recomp["oracle_cer"] == pytest.approx(ref["cer"], abs=1e-6)
    assert recomp["oracle_wer"] == pytest.approx(ref["wer"], abs=1e-6)
    assert recomp["diacritic_acc"] == pytest.approx(ref["diacritic_acc"], abs=1e-6)
    assert recomp["ctc_blank_ratio"] == pytest.approx(ref["ctc_blank_ratio"], abs=1e-6)
    assert recomp["ctc_empty_pred_ratio"] == pytest.approx(ref["ctc_empty_pred_ratio"], abs=1e-6)

    # Point #5 Nikolai counterexample: 1/1 pair TP in batch 0 + 0/99 pair TP in batch 1
    # Naive batch F1 average = (1.0 + 0.0)/2 = 50.0%, corpus micro-F1 = 2/(2+0+99) = 2/101 ≈ 1.9802%
    h_big, w_big = 80, 80
    gt_b0 = torch.zeros(1, 8, h_big, w_big)
    pred_b0 = torch.full((1, 8, h_big, w_big), -6.0)
    gt_b0[0, 0, 10, 10] = 1.0
    pred_b0[0, 0, 10, 10] = 6.0
    gt_b0[0, 2:4, 10, 10] = 0.0
    pred_b0[0, 2:4, 10, 10] = 0.0

    # Batch 1: 99 well-separated GT start endpoints (grid 11x9 spaced by 7 px > 3x3 peak window) all missed
    gt_b1 = torch.zeros(1, 8, h_big, w_big)
    pred_b1 = torch.full((1, 8, h_big, w_big), -6.0)
    count = 0
    for gy in range(4, 78, 7):
        for gx in range(4, 78, 7):
            if count < 99:
                gt_b1[0, 0, gy, gx] = 1.0
                count += 1
    assert count == 99

    acc_split = GeometryAccumulator(interline=TARGET_INTERLINE)
    acc_split.update(pred_b0, gt_b0)
    acc_split.update(pred_b1, gt_b1)
    m_split = acc_split.compute()

    acc_joint = GeometryAccumulator(interline=TARGET_INTERLINE)
    acc_joint.update(torch.cat([pred_b1, pred_b0], dim=0), torch.cat([gt_b1, gt_b0], dim=0))
    m_joint = acc_joint.compute()

    expected_f1 = 2.0 / 101.0
    assert m_split["geom_pair_f1"] == pytest.approx(expected_f1, abs=1e-6)
    assert m_joint["geom_pair_f1"] == pytest.approx(expected_f1, abs=1e-6)
    assert m_split["geom_endpoint_f1"] == pytest.approx(expected_f1, abs=1e-6)

    # Variable per-sample box & peak counts still preserve exact corpus-metric invariance
    var_results: dict[str, dict[str, Any]] = {}
    for tag, bs, order in configs_to_compare:
        ds_v = _HeterogeneousMultiTaskDataset(order, variable_counts=True)
        loader_v = DataLoader(ds_v, batch_size=bs, shuffle=False, collate_fn=_multitask_collate)
        tr_v = DiezaTrainer(
            model=_DeterministicMultiTaskModel(),
            cfg=cfg,
            train_loader=loader_v,
            val_loader=loader_v,
            out_dir=tmp_path / f"var_{tag}",
            device="cpu",
            enable_tensorboard=False,
            enable_alerts=False,
        )
        var_results[tag] = tr_v.validate()
        tr_v.close()

    corpus_keys = tuple(k for k in checked_keys if k != "val_loss")
    for tag in ("bs2_shuf", "bs3_rev"):
        for key in corpus_keys:
            assert abs(float(var_results[tag][key]) - float(var_results["bs1_orig"][key])) < 1e-5, (
                f"Variable-count invariance violation for {key} ({tag})"
            )


# ---------------------------------------------------------------------------
# Point #6: monitor_report.py --record-go-eval breakdown & provenance
# ---------------------------------------------------------------------------


def test_point6_record_go_eval_breakdown_provenance_radar_and_html(tmp_path: Path) -> None:
    """Point #6: Full Go-eval MusicXML breakdown, provenance, Axis 5 Radar, console & HTML."""
    mr = _load_script_module("scripts/monitor_report.py", "monitor_report_p6")
    runs_dir = tmp_path / "runs"
    reg_dir = tmp_path / "registry"
    run_id = "dieza_v7_8_go_check"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)

    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "created_at_utc": "2026-05-01T10:00:00+00:00",
                "experiment": "dieza_unet_v7_8_multitask_large",
                "phase": "v7.8",
                "profile": "large",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "epochs.jsonl").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "metric_schema_version": 1,
                "epoch": 0,
                "global_step": 100,
                "train": {"loss": 0.4},
                "val": {"loss": 0.35, "score": 0.80},
                "anchor": {"miou_v6_core5": 0.81, "miou_v6_all23": 0.86},
                "phase_metrics": {"miou_rare": 0.79, "oracle_cer": 0.03},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_html = tmp_path / "report_p6.html"
    out_json = tmp_path / "summary_p6.json"
    rc = mr.main(
        [
            "--runs-dir",
            str(runs_dir),
            "--registry",
            str(reg_dir),
            "--record-go-eval",
            "--run-id",
            run_id,
            "--go-phase",
            "v7.8",
            "--sosna-score",
            "334/449",
            "--sosna-p1-p3",
            "334/334",
            "--sosna-rhythm",
            "449/449",
            "--sosna-p4-offset",
            "bass -2st (115 notes)",
            "--exact-measures",
            "42/48",
            "--slur-both-notes-f1",
            "0.91",
            "--weights-sha256",
            "deadbeef",
            "--reference-sha256",
            "cafebabe",
            "--go-builder-version",
            "go-1.4.2",
            "--tiling-params",
            "tile=768,overlap=128,blend=hann",
            "--out",
            str(out_html),
            "--json-summary",
            str(out_json),
        ]
    )
    assert rc == 0

    # 1. Verify persisted per-run registry JSON
    reg_file = reg_dir / f"{run_id}.json"
    assert reg_file.is_file()
    persisted = json.loads(reg_file.read_text(encoding="utf-8"))
    assert persisted["run_id"] == run_id
    assert persisted["sosna_score"] == pytest.approx(334.0 / 449.0)
    assert persisted["sosna_passed"] == 334 and persisted["sosna_total"] == 449

    e2e = persisted["e2e_musicxml"]
    assert e2e["sosna_p1_p3"] == pytest.approx(1.0)
    assert e2e["sosna_p1_p3_passed"] == 334 and e2e["sosna_p1_p3_total"] == 334
    assert e2e["sosna_rhythm"] == pytest.approx(1.0)
    assert e2e["sosna_rhythm_passed"] == 449 and e2e["sosna_rhythm_total"] == 449
    assert e2e["sosna_p4_offset"] == "bass -2st (115 notes)"
    assert e2e["exact_measures"] == pytest.approx(42.0 / 48.0)
    assert e2e["exact_measures_passed"] == 42 and e2e["exact_measures_total"] == 48
    assert e2e["slur_both_notes_f1"] == pytest.approx(0.91)

    prov = persisted["provenance"]
    assert prov == {
        "weights_sha256": "deadbeef",
        "reference_sha256": "cafebabe",
        "go_builder_version": "go-1.4.2",
        "tiling_params": "tile=768,overlap=128,blend=hann",
    }

    # 2. Verify Readiness Radar Axis 5 (real_e2e)
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    axes = {ax["id"]: ax for ax in summary["readiness_radar"]["axes"]}
    assert axes["real_e2e"]["measured"] is True
    assert axes["real_e2e"]["raw_value"] == pytest.approx(334.0 / 449.0, abs=1e-5)

    # 3. Verify console output includes breakdown & provenance
    console_txt = mr.format_console_summary(summary)
    for token in (
        "334/449",
        "p1_p3=1.0000 (334/334)",
        "rhythm=1.0000 (449/449)",
        "p4_offset=bass -2st (115 notes)",
        "exact_measures=0.8750 (42/48)",
        "slur_both_f1=0.9100",
        "weights=deadbeef",
        "ref=cafebabe",
        "go=go-1.4.2",
        "tiling=tile=768,overlap=128,blend=hann",
    ):
        assert token in console_txt, f"Missing {token!r} in console output:\n{console_txt}"

    # 4. Verify HTML rendering includes separated MusicXML E2E and Provenance sections
    html_txt = out_html.read_text(encoding="utf-8")
    for token in (
        "MusicXML E2E:",
        "Provenance:",
        "334/449",
        "334/334",
        "449/449",
        "bass -2st (115 notes)",
        "42/48",
        "slur_both_f1=0.9100",
        "deadbeef",
        "cafebabe",
        "go-1.4.2",
        "tile=768,overlap=128,blend=hann",
    ):
        assert token in html_txt, f"Missing {token!r} in rendered HTML"


# ---------------------------------------------------------------------------
# Point #7: Crash vs Diagnostic & Non-finite checkpoint guard
# ---------------------------------------------------------------------------


def _make_v78_records(
    n_epochs: int,
    *,
    val_losses: list[float] | None = None,
    train_losses: list[float] | None = None,
    ctc_blank_ratio: float | None = None,
    ctc_empty_pred_ratio: float | None = None,
    oracle_cer: float | None = None,
) -> list[dict[str, Any]]:
    traj = load_expected_trajectories()
    _, v78 = resolve_phase_config("v7.8", traj)
    assert v78 is not None
    prior_vals = eval_prior_curve(np.arange(1, n_epochs + 1, dtype=np.float64), v78["prior_curve"]).tolist()
    recs: list[dict[str, Any]] = []
    for i, m in enumerate(prior_vals):
        tl = train_losses[i] if train_losses is not None else max(0.05, 0.7 - 0.03 * i)
        vl = val_losses[i] if val_losses is not None else tl + 0.03
        pm: dict[str, Any] = {"miou_rare": m}
        if ctc_blank_ratio is not None:
            pm["ctc_blank_ratio"] = ctc_blank_ratio
        if ctc_empty_pred_ratio is not None:
            pm["ctc_empty_pred_ratio"] = ctc_empty_pred_ratio
        if oracle_cer is not None:
            pm["oracle_cer"] = oracle_cer
        recs.append(
            {
                "epoch": i,
                "gpu_hours_cum": round((i + 1) * 0.5, 4),
                "train": {"loss": tl},
                "val": {"loss": vl, "score": m},
                "anchor": {"miou_v6_core5": m, "miou_v6_all23": min(0.99, m + 0.04)},
                "phase_metrics": pm,
            }
        )
    return recs


def test_point7_crash_vs_diagnostic_ctc_and_val_loss_rules() -> None:
    """Point #7: 1-char word on 32 timesteps NOT collapse; true collapse & +30% spike -> YELLOW_DIAGNOSTIC; NaN -> RED_DIVERGENCE."""
    traj = load_expected_trajectories()
    _, v78 = resolve_phase_config("v7.8", traj)
    assert v78 is not None
    thr = traj["thresholds"]

    # 1. Exact Nikolai 1-char word on 32 timesteps: 31/32 = 96.875% blank, CER=0.0, empty_pred_ratio=0.0
    c2i = {ch: i for i, ch in enumerate(CHORAL_ALPHABET)}
    logits_32 = torch.full((1, 32, len(CHORAL_ALPHABET)), -5.0)
    logits_32[:, :, 0] = 5.0  # blank everywhere
    logits_32[0, 15, 0] = -5.0
    logits_32[0, 15, c2i["f"]] = 5.0  # single dynamic glyph 'f'

    blank_ratio = compute_ctc_blank_ratio(logits_32)
    assert blank_ratio == pytest.approx(31.0 / 32.0)
    assert blank_ratio > 0.95
    decoded = ctc_greedy_decode(logits_32)
    assert decoded == ["f"]
    cer = compute_cer_wer(decoded, ["f"])["cer"]
    empty_ratio = compute_ctc_empty_pred_ratio(decoded, ["f"])
    assert cer == pytest.approx(0.0)
    assert empty_ratio == pytest.approx(0.0)

    # Evaluate on 9 epochs (post-warmup for v7.8 where t_warm = max(5, 4+3) = 7)
    fc_short_word = evaluate_run_forecast(
        _make_v78_records(
            9,
            ctc_blank_ratio=float(blank_ratio),
            ctc_empty_pred_ratio=float(empty_ratio),
            oracle_cer=float(cer),
        ),
        v78,
        thresholds=thr,
    )
    assert fc_short_word is not None
    assert fc_short_word["status"] == "GREEN"
    assert fc_short_word["status"] != "RED_DIVERGENCE"
    assert fc_short_word["diagnostic_warnings"] == []

    # 2. True CTC collapse (blank=0.98, empty_pred=0.90, oracle_cer=0.95) -> YELLOW_DIAGNOSTIC (NOT hard RED_DIVERGENCE)
    fc_collapse = evaluate_run_forecast(
        _make_v78_records(
            9,
            ctc_blank_ratio=0.98,
            ctc_empty_pred_ratio=0.90,
            oracle_cer=0.95,
        ),
        v78,
        thresholds=thr,
    )
    assert fc_collapse is not None
    assert fc_collapse["status"] == "YELLOW_DIAGNOSTIC"
    assert any("CTC collapse warning" in w for w in fc_collapse["diagnostic_warnings"])

    # 3. Finite val_loss +30% spike over last 2 epochs -> YELLOW_DIAGNOSTIC (NOT RED_DIVERGENCE)
    vl_spike = [0.60, 0.56, 0.52, 0.48, 0.45, 0.42, 0.40, 0.44, 0.52]  # (0.52 - 0.40)/0.40 = +30%
    fc_spike = evaluate_run_forecast(
        _make_v78_records(9, val_losses=vl_spike),
        v78,
        thresholds=thr,
    )
    assert fc_spike is not None
    assert fc_spike["status"] == "YELLOW_DIAGNOSTIC"
    assert any("val_loss spiked" in w for w in fc_spike["diagnostic_warnings"])

    # 4. NaN and Inf losses -> RED_DIVERGENCE
    vl_nan = [0.60, 0.56, 0.52, 0.48, 0.45, 0.42, 0.40, 0.44, float("nan")]
    fc_nan = evaluate_run_forecast(_make_v78_records(9, val_losses=vl_nan), v78, thresholds=thr)
    assert fc_nan is not None and fc_nan["status"] == "RED_DIVERGENCE"

    tl_inf = [0.60, 0.56, 0.52, 0.48, 0.45, 0.42, 0.40, 0.44, float("inf")]
    fc_inf = evaluate_run_forecast(_make_v78_records(9, train_losses=tl_inf), v78, thresholds=thr)
    assert fc_inf is not None and fc_inf["status"] == "RED_DIVERGENCE"


def test_point7_trainer_nonfinite_checkpoint_guard_preserves_good_ckpts_and_aborts(
    tmp_path: Path,
) -> None:
    """Point #7: Valid last.pt & best.pt are NOT overwritten on NaN loss, and fit() aborts cleanly."""
    batches = _make_simple_seg_batches(num_batches=2, batch_size=2)
    out_dir = tmp_path / "run_nan_guard"

    trainer = DiezaTrainer(
        model=_SimpleSegModel(),
        cfg=_simple_v70_cfg(epochs=4),
        train_loader=batches,
        val_loader=batches,
        out_dir=out_dir,
        device="cpu",
        enable_tensorboard=False,
        enable_alerts=True,
        max_consecutive_nan_steps=2,
        max_consecutive_nonfinite_epochs=1,
    )

    # Run 1 clean epoch to produce valid last.pt and best.pt
    sum_good = trainer.fit(epochs=1)
    assert sum_good["epochs_completed"] == 1
    assert sum_good["aborted_nonfinite"] is False
    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"
    assert last_path.is_file() and best_path.is_file()
    good_last_bytes = last_path.read_bytes()
    good_best_bytes = best_path.read_bytes()

    # Now inject NaN loss during epoch 1+ (resuming from epoch 1)
    class _NaNCriterion(nn.Module):
        def forward(self, outputs: dict[str, torch.Tensor], _batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            nan_t = outputs["logits"].sum() * 0.0 + float("nan")
            return {
                "loss": nan_t,
                "loss_omr": nan_t.detach(),
                "loss_ds": nan_t.detach() * 0.0,
                "loss_geom": nan_t.detach() * 0.0,
                "loss_text": nan_t.detach() * 0.0,
            }

    trainer.start_epoch = 1
    trainer.criterion = _NaNCriterion()
    sum_abort = trainer.fit(epochs=4)
    trainer.close()

    assert sum_abort["aborted_nonfinite"] is True
    assert sum_abort["epochs_completed"] == 1  # Epoch 1 aborted -> did not complete
    # Valid checkpoints MUST remain byte-for-byte untouched!
    assert last_path.read_bytes() == good_last_bytes
    assert best_path.read_bytes() == good_best_bytes

    # Heartbeat marks aborted and alerts.jsonl records nonfinite_abort
    hb = json.loads((out_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["state"] == "aborted"
    alerts = [
        json.loads(line)
        for line in (out_dir / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(a["event_type"] == "nonfinite_abort" for a in alerts)


# ---------------------------------------------------------------------------
# Point #8: Warmup status, advisory gate check, and rolling-origin backtesting
# ---------------------------------------------------------------------------


def test_point8_v80_warmup_advisory_gate_check_and_rolling_origin_backtest() -> None:
    """Point #8: v8.0 warmup at epoch 4, advisory YELLOW_CHECK_GATE vs strict RED_UNDERPERFORM, backtest."""
    traj = load_expected_trajectories()
    _, v80 = resolve_phase_config("v8.0", traj)
    _, v70 = resolve_phase_config("v7.0", traj)
    assert v80 is not None and v70 is not None
    # Synthetic runs below follow this curve; the calibrated one in the YAML is checked separately (U-35)
    v70 = {**v70, "prior_curve": {
        "family": "weibull", "m0": 0.25, "m_max": 0.85, "m_max_prior_std": 0.06, "tau": 10.0, "gamma": 1.15,
    }}
    thr = dict(traj["thresholds"])

    # 1. v8.0 (10 epochs, warmup_epochs=1 -> t_warm=max(5, 4)=5) at epoch 4 -> WARMUP (even with poor score)
    v80_recs_ep4 = [
        {
            "epoch": ep,
            "train": {"loss": 0.4 - 0.02 * ep},
            "val": {"loss": 0.45 - 0.01 * ep, "score": 0.50 + 0.01 * ep},
            "anchor": {"miou_v6_core5": 0.50 + 0.01 * ep},
            "phase_metrics": {"miou_rare": 0.50 + 0.01 * ep},
        }
        for ep in range(4)
    ]
    fc_v80_ep4 = evaluate_run_forecast(v80_recs_ep4, v80, thresholds=thr, total_epochs=10)
    assert fc_v80_ep4 is not None
    assert fc_v80_ep4["status"] == "WARMUP"
    assert fc_v80_ep4["is_warmup"] is True
    assert fc_v80_ep4["stage"] == "warmup"

    # 2. Low P_gate in adaptive stage (progress >= 0.40):
    #    default advisory -> YELLOW_CHECK_GATE (advisory_check=True)
    #    strict mode      -> RED_UNDERPERFORM  (advisory_check=False)
    ep18 = np.arange(1, 19, dtype=np.float64)
    # Curve stays within -1.5 sigma of prior but saturates well below gate_min=0.78 -> low P_gate
    low_gate_vals = eval_weibull(ep18, 0.25, 0.67, 7.0, 1.2).tolist()
    low_gate_recs = [
        {
            "epoch": i,
            "gpu_hours_cum": round((i + 1) * 0.5, 4),
            "train": {"loss": 0.5 * ((i + 2) ** -0.4)},
            "val": {"loss": 0.55 * ((i + 2) ** -0.38), "score": v},
            "anchor": {"miou_v6_core5": v, "miou_v6_all23": min(0.99, v + 0.05)},
            "phase_metrics": {"miou_rare": v},
        }
        for i, v in enumerate(low_gate_vals)
    ]
    # Isolate low_gate_prob cleanly without z-score tail override
    thr_advisory = {**thr, "underperform_consecutive_epochs": 99, "gate_stop_mode": "advisory"}
    fc_adv = evaluate_run_forecast(low_gate_recs, v70, thresholds=thr_advisory, total_epochs=40)
    assert fc_adv is not None
    assert fc_adv["stage"] == "adaptive"
    assert fc_adv["gate_reach_prob"] < float(thr["gate_stop_prob"])
    assert fc_adv["status"] == "YELLOW_CHECK_GATE"
    assert fc_adv["advisory_check"] is True

    thr_strict = {**thr_advisory, "gate_stop_mode": "strict"}
    fc_strict = evaluate_run_forecast(low_gate_recs, v70, thresholds=thr_strict, total_epochs=40)
    assert fc_strict is not None
    assert fc_strict["status"] == "RED_UNDERPERFORM"
    assert fc_strict["advisory_check"] is False

    # 3. Rolling-origin backtesting on 3 completed 40-epoch v7.0 runs (2 passing, 1 failing)
    ep40 = np.arange(1, 41, dtype=np.float64)

    def _build_completed_run(vals: np.ndarray, gh_per_ep: float = 0.5) -> list[dict[str, Any]]:
        return [
            {
                "epoch": idx,
                "gpu_hours_cum": round((idx + 1) * gh_per_ep, 4),
                "train": {"loss": round(0.8 * ((idx + 2) ** -0.45), 5)},
                "val": {"loss": round(0.85 * ((idx + 2) ** -0.43), 5), "score": float(v)},
                "anchor": {"miou_v6_core5": float(v), "miou_v6_all23": min(0.99, float(v) + 0.05)},
                "phase_metrics": {"miou_rare": float(v)},
            }
            for idx, v in enumerate(vals.tolist())
        ]

    run_pass_1 = _build_completed_run(eval_weibull(ep40, 0.25, 0.84, 9.5, 1.15))
    run_pass_2 = _build_completed_run(eval_weibull(ep40, 0.24, 0.82, 10.5, 1.12))
    run_fail = _build_completed_run(eval_weibull(ep40, 0.20, 0.52, 8.0, 1.10))

    bt_reports = [
        backtest_run_forecast(r, v70, horizons=(0.25, 0.40, 0.60), thresholds=thr, total_epochs=40)
        for r in (run_pass_1, run_pass_2, run_fail)
    ]
    assert all(bt is not None for bt in bt_reports)
    assert bt_reports[0]["actual_passed_gate"] is True  # type: ignore[index]
    assert bt_reports[1]["actual_passed_gate"] is True  # type: ignore[index]
    assert bt_reports[2]["actual_passed_gate"] is False  # type: ignore[index]

    # Verify cut epochs correspond to 25%, 40%, 60% of 40 epochs (10, 16, 24)
    cut_epochs = [h["cut_epoch"] for h in bt_reports[0]["horizons"]]  # type: ignore[index]
    assert cut_epochs == [10, 16, 24]

    # Failing run saves GPU hours at 40% and 60% horizons
    fail_by_h = {h["horizon"]: h for h in bt_reports[2]["horizons"]}  # type: ignore[index]
    assert fail_by_h[0.4]["would_flag_stop"] is True
    assert fail_by_h[0.4]["false_stop"] is False
    assert fail_by_h[0.4]["gpu_hours_saved"] > 0.0

    agg = aggregate_backtest_reports(bt_reports)
    assert agg["num_runs"] == 3
    assert set(agg["by_horizon"].keys()) == {"0.25", "0.40", "0.60"}
    for h_key in ("0.25", "0.40", "0.60"):
        row = agg["by_horizon"][h_key]
        assert row["num_runs"] == 3
        assert row["ensemble_mae"] is not None and row["naive_mae"] is not None
        assert 0.0 <= row["pi95_coverage"] <= 1.0
        assert row["false_stop_count"] == 0
        assert row["false_stop_rate"] == 0.0
    # Ensemble beats naive last-point baseline on growing learning curves at early horizon 25%
    assert agg["by_horizon"]["0.25"]["ensemble_mae"] < agg["by_horizon"]["0.25"]["naive_mae"]
    # GPU-hours saved strictly positive at 40% and 60%
    assert agg["by_horizon"]["0.40"]["total_gpu_hours_saved"] > 0.0
    assert agg["by_horizon"]["0.60"]["total_gpu_hours_saved"] > 0.0


# ---------------------------------------------------------------------------
# Point #9: Scaling law 2x2 factorial deltas & >=6-point guard
# ---------------------------------------------------------------------------


def test_point9_scaling_law_2x2_deltas_and_six_point_guard() -> None:
    """Point #9: 4 points -> insufficient_data + factorial_2x2; 6+ varied points -> status == ok."""
    obs_4 = [
        {"num_params": 10_000_000, "num_samples": 2_000, "metric": 0.70},
        {"num_params": 40_000_000, "num_samples": 2_000, "metric": 0.74},
        {"num_params": 10_000_000, "num_samples": 8_000, "metric": 0.77},
        {"num_params": 40_000_000, "num_samples": 8_000, "metric": 0.82},
    ]

    res4 = fit_scaling_law_nd(obs_4)
    assert res4["status"] == "insufficient_data"
    assert res4["num_points"] == 4
    assert res4["min_points_required"] == 6
    f2x2 = res4["factorial_2x2"]
    assert f2x2["is_complete_2x2"] is True
    assert f2x2["mean_delta_N"] == pytest.approx(0.045, abs=1e-6)
    assert f2x2["mean_delta_D"] == pytest.approx(0.075, abs=1e-6)
    assert "effort" in f2x2["effort_caveat"].lower()

    # Guard cannot be lowered below 6 even if min_points=4 is passed
    assert fit_scaling_law_nd(obs_4, min_points=4)["status"] == "insufficient_data"

    # Direct compute_scaling_2x2_deltas supports repeated seeds
    obs_rep = obs_4 + [{"num_params": 10_000_000, "num_samples": 2_000, "metric": 0.72}]
    d2x2 = compute_scaling_2x2_deltas(obs_rep)
    assert d2x2["num_observations"] == 5
    assert d2x2["num_cells"] == 4
    assert d2x2["is_complete_2x2"] is True

    # 6+ varied points (2 param sizes x 3 sample sizes) -> status == "ok" + factorial_2x2
    obs_6: list[dict[str, float]] = []
    for n_p in (10_000_000.0, 40_000_000.0):
        for d_s in (1_000.0, 4_000.0, 16_000.0):
            err = 0.05 + 0.04 * ((n_p / 10_000_000.0) ** -0.25) + 0.22 * ((d_s / 1_000.0) ** -0.45)
            obs_6.append({"num_params": n_p, "num_samples": d_s, "error": err})

    res6 = fit_scaling_law_nd(obs_6)
    assert res6["status"] == "ok"
    assert res6["num_points"] == 6
    assert res6["rmse"] < 1e-2
    assert res6["bottleneck"] == "scale_data"
    assert res6["factorial_2x2"]["is_complete_2x2"] is True
    assert res6["factorial_2x2"]["mean_delta_N"] > 0.0
    assert res6["factorial_2x2"]["mean_delta_D"] > 0.0


# ---------------------------------------------------------------------------
# Point #10: Per-run registry/<run_id>.json & .gitignore verification
# ---------------------------------------------------------------------------


def test_point10_per_run_registry_files_legacy_jsonl_and_gitignore(tmp_path: Path) -> None:
    """Point #10: Separate registry/<run_id>.json files, aggregation, legacy .jsonl, git check-ignore."""
    reg_dir = tmp_path / "registry"

    p_a = append_registry_entry(
        reg_dir,
        {
            "run_id": "run_alpha",
            "phase": "v7.0",
            "recorded_at_utc": "2026-05-01T10:00:00+00:00",
            "miou_rare": 0.76,
        },
    )
    p_b = append_registry_entry(
        reg_dir,
        {
            "run_id": "run_beta",
            "phase": "v7.5",
            "recorded_at_utc": "2026-05-01T11:00:00+00:00",
            "miou_rare": 0.81,
        },
    )
    assert p_a == reg_dir / "run_alpha.json"
    assert p_b == reg_dir / "run_beta.json"
    assert p_a.is_file() and p_b.is_file()
    assert list(reg_dir.glob("*.tmp")) == []

    # Second update to run_alpha updates only run_alpha.json (no contention on run_beta.json)
    beta_before = p_b.read_text(encoding="utf-8")
    append_registry_entry(
        reg_dir,
        {
            "run_id": "run_alpha",
            "phase": "v7.0",
            "recorded_at_utc": "2026-05-01T12:00:00+00:00",
            "sosna_score": 0.80,
        },
    )
    assert p_b.read_text(encoding="utf-8") == beta_before

    # load_registry aggregates all entries in chronological order
    loaded = load_registry(reg_dir)
    assert len(loaded) == 3
    assert [e["run_id"] for e in loaded] == ["run_alpha", "run_beta", "run_alpha"]
    assert loaded[2]["sosna_score"] == pytest.approx(0.80)

    # Legacy .jsonl still works seamlessly
    legacy_jsonl = tmp_path / "legacy" / "registry.jsonl"
    append_registry_entry(legacy_jsonl, {"run_id": "legacy_v6", "phase": "v6", "miou_rare": 0.68})
    append_registry_entry(legacy_jsonl, {"run_id": "legacy_v7", "phase": "v7.0", "miou_rare": 0.75})
    assert legacy_jsonl.is_file()
    legacy_loaded = load_registry(legacy_jsonl)
    assert [e["run_id"] for e in legacy_loaded] == ["legacy_v6", "legacy_v7"]

    # Verify via `git check-ignore` that registry/ is NOT ignored by .gitignore, while runs/ IS ignored
    res_reg = subprocess.run(
        ["git", "check-ignore", "registry/sample_run.json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_reg.returncode == 1, (
        f"registry/sample_run.json MUST NOT be ignored by .gitignore (got rc={res_reg.returncode}, out={res_reg.stdout!r})"
    )

    res_runs = subprocess.run(
        ["git", "check-ignore", "runs/sample_run.json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_runs.returncode == 0, "runs/ telemetry should remain ignored by .gitignore"


def test_audit_regressions_privacy_scaling_backtest_watchdog_html_and_transient_nan(
    tmp_path: Path,
) -> None:
    """Regression coverage for Phase 4 independent audit findings."""
    # 1. AlertSink.notify_event must redact file paths/URIs in free-form message & webhook text
    sent: list[dict[str, Any]] = []
    sink = AlertSink(
        tmp_path / "alert_run",
        webhook_url="https://example.invalid/hook",
        http_sender=lambda _url, payload, _timeout: sent.append(payload),
    )
    rec = sink.notify_event(
        "sync_failed",
        r"Failed reading C:\secret\copyright_score.pdf and https://user:pw@host/a.png",
        {"epoch": 1},
    )
    assert rec is not None
    assert "copyright_score.pdf" not in rec["message"]
    assert r"C:\secret" not in rec["message"]
    assert "https://" not in rec["message"]
    assert len(sent) == 1
    assert "copyright_score.pdf" not in sent[0]["text"]

    # 2. Never-synced failing run for > sync_stale_sec must escalate to ALERT_SYNC_STALE
    t0 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    hb_dir = tmp_path / "hb_never_synced"
    hb = HeartbeatTracker(hb_dir, run_id="never_sync", now_fn=lambda: t0, min_write_interval_sec=0.0)
    hb.update(state="train", epoch=0, global_step=1, force_write=True)
    for _ in range(5):
        hb.record_sync_result(False, epoch=0, global_step=1, error="TimeoutError: GCS unreachable")
    wd = check_run_watchdog(
        hb_dir,
        train_stall_sec=99999.0,
        sync_stale_sec=3600.0,
        now_utc=t0 + timedelta(hours=2),
    )
    assert wd["status"] == "ALERT_SYNC_STALE"
    assert wd["is_alert"] is True

    # 3. Scaling law with 2x2 cells repeated across 2 seeds (8 rows, only 4 unique cells) stays insufficient_data
    obs_4cells_2seeds = [
        {"num_params": 10e6, "num_samples": 1000, "metric": 0.70},
        {"num_params": 10e6, "num_samples": 1000, "metric": 0.71},
        {"num_params": 10e6, "num_samples": 4000, "metric": 0.78},
        {"num_params": 10e6, "num_samples": 4000, "metric": 0.79},
        {"num_params": 30e6, "num_samples": 1000, "metric": 0.74},
        {"num_params": 30e6, "num_samples": 1000, "metric": 0.75},
        {"num_params": 30e6, "num_samples": 4000, "metric": 0.84},
        {"num_params": 30e6, "num_samples": 4000, "metric": 0.85},
    ]
    sc_4c = fit_scaling_law_nd(obs_4cells_2seeds)
    assert sc_4c["status"] == "insufficient_data"
    assert sc_4c["num_cells"] == 4
    assert sc_4c["factorial_2x2"]["is_complete_2x2"] is True

    # 4. Geometry empty-set F1 parity between GeometryAccumulator.compute() and recompute_epoch_metrics()
    recomp_empty = recompute_epoch_metrics(
        {
            "raw_stats": {
                "geom": {
                    "ep_tp": 0,
                    "ep_fp": 0,
                    "ep_fn": 0,
                    "pair_tp": 0,
                    "pair_fp": 0,
                    "pair_fn": 0,
                    "offset_abs_sum_px": 0.0,
                    "offset_count": 0,
                    "stem_up_tp": 0,
                    "stem_up_fp": 0,
                    "stem_up_fn": 0,
                    "stem_down_tp": 0,
                    "stem_down_fp": 0,
                    "stem_down_fn": 0,
                }
            }
        }
    )
    assert recomp_empty["geom_endpoint_f1"] == pytest.approx(1.0)
    assert recomp_empty["geom_pair_f1"] == pytest.approx(1.0)

    # 5. Backtest false stop on a run that actually passed gate must credit 0.0 gpu_hours_saved
    trajs = load_expected_trajectories()
    _, phase_cfg = resolve_phase_config("v7.0", trajs)
    # Starts very low (triggers advisory/stop flag mid-run), then leaps past gate_min at final epoch
    late_bloom_records = [
        {
            "epoch": ep,
            "gpu_hours_cum": float(ep + 1),
            "train": {"loss": 0.5},
            "val": {"loss": 0.5, "score": 0.30 if ep < 35 else 0.92},
            "phase_metrics": {"miou_rare": 0.30 if ep < 35 else 0.92},
        }
        for ep in range(40)
    ]
    bt = backtest_run_forecast(late_bloom_records, phase_cfg, horizons=(0.60,), total_epochs=40)
    assert bt is not None
    h60 = bt["horizons"][0]
    assert h60["actual_passed_gate"] is True
    assert h60["false_stop"] is True
    assert h60["gpu_hours_saved"] == pytest.approx(0.0)

    # 6. render_html_report must never emit literal NaN / Infinity inside embedded JSON
    monitor_report = _load_script_module("scripts/monitor_report.py", "monitor_report_audit_test")
    nan_bundle = {
        "run_dir": str(tmp_path / "nan_run"),
        "run_id": "nan_run",
        "manifest": {"run_id": "nan_run", "phase": "v7.0", "total_epochs": 10},
        "epochs": [
            {
                "epoch": 0,
                "train": {"loss": float("nan")},
                "val": {"loss": float("inf"), "score": 0.4},
                "phase_metrics": {"miou_rare": 0.4},
            }
        ],
        "steps": [],
        "alerts": [],
        "heartbeat": None,
        "watchdog": None,
    }
    nan_report = monitor_report.analyze_runs([nan_bundle], trajs)
    html_out = monitor_report.render_html_report(nan_report)
    assert ": NaN" not in html_out
    assert ": Infinity" not in html_out
    assert "[NaN]" not in html_out
    assert "[Infinity]" not in html_out

    # 7. Transient single-batch NaN loss skipped by optimizer must NOT poison epoch train_loss
    torch.manual_seed(0)
    model = _SimpleSegModel(num_classes=24)

    class _TransientNanLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, outputs: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            self.calls += 1
            base = (outputs["logits"] ** 2).mean()
            if self.calls == 1:
                nan_t = base * float("nan")
                return {
                    "loss": nan_t,
                    "loss_omr": nan_t,
                    "loss_ds": base.new_tensor(0.0),
                    "loss_geom": base.new_tensor(0.0),
                    "loss_text": base.new_tensor(0.0),
                }
            return {
                "loss": base,
                "loss_omr": base,
                "loss_ds": base.new_tensor(0.0),
                "loss_geom": base.new_tensor(0.0),
                "loss_text": base.new_tensor(0.0),
            }

    batches = _make_simple_seg_batches(num_batches=2, batch_size=2)
    cfg = _simple_v70_cfg(epochs=1)
    cfg["train"]["max_consecutive_nan_steps"] = 5
    trainer = DiezaTrainer(
        model=model,
        train_loader=batches,
        val_loader=batches,
        cfg=cfg,
        out_dir=tmp_path / "transient_nan_run",
        device="cpu",
        enable_tensorboard=False,
    )
    trainer.criterion = _TransientNanLoss()
    fit_res = trainer.fit(epochs=1)
    assert fit_res["aborted_nonfinite"] is False
    assert fit_res["skipped_steps"] == 1
    assert fit_res["global_step"] == 1
    assert math.isfinite(fit_res["history"][0]["train_loss"])
    assert (tmp_path / "transient_nan_run" / "last.pt").is_file()
