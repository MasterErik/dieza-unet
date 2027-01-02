"""Tests for the shared training launcher, local runner and Vertex AI job spec builder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from dieza_unet_v7 import launch


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("vram", "profile"),
    [(80.0, "80gb"), (79.6, "80gb"), (64.0, "64gb"), (63.9, "64gb"), (47.5, "40gb"), (39.4, "40gb"),
     (22.5, "24gb"), (15.0, "16gb"), (8.0, "cpu"), (0.0, "cpu")],
)
def test_pick_profile(vram, profile):
    assert launch.pick_profile(vram) == profile


def test_presets_cover_all_configs_and_keep_effective_batch():
    configs = sorted(p.stem for p in (_REPO_ROOT / "configs").glob("*.yaml"))
    assert configs == sorted(launch.CONFIG_PRESETS)
    for stem, presets in launch.CONFIG_PRESETS.items():
        assert set(presets) == set(launch.PROFILE_MIN_VRAM_GB)
        for profile, (bs, ga) in presets.items():
            if profile != "cpu":
                assert bs * ga == 16, (stem, profile)
    assert launch.preset_for("configs/v7_0_base_dropin.yaml", "64gb") == (16, 1)
    assert launch.preset_for(Path("configs") / "v7_8_multitask_large.yaml", "80gb") == (16, 1)
    assert launch.preset_for("configs/ablations/c1_generated/v7_0_base_dots_c1_d1_narrow.yaml", "64gb") == (16, 1)
    assert launch.preset_for("configs/ablations/c1_generated/v7_5_multilabel_large_c1_tail_both.yaml", "64gb") == (8, 2)
    with pytest.raises(KeyError):
        launch.preset_for("configs/unknown_custom.yaml", "64gb")
    with pytest.raises(ValueError):
        launch.preset_for("configs/v7_0_base_dropin.yaml", "128gb")


def test_train_local_dry_run_accepts_c1_and_explicit_batch_override(tmp_path):
    train_local = _load_script("train_local")
    assert train_local.main([
        "--config", "configs/ablations/c1_generated/v7_0_base_dots_c1_d1_narrow.yaml",
        "--profile", "24gb",
        "--runs-dir", str(tmp_path),
        "--dry-run",
    ]) == 0
    assert train_local.main([
        "--config", "configs/unknown_custom.yaml",
        "--profile", "24gb",
        "--batch-size", "4",
        "--grad-accum", "4",
        "--runs-dir", str(tmp_path),
        "--dry-run",
    ]) == 0


def test_gcs_to_fuse_and_resume(tmp_path):
    assert launch.gcs_to_fuse("gs://bucket/runs/x") == "/gcs/bucket/runs/x"
    assert launch.gcs_to_fuse("/local/dir") == "/local/dir"
    assert launch.find_resume_checkpoint(tmp_path) is None
    (tmp_path / "last.pt").write_bytes(b"x")
    assert launch.find_resume_checkpoint(tmp_path) == tmp_path / "last.pt"


def test_stage_and_check_shards(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for split in ("train", "val"):
        (src / split).mkdir(parents=True)
        (src / split / f"{split}-000000.tar").write_bytes(b"abc")
    assert launch.stage_shards(src, dst) == {"train": 1, "val": 1, "test": 0}
    assert launch.check_shard_dirs(dst) == {"train": 1, "val": 1}
    with pytest.raises(FileNotFoundError):
        launch.check_shard_dirs(dst, splits=("train", "val", "test"))


def test_build_train_command_contains_overrides(tmp_path):
    cmd = launch.build_train_command(
        config="configs/v7_0_base_dropin.yaml", train_dir="d/train", val_dir="d/val", out_dir=tmp_path,
        batch_size=16, grad_accum=1, num_workers=6, device="cuda", epochs=40, resume=tmp_path / "last.pt",
    )
    joined = " ".join(cmd)
    for frag in ("--batch-size 16", "--grad-accum 1", "--num-workers 6", "--device cuda", "--epochs 40",
                 "--resume"):
        assert frag in joined
    assert cmd[1].endswith("train.py")


def test_run_training_backs_off_on_oom_and_resumes(tmp_path):
    calls: list[list[str]] = []

    def fake_runner(cmd):
        calls.append(list(cmd))
        if len(calls) == 1:
            (tmp_path / "last.pt").write_bytes(b"ckpt")  # first epoch saved before OOM
            return 1, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
        return 0, "done"

    result = launch.run_training(
        config="configs/v7_8_multitask_large.yaml", train_dir="d/train", val_dir="d/val", out_dir=tmp_path,
        batch_size=16, grad_accum=1, num_workers=0, runner=fake_runner,
    )
    assert result["returncode"] == 0
    assert (result["batch_size"], result["grad_accum"]) == (8, 2)
    assert "--resume" not in calls[0]
    assert "--resume" in calls[1] and "--batch-size" in calls[1]
    assert calls[1][calls[1].index("--batch-size") + 1] == "8"


def test_run_training_raises_on_non_oom_failure(tmp_path):
    with pytest.raises(RuntimeError, match="exit code 2"):
        launch.run_training(
            config="configs/v7_0_base_dropin.yaml", train_dir="d/train", val_dir="d/val", out_dir=tmp_path,
            batch_size=4, grad_accum=4, num_workers=0, runner=lambda cmd: (2, "KeyError: boom"),
        )


def test_force_restart_ignores_checkpoint_only_once(tmp_path):
    (tmp_path / "last.pt").write_bytes(b"ckpt")
    calls: list[list[str]] = []

    def runner(cmd):
        calls.append(list(cmd))
        return (1, "CUDA out of memory") if len(calls) == 1 else (0, "")

    launch.run_training(
        config="configs/v7_0_base_dropin.yaml", train_dir="d/train", val_dir="d/val", out_dir=tmp_path,
        batch_size=4, grad_accum=4, num_workers=0, force_restart=True, runner=runner,
    )
    assert "--resume" not in calls[0]
    assert "--resume" in calls[1]


@pytest.mark.parametrize(
    ("gpu", "machine", "accel", "profile"),
    [
        ("a100-40", "a2-highgpu-1g", "NVIDIA_TESLA_A100", "40gb"),
        ("a100-80", "a2-ultragpu-1g", "NVIDIA_A100_80GB", "80gb"),
        ("h100-80", "a3-highgpu-1g", "NVIDIA_H100_80GB", "80gb"),
    ],
)
def test_vertex_job_spec(gpu, machine, accel, profile):
    vs = _load_script("vertex_submit")
    spec = vs.build_job_spec(
        image="europe-west4-docker.pkg.dev/p/dieza/dieza-unet-v7:latest",
        config="configs/v7_8_multitask_large.yaml", bucket="my-bucket", run_name="v78", gpu=gpu,
        strategy="spot", epochs=60, export=True, extra_entry_args=["--tile-size", "1024"],
    )
    pool = spec["workerPoolSpecs"][0]
    assert pool["machineSpec"] == {"machineType": machine, "acceleratorType": accel, "acceleratorCount": 1}
    args = pool["containerSpec"]["args"]
    assert args[args.index("--shards") + 1] == "gs://my-bucket/shards"
    assert args[args.index("--run-dir") + 1] == "gs://my-bucket/runs/v78"
    assert args[args.index("--profile") + 1] == profile
    assert args[args.index("--config") + 1] == "configs/v7_8_multitask_large.yaml"
    assert "--export" in args and args[-2:] == ["--tile-size", "1024"]
    assert spec["scheduling"]["strategy"] == "SPOT"
    assert spec["scheduling"]["restartJobOnWorkerRestart"] is True
    assert spec["baseOutputDirectory"]["outputUriPrefix"] == "gs://my-bucket/vertex/v78"


def test_vertex_strategies_and_cli_dry_run(capsys):
    vs = _load_script("vertex_submit")
    on_demand = vs.build_job_spec(image="img", config="configs/v7_5_multilabel_base.yaml", bucket="gs://b",
                                  run_name="r")
    assert "strategy" not in on_demand["scheduling"]
    flex = vs.build_job_spec(image="img", config="configs/v7_5_multilabel_base.yaml", bucket="gs://b",
                             run_name="r", gpu="h100-80", strategy="flex-start", max_wait_hours=1)
    assert flex["scheduling"]["strategy"] == "FLEX_START"
    assert flex["scheduling"]["maxWaitDuration"] == "3600s"
    with pytest.raises(ValueError):
        vs.build_job_spec(image="img", config="c.yaml", bucket="b", run_name="r", gpu="t4")

    rc = vs.main(["submit", "--project", "p", "--bucket", "b", "--config", "configs/v7_0_base_dropin.yaml",
                  "--gpu", "a100-80", "--strategy", "spot", "--run-name", "pytest-dry", "--dry-run",
                  "--", "--epochs", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "gcloud ai custom-jobs create" in out and "a2-ultragpu-1g" in out
    for spec_file in (_REPO_ROOT / "runs" / "vertex").glob("pytest-dry-*.json"):
        spec_file.unlink()


def test_train_local_dry_run(capsys):
    tl = _load_script("train_local")
    rc = tl.main(["--config", "configs/v7_5_multilabel_base.yaml", "--profile", "64gb", "--dry-run",
                  "--runs-dir", str(_REPO_ROOT / "runs" / "pytest-none")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "profile=64gb -> batch_size=16 grad_accum=1" in out


def test_gcs_checkpoint_syncer_async_and_server_side_best_copy(tmp_path):
    assert launch.parse_gcs_uri("gs://my-bucket/runs/v70") == ("my-bucket", "runs/v70")

    # 1. Mock GCS client: verify single upload of last.pt + server-side copy_blob for best.pt (U-19 / #9)
    stored: dict[str, bytes] = {}
    copies: list[tuple[str, str]] = []

    class _FakeBlob:
        def __init__(self, name: str) -> None:
            self.name = name

        def exists(self) -> bool:
            return self.name in stored

        def upload_from_filename(self, filename: str, timeout: float | None = None) -> None:
            stored[self.name] = Path(filename).read_bytes()

        def download_to_filename(self, filename: str) -> None:
            Path(filename).write_bytes(stored[self.name])

    class _FakeBucket:
        def blob(self, name: str) -> _FakeBlob:
            return _FakeBlob(name)

        def copy_blob(self, src_blob: _FakeBlob, _dst_bucket, new_name: str) -> _FakeBlob:
            copies.append((src_blob.name, new_name))
            stored[new_name] = stored[src_blob.name]
            return _FakeBlob(new_name)

    class _FakeClient:
        def bucket(self, _name: str) -> _FakeBucket:
            return _FakeBucket()

    syncer = launch.GCSCheckpointSyncer("gs://dieza-b/runs/v75", gcs_client=_FakeClient())
    local_dir = tmp_path / "ssd_run"
    local_dir.mkdir()
    (local_dir / "last.pt").write_bytes(b"weights_epoch_1")
    (local_dir / "history.jsonl").write_text('{"epoch":0}\n', encoding="utf-8")
    (local_dir / "run_manifest.json").write_text('{"run_id":"v75"}\n', encoding="utf-8")
    (local_dir / "epochs.jsonl").write_text('{"epoch":0,"schema_version":1}\n', encoding="utf-8")
    (local_dir / "steps.jsonl").write_text('{"global_step":1}\n', encoding="utf-8")
    (local_dir / "tb").mkdir()
    (local_dir / "tb" / "events.out.tfevents.1").write_bytes(b"tb_payload")

    syncer.sync_checkpoint_async(
        local_dir / "last.pt",
        is_best=True,
        history_path=local_dir / "history.jsonl",
        extra_files=(
            local_dir / "run_manifest.json",
            local_dir / "epochs.jsonl",
            local_dir / "steps.jsonl",
        ),
        extra_dirs=((local_dir / "tb", "tb"),),
    )
    assert syncer.flush(timeout_sec=10.0) is True
    assert stored["runs/v75/last.pt"] == b"weights_epoch_1"
    assert stored["runs/v75/best.pt"] == b"weights_epoch_1"
    assert copies == [("runs/v75/last.pt", "runs/v75/best.pt")]
    assert "runs/v75/history.jsonl" in stored
    assert "runs/v75/run_manifest.json" in stored
    assert "runs/v75/epochs.jsonl" in stored
    assert "runs/v75/steps.jsonl" in stored
    assert stored["runs/v75/tb/events.out.tfevents.1"] == b"tb_payload"
    # Verify staged temp files were cleaned up locally
    assert not list(local_dir.rglob("*.upload_stage.*"))

    restored = syncer.download_if_exists("last.pt", tmp_path / "restored" / "last.pt")
    assert restored is not None and restored.read_bytes() == b"weights_epoch_1"
    syncer.close(timeout_sec=5.0)


def test_vertex_entry_spot_resume_restores_alerts_jsonl(tmp_path, monkeypatch):
    ve = _load_script("vertex_entry")
    shards_dir = tmp_path / "shards"
    for split in ("train", "val"):
        (shards_dir / split).mkdir(parents=True)
        (shards_dir / split / f"{split}-000000.tar").write_bytes(b"tar")

    prior_alert = '{"event_type":"sigterm","epoch":1,"global_step":120}\n'
    remote_files: dict[str, bytes] = {
        "last.pt": b"ckpt_bytes",
        "history.jsonl": b'{"epoch":0}\n',
        "epochs.jsonl": b'{"epoch":0,"schema_version":1}\n',
        "steps.jsonl": b'{"global_step":50}\n',
        "alerts.jsonl": prior_alert.encode("utf-8"),
        "run_manifest.json": b'{"run_id":"spot_run"}\n',
    }
    downloaded: list[str] = []

    class _FakeSyncer:
        def __init__(self, gcs_uri: str) -> None:
            self.gcs_uri = gcs_uri

        def download_if_exists(self, rel_name: str, local_dst: Path) -> Path | None:
            downloaded.append(rel_name)
            if rel_name not in remote_files:
                return None
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_bytes(remote_files[rel_name])
            return local_dst

        def upload_file(self, local_path: Path, rel_name: str | None = None) -> str:
            return rel_name or local_path.name

        def close(self, timeout_sec: float = 10.0) -> None:
            return None

    seen_alerts_before_train: list[str] = []

    def _fake_run_training(**kwargs):
        out_dir = Path(kwargs["out_dir"])
        alerts_file = out_dir / "alerts.jsonl"
        if alerts_file.is_file():
            seen_alerts_before_train.append(alerts_file.read_text(encoding="utf-8"))
        return {"returncode": 0, "batch_size": 16, "grad_accum": 1}

    monkeypatch.setattr(ve, "GCSCheckpointSyncer", _FakeSyncer)
    monkeypatch.setattr(ve, "preflight_data_package", lambda: None)
    monkeypatch.setattr(ve, "detect_accelerator", lambda: launch.AcceleratorInfo("cuda", "A100", 80.0, True))
    monkeypatch.setattr(ve, "run_training", _fake_run_training)

    local_run_dir = tmp_path / "local_run"
    rc = ve.main(
        [
            "--config",
            "configs/v7_0_base_dropin.yaml",
            "--shards",
            str(shards_dir),
            "--run-dir",
            "gs://dieza-b/runs/spot_run",
            "--local-run-dir",
            str(local_run_dir),
            "--no-stage",
        ]
    )
    assert rc == 0
    assert "alerts.jsonl" in downloaded
    assert seen_alerts_before_train == [prior_alert]
    assert (local_run_dir / "alerts.jsonl").read_text(encoding="utf-8") == prior_alert

    # With --force-restart, prior logs including alerts.jsonl must NOT be downloaded
    downloaded.clear()
    fresh_dir = tmp_path / "local_fresh"
    rc2 = ve.main(
        [
            "--config",
            "configs/v7_0_base_dropin.yaml",
            "--shards",
            str(shards_dir),
            "--run-dir",
            "gs://dieza-b/runs/spot_run",
            "--local-run-dir",
            str(fresh_dir),
            "--no-stage",
            "--force-restart",
        ]
    )
    assert rc2 == 0
    assert downloaded == []
    assert not (fresh_dir / "alerts.jsonl").exists()


def test_stopped_training_is_not_a_failure(tmp_path):
    """U-19 (M10): exit code 143 after a clean checkpoint flush is reported as a stop, without retries."""
    calls = []

    def _runner(cmd):
        calls.append(cmd)
        return 143, ""

    res = launch.run_training(
        config="c.yaml", train_dir="t", val_dir="v", out_dir=tmp_path, batch_size=4, grad_accum=1,
        num_workers=0, runner=_runner,
    )
    assert res["stopped"] is True and res["returncode"] == 143 and len(calls) == 1


def test_stalled_upload_does_not_block_exit(tmp_path):
    """U-19 (M10): the process ends on time even if an upload hangs."""
    import subprocess
    import time

    code = (
        "import sys, time; sys.path.insert(0, sys.argv[1])\n"
        "from dieza_unet_v7.launch import GCSCheckpointSyncer as S\n"
        "s = S(sys.argv[2]); s.upload_file = lambda *a, **k: time.sleep(60)\n"
        "s.sync_checkpoint_async(sys.argv[3]); print(s.close(timeout_sec=0.3))\n"
    )
    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"x")
    t0 = time.monotonic()
    out = subprocess.run(
        [sys.executable, "-c", code, str(_REPO_ROOT / "src"), str(tmp_path / "m"), str(ckpt)],
        capture_output=True, text=True, timeout=40, check=True,
    )
    assert out.stdout.strip().endswith("False")
    assert time.monotonic() - t0 < 30


def test_vertex_entry_unwinds_on_signal():
    """U-19 (M10): SIGTERM outside of training raises SystemExit(143), so ``finally`` blocks run."""
    import signal

    ve = _load_script("vertex_entry")
    with pytest.raises(SystemExit) as exc:
        ve._exit_on_signal(signal.SIGTERM, None)
    assert exc.value.code == 143
