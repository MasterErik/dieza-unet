"""Tests for Google Drive heavy-asset sync (scripts/sync_drive.py) and .gitignore hygiene."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_drive.py"
SYNC_CONFIG = REPO_ROOT / "configs" / "sync" / "drive_sync.yaml"


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_drive", SYNC_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sync_drive"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_load_default_config_and_group_selection() -> None:
    mod = _load_sync_module()
    cfg = mod.load_sync_config(SYNC_CONFIG)
    assert cfg.drive_folder_name == "dieza-unet-v7"
    assert {"shards", "pdmx_shards", "pdmx_manifest", "pdmx_raw", "models", "exports", "runs"} <= set(
        cfg.groups
    )

    pull_defaults = [g.name for g in mod.resolve_groups(cfg, None, action="pull")]
    assert "shards" in pull_defaults
    assert "models" in pull_defaults
    assert "pdmx_manifest" in pull_defaults
    assert "pdmx_raw" not in pull_defaults
    assert "runs" not in pull_defaults

    all_groups = [g.name for g in mod.resolve_groups(cfg, None, action="pull", include_all=True)]
    assert "pdmx_raw" in all_groups
    assert "runs" in all_groups

    explicit = [g.name for g in mod.resolve_groups(cfg, ["models,shards", "runs"], action="pull")]
    assert explicit == ["models", "shards", "runs"]

    with pytest.raises(ValueError, match="Unknown group"):
        mod.resolve_groups(cfg, ["nonexistent"], action="pull")


def test_privacy_denylist_blocks_scans_and_secrets() -> None:
    mod = _load_sync_module()

    allowed = [
        "data/shards/train/train-000000.tar",
        "data/pdmx/manifest.csv",
        "models/dieza-unet-v6.onnx",
        "exports/v7_0/dieza-v7-vision_fp16.onnx",
        "runs/v7_0/best.pt",
        "runs/v7_0/epochs.jsonl",
        "runs/v7_0/tb/events.out.tfevents.12345",
    ]
    for path in allowed:
        assert mod.is_sync_path_allowed(path), f"Expected allowed: {path}"

    blocked = [
        "data/holdout_scans/viskov.pdf",
        "data/holdout_scans/page_01.png",
        "runs/v7_0/canary/scan_01.png",
        "runs/pseudo_v6_smoke/cvat_hardest/images/000001.png",
        "runs/pseudo_v6_smoke/pseudo_report.json",
        "runs/baseline_v6/page_01_hann_overlay.png",
        "runs/baseline_v6/page_01_seam_diff.png",
        "runs/baseline_v6/baseline_v6_metrics.json",
        "runs/report.html",
        "models/.gitkeep",
        "data/pdmx/raw/PDMX.csv.part",
        "runs/v7_0/best.pt.upload_stage.123.tmp",
        "models/.env",
        "models/.env.local",
        "models/google_token.json",
        "models/client_secret_123.json",
        "tests/fixtures/score.pdf",
    ]
    for path in blocked:
        assert not mod.is_sync_path_allowed(path), f"Expected blocked: {path}"


def test_drive_dir_push_pull_incremental_and_privacy_filter(tmp_path: Path) -> None:
    mod = _load_sync_module()
    cfg = mod.load_sync_config(SYNC_CONFIG)

    repo_a = tmp_path / "machine_a"
    repo_b = tmp_path / "machine_b"
    drive = tmp_path / "MyDrive" / "dieza-unet-v7"

    # Populate machine A with allowed + blocked files
    (repo_a / "models").mkdir(parents=True)
    (repo_a / "models" / ".gitkeep").write_text("", encoding="utf-8")
    (repo_a / "models" / "dieza-unet-v6.onnx").write_bytes(b"onnx-bytes-123")
    (repo_a / "data" / "pdmx").mkdir(parents=True)
    (repo_a / "data" / "pdmx" / "manifest.csv").write_text("path,split\na.mxl,train\n", encoding="utf-8")
    (repo_a / "runs" / "v7_0" / "canary").mkdir(parents=True)
    (repo_a / "runs" / "v7_0" / "best.pt").write_bytes(b"ckpt-data")
    (repo_a / "runs" / "v7_0" / "canary" / "protected.png").write_bytes(b"secret-scan")
    (repo_a / "runs" / "pseudo_v6_smoke").mkdir(parents=True)
    (repo_a / "runs" / "pseudo_v6_smoke" / "pseudo_report.json").write_text("{}", encoding="utf-8")

    # Dry-run push writes nothing
    dry = mod.sync_group_via_drive_dir(
        cfg.groups["models"], action="push", repo_root=repo_a, drive_root=drive, dry_run=True
    )
    assert dry["copied"] == 1
    assert dry["blocked"] == 1  # .gitkeep
    assert not (drive / "models" / "dieza-unet-v6.onnx").exists()

    # Real push: models + pdmx_manifest + runs
    res_models = mod.sync_group_via_drive_dir(
        cfg.groups["models"], action="push", repo_root=repo_a, drive_root=drive
    )
    assert res_models["copied"] == 1
    assert (drive / "models" / "dieza-unet-v6.onnx").read_bytes() == b"onnx-bytes-123"
    assert not (drive / "models" / ".gitkeep").exists()

    # Repeat push skips unchanged file
    res_models_again = mod.sync_group_via_drive_dir(
        cfg.groups["models"], action="push", repo_root=repo_a, drive_root=drive
    )
    assert res_models_again["copied"] == 0
    assert res_models_again["skipped"] == 1

    res_manifest = mod.sync_group_via_drive_dir(
        cfg.groups["pdmx_manifest"], action="push", repo_root=repo_a, drive_root=drive
    )
    assert res_manifest["copied"] == 1
    assert (drive / "pdmx" / "manifest.csv").is_file()

    res_runs = mod.sync_group_via_drive_dir(
        cfg.groups["runs"], action="push", repo_root=repo_a, drive_root=drive
    )
    assert res_runs["copied"] == 1
    assert res_runs["blocked"] >= 2
    assert (drive / "runs" / "v7_0" / "best.pt").is_file()
    assert not (drive / "runs" / "v7_0" / "canary" / "protected.png").exists()
    assert not (drive / "runs" / "pseudo_v6_smoke" / "pseudo_report.json").exists()

    # Machine B pulls models + pdmx_manifest + runs from Drive
    for gname in ("models", "pdmx_manifest", "runs"):
        res_pull = mod.sync_group_via_drive_dir(
            cfg.groups[gname], action="pull", repo_root=repo_b, drive_root=drive
        )
        assert res_pull["copied"] == 1

    assert (repo_b / "models" / "dieza-unet-v6.onnx").read_bytes() == b"onnx-bytes-123"
    assert (repo_b / "data" / "pdmx" / "manifest.csv").read_text(encoding="utf-8").startswith("path,split")
    assert (repo_b / "runs" / "v7_0" / "best.pt").read_bytes() == b"ckpt-data"


def test_rclone_command_contains_privacy_excludes(tmp_path: Path) -> None:
    mod = _load_sync_module()
    cfg = mod.load_sync_config(SYNC_CONFIG)
    cmd = mod.build_rclone_command(
        cfg.groups["runs"],
        action="push",
        repo_root=tmp_path,
        rclone_remote="gdrive:dieza-unet-v7",
        dry_run=True,
    )
    assert cmd[:2] == ["rclone", "copy"]
    assert "--dry-run" in cmd
    assert "**/canary/**" in cmd
    assert "**/holdout_scans/**" in cmd
    assert "**/pseudo_v6_smoke/**" in cmd
    assert "*.pdf" in cmd

    file_cmd = mod.build_rclone_command(
        cfg.groups["pdmx_manifest"],
        action="pull",
        repo_root=tmp_path,
        rclone_remote="gdrive:dieza-unet-v7",
    )
    assert file_cmd[:2] == ["rclone", "copyto"]
    assert file_cmd[2] == "gdrive:dieza-unet-v7/pdmx/manifest.csv"


def test_detect_mounted_drive_dir_env_override(tmp_path: Path) -> None:
    mod = _load_sync_module()
    custom = tmp_path / "custom_drive"
    custom.mkdir()
    found = mod.detect_mounted_drive_dir("dieza-unet-v7", env={"DIEZA_DRIVE_DIR": str(custom)})
    assert found == custom


def test_gitignore_preserves_dirs_and_small_files_while_blocking_heavy_and_private() -> None:
    def _is_ignored(rel: str) -> bool:
        proc = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=REPO_ROOT,
            check=False,
        )
        return proc.returncode == 0

    # Must NOT be ignored (directories via .gitkeep + small safe metadata/telemetry)
    for tracked in [
        "data/pdmx/raw/.gitkeep",
        "data/pdmx/shards/train/.gitkeep",
        "data/shards/train/.gitkeep",
        "data/holdout_scans/.gitkeep",
        "models/.gitkeep",
        "runs/.gitkeep",
        "checkpoints/.gitkeep",
        "exports/.gitkeep",
        "data/pdmx/download_report.json",
        "data/pdmx/shards/build_summary.json",
        "runs/real_pdmx_smoke/v7_0/history.jsonl",
        "runs/real_pdmx_smoke/export_v7_0/export_report.json",
        "runs/real_pdmx_smoke/v7_0/tb/events.out.tfevents.123",
    ]:
        assert not _is_ignored(tracked), f"Should NOT be gitignored: {tracked}"

    # Must BE ignored (heavy data, weights, shards, scans, copyrighted outputs)
    for ignored in [
        "data/pdmx/raw/mxl.tar.gz",
        "data/pdmx/raw/PDMX.csv",
        "data/pdmx/manifest.csv",
        "data/pdmx/shards/train/train-000000.tar",
        "data/holdout_scans/viskov.pdf",
        "models/dieza-unet-v6.onnx",
        "runs/real_pdmx_smoke/v7_0/best.pt",
        "runs/real_pdmx_smoke/v7_0/visuals/val_epoch_001.png",
        "runs/v7_0/canary/scan.png",
        "runs/baseline_v6/page_01_hann_overlay.png",
        "runs/baseline_v6/baseline_v6_metrics.json",
        "runs/pseudo_v6_smoke/pseudo_report.json",
        "runs/pseudo_v6_smoke/cvat_hardest/images/000001.png",
        "runs/report.html",
    ]:
        assert _is_ignored(ignored), f"MUST be gitignored: {ignored}"
