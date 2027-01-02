#!/usr/bin/env python3
"""Local workstation training for dieza-unet-v7+ (main path: a large local GPU, e.g. 64 GB VRAM).

Works with NVIDIA CUDA, AMD ROCm (PyTorch reports it as ``cuda``), Intel XPU, Apple MPS or CPU.

Typical usage:

    # 1) (once) build the full PDMX dataset locally on all CPU cores, no Colab timeouts
    python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --build-pdmx --max-scores 8000 --build-only

    # 2) train with the preset for the detected GPU (auto-resume from runs/<run-name>/last.pt)
    python scripts/train_local.py --config configs/v7_0_base_dropin.yaml --export

    # dry run: only print the detected profile and the commands
    python scripts/train_local.py --config configs/v7_5_multilabel_base.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from dieza_unet_v7.launch import (
    PROFILE_MIN_VRAM_GB,
    build_export_command,
    check_shard_dirs,
    config_stem,
    default_num_workers,
    detect_accelerator,
    find_resume_checkpoint,
    pick_profile,
    preflight_data_package,
    preset_for,
    run_training,
    stream_command,
)

ZENODO_FILES_URL = "https://zenodo.org/api/records/14648209/files"


def _download(filename: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"[local] using cached {dst} ({dst.stat().st_size / 1024**2:.1f} MB)")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = f"{ZENODO_FILES_URL}/{filename}/content"
    print(f"[local] downloading {url} -> {dst}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(8 * 1024 * 1024):
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r[local]   {done / 1024**2:.0f}/{total / 1024**2:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dst)
    return dst


def build_pdmx_dataset(args: argparse.Namespace) -> None:
    raw = Path(args.pdmx_raw_dir)
    csv_path = Path(args.pdmx_csv) if args.pdmx_csv else _download("PDMX.csv", raw / "PDMX.csv")
    mxl_tar = Path(args.mxl_tar) if args.mxl_tar else _download("mxl.tar.gz", raw / "mxl.tar.gz")
    manifest = raw / "pdmx_manifest.csv"
    data_dir = Path(args.data_dir)

    curate = [sys.executable, str(_REPO_ROOT / "scripts" / "prepare_pdmx.py"),
              "--pdmx-csv", str(csv_path), "--out-manifest", str(manifest)]
    if args.target_count is not None:
        curate += ["--target-count", str(args.target_count)]
    build = [sys.executable, str(_REPO_ROOT / "scripts" / "prepare_pdmx.py"), "--build-shards",
             "--config", str(args.config),
             "--manifest", str(manifest), "--mxl-tar", str(mxl_tar), "--out-dir", str(data_dir),
             "--max-pages-per-score", str(args.max_pages_per_score), "--shard-size", "100",
             "--workers", str(args.build_workers)]
    if args.max_scores is not None:
        build += ["--max-scores", str(args.max_scores)]

    for cmd in (curate, build):
        print("[local] " + " ".join(cmd), flush=True)
        if not args.dry_run:
            code, _ = stream_command(cmd)
            if code != 0:
                raise SystemExit(f"Dataset step failed with exit code {code}")
    if not args.dry_run:
        shutil.copy2(manifest, data_dir / manifest.name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local GPU training for dieza-unet-v7+")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=_REPO_ROOT / "data" / "shards",
                   help="Directory with train/ val/ (test/) WebDataset .tar shards")
    p.add_argument("--runs-dir", type=Path, default=_REPO_ROOT / "runs")
    p.add_argument("--run-name", type=str, default=None, help="Default: <config>-local")
    p.add_argument("--profile", choices=["auto", *PROFILE_MIN_VRAM_GB], default="auto",
                   help="GPU memory profile for batch presets (auto = from detected VRAM)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--device", type=str, default=None, help="cuda | xpu | mps | cpu (default: auto)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--smoke-steps", type=int, default=None)
    p.add_argument("--tile-size", type=int, default=None)
    p.add_argument("--visual-every", type=int, default=5)
    p.add_argument("--force-restart", action="store_true", help="Ignore an existing last.pt once")
    p.add_argument("--init-from", type=Path, default=None, help="Warm-start from prior phase checkpoint (.pt)")
    p.add_argument("--holdout-scans-dir", type=Path, default=None, help="Real holdout scans for periodic canary")
    p.add_argument("--real-train-dir", type=Path, default=None, help="Phase 4 real pseudo/CVAT .tar shards")
    p.add_argument("--gcs-sync-dir", type=str, default=None, help="Optional gs://bucket/runs/<name> or mirror dir for telemetry & checkpoint sync")
    p.add_argument("--change-tag", type=str, default=None, help="Short changepoint tag stored in run_manifest.json and registry/")
    p.add_argument("--change-category", type=str, default=None, help="Optional change category (architecture|data|loss|head|hyperparams|...)")
    p.add_argument("--notes", type=str, default=None, help="Optional run notes stored in run_manifest.json and registry/")
    p.add_argument("--register-run", action="store_true", help="Record compact evolution snapshot into registry/<run_id>.json on clean finish")
    p.add_argument("--max-oom-retries", type=int, default=3)
    p.add_argument("--export", action="store_true", help="Export best.pt to ONNX FP32/FP16/INT8 after training")
    p.add_argument("--dry-run", action="store_true")

    g = p.add_argument_group("local PDMX dataset build")
    g.add_argument("--build-pdmx", action="store_true", help="Download PDMX and render shards into --data-dir")
    g.add_argument("--build-only", action="store_true", help="Stop after building the dataset")
    g.add_argument("--pdmx-raw-dir", type=Path, default=_REPO_ROOT / "data" / "pdmx_raw")
    g.add_argument("--pdmx-csv", type=str, default=None)
    g.add_argument("--mxl-tar", type=str, default=None)
    g.add_argument("--max-scores", type=int, default=8000)
    g.add_argument("--target-count", type=int, default=None)
    g.add_argument("--max-pages-per-score", type=int, default=4)
    g.add_argument("--build-workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.build_pdmx:
        build_pdmx_dataset(args)
        if args.build_only:
            return 0

    acc = detect_accelerator()
    profile = pick_profile(acc.vram_gb) if args.profile == "auto" else args.profile
    if args.batch_size is None or args.grad_accum is None:
        preset_bs, preset_ga = preset_for(args.config, profile)
        batch_size = args.batch_size if args.batch_size is not None else preset_bs
        grad_accum = args.grad_accum if args.grad_accum is not None else preset_ga
    else:
        batch_size = args.batch_size
        grad_accum = args.grad_accum
    num_workers = default_num_workers() if args.num_workers is None else args.num_workers
    device = args.device or acc.device
    run_name = args.run_name or f"{config_stem(args.config)}-local"
    run_dir = Path(args.runs_dir) / run_name

    print(f"[local] accelerator: {acc.name} | kind={acc.kind} | VRAM={acc.vram_gb:.1f} GB | bf16={acc.bf16}")
    print(f"[local] profile={profile} -> batch_size={batch_size} grad_accum={grad_accum} "
          f"(effective {batch_size * grad_accum}) | num_workers={num_workers} | run_dir={run_dir}")
    if acc.kind == "cpu" and args.smoke_steps is None:
        print("[local] WARNING: no GPU detected - full training on CPU is not practical.")
    if acc.kind == "mps" and args.profile == "auto":
        print("[local] NOTE: Apple MPS does not report VRAM; pass --profile 64gb (or similar) explicitly.")

    resume = None if args.force_restart else find_resume_checkpoint(run_dir)
    print(f"[local] resume: {resume or 'fresh start'}")

    if args.dry_run:
        return 0

    preflight_data_package()
    counts = check_shard_dirs(args.data_dir)
    print(f"[local] shards: {counts}")

    run_dir.mkdir(parents=True, exist_ok=True)
    extra_train_args: list[str] = []
    if args.change_tag:
        extra_train_args += ["--change-tag", str(args.change_tag)]
    if args.change_category:
        extra_train_args += ["--change-category", str(args.change_category)]
    if args.notes:
        extra_train_args += ["--notes", str(args.notes)]
    if args.register_run:
        extra_train_args.append("--register-run")

    result = run_training(
        config=args.config,
        train_dir=Path(args.data_dir) / "train",
        val_dir=Path(args.data_dir) / "val",
        out_dir=run_dir,
        batch_size=batch_size,
        grad_accum=grad_accum,
        num_workers=num_workers,
        device=device,
        epochs=args.epochs,
        force_restart=args.force_restart,
        init_from=args.init_from,
        gcs_sync_dir=args.gcs_sync_dir,
        holdout_scans_dir=args.holdout_scans_dir,
        real_train_dir=args.real_train_dir,
        smoke_steps=args.smoke_steps,
        tile_size=args.tile_size,
        visual_every=args.visual_every,
        extra_args=extra_train_args,
        max_oom_retries=args.max_oom_retries,
    )
    (run_dir / "launch_info.json").write_text(
        json.dumps(
            {"environment": "local", "accelerator": acc.__dict__, "profile": profile, **result},
            indent=2,
        ),
        encoding="utf-8",
    )

    if result.get("stopped"):
        print("[local] training was stopped; run the same command again to continue from last.pt")
        return 143

    if args.export:
        ckpt = run_dir / "best.pt"
        if not ckpt.exists():
            ckpt = run_dir / "last.pt"
        val_dir = Path(args.data_dir) / "val"
        cmd = build_export_command(
            config=args.config,
            checkpoint=ckpt,
            out_dir=run_dir / "exports",
            calib_dir=val_dir if val_dir.is_dir() else None,
        )
        print("[local] " + " ".join(cmd), flush=True)
        code, _ = stream_command(cmd)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
