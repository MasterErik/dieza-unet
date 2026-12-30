#!/usr/bin/env python3
"""Container entrypoint for Vertex AI Custom Jobs (also runnable locally with plain paths).

Inside the job, Cloud Storage is mounted at ``/gcs/<bucket>`` (Cloud Storage FUSE), so
``gs://`` URIs are mapped to that mount. Flow:

1. copy ``<shards>/{train,val,test}/*.tar`` to the VM's local SSD;
2. pick batch / grad_accum for the GPU (A100 40GB -> 40gb, A100 80GB / H100 -> 80gb);
3. train with auto-resume from ``<run-dir>/last.pt`` (survives Spot preemption / job restarts)
   and automatic OOM back-off;
4. optionally export best.pt to ONNX FP32/FP16/INT8 with the ORT parity gate into ``<run-dir>/exports``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from dieza_unet_v7.launch import (
    PROFILE_MIN_VRAM_GB,
    build_export_command,
    check_shard_dirs,
    default_num_workers,
    detect_accelerator,
    gcs_to_fuse,
    pick_profile,
    preflight_data_package,
    preset_for,
    run_training,
    stage_shards,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vertex AI training entrypoint for dieza-unet-v7+")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--shards", type=str, required=True, help="gs://bucket/shards or local dir with train/ val/")
    p.add_argument("--run-dir", type=str, required=True, help="gs://bucket/runs/<name> or local dir")
    p.add_argument("--local-data", type=str, default="/tmp/dieza/shards", help="Fast local copy of shards")
    p.add_argument("--no-stage", action="store_true", help="Read shards directly from --shards")
    p.add_argument("--profile", choices=["auto", *PROFILE_MIN_VRAM_GB], default="auto")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--smoke-steps", type=int, default=None)
    p.add_argument("--tile-size", type=int, default=None)
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--max-oom-retries", type=int, default=3)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shards_src = Path(gcs_to_fuse(args.shards))
    run_dir = Path(gcs_to_fuse(args.run_dir))
    config = Path(args.config)
    if not config.is_absolute() and not config.exists():
        config = _REPO_ROOT / config

    preflight_data_package()
    if args.no_stage:
        data_dir = shards_src
    else:
        data_dir = Path(args.local_data)
        print(f"[vertex] staging shards {shards_src} -> {data_dir}", flush=True)
        print(f"[vertex] staged: {stage_shards(shards_src, data_dir)}", flush=True)
    counts = check_shard_dirs(data_dir)

    acc = detect_accelerator()
    profile = pick_profile(acc.vram_gb) if args.profile == "auto" else args.profile
    preset_bs, preset_ga = preset_for(config, profile)
    batch_size = args.batch_size or preset_bs
    grad_accum = args.grad_accum or preset_ga
    num_workers = default_num_workers(cap=12) if args.num_workers is None else args.num_workers
    print(f"[vertex] job={os.environ.get('CLOUD_ML_JOB_ID', '-')} | {acc.name} | VRAM={acc.vram_gb:.1f} GB | "
          f"profile={profile} | batch_size={batch_size} grad_accum={grad_accum} | workers={num_workers} | "
          f"shards={counts} | run_dir={run_dir}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_training(
        config=config,
        train_dir=data_dir / "train",
        val_dir=data_dir / "val",
        out_dir=run_dir,
        batch_size=batch_size,
        grad_accum=grad_accum,
        num_workers=num_workers,
        device=acc.device,
        epochs=args.epochs,
        force_restart=args.force_restart,
        smoke_steps=args.smoke_steps,
        tile_size=args.tile_size,
        max_oom_retries=args.max_oom_retries,
    )
    (run_dir / "launch_info.json").write_text(
        json.dumps(
            {
                "environment": "vertex",
                "job_id": os.environ.get("CLOUD_ML_JOB_ID"),
                "accelerator": acc.__dict__,
                "profile": profile,
                **result,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.export:
        ckpt = run_dir / "best.pt"
        if not ckpt.exists():
            ckpt = run_dir / "last.pt"
        cmd = build_export_command(config=config, checkpoint=ckpt, out_dir=run_dir / "exports")
        print("[vertex] " + " ".join(cmd), flush=True)
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
