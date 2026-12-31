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
import signal
import sys
import threading
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from dieza_unet_v7.launch import (
    PROFILE_MIN_VRAM_GB,
    GCSCheckpointSyncer,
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
    stream_command,
)

# Telemetry logs restored from GCS on Spot resume (when --force-restart is not set).
# ``heartbeat.json`` is intentionally excluded: a newly restarted VM must NOT inherit a
# stale heartbeat from a dead/preempted VM; it writes a fresh heartbeat with an incremented
# ``attempt_id`` derived from the restored ``run_manifest.json``.
SPOT_RESTORE_TELEMETRY_FILES: tuple[str, ...] = (
    "history.jsonl",
    "epochs.jsonl",
    "steps.jsonl",
    "alerts.jsonl",
    "run_manifest.json",
)

# Lightweight telemetry files best-effort synced to GCS on job exit so external watchdogs
# see terminal heartbeat states alongside final alerts and manifest metadata.
FINAL_SYNC_TELEMETRY_FILES: tuple[str, ...] = (
    "heartbeat.json",
    "alerts.jsonl",
    "run_manifest.json",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vertex AI training entrypoint for dieza-unet-v7+")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--shards", type=str, required=True, help="gs://bucket/shards or local dir with train/ val/")
    p.add_argument("--run-dir", type=str, required=True, help="gs://bucket/runs/<name> or local dir")
    p.add_argument("--local-data", type=str, default="/tmp/dieza/shards", help="Fast local copy of shards")
    p.add_argument(
        "--local-run-dir",
        type=str,
        default="/tmp/dieza/run",
        help="Fast local SSD run dir when --run-dir is gs:// (avoids writing checkpoints to gcsfuse, U-19)",
    )
    p.add_argument("--no-stage", action="store_true", help="Read shards directly from --shards")
    p.add_argument("--profile", choices=["auto", *PROFILE_MIN_VRAM_GB], default="auto")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--smoke-steps", type=int, default=None)
    p.add_argument("--tile-size", type=int, default=None)
    p.add_argument("--init-from", type=str, default=None, help="Warm-start checkpoint (local path or gs://)")
    p.add_argument("--holdout-scans-dir", type=str, default=None, help="Holdout scans dir (local or gs://)")
    p.add_argument("--real-train-dir", type=str, default=None, help="Phase 4 real shards dir (local or gs://)")
    p.add_argument("--mid-epoch-ckpt-every", type=int, default=0, help="Mid-epoch checkpoint step interval")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--max-oom-retries", type=int, default=3)
    return p.parse_args(argv)


def _exit_on_signal(signum: int, _frame: object) -> None:
    """Outside of training (staging, export upload) unwind normally so final telemetry is still synced."""
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # While training/export runs, stream_command() swaps these for handlers that forward to the child
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, _exit_on_signal)
    shards_src = Path(gcs_to_fuse(args.shards))
    config = Path(args.config)
    if not config.is_absolute() and not config.exists():
        config = _REPO_ROOT / config

    os.environ.setdefault("DIEZA_ENV", "vertex")
    use_gcs_sync = args.run_dir.startswith("gs://")
    syncer: GCSCheckpointSyncer | None = None
    resuming = False
    if use_gcs_sync:
        local_run_dir = Path(args.local_run_dir)
        local_run_dir.mkdir(parents=True, exist_ok=True)
        syncer = GCSCheckpointSyncer(args.run_dir)
        if not args.force_restart:
            restored = syncer.download_if_exists("last.pt", local_run_dir / "last.pt")
            for log_name in SPOT_RESTORE_TELEMETRY_FILES:
                syncer.download_if_exists(log_name, local_run_dir / log_name)
            resuming = restored is not None
            if restored is not None:
                print(f"[vertex] restored resume checkpoint from {args.run_dir}/last.pt -> {restored}", flush=True)
        run_dir = local_run_dir
    else:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

    # Resolve optional warm-start checkpoint (copy from GCS to SSD if gs://); useless when resuming
    init_from_local: Path | None = None
    if args.init_from and not resuming:
        if args.init_from.startswith("gs://"):
            init_parent, init_name = args.init_from.rsplit("/", 1)
            init_syncer = GCSCheckpointSyncer(init_parent)
            init_dst = run_dir / f"_init_{init_name}"
            if init_syncer.download_if_exists(init_name, init_dst) is None:
                raise FileNotFoundError(f"--init-from object not found in GCS: {args.init_from}")
            init_syncer.close(timeout_sec=5.0)
            init_from_local = init_dst
        else:
            init_from_local = Path(args.init_from)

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
          f"shards={counts} | local_run_dir={run_dir} | remote_run_dir={args.run_dir}", flush=True)

    holdout_dir = Path(gcs_to_fuse(args.holdout_scans_dir)) if args.holdout_scans_dir else None
    real_dir = Path(gcs_to_fuse(args.real_train_dir)) if args.real_train_dir else None

    try:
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
            init_from=init_from_local,
            gcs_sync_dir=args.run_dir if use_gcs_sync else None,
            holdout_scans_dir=holdout_dir,
            real_train_dir=real_dir,
            mid_epoch_ckpt_every=args.mid_epoch_ckpt_every or None,
            smoke_steps=args.smoke_steps,
            tile_size=args.tile_size,
            max_oom_retries=args.max_oom_retries,
        )
        launch_info_path = run_dir / "launch_info.json"
        launch_info_path.write_text(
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
        if syncer is not None:
            syncer.upload_file(launch_info_path, rel_name="launch_info.json")
        if result.get("stopped"):
            return 143

        if args.export:
            ckpt = run_dir / "best.pt"
            if not ckpt.exists():
                ckpt = run_dir / "last.pt"
            export_dir = run_dir / "exports"
            cmd = build_export_command(
                config=config,
                checkpoint=ckpt,
                out_dir=export_dir,
                calib_dir=data_dir / "val",
            )
            print("[vertex] " + " ".join(cmd), flush=True)
            code, _ = stream_command(cmd)
            if code != 0:
                return code
            if syncer is not None:
                uploaded = syncer.upload_directory(export_dir, "exports")
                print(f"[vertex] uploaded {uploaded} exported artifact(s) -> {args.run_dir}/exports", flush=True)
        return 0
    finally:
        if syncer is not None:
            for telemetry_name in FINAL_SYNC_TELEMETRY_FILES:
                fp = run_dir / telemetry_name
                if fp.is_file():
                    try:
                        syncer.upload_file(fp, rel_name=telemetry_name)
                    except Exception as exc:  # noqa: BLE001 — final telemetry sync must not mask exit status
                        print(
                            f"[vertex] WARNING: failed to upload final {telemetry_name}: {type(exc).__name__}",
                            flush=True,
                        )
            syncer.close(timeout_sec=25.0)


if __name__ == "__main__":
    raise SystemExit(main())
