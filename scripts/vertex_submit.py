#!/usr/bin/env python3
"""Submit dieza-unet-v7+ training to Vertex AI Custom Training (single A100 / H100 GPU).

Requires a working Google Cloud SDK (``gcloud``) logged into the project that receives the
Google AI Ultra / Developer Program credits. Subcommands:

    # 1) one-time: build and push the training image with Cloud Build
    python scripts/vertex_submit.py build-image --project P --region europe-west4

    # 2) upload WebDataset shards (train/ val/ test/) to Cloud Storage
    python scripts/vertex_submit.py upload-shards --local data/shards --bucket gs://B

    # 3) submit a training job (auto-resumes when re-submitted with the same --run-name)
    python scripts/vertex_submit.py submit --project P --region europe-west4 --bucket gs://B \
        --config configs/v7_8_multitask_large.yaml --gpu a100-80 --strategy spot --export

    # follow logs
    python scripts/vertex_submit.py logs --project P --region europe-west4 --job JOB_ID

Every subcommand supports --dry-run (print the gcloud commands / job spec without running them).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REGION = "europe-west4"
DEFAULT_REPO = "dieza"
IMAGE_NAME = "dieza-unet-v7"

# Single-GPU Vertex AI machine shapes (the trainer is single-GPU; minimum is an A100).
GPU_MACHINES: dict[str, dict[str, object]] = {
    "a100-40": {"machineType": "a2-highgpu-1g", "acceleratorType": "NVIDIA_TESLA_A100", "profile": "40gb",
                "vcpus": 12},
    "a100-80": {"machineType": "a2-ultragpu-1g", "acceleratorType": "NVIDIA_A100_80GB", "profile": "80gb",
                "vcpus": 12},
    "h100-80": {"machineType": "a3-highgpu-1g", "acceleratorType": "NVIDIA_H100_80GB", "profile": "80gb",
                "vcpus": 26},
}

STRATEGIES: dict[str, str | None] = {
    "on-demand": None,  # default Vertex scheduling
    "spot": "SPOT",  # much cheaper, can be preempted -> job restarts and auto-resumes from last.pt
    "flex-start": "FLEX_START",  # Dynamic Workload Scheduler: waits for capacity (useful for H100)
}


def _gcloud() -> str:
    exe = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if exe is None:
        raise SystemExit("gcloud not found: install the Google Cloud SDK or run from Cloud Shell.")
    return exe


def _run(cmd: list[str], dry_run: bool) -> int:
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.call([_gcloud(), *cmd[1:]] if cmd and cmd[0] == "gcloud" else cmd)


def image_uri(project: str, region: str, repo: str = DEFAULT_REPO, tag: str = "latest") -> str:
    return f"{region}-docker.pkg.dev/{project}/{repo}/{IMAGE_NAME}:{tag}"


def _bucket_uri(bucket: str) -> str:
    b = bucket.rstrip("/")
    return b if b.startswith("gs://") else f"gs://{b}"


def build_job_spec(
    *,
    image: str,
    config: str,
    bucket: str,
    run_name: str,
    gpu: str = "a100-40",
    strategy: str = "on-demand",
    shards_prefix: str = "shards",
    epochs: int | None = None,
    export: bool = True,
    timeout_hours: float = 24.0,
    max_wait_hours: float = 2.0,
    boot_disk_gb: int = 200,
    service_account: str | None = None,
    extra_entry_args: list[str] | None = None,
) -> dict:
    """Build a Vertex AI CustomJobSpec dict (used as ``gcloud ai custom-jobs create --config``)."""
    if gpu not in GPU_MACHINES:
        raise ValueError(f"Unknown --gpu {gpu!r}; choose from {list(GPU_MACHINES)}")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown --strategy {strategy!r}; choose from {list(STRATEGIES)}")
    machine = GPU_MACHINES[gpu]
    b = _bucket_uri(bucket)
    config_rel = Path(config).as_posix()
    if Path(config).is_absolute():
        config_rel = Path(config).resolve().relative_to(_REPO_ROOT).as_posix()

    args = [
        "--config", config_rel,
        "--shards", f"{b}/{shards_prefix.strip('/')}",
        "--run-dir", f"{b}/runs/{run_name}",
        "--profile", str(machine["profile"]),
        "--num-workers", str(max(2, min(12, int(machine["vcpus"]) - 2))),
    ]
    if epochs is not None:
        args += ["--epochs", str(int(epochs))]
    if export:
        args.append("--export")
    args += list(extra_entry_args or [])

    scheduling: dict[str, object] = {
        "timeout": f"{int(timeout_hours * 3600)}s",
        "restartJobOnWorkerRestart": True,
    }
    if STRATEGIES[strategy]:
        scheduling["strategy"] = STRATEGIES[strategy]
    if strategy == "flex-start":
        scheduling["maxWaitDuration"] = f"{int(max_wait_hours * 3600)}s"

    spec: dict[str, object] = {
        "workerPoolSpecs": [
            {
                "machineSpec": {
                    "machineType": machine["machineType"],
                    "acceleratorType": machine["acceleratorType"],
                    "acceleratorCount": 1,
                },
                "replicaCount": 1,
                "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": int(boot_disk_gb)},
                "containerSpec": {
                    "imageUri": image,
                    "command": ["python", "scripts/vertex_entry.py"],
                    "args": args,
                    "env": [{"name": "PYTHONUNBUFFERED", "value": "1"}],
                },
            }
        ],
        "scheduling": scheduling,
        "baseOutputDirectory": {"outputUriPrefix": f"{b}/vertex/{run_name}"},
    }
    if service_account:
        spec["serviceAccount"] = service_account
    return spec


def cmd_build_image(a: argparse.Namespace) -> int:
    img = a.image or image_uri(a.project, a.region, a.repo, a.tag)
    rc = _run(["gcloud", "artifacts", "repositories", "describe", a.repo, f"--project={a.project}",
               f"--location={a.region}"], a.dry_run)
    if rc != 0:
        rc = _run(["gcloud", "artifacts", "repositories", "create", a.repo, "--repository-format=docker",
                   f"--project={a.project}", f"--location={a.region}",
                   "--description=dieza-unet-v7 training images"], a.dry_run)
        if rc != 0:
            return rc
    return _run(["gcloud", "builds", "submit", str(_REPO_ROOT), f"--project={a.project}",
                 f"--region={a.region}", "--config", str(_REPO_ROOT / "docker" / "vertex" / "cloudbuild.yaml"),
                 f"--substitutions=_IMAGE={img}"], a.dry_run)


def cmd_upload_shards(a: argparse.Namespace) -> int:
    local = Path(a.local)
    for split in ("train", "val"):
        if not a.dry_run and not list((local / split).glob("*.tar")):
            raise SystemExit(f"No .tar shards in {local / split}")
    dst = f"{_bucket_uri(a.bucket)}/{a.prefix.strip('/')}"
    return _run(["gcloud", "storage", "rsync", str(local), dst, "--recursive", "--delete-unmatched-destination-objects"]
                if a.delete else ["gcloud", "storage", "rsync", str(local), dst, "--recursive"], a.dry_run)


def cmd_submit(a: argparse.Namespace) -> int:
    img = a.image or image_uri(a.project, a.region, a.repo, a.tag)
    run_name = a.run_name or f"{Path(a.config).stem}-{a.gpu}"
    if a.gpu == "h100-80" and a.strategy == "on-demand":
        print("[vertex] NOTE: single-GPU a3-highgpu-1g is usually only available with --strategy spot or "
              "flex-start; consider one of them if the job stays pending.")
    spec = build_job_spec(
        image=img, config=a.config, bucket=a.bucket, run_name=run_name, gpu=a.gpu, strategy=a.strategy,
        shards_prefix=a.shards_prefix, epochs=a.epochs, export=a.export, timeout_hours=a.timeout_hours,
        max_wait_hours=a.max_wait_hours, boot_disk_gb=a.boot_disk_gb, service_account=a.service_account,
        extra_entry_args=a.extra,
    )
    out_dir = _REPO_ROOT / "runs" / "vertex"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / f"{run_name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")  # JSON is valid YAML for --config
    print(json.dumps(spec, indent=2))
    print(f"[vertex] job spec -> {spec_path}")
    return _run(["gcloud", "ai", "custom-jobs", "create", f"--project={a.project}", f"--region={a.region}",
                 f"--display-name=dieza-{run_name}", f"--config={spec_path}"], a.dry_run)


def cmd_logs(a: argparse.Namespace) -> int:
    return _run(["gcloud", "ai", "custom-jobs", "stream-logs", a.job, f"--project={a.project}",
                 f"--region={a.region}"], a.dry_run)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vertex AI training for dieza-unet-v7+ (A100 / H100)")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, project: bool = True) -> None:
        if project:
            sp.add_argument("--project", required=True)
            sp.add_argument("--region", default=DEFAULT_REGION)
        sp.add_argument("--dry-run", action="store_true")

    b = sub.add_parser("build-image", help="Build & push the training image with Cloud Build")
    common(b)
    b.add_argument("--repo", default=DEFAULT_REPO)
    b.add_argument("--tag", default="latest")
    b.add_argument("--image", default=None, help="Full image URI (overrides --repo/--tag)")
    b.set_defaults(func=cmd_build_image)

    u = sub.add_parser("upload-shards", help="rsync local train/ val/ test/ shards to Cloud Storage")
    common(u, project=False)
    u.add_argument("--local", default=str(_REPO_ROOT / "data" / "shards"))
    u.add_argument("--bucket", required=True)
    u.add_argument("--prefix", default="shards")
    u.add_argument("--delete", action="store_true", help="Delete remote shards missing locally")
    u.set_defaults(func=cmd_upload_shards)

    s = sub.add_parser("submit", help="Submit a Vertex AI Custom Job")
    common(s)
    s.add_argument("--bucket", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--gpu", choices=list(GPU_MACHINES), default="a100-40")
    s.add_argument("--strategy", choices=list(STRATEGIES), default="on-demand")
    s.add_argument("--run-name", default=None, help="Default: <config>-<gpu>; reuse to resume")
    s.add_argument("--shards-prefix", default="shards")
    s.add_argument("--epochs", type=int, default=None)
    s.add_argument("--export", action="store_true", help="Export ONNX FP32/FP16/INT8 after training")
    s.add_argument("--timeout-hours", type=float, default=24.0)
    s.add_argument("--max-wait-hours", type=float, default=2.0, help="flex-start only")
    s.add_argument("--boot-disk-gb", type=int, default=200)
    s.add_argument("--service-account", default=None)
    s.add_argument("--repo", default=DEFAULT_REPO)
    s.add_argument("--tag", default="latest")
    s.add_argument("--image", default=None)
    s.add_argument("extra", nargs=argparse.REMAINDER, help="Extra vertex_entry.py args after --")
    s.set_defaults(func=cmd_submit)

    lg = sub.add_parser("logs", help="Stream logs of a job")
    common(lg)
    lg.add_argument("--job", required=True)
    lg.set_defaults(func=cmd_logs)

    args = p.parse_args(argv)
    if getattr(args, "extra", None) and args.extra[:1] == ["--"]:
        args.extra = args.extra[1:]
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
