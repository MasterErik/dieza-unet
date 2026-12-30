"""Shared training launcher for the three training environments of dieza-unet-v7+.

Used by:
  - ``scripts/train_local.py``  — local workstation GPU (e.g. 64 GB VRAM), main training path;
  - ``scripts/vertex_entry.py`` — container entrypoint inside a Vertex AI Custom Job (A100 / H100);
  - (Colab keeps its own lightweight notebook logic and is only meant for smoke / trial runs).

The module deliberately avoids importing ``torch`` at import time so that ``scripts/vertex_submit.py``
can reuse presets and helpers on a machine without PyTorch.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# GPU memory profiles and per-config presets
# ---------------------------------------------------------------------------

# Profile name -> minimum usable VRAM in GB (checked from largest to smallest).
PROFILE_MIN_VRAM_GB: dict[str, float] = {
    "80gb": 70.0,  # A100 80GB, H100 80GB, H200 (single GPU)
    "64gb": 56.0,  # local 64 GB workstation GPU
    "40gb": 36.0,  # A100 40GB, A6000 48GB
    "24gb": 20.0,  # L4, RTX 3090/4090
    "16gb": 12.0,  # T4, RTX 4080
    "cpu": 0.0,
}

# Config stem -> profile -> (batch_size, grad_accum). Effective batch stays at 16
# (the value the learning rates in configs/*.yaml were tuned for); bigger GPUs simply
# need fewer accumulation steps. If a preset still OOMs, run_training() halves the
# batch and doubles grad_accum automatically.
CONFIG_PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "v7_0_base_dropin": {
        "80gb": (16, 1), "64gb": (16, 1), "40gb": (16, 1), "24gb": (8, 2), "16gb": (2, 8), "cpu": (2, 1),
    },
    "v7_5_multilabel_base": {
        "80gb": (16, 1), "64gb": (16, 1), "40gb": (16, 1), "24gb": (8, 2), "16gb": (2, 8), "cpu": (2, 1),
    },
    "v7_8_multitask_large": {
        "80gb": (16, 1), "64gb": (8, 2), "40gb": (8, 2), "24gb": (4, 4), "16gb": (1, 16), "cpu": (1, 1),
    },
    "v8_0_realscan_large": {
        "80gb": (16, 1), "64gb": (8, 2), "40gb": (8, 2), "24gb": (4, 4), "16gb": (1, 16), "cpu": (1, 1),
    },
}

OOM_MARKERS: tuple[str, ...] = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "HIP out of memory",
    "MPS backend out of memory",
    "XPU out of memory",
)


@dataclass(frozen=True)
class AcceleratorInfo:
    kind: str  # "cuda" (NVIDIA or AMD ROCm), "mps", "xpu", "cpu"
    name: str
    vram_gb: float
    bf16: bool

    @property
    def device(self) -> str:
        return self.kind


def detect_accelerator() -> AcceleratorInfo:
    """Detect the best available accelerator (CUDA/ROCm, Apple MPS, Intel XPU, CPU)."""
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return AcceleratorInfo(
            kind="cuda",
            name=f"{props.name} ({backend})",
            vram_gb=props.total_memory / 1024**3,
            bf16=bool(torch.cuda.is_bf16_supported()),
        )
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        props = torch.xpu.get_device_properties(0)
        return AcceleratorInfo("xpu", str(props.name), props.total_memory / 1024**3, True)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        # Unified memory: VRAM is not reported, pick the profile explicitly with --profile.
        return AcceleratorInfo("mps", "Apple MPS", 0.0, False)
    return AcceleratorInfo("cpu", "CPU", 0.0, False)


def pick_profile(vram_gb: float) -> str:
    for name, min_gb in PROFILE_MIN_VRAM_GB.items():
        if vram_gb >= min_gb:
            return name
    return "cpu"


def config_stem(config: str | Path) -> str:
    return Path(config).stem


def preset_for(config: str | Path, profile: str) -> tuple[int, int]:
    """Return (batch_size, grad_accum) for a config + memory profile."""
    if profile not in PROFILE_MIN_VRAM_GB:
        raise ValueError(f"Unknown profile {profile!r}; choose from {list(PROFILE_MIN_VRAM_GB)}")
    stem = config_stem(config)
    presets = CONFIG_PRESETS.get(stem)
    if presets is None:
        raise KeyError(f"No presets for config {stem!r}; known: {sorted(CONFIG_PRESETS)}")
    return presets[profile]


def default_num_workers(cap: int = 8) -> int:
    return max(0, min(cap, (os.cpu_count() or 2) - 1))


# ---------------------------------------------------------------------------
# Paths, data staging and resume
# ---------------------------------------------------------------------------


def gcs_to_fuse(path: str) -> str:
    """Map ``gs://bucket/a/b`` to the Vertex AI Cloud Storage FUSE mount ``/gcs/bucket/a/b``."""
    if path.startswith("gs://"):
        return "/gcs/" + path[len("gs://") :].lstrip("/")
    return path


def find_resume_checkpoint(run_dir: str | Path) -> Path | None:
    ckpt = Path(run_dir) / "last.pt"
    return ckpt if ckpt.is_file() and ckpt.stat().st_size > 0 else None


def check_shard_dirs(data_dir: str | Path, splits: Sequence[str] = ("train", "val")) -> dict[str, int]:
    """Return number of .tar shards per split; raise if a required split is empty."""
    root = Path(data_dir)
    counts = {s: len(list((root / s).glob("*.tar"))) for s in splits}
    missing = [s for s, n in counts.items() if n == 0]
    if missing:
        raise FileNotFoundError(f"No .tar shards for split(s) {missing} under {root}")
    return counts


def stage_shards(src_root: str | Path, dst_root: str | Path, splits: Sequence[str] = ("train", "val", "test"),
                 max_workers: int = 8) -> dict[str, int]:
    """Copy ``<src>/<split>/*.tar`` to fast local disk (skips files that already match in size)."""
    src_root, dst_root = Path(src_root), Path(dst_root)
    jobs: list[tuple[Path, Path]] = []
    counts: dict[str, int] = {}
    for split in splits:
        tars = sorted((src_root / split).glob("*.tar"))
        counts[split] = len(tars)
        for src in tars:
            jobs.append((src, dst_root / split / src.name))

    def _copy(pair: tuple[Path, Path]) -> None:
        src, dst = pair
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, dst)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_copy, jobs))
    return counts


def preflight_data_package() -> None:
    """Fail fast if the full data pipeline is not importable.

    ``scripts/train.py`` silently falls back to a simplified reader when ``dieza_unet_v7.data``
    cannot be imported (e.g. verovio/resvg missing), which would change the labels.
    """
    try:
        import dieza_unet_v7.data  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "dieza_unet_v7.data is not importable; install the data extras: pip install -e '.[train,data]'"
        ) from exc


# ---------------------------------------------------------------------------
# Commands and the training loop with OOM back-off
# ---------------------------------------------------------------------------


def build_train_command(
    *,
    config: str | Path,
    train_dir: str | Path,
    val_dir: str | Path,
    out_dir: str | Path,
    batch_size: int,
    grad_accum: int,
    num_workers: int,
    device: str | None = None,
    epochs: int | None = None,
    resume: str | Path | None = None,
    smoke_steps: int | None = None,
    tile_size: int | None = None,
    visual_every: int = 5,
    extra_args: Sequence[str] = (),
    python: str = sys.executable,
) -> list[str]:
    cmd = [
        python, str(REPO_ROOT / "scripts" / "train.py"),
        "--config", str(config),
        "--train-dir", str(train_dir),
        "--val-dir", str(val_dir),
        "--out-dir", str(out_dir),
        "--batch-size", str(int(batch_size)),
        "--grad-accum", str(int(grad_accum)),
        "--num-workers", str(int(num_workers)),
        "--visual-every", str(int(visual_every)),
    ]
    if device:
        cmd += ["--device", device]
    if epochs is not None:
        cmd += ["--epochs", str(int(epochs))]
    if resume is not None:
        cmd += ["--resume", str(resume)]
    if smoke_steps is not None:
        cmd += ["--smoke-steps", str(int(smoke_steps))]
    if tile_size is not None:
        cmd += ["--tile-size", str(int(tile_size))]
    cmd += list(extra_args)
    return cmd


def build_export_command(
    *, config: str | Path, checkpoint: str | Path, out_dir: str | Path, python: str = sys.executable,
    fp16: bool = True, int8: bool = True, benchmark: bool = True,
) -> list[str]:
    cmd = [
        python, str(REPO_ROOT / "scripts" / "export_model.py"),
        "--config", str(config),
        "--checkpoint", str(checkpoint),
        "--out-dir", str(out_dir),
        "--name-prefix", "dieza-v7",
        "--atol", "1e-4",
    ]
    if fp16:
        cmd.append("--fp16")
    if int8:
        cmd.append("--int8")
    if benchmark:
        cmd.append("--benchmark")
    return cmd


def stream_command(cmd: Sequence[str], tail_lines: int = 200) -> tuple[int, str]:
    """Run a command, stream its output live and return (returncode, tail_of_output)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    tail: list[str] = []
    with subprocess.Popen(
        list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
        encoding="utf-8", errors="replace",
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail.append(line)
            if len(tail) > tail_lines:
                del tail[0]
        return proc.wait(), "".join(tail)


def is_oom(output: str) -> bool:
    return any(marker in output for marker in OOM_MARKERS)


def run_training(
    *,
    config: str | Path,
    train_dir: str | Path,
    val_dir: str | Path,
    out_dir: str | Path,
    batch_size: int,
    grad_accum: int,
    num_workers: int,
    device: str | None = None,
    epochs: int | None = None,
    force_restart: bool = False,
    smoke_steps: int | None = None,
    tile_size: int | None = None,
    visual_every: int = 5,
    extra_args: Sequence[str] = (),
    max_oom_retries: int = 3,
    runner: Callable[[Sequence[str]], tuple[int, str]] = stream_command,
) -> dict[str, object]:
    """Train with auto-resume from ``<out_dir>/last.pt`` and automatic OOM back-off.

    On an out-of-memory failure the batch size is halved and grad_accum doubled (effective
    batch preserved), then training resumes from the latest checkpoint.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bs, ga = int(batch_size), int(grad_accum)
    attempts: list[dict[str, object]] = []
    for attempt in range(max_oom_retries + 1):
        resume = None if (force_restart and attempt == 0) else find_resume_checkpoint(out_dir)
        cmd = build_train_command(
            config=config, train_dir=train_dir, val_dir=val_dir, out_dir=out_dir,
            batch_size=bs, grad_accum=ga, num_workers=num_workers, device=device, epochs=epochs,
            resume=resume, smoke_steps=smoke_steps, tile_size=tile_size, visual_every=visual_every,
            extra_args=extra_args,
        )
        print(f"[launch] attempt {attempt + 1}: batch_size={bs} grad_accum={ga} "
              f"resume={resume or '-'}", flush=True)
        print("[launch] " + " ".join(cmd), flush=True)
        code, tail = runner(cmd)
        attempts.append({"batch_size": bs, "grad_accum": ga, "returncode": code})
        if code == 0:
            return {"returncode": 0, "batch_size": bs, "grad_accum": ga, "attempts": attempts}
        if is_oom(tail) and bs > 1 and attempt < max_oom_retries:
            bs, ga = max(1, bs // 2), ga * 2
            print(f"[launch] out of memory -> retrying with batch_size={bs} grad_accum={ga}", flush=True)
            continue
        raise RuntimeError(f"Training failed with exit code {code} (attempts={attempts})")
    raise RuntimeError(f"Training still out of memory after {max_oom_retries} retries (attempts={attempts})")
