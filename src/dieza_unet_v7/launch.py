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
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    "v7_0_base_lowres": {
        "80gb": (16, 1), "64gb": (16, 1), "40gb": (16, 1), "24gb": (8, 2), "16gb": (2, 8), "cpu": (2, 1),
    },
    "v7_0_base_dots": {
        "80gb": (16, 1), "64gb": (16, 1), "40gb": (16, 1), "24gb": (8, 2), "16gb": (2, 8), "cpu": (2, 1),
    },
    "v7_5_multilabel_base": {
        "80gb": (16, 1), "64gb": (16, 1), "40gb": (16, 1), "24gb": (8, 2), "16gb": (2, 8), "cpu": (2, 1),
    },
    "v7_5_multilabel_large": {
        "80gb": (16, 1), "64gb": (8, 2), "40gb": (8, 2), "24gb": (4, 4), "16gb": (1, 16), "cpu": (1, 1),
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
    """Return (batch_size, grad_accum) for a config + memory profile.

    Generated Stage C1 ablation configs (``<base_stem>_c1_<variant>.yaml``) inherit
    the preset of ``<base_stem>``.
    """
    if profile not in PROFILE_MIN_VRAM_GB:
        raise ValueError(f"Unknown profile {profile!r}; choose from {list(PROFILE_MIN_VRAM_GB)}")
    stem = config_stem(config)
    presets = CONFIG_PRESETS.get(stem)
    if presets is None and "_c1_" in stem:
        presets = CONFIG_PRESETS.get(stem.split("_c1_", 1)[0])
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


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/prefix/path`` into ``(bucket_name, prefix_without_leading_slash)``."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = uri[len("gs://") :].strip("/")
    if not rest:
        raise ValueError(f"Empty bucket in GCS URI {uri!r}")
    parts = rest.split("/", 1)
    bucket = parts[0]
    prefix = parts[1].strip("/") if len(parts) > 1 else ""
    return bucket, prefix


_SYNC_URI_RE = re.compile(
    r"(?:file|gs|s3|http|https|ftp|gdrive)://[^\s'\",;)}\]]+",
    re.IGNORECASE,
)
_SYNC_DATA_URI_RE = re.compile(r"\bdata:[^\s'\",;)}\]]+", re.IGNORECASE)
_SYNC_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)}\]]+")
_SYNC_UNC_PATH_RE = re.compile(r"\\\\[^\s'\",;)}\]]+")
_SYNC_UNIX_PATH_RE = re.compile(r"(?:^|(?<=[\s(\['\":=,]))(?:~|\.\.?)?/[^\s'\",;)}\]]+")
_SYNC_FILE_TOKEN_RE = re.compile(
    r"[^\s'\",;)}\]]+\.(?:png|jpe?g|webp|tiff?|bmp|pdf|svg|tar|gz|zip|pt|pth|onnx|ckpt|"
    r"ya?ml|jsonl?|py|txt|csv|xml|mxl|mei|musicxml)\b",
    re.IGNORECASE,
)
_SYNC_AUTH_SCHEME_RE = re.compile(r"\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_SYNC_SECRET_KV_RE = re.compile(
    r"\b(token|secret|password|passwd|api[_-]?key|authorization|auth|cookie)(\s*[=:]\s*)[^\s,;)}\]]+",
    re.IGNORECASE,
)


def _sanitize_sync_error(error: BaseException | str | None, *, max_len: int = 160) -> str | None:
    """Return a short privacy-safe error summary (no URIs, local paths, filenames, or secrets)."""
    if error is None:
        return None
    raw = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    text = re.sub(r"[\r\n\t\x00]+", " ", raw).strip()
    if not text:
        return None
    text = _SYNC_URI_RE.sub("<redacted_uri>", text)
    text = _SYNC_DATA_URI_RE.sub("<redacted_uri>", text)
    text = _SYNC_WIN_PATH_RE.sub("<redacted_path>", text)
    text = _SYNC_UNC_PATH_RE.sub("<redacted_path>", text)
    text = _SYNC_UNIX_PATH_RE.sub("<redacted_path>", text)
    text = _SYNC_FILE_TOKEN_RE.sub("<redacted_file>", text)
    text = _SYNC_AUTH_SCHEME_RE.sub(r"\1 <redacted_secret>", text)
    text = _SYNC_SECRET_KV_RE.sub(r"\1\2<redacted_secret>", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


class _DaemonWorker:
    """One background thread running jobs in order.

    Unlike ``ThreadPoolExecutor`` its thread is a daemon: a stalled upload cannot keep the process alive
    after the Spot grace period.
    """

    def __init__(self, name: str) -> None:
        self._jobs: queue.SimpleQueue[tuple[Future[None], Callable[[], None]] | None] = queue.SimpleQueue()
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def _run(self) -> None:
        while (job := self._jobs.get()) is not None:
            future, fn = job
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 - handed to whoever waits on the future
                future.set_exception(exc)
            else:
                future.set_result(None)

    def submit(self, fn: Callable[[], None]) -> Future[None]:
        future: Future[None] = Future()
        self._jobs.put((future, fn))
        return future

    def stop(self) -> None:
        """Finish queued jobs, then end the thread; does not wait."""
        self._jobs.put(None)


# Per-request timeout, so a stalled connection cannot hold the VM past the Spot grace period
GCS_UPLOAD_TIMEOUT_SEC = 120.0


class GCSCheckpointSyncer:
    """Async checkpoint & artifact syncer between local SSD and GCS (U-19 / U-26).

    Design for Spot VMs (30s preemption grace period):
      - Writes checkpoints locally on fast SSD (zero gcsfuse corruption/stall risk).
      - Uploads ``last.pt`` asynchronously via ``google.cloud.storage`` (atomic GCS object
        replacement — the prior ``last.pt`` stays intact until upload completes).
      - Creates ``best.pt`` via **server-side ``bucket.copy_blob``** instead of uploading a
        second 250-870 MB file, fitting easily within the 30s Spot SIGTERM window.
      - Supports a local filesystem directory mirror as target (useful for tests/local runs).
      - Tracks thread-safe sync observability (``get_sync_status``) and invokes an optional
        ``on_sync_result(ok, epoch, global_step, error_str)`` callback after every upload.
    """

    def __init__(
        self,
        remote_uri: str | Path,
        *,
        gcs_client: Any | None = None,
        on_sync_result: Callable[[bool, int | None, int | None, str | None], None] | None = None,
    ) -> None:
        self.remote_uri = str(remote_uri)
        self.is_gcs = self.remote_uri.startswith("gs://")
        self._executor = _DaemonWorker("gcs-sync")
        self._pending: Future[None] | None = None
        self._last_error: Exception | None = None
        self._stage_seq = 0
        self._on_sync_result = on_sync_result
        self._status_lock = threading.Lock()
        self._last_synced_utc: str | None = None
        self._last_synced_epoch: int | None = None
        self._last_synced_step: int | None = None
        self._last_sync_error_str: str | None = None
        self._consecutive_failures: int = 0
        self._sync_ok_count: int = 0

        if self.is_gcs:
            self.bucket_name, self.prefix = parse_gcs_uri(self.remote_uri)
            if gcs_client is not None:
                self._client = gcs_client
            else:
                try:
                    from google.cloud import storage  # type: ignore[import-untyped]
                except ImportError as exc:
                    raise RuntimeError(
                        "google-cloud-storage is required to sync checkpoints to gs:// URIs "
                        "(install with: pip install -e '.[vertex]')"
                    ) from exc
                self._client = storage.Client()
            self._bucket = self._client.bucket(self.bucket_name)
            self._local_mirror: Path | None = None
        else:
            self.bucket_name = ""
            self.prefix = ""
            self._client = None
            self._bucket = None
            self._local_mirror = Path(self.remote_uri)
            self._local_mirror.mkdir(parents=True, exist_ok=True)

    def _blob_name(self, rel_path: str) -> str:
        rel = rel_path.lstrip("/").replace("\\", "/")
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def download_if_exists(self, rel_name: str, local_dst: str | Path) -> Path | None:
        """Download ``rel_name`` from remote into ``local_dst`` atomically if it exists."""
        dst = Path(local_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".dl.tmp")

        if self.is_gcs:
            blob = self._bucket.blob(self._blob_name(rel_name))
            if not blob.exists():
                return None
            blob.download_to_filename(str(tmp))
            os.replace(tmp, dst)
            return dst

        assert self._local_mirror is not None
        src = self._local_mirror / rel_name
        if not src.is_file() or src.stat().st_size == 0:
            return None
        if src.resolve() == dst.resolve():
            return dst
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return dst

    def upload_file(self, local_path: str | Path, rel_name: str | None = None) -> None:
        """Synchronously upload a single local file atomically to remote."""
        src = Path(local_path)
        if not src.is_file():
            return
        rel = rel_name or src.name
        if self.is_gcs:
            blob = self._bucket.blob(self._blob_name(rel))
            blob.upload_from_filename(str(src), timeout=GCS_UPLOAD_TIMEOUT_SEC)
            return

        assert self._local_mirror is not None
        dst = self._local_mirror / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() == dst.resolve():
            return
        tmp = dst.with_suffix(dst.suffix + ".sync.tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    def copy_remote(self, src_rel: str, dst_rel: str) -> None:
        """Server-side copy inside GCS (or atomic local copy in mirror mode)."""
        if self.is_gcs:
            src_blob = self._bucket.blob(self._blob_name(src_rel))
            self._bucket.copy_blob(src_blob, self._bucket, new_name=self._blob_name(dst_rel))
            return

        assert self._local_mirror is not None
        src = self._local_mirror / src_rel
        dst = self._local_mirror / dst_rel
        if not src.is_file():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".copy.tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    def upload_directory(self, local_dir: str | Path, remote_subdir: str) -> int:
        """Upload every file under ``local_dir`` into ``<remote>/<remote_subdir>/``."""
        root = Path(local_dir)
        if not root.is_dir():
            return 0
        count = 0
        for fp in sorted(root.rglob("*")):
            if not fp.is_file():
                continue
            rel = f"{remote_subdir.strip('/')}/{fp.relative_to(root).as_posix()}"
            self.upload_file(fp, rel_name=rel)
            count += 1
        return count

    def get_sync_status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of checkpoint sync observability counters."""
        with self._status_lock:
            return {
                "last_synced_utc": self._last_synced_utc,
                "last_synced_epoch": self._last_synced_epoch,
                "last_synced_step": self._last_synced_step,
                "last_sync_error": self._last_sync_error_str,
                "consecutive_failures": self._consecutive_failures,
                "sync_ok_count": self._sync_ok_count,
            }

    def _record_sync_outcome(
        self,
        ok: bool,
        epoch: int | None,
        global_step: int | None,
        err_str: str | None,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._status_lock:
            if ok:
                self._last_synced_utc = now_iso
                if epoch is not None:
                    self._last_synced_epoch = int(epoch)
                if global_step is not None:
                    self._last_synced_step = int(global_step)
                self._last_sync_error_str = None
                self._consecutive_failures = 0
                self._sync_ok_count += 1
            else:
                self._consecutive_failures += 1
                self._last_sync_error_str = err_str or "sync_failed"

        cb = self._on_sync_result
        if cb is not None:
            try:
                cb(ok, epoch, global_step, err_str)
            except Exception as cb_exc:  # noqa: BLE001 — callback errors must never crash sync/training
                safe_cb_err = _sanitize_sync_error(cb_exc) or type(cb_exc).__name__
                print(
                    f"[gcs-sync] WARNING: on_sync_result callback failed: {safe_cb_err}",
                    flush=True,
                )

    def sync_checkpoint_async(
        self,
        local_last_path: str | Path,
        *,
        is_best: bool = False,
        history_path: str | Path | None = None,
        extra_files: Sequence[str | Path] | None = None,
        extra_dirs: Sequence[tuple[str | Path, str]] | None = None,
        epoch: int | None = None,
        global_step: int | None = None,
    ) -> Future[None]:
        """Snapshot local ``last.pt`` + telemetry artifacts and asynchronously upload (+ server-side ``best.pt`` copy)."""
        epoch_val = int(epoch) if epoch is not None else None
        step_val = int(global_step) if global_step is not None else None
        self._stage_seq += 1
        seq = self._stage_seq
        src = Path(local_last_path)
        # Stage private copies with unique suffix so next-epoch writes cannot race with in-flight uploads
        staged = src.with_name(f"{src.name}.upload_stage.{seq}")
        shutil.copy2(src, staged)

        staged_extras: list[tuple[Path, str]] = []
        if history_path is not None and Path(history_path).is_file():
            hist_src = Path(history_path)
            hist_staged = hist_src.with_name(f"{hist_src.name}.upload_stage.{seq}")
            shutil.copy2(hist_src, hist_staged)
            staged_extras.append((hist_staged, "history.jsonl"))

        seen_rels: set[str] = {rel for _, rel in staged_extras}
        if extra_files is not None:
            for item in extra_files:
                fp = Path(item)
                if not fp.is_file() or fp.name in seen_rels:
                    continue
                tmp_fp = fp.with_name(f"{fp.name}.upload_stage.{seq}")
                shutil.copy2(fp, tmp_fp)
                staged_extras.append((tmp_fp, fp.name))
                seen_rels.add(fp.name)

        if extra_dirs is not None:
            for dir_path, remote_subdir in extra_dirs:
                root = Path(dir_path)
                if not root.is_dir():
                    continue
                sub = remote_subdir.strip("/")
                for fp in sorted(root.rglob("*")):
                    if not fp.is_file() or ".upload_stage." in fp.name:
                        continue
                    rel = f"{sub}/{fp.relative_to(root).as_posix()}" if sub else fp.relative_to(root).as_posix()
                    if rel in seen_rels:
                        continue
                    tmp_fp = fp.with_name(f"{fp.name}.upload_stage.{seq}")
                    try:
                        shutil.copy2(fp, tmp_fp)
                    except OSError:
                        continue
                    staged_extras.append((tmp_fp, rel))
                    seen_rels.add(rel)

        def _worker() -> None:
            try:
                self.upload_file(staged, rel_name="last.pt")
                if is_best:
                    self.copy_remote("last.pt", "best.pt")
                for tmp_fp, rel_name in staged_extras:
                    if tmp_fp.is_file():
                        self.upload_file(tmp_fp, rel_name=rel_name)
            except Exception as exc:
                self._last_error = exc
                err_str = _sanitize_sync_error(exc) or type(exc).__name__
                print(f"[gcs-sync] WARNING: async checkpoint upload failed: {err_str}", flush=True)
                self._record_sync_outcome(False, epoch_val, step_val, err_str)
                raise
            else:
                self._record_sync_outcome(True, epoch_val, step_val, None)
            finally:
                for tmp_f in (staged, *(p for p, _ in staged_extras)):
                    if tmp_f is not None and tmp_f.exists():
                        try:
                            tmp_f.unlink()
                        except OSError:
                            pass

        self._pending = self._executor.submit(_worker)
        return self._pending

    def flush(self, timeout_sec: float = 25.0) -> bool:
        """Block until the in-flight upload finishes (bounded by Spot grace period)."""
        fut = self._pending
        if fut is None:
            return True
        try:
            fut.result(timeout=timeout_sec)
            return True
        except Exception as exc:  # noqa: BLE001 — Spot shutdown flush must not crash caller
            err_str = _sanitize_sync_error(exc) or type(exc).__name__
            print(f"[gcs-sync] WARNING: flush did not complete within {timeout_sec:.1f}s: {err_str}", flush=True)
            return False

    def close(self, timeout_sec: float = 25.0) -> bool:
        ok = self.flush(timeout_sec=timeout_sec)
        self._executor.stop()
        return ok


# ---------------------------------------------------------------------------
# Cross-machine lightweight telemetry sync (no checkpoints, no copyrighted scans)
# ---------------------------------------------------------------------------

LIGHTWEIGHT_TELEMETRY_FILES: frozenset[str] = frozenset(
    {
        "run_manifest.json",
        "heartbeat.json",
        "epochs.jsonl",
        "history.jsonl",
        "steps.jsonl",
        "alerts.jsonl",
        "launch_info.json",
    }
)
LIGHTWEIGHT_TELEMETRY_SUBDIRS: frozenset[str] = frozenset({"tb", "dvclive"})
_BLOCKED_TELEMETRY_EXTS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".bin",
        ".safetensors",
        ".tar",
        ".gz",
        ".zip",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
    }
)


def is_lightweight_telemetry_relpath(rel_path: str) -> bool:
    """Return True iff ``rel_path`` (inside a run dir) is safe, lightweight telemetry.

    Allows canonical JSON/JSONL logs plus ``tb/`` (TensorBoard tfevents) and ``dvclive/``
    scalar metadata. Explicitly blocks checkpoints, ONNX weights, staging temp files,
    visual overlays, and ``canary/`` holdout scan images.
    """
    norm = str(rel_path).replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return False
    leaf = parts[-1]
    if ".upload_stage." in leaf or leaf.endswith((".tmp", ".part")):
        return False
    if Path(leaf).suffix.lower() in _BLOCKED_TELEMETRY_EXTS:
        return False
    if len(parts) == 1:
        return leaf in LIGHTWEIGHT_TELEMETRY_FILES
    return parts[0] in LIGHTWEIGHT_TELEMETRY_SUBDIRS


def _discover_local_telemetry_runs(
    local_runs_dir: Path,
    run_ids: Sequence[str] | None = None,
) -> list[tuple[str, Path]]:
    """Find ``(run_id, run_dir)`` pairs under ``local_runs_dir`` containing telemetry files."""
    if not local_runs_dir.is_dir():
        return []
    wanted = {str(r).strip() for r in run_ids if str(r).strip()} if run_ids else None
    found: list[tuple[str, Path]] = []

    def _has_telemetry(d: Path) -> bool:
        return any((d / f).is_file() for f in LIGHTWEIGHT_TELEMETRY_FILES) or any(
            (d / s).is_dir() for s in LIGHTWEIGHT_TELEMETRY_SUBDIRS
        )

    if _has_telemetry(local_runs_dir):
        rid = local_runs_dir.name
        if wanted is None or rid in wanted:
            found.append((rid, local_runs_dir))
        return found

    for child in sorted(local_runs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if _has_telemetry(child) and (wanted is None or child.name in wanted):
            found.append((child.name, child))
    return found


def sync_telemetry_to_remote(
    local_runs_dir: str | Path,
    remote_runs_uri: str | Path,
    *,
    run_ids: Sequence[str] | None = None,
    gcs_client: Any | None = None,
) -> dict[str, Any]:
    """Push allowlisted lightweight telemetry (JSON/JSONL + ``tb/`` + ``dvclive/``) to GCS or a shared dir.

    Never uploads checkpoints (``.pt``), ONNX exports, ``visuals/``, or ``canary/`` scans.
    """
    src_root = Path(local_runs_dir)
    uri_str = str(remote_runs_uri)
    is_gcs = uri_str.startswith("gs://")
    runs = _discover_local_telemetry_runs(src_root, run_ids=run_ids)

    bucket = None
    prefix = ""
    remote_root: Path | None = None
    if is_gcs:
        bucket_name, prefix = parse_gcs_uri(uri_str)
        if gcs_client is not None:
            client = gcs_client
        else:
            try:
                from google.cloud import storage  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-storage is required to sync telemetry to gs:// URIs "
                    "(install with: pip install -e '.[vertex]')"
                ) from exc
            client = storage.Client()
        bucket = client.bucket(bucket_name)
    else:
        remote_root = Path(uri_str)
        remote_root.mkdir(parents=True, exist_ok=True)

    uploaded = 0
    skipped = 0
    synced_runs: list[str] = []

    for rid, run_dir in runs:
        run_had_files = False
        for fp in sorted(run_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(run_dir).as_posix()
            if not is_lightweight_telemetry_relpath(rel):
                continue
            run_had_files = True
            remote_rel = f"{rid}/{rel}"
            if is_gcs:
                assert bucket is not None
                blob_name = f"{prefix}/{remote_rel}" if prefix else remote_rel
                blob = bucket.blob(blob_name)
                blob.upload_from_filename(str(fp), timeout=GCS_UPLOAD_TIMEOUT_SEC)
                uploaded += 1
            else:
                assert remote_root is not None
                dst = remote_root / rid / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_file() and dst.stat().st_size == fp.stat().st_size and dst.stat().st_mtime >= fp.stat().st_mtime:
                    skipped += 1
                    continue
                tmp = dst.with_name(f"{dst.name}.sync.tmp")
                shutil.copy2(fp, tmp)
                os.replace(tmp, dst)
                uploaded += 1
        if run_had_files:
            synced_runs.append(rid)

    return {
        "direction": "push",
        "remote": uri_str,
        "local": str(src_root),
        "runs": synced_runs,
        "files_synced": uploaded,
        "files_skipped": skipped,
    }


def sync_telemetry_from_remote(
    remote_runs_uri: str | Path,
    local_runs_dir: str | Path,
    *,
    run_ids: Sequence[str] | None = None,
    gcs_client: Any | None = None,
) -> dict[str, Any]:
    """Pull allowlisted lightweight telemetry (JSON/JSONL + ``tb/`` + ``dvclive/``) from GCS or a shared dir.

    Enables instant ``tensorboard --logdir runs`` and ``scripts/monitor_report.py`` on a fresh machine
    without downloading multi-hundred-MB checkpoints or copyrighted holdout scan images.
    """
    dst_root = Path(local_runs_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    uri_str = str(remote_runs_uri)
    is_gcs = uri_str.startswith("gs://")
    wanted = {str(r).strip() for r in run_ids if str(r).strip()} if run_ids else None

    downloaded = 0
    skipped = 0
    synced_runs_set: set[str] = set()

    if is_gcs:
        bucket_name, prefix = parse_gcs_uri(uri_str)
        if gcs_client is not None:
            client = gcs_client
        else:
            try:
                from google.cloud import storage  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-storage is required to sync telemetry from gs:// URIs "
                    "(install with: pip install -e '.[vertex]')"
                ) from exc
            client = storage.Client()
        bucket = client.bucket(bucket_name)
        list_prefix = f"{prefix}/" if prefix else ""
        for blob in bucket.list_blobs(prefix=list_prefix):
            name = str(getattr(blob, "name", "") or "")
            if not name or name.endswith("/"):
                continue
            rel_from_prefix = name[len(list_prefix):] if list_prefix and name.startswith(list_prefix) else name
            parts = [p for p in rel_from_prefix.strip("/").split("/") if p]
            if len(parts) < 2:
                continue
            rid = parts[0]
            inner_rel = "/".join(parts[1:])
            if wanted is not None and rid not in wanted:
                continue
            if not is_lightweight_telemetry_relpath(inner_rel):
                continue

            local_dst = dst_root / rid / inner_rel
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            remote_size = getattr(blob, "size", None)
            remote_updated = getattr(blob, "updated", None)
            if (
                local_dst.is_file()
                and remote_size is not None
                and local_dst.stat().st_size == int(remote_size)
                and (remote_updated is None or local_dst.stat().st_mtime >= remote_updated.timestamp())
            ):
                skipped += 1
                synced_runs_set.add(rid)
                continue
            tmp = local_dst.with_name(f"{local_dst.name}.dl.tmp")
            blob.download_to_filename(str(tmp))
            os.replace(tmp, local_dst)
            downloaded += 1
            synced_runs_set.add(rid)
    else:
        remote_root = Path(uri_str)
        if not remote_root.is_dir():
            raise FileNotFoundError(f"Remote telemetry directory does not exist: {remote_root}")
        runs = _discover_local_telemetry_runs(remote_root, run_ids=run_ids)
        for rid, run_dir in runs:
            for fp in sorted(run_dir.rglob("*")):
                if not fp.is_file():
                    continue
                inner_rel = fp.relative_to(run_dir).as_posix()
                if not is_lightweight_telemetry_relpath(inner_rel):
                    continue
                local_dst = dst_root / rid / inner_rel
                local_dst.parent.mkdir(parents=True, exist_ok=True)
                if (
                    local_dst.is_file()
                    and local_dst.stat().st_size == fp.stat().st_size
                    and local_dst.stat().st_mtime >= fp.stat().st_mtime
                ):
                    skipped += 1
                    synced_runs_set.add(rid)
                    continue
                tmp = local_dst.with_name(f"{local_dst.name}.dl.tmp")
                shutil.copy2(fp, tmp)
                os.replace(tmp, local_dst)
                downloaded += 1
                synced_runs_set.add(rid)

    return {
        "direction": "pull",
        "remote": uri_str,
        "local": str(dst_root),
        "runs": sorted(synced_runs_set),
        "files_synced": downloaded,
        "files_skipped": skipped,
    }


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
    init_from: str | Path | None = None,
    gcs_sync_dir: str | None = None,
    holdout_scans_dir: str | Path | None = None,
    real_train_dir: str | Path | None = None,
    mid_epoch_ckpt_every: int | None = None,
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
    elif init_from is not None:
        cmd += ["--init-from", str(init_from)]
    if gcs_sync_dir:
        cmd += ["--gcs-sync-dir", str(gcs_sync_dir)]
    if holdout_scans_dir is not None:
        cmd += ["--holdout-scans-dir", str(holdout_scans_dir)]
    if real_train_dir is not None:
        cmd += ["--real-train-dir", str(real_train_dir)]
    if mid_epoch_ckpt_every is not None and int(mid_epoch_ckpt_every) > 0:
        cmd += ["--mid-epoch-ckpt-every", str(int(mid_epoch_ckpt_every))]
    if smoke_steps is not None:
        cmd += ["--smoke-steps", str(int(smoke_steps))]
    if tile_size is not None:
        cmd += ["--tile-size", str(int(tile_size))]
    cmd += list(extra_args)
    return cmd


def build_export_command(
    *,
    config: str | Path,
    checkpoint: str | Path,
    out_dir: str | Path,
    python: str = sys.executable,
    fp16: bool = True,
    int8: bool = True,
    benchmark: bool = True,
    calib_dir: str | Path | None = None,
    int8_mode: str | None = None,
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
        if int8_mode is not None:
            cmd += ["--int8-mode", str(int8_mode)]
        if calib_dir is not None:
            cmd += ["--calib-dir", str(calib_dir)]
    if benchmark:
        cmd.append("--benchmark")
    return cmd


def stream_command(cmd: Sequence[str], tail_lines: int = 200) -> tuple[int, str]:
    """Run a command, stream its output live, forward SIGTERM/SIGINT cleanly, and return (rc, tail)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    tail: list[str] = []
    with subprocess.Popen(
        list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
        encoding="utf-8", errors="replace",
    ) as proc:
        prev_handlers: dict[int, Any] = {}

        def _forward_signal(signum: int, _frame: Any) -> None:
            if proc.poll() is None:
                try:
                    proc.send_signal(signum)
                except (OSError, ValueError):
                    try:
                        proc.terminate()
                    except OSError:
                        pass

        # Forward SIGTERM/SIGINT to child process so Spot preemption triggers clean checkpoint flush (U-19)
        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _forward_signal)
            except (ValueError, OSError):
                # Not in main thread
                pass

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                tail.append(line)
                if len(tail) > tail_lines:
                    del tail[0]
            return proc.wait(), "".join(tail)
        finally:
            for sig, handler in prev_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass


# 128+N as reported by shells/train.py, -N as reported by subprocess when the child died from the signal
STOP_SIGNAL_RETURNCODES: frozenset[int] = frozenset({130, 143, -2, -15})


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
    init_from: str | Path | None = None,
    gcs_sync_dir: str | None = None,
    holdout_scans_dir: str | Path | None = None,
    real_train_dir: str | Path | None = None,
    mid_epoch_ckpt_every: int | None = None,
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
            resume=resume, init_from=init_from if resume is None else None,
            gcs_sync_dir=gcs_sync_dir, holdout_scans_dir=holdout_scans_dir,
            real_train_dir=real_train_dir, mid_epoch_ckpt_every=mid_epoch_ckpt_every,
            smoke_steps=smoke_steps, tile_size=tile_size, visual_every=visual_every,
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
        if code in STOP_SIGNAL_RETURNCODES:
            # Preempted / stopped on request: train.py already flushed last.pt, this is not a failure
            print(f"[launch] training stopped by signal (exit code {code})", flush=True)
            return {
                "returncode": code, "batch_size": bs, "grad_accum": ga, "attempts": attempts, "stopped": True,
            }
        raise RuntimeError(f"Training failed with exit code {code} (attempts={attempts})")
    raise RuntimeError(f"Training still out of memory after {max_oom_retries} retries (attempts={attempts})")
