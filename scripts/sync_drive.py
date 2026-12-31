#!/usr/bin/env python3
"""Universal Google Drive sync for heavy dieza-unet-v7+ assets (data, models, exports, runs).

Small metadata files, registry entries, and directory ``.gitkeep`` placeholders live in Git.
Heavy binaries (PDMX raw archives, WebDataset ``.tar`` shards, ``.onnx`` models, ``.pt``
checkpoints) are synced via Google Drive using whichever backend is available on the machine:

1. ``drive-dir`` — local mounted Google Drive folder (Google Drive for Desktop on Windows/macOS,
   or ``/content/drive/MyDrive/dieza-unet-v7`` in Colab).
2. ``rclone`` — CLI sync via an ``rclone`` remote (e.g. ``gdrive:dieza-unet-v7``).
3. ``gdown`` — pull-only download by Google Drive folder/file IDs configured in
   ``configs/sync/drive_sync.yaml``.

Privacy invariant (AGENTS.md):
Copyrighted score scans (``canary/``, ``holdout_scans/``, ``real_scans/``, ``pseudo_v6_smoke/``,
``cvat_hardest/``, ``tests/fixtures/``, ``*.pdf``, Viskov overlays) and credentials/secrets are
hard-blocked and NEVER uploaded or synced.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "sync" / "drive_sync.yaml"

# Hard privacy & transient-file denylist (relative path segments / filenames / extensions).
BLOCKED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "canary",
        "holdout_scans",
        "real_scans",
        "cvat_hardest",
        "pseudo_v6_smoke",
        "pseudo_shards",
        "fixtures",
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
    }
)

BLOCKED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".gitkeep",
        ".DS_Store",
        "Thumbs.db",
        "desktop.ini",
        ".env",
        "google_token.json",
        "google_client_secret.json",
        "baseline_v6_metrics.json",
        "pseudo_report.json",
        "report.html",
    }
)

BLOCKED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pdf",
        ".part",
        ".tmp",
    }
)

BLOCKED_NAME_SUBSTRINGS: tuple[str, ...] = (
    ".upload_stage.",
    "_hann_overlay.png",
    "_seam_diff.png",
    "client_secret",
)


@dataclass(frozen=True)
class SyncGroup:
    name: str
    local: str
    remote: str
    kind: str  # "dir" or "file"
    description: str
    default_pull: bool
    default_push: bool


@dataclass(frozen=True)
class DriveSyncConfig:
    drive_folder_name: str
    rclone_remote: str
    gdrive_folder_ids: dict[str, str]
    groups: dict[str, SyncGroup]


def load_sync_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> DriveSyncConfig:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Drive sync config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid YAML root in {path}")

    folder_name = str(raw.get("drive_folder_name") or "dieza-unet-v7").strip()
    rclone_remote = str(raw.get("rclone_remote") or f"gdrive:{folder_name}").strip()
    raw_ids = raw.get("gdrive_folder_ids") or {}
    folder_ids = {str(k): str(v or "").strip() for k, v in raw_ids.items()} if isinstance(raw_ids, dict) else {}

    groups: dict[str, SyncGroup] = {}
    raw_groups = raw.get("groups") or {}
    if not isinstance(raw_groups, dict):
        raise TypeError(f"'groups' must be a mapping in {path}")
    for gname, gcfg in raw_groups.items():
        if not isinstance(gcfg, dict):
            continue
        kind = str(gcfg.get("kind") or "dir").strip().lower()
        if kind not in ("dir", "file"):
            raise ValueError(f"Group '{gname}' has invalid kind={kind!r} (expected 'dir' or 'file')")
        groups[str(gname)] = SyncGroup(
            name=str(gname),
            local=str(gcfg["local"]).replace("\\", "/").strip("/"),
            remote=str(gcfg["remote"]).replace("\\", "/").strip("/"),
            kind=kind,
            description=str(gcfg.get("description") or "").strip(),
            default_pull=bool(gcfg.get("default_pull", False)),
            default_push=bool(gcfg.get("default_push", False)),
        )

    return DriveSyncConfig(
        drive_folder_name=folder_name,
        rclone_remote=rclone_remote,
        gdrive_folder_ids=folder_ids,
        groups=groups,
    )


def is_sync_path_allowed(rel_path: str | Path) -> bool:
    """Return False for copyrighted-scan folders, secrets, or transient staging artifacts."""
    norm = str(rel_path).replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return False

    lower_parts = [p.lower() for p in parts]
    if any(seg in BLOCKED_DIR_NAMES for seg in lower_parts[:-1]):
        return False

    leaf = parts[-1]
    leaf_low = leaf.lower()
    if leaf in BLOCKED_FILE_NAMES or leaf_low in {f.lower() for f in BLOCKED_FILE_NAMES}:
        return False
    if leaf_low.startswith(".env."):
        return False
    if Path(leaf_low).suffix in BLOCKED_SUFFIXES:
        return False
    return not any(sub in leaf_low for sub in BLOCKED_NAME_SUBSTRINGS)


def build_rclone_exclude_args() -> list[str]:
    """Generate ``rclone --exclude`` arguments matching ``is_sync_path_allowed``."""
    args: list[str] = []
    for d in sorted(BLOCKED_DIR_NAMES):
        args.extend(["--exclude", f"**/{d}/**", "--exclude", f"{d}/**"])
    for fname in sorted(BLOCKED_FILE_NAMES):
        args.extend(["--exclude", fname, "--exclude", f"**/{fname}"])
    for ext in sorted(BLOCKED_SUFFIXES):
        args.extend(["--exclude", f"*{ext}"])
    for sub in BLOCKED_NAME_SUBSTRINGS:
        args.extend(["--exclude", f"*{sub}*"])
    args.extend(["--exclude", ".env.*", "--exclude", "**/.env.*"])
    return args


def detect_mounted_drive_dir(
    folder_name: str,
    *,
    explicit_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Path | None:
    """Locate a mounted Google Drive folder for ``folder_name`` on Windows, macOS, or Colab/Linux."""
    env_map = env if env is not None else dict(os.environ)
    if explicit_dir:
        return Path(explicit_dir).expanduser()
    env_dir = env_map.get("DIEZA_DRIVE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    candidates: list[Path] = []
    home = Path.home()

    # Colab / Linux
    candidates.extend(
        [
            Path("/content/drive/MyDrive") / folder_name,
            Path("/content/drive/Shareddrives") / folder_name,
            home / "GoogleDrive" / folder_name,
            home / "Google Drive" / folder_name,
        ]
    )

    # Windows (Google Drive for Desktop commonly mounts G: or H:)
    if sys.platform == "win32":
        for drive in ("G:", "H:", "D:", "E:", "I:"):
            for sub in ("My Drive", "Мой диск", "Shared drives", "Общие диски"):
                candidates.append(Path(f"{drive}/{sub}/{folder_name}"))
        candidates.extend(
            [
                home / "Google Drive" / "My Drive" / folder_name,
                home / "Google Drive" / "Мой диск" / folder_name,
            ]
        )

    # macOS (Google Drive for Desktop File Provider under ~/Library/CloudStorage/GoogleDrive-*)
    cloud_storage = home / "Library" / "CloudStorage"
    if cloud_storage.is_dir():
        for entry in sorted(cloud_storage.glob("GoogleDrive-*")):
            for sub in ("My Drive", "Мой диск", "Shared drives", "Общие диски"):
                candidates.append(entry / sub / folder_name)
    candidates.append(Path("/Volumes/GoogleDrive/My Drive") / folder_name)

    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def resolve_groups(
    cfg: DriveSyncConfig,
    requested: Sequence[str] | None,
    *,
    action: str,
    include_all: bool = False,
) -> list[SyncGroup]:
    if requested:
        names: list[str] = []
        for item in requested:
            for part in item.split(","):
                part = part.strip()
                if part:
                    names.append(part)
        unknown = [n for n in names if n not in cfg.groups]
        if unknown:
            valid = ", ".join(sorted(cfg.groups))
            raise ValueError(f"Unknown group(s): {', '.join(unknown)}. Available: {valid}")
        return [cfg.groups[n] for n in dict.fromkeys(names)]

    if include_all:
        return list(cfg.groups.values())

    if action == "pull":
        return [g for g in cfg.groups.values() if g.default_pull]
    if action == "push":
        return [g for g in cfg.groups.values() if g.default_push]
    return list(cfg.groups.values())


def _needs_copy(src: Path, dst: Path, *, force: bool = False) -> bool:
    if force or not dst.is_file():
        return True
    s_stat = src.stat()
    d_stat = dst.stat()
    if s_stat.st_size != d_stat.st_size:
        return True
    # Allow 2-second mtime slack for FAT/DriveFS/macOS timestamp rounding.
    return s_stat.st_mtime > d_stat.st_mtime + 2.0


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.upload_stage.{os.getpid()}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def sync_group_via_drive_dir(
    group: SyncGroup,
    *,
    action: str,
    repo_root: Path,
    drive_root: Path,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Copy a single ``SyncGroup`` between ``repo_root`` and mounted ``drive_root``."""
    local_target = repo_root / group.local
    remote_target = drive_root / group.remote
    src_root = remote_target if action == "pull" else local_target
    dst_root = local_target if action == "pull" else remote_target

    copied = 0
    skipped = 0
    blocked = 0
    bytes_copied = 0

    if group.kind == "file":
        if not src_root.is_file():
            return {
                "group": group.name,
                "status": "missing_source",
                "src": str(src_root),
                "dst": str(dst_root),
                "copied": 0,
                "skipped": 0,
                "blocked": 0,
                "bytes_copied": 0,
            }
        rel = group.local
        if not is_sync_path_allowed(rel):
            return {
                "group": group.name,
                "status": "blocked",
                "src": str(src_root),
                "dst": str(dst_root),
                "copied": 0,
                "skipped": 0,
                "blocked": 1,
                "bytes_copied": 0,
            }
        if _needs_copy(src_root, dst_root, force=force):
            size = src_root.stat().st_size
            if not dry_run:
                _atomic_copy(src_root, dst_root)
            copied = 1
            bytes_copied = size
        else:
            skipped = 1
        return {
            "group": group.name,
            "status": "dry_run" if dry_run else "ok",
            "src": str(src_root),
            "dst": str(dst_root),
            "copied": copied,
            "skipped": skipped,
            "blocked": blocked,
            "bytes_copied": bytes_copied,
        }

    # Directory group
    if not src_root.is_dir():
        return {
            "group": group.name,
            "status": "missing_source",
            "src": str(src_root),
            "dst": str(dst_root),
            "copied": 0,
            "skipped": 0,
            "blocked": 0,
            "bytes_copied": 0,
        }

    if not dry_run:
        dst_root.mkdir(parents=True, exist_ok=True)

    for src_file in sorted(src_root.rglob("*")):
        if not src_file.is_file():
            continue
        rel_inside = src_file.relative_to(src_root)
        rel_full = f"{group.local}/{rel_inside.as_posix()}"
        if not is_sync_path_allowed(rel_full):
            blocked += 1
            continue
        dst_file = dst_root / rel_inside
        if _needs_copy(src_file, dst_file, force=force):
            size = src_file.stat().st_size
            if not dry_run:
                _atomic_copy(src_file, dst_file)
            copied += 1
            bytes_copied += size
        else:
            skipped += 1

    return {
        "group": group.name,
        "status": "dry_run" if dry_run else "ok",
        "src": str(src_root),
        "dst": str(dst_root),
        "copied": copied,
        "skipped": skipped,
        "blocked": blocked,
        "bytes_copied": bytes_copied,
    }


def build_rclone_command(
    group: SyncGroup,
    *,
    action: str,
    repo_root: Path,
    rclone_remote: str,
    dry_run: bool = False,
    transfers: int = 4,
    rclone_bin: str = "rclone",
) -> list[str]:
    remote_base = rclone_remote.rstrip("/")
    remote_path = f"{remote_base}/{group.remote}"
    local_path = str(repo_root / group.local)

    if group.kind == "file":
        cmd = [rclone_bin, "copyto"]
    else:
        cmd = [rclone_bin, "copy"]

    if action == "pull":
        cmd.extend([remote_path, local_path])
    else:
        cmd.extend([local_path, remote_path])

    cmd.extend(["--transfers", str(max(1, int(transfers))), "--stats-one-line", "--stats", "10s"])
    if group.kind == "dir":
        cmd.extend(build_rclone_exclude_args())
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def sync_group_via_rclone(
    group: SyncGroup,
    *,
    action: str,
    repo_root: Path,
    rclone_remote: str,
    dry_run: bool = False,
    transfers: int = 4,
) -> dict[str, Any]:
    rclone_bin = shutil.which("rclone")
    if not rclone_bin:
        raise RuntimeError(
            "rclone is not installed on PATH. Install from https://rclone.org/downloads/ "
            "and configure once with: rclone config (create a Google Drive remote named 'gdrive')."
        )

    local_target = repo_root / group.local
    if action == "push":
        if group.kind == "file" and not local_target.is_file():
            return {"group": group.name, "status": "missing_source", "cmd": []}
        if group.kind == "dir" and not local_target.is_dir():
            return {"group": group.name, "status": "missing_source", "cmd": []}
        if group.kind == "file" and not is_sync_path_allowed(group.local):
            return {"group": group.name, "status": "blocked", "cmd": []}
    else:
        if group.kind == "file":
            local_target.parent.mkdir(parents=True, exist_ok=True)
        else:
            local_target.mkdir(parents=True, exist_ok=True)

    cmd = build_rclone_command(
        group,
        action=action,
        repo_root=repo_root,
        rclone_remote=rclone_remote,
        dry_run=dry_run,
        transfers=transfers,
        rclone_bin=rclone_bin,
    )
    print(f"[rclone] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rclone failed for group '{group.name}' (exit {proc.returncode})")
    return {"group": group.name, "status": "dry_run" if dry_run else "ok", "cmd": cmd}


def pull_group_via_gdown(
    group: SyncGroup,
    *,
    repo_root: Path,
    folder_id: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not folder_id:
        return {
            "group": group.name,
            "status": "missing_folder_id",
            "message": (
                f"gdrive_folder_ids.{group.name} is empty in configs/sync/drive_sync.yaml "
                "(pass --folder-id or fill configs/sync/drive_sync.yaml)"
            ),
        }

    local_target = repo_root / group.local
    if dry_run:
        return {
            "group": group.name,
            "status": "dry_run",
            "folder_id": folder_id,
            "dst": str(local_target),
        }

    try:
        import gdown  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "gdown is required for --backend gdown. Install with: uv pip install gdown"
        ) from exc

    if group.kind == "file":
        local_target.parent.mkdir(parents=True, exist_ok=True)
        out = gdown.download(id=folder_id, output=str(local_target), quiet=False)
        if not out:
            raise RuntimeError(f"gdown failed to download file id={folder_id} for group '{group.name}'")
    else:
        local_target.mkdir(parents=True, exist_ok=True)
        downloaded = gdown.download_folder(
            id=folder_id,
            output=str(local_target),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
        )
        if downloaded is None:
            raise RuntimeError(f"gdown failed to download folder id={folder_id} for group '{group.name}'")
    return {"group": group.name, "status": "ok", "folder_id": folder_id, "dst": str(local_target)}


def select_backend(
    requested: str,
    *,
    cfg: DriveSyncConfig,
    explicit_drive_dir: str | Path | None = None,
    action: str = "pull",
) -> tuple[str, Path | None]:
    drive_dir = detect_mounted_drive_dir(cfg.drive_folder_name, explicit_dir=explicit_drive_dir)
    if requested != "auto":
        if requested == "drive-dir":
            if drive_dir is None:
                raise RuntimeError(
                    f"Mounted Google Drive folder '{cfg.drive_folder_name}' not found. "
                    "Pass --drive-dir <path> or set DIEZA_DRIVE_DIR."
                )
            return "drive-dir", drive_dir
        return requested, drive_dir

    if drive_dir is not None and (drive_dir.is_dir() or explicit_drive_dir is not None):
        return "drive-dir", drive_dir
    if shutil.which("rclone"):
        return "rclone", None
    if action == "pull" and any(cfg.gdrive_folder_ids.values()):
        return "gdown", None
    return "none", None


def _dir_stats(target: Path, kind: str, local_prefix: str) -> tuple[int, int]:
    if kind == "file":
        if target.is_file() and is_sync_path_allowed(local_prefix):
            return 1, target.stat().st_size
        return 0, 0
    if not target.is_dir():
        return 0, 0
    count = 0
    total = 0
    for f in target.rglob("*"):
        if not f.is_file():
            continue
        rel_full = f"{local_prefix}/{f.relative_to(target).as_posix()}"
        if not is_sync_path_allowed(rel_full):
            continue
        count += 1
        total += f.stat().st_size
    return count, total


def _fmt_bytes(num: int) -> str:
    val = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num} B"


def print_status(
    cfg: DriveSyncConfig,
    *,
    repo_root: Path,
    explicit_drive_dir: str | Path | None = None,
    rclone_remote: str | None = None,
) -> int:
    backend, drive_dir = select_backend("auto", cfg=cfg, explicit_drive_dir=explicit_drive_dir, action="pull")
    remote_name = rclone_remote or os.environ.get("DIEZA_RCLONE_REMOTE", "").strip() or cfg.rclone_remote
    has_rclone = bool(shutil.which("rclone"))
    has_gdown_ids = [k for k, v in cfg.gdrive_folder_ids.items() if v]

    print("=" * 96)
    print("dieza-unet-v7+ Google Drive Sync Status")
    print("=" * 96)
    print(f"Auto backend      : {backend}")
    print(f"Drive folder name : {cfg.drive_folder_name}")
    print(f"Mounted Drive dir : {drive_dir if drive_dir else '(not detected — pass --drive-dir or set DIEZA_DRIVE_DIR)'}")
    print(f"rclone            : {'installed' if has_rclone else 'not installed'} (remote={remote_name})")
    print(f"gdown IDs set     : {', '.join(has_gdown_ids) if has_gdown_ids else '(none in configs/sync/drive_sync.yaml)'}")
    print("-" * 96)
    print(f"{'GROUP':<15} {'DEF':<6} {'LOCAL PATH':<24} {'LOCAL FILES':>12} {'LOCAL SIZE':>11}  {'REMOTE / ID'}")
    print("-" * 96)
    for g in cfg.groups.values():
        cnt, size = _dir_stats(repo_root / g.local, g.kind, g.local)
        flags = ("P" if g.default_pull else "-") + ("U" if g.default_push else "-")
        remote_info = g.remote
        gid = cfg.gdrive_folder_ids.get(g.name, "")
        if drive_dir and (drive_dir / g.remote).exists():
            rcnt, rsize = _dir_stats(drive_dir / g.remote, g.kind, g.local)
            remote_info = f"{g.remote} ({rcnt} files, {_fmt_bytes(rsize)})"
        elif gid:
            remote_info = f"{g.remote} [id={gid[:10]}...]"
        print(f"{g.name:<15} {flags:<6} {g.local:<24} {cnt:>12} {_fmt_bytes(size):>11}  {remote_info}")
    print("-" * 96)
    print("DEF flags: P = included in default pull, U = included in default push (use --all or --groups ...)")
    print("Privacy  : canary/, holdout_scans/, pseudo_v6_smoke/, *.pdf, secrets are ALWAYS excluded.")
    print("=" * 96)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync heavy dieza-unet-v7+ datasets, shards, models, and checkpoints with Google Drive."
    )
    parser.add_argument(
        "action",
        choices=("status", "pull", "push"),
        help="status: inspect local/remote state; pull: Drive -> local; push: local -> Drive",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to drive_sync.yaml (default: configs/sync/drive_sync.yaml)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "drive-dir", "rclone", "gdown"),
        default="auto",
        help="Sync backend (default: auto -> drive-dir -> rclone -> gdown)",
    )
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Path to mounted Google Drive folder (e.g. 'G:/My Drive/dieza-unet-v7'). Also reads DIEZA_DRIVE_DIR.",
    )
    parser.add_argument(
        "--rclone-remote",
        type=str,
        default=None,
        help="rclone remote path (e.g. 'gdrive:dieza-unet-v7'). Also reads DIEZA_RCLONE_REMOTE.",
    )
    parser.add_argument(
        "--folder-id",
        type=str,
        default=None,
        help="Override Google Drive folder/file ID when pulling a single group via --backend gdown.",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Specific group(s) to sync (space or comma separated), e.g. --groups models shards",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include all groups (including pdmx_raw and runs)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files/commands without copying anything",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files even when size & mtime match (drive-dir backend)",
    )
    parser.add_argument(
        "--transfers",
        type=int,
        default=4,
        help="Parallel transfer count for rclone (default: 4)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_sync_config(args.config)
    rclone_remote = args.rclone_remote or os.environ.get("DIEZA_RCLONE_REMOTE", "").strip() or cfg.rclone_remote

    if args.action == "status":
        return print_status(
            cfg,
            repo_root=REPO_ROOT,
            explicit_drive_dir=args.drive_dir,
            rclone_remote=rclone_remote,
        )

    groups = resolve_groups(cfg, args.groups, action=args.action, include_all=args.all)
    if not groups:
        print("No groups selected.", flush=True)
        return 0

    backend, drive_dir = select_backend(
        args.backend,
        cfg=cfg,
        explicit_drive_dir=args.drive_dir,
        action=args.action,
    )

    if backend == "none":
        print(
            "No Google Drive backend detected.\n"
            "Choose one of:\n"
            f"  1) Google Drive for Desktop: pass --drive-dir <path/to/{cfg.drive_folder_name}> "
            "or set DIEZA_DRIVE_DIR\n"
            f"  2) rclone: install rclone, run `rclone config` (remote 'gdrive'), "
            f"then rerun with --backend rclone --rclone-remote {rclone_remote}\n"
            "  3) gdown (pull-only): fill gdrive_folder_ids in configs/sync/drive_sync.yaml "
            "and rerun with --backend gdown",
            file=sys.stderr,
        )
        return 2

    if backend == "gdown" and args.action == "push":
        print("Error: --backend gdown is pull-only. Use --backend drive-dir or --backend rclone to push.", file=sys.stderr)
        return 2

    if args.folder_id and len(groups) != 1:
        print("Error: --folder-id can only be used with a single --groups <name>.", file=sys.stderr)
        return 2

    print(f"[sync-drive] action={args.action} backend={backend} groups={[g.name for g in groups]} dry_run={args.dry_run}", flush=True)

    total_copied = 0
    total_skipped = 0
    total_blocked = 0
    total_bytes = 0

    for g in groups:
        if backend == "drive-dir":
            assert drive_dir is not None
            if args.action == "push" and not args.dry_run:
                drive_dir.mkdir(parents=True, exist_ok=True)
            res = sync_group_via_drive_dir(
                g,
                action=args.action,
                repo_root=REPO_ROOT,
                drive_root=drive_dir,
                dry_run=args.dry_run,
                force=args.force,
            )
            total_copied += res["copied"]
            total_skipped += res["skipped"]
            total_blocked += res["blocked"]
            total_bytes += res["bytes_copied"]
            print(
                f"  [{g.name:<13}] {res['status']:<14} "
                f"copied={res['copied']} ({_fmt_bytes(res['bytes_copied'])}) "
                f"skipped={res['skipped']} blocked={res['blocked']}",
                flush=True,
            )
        elif backend == "rclone":
            res = sync_group_via_rclone(
                g,
                action=args.action,
                repo_root=REPO_ROOT,
                rclone_remote=rclone_remote,
                dry_run=args.dry_run,
                transfers=args.transfers,
            )
            print(f"  [{g.name:<13}] {res['status']}", flush=True)
        elif backend == "gdown":
            fid = args.folder_id or cfg.gdrive_folder_ids.get(g.name, "")
            res = pull_group_via_gdown(
                g,
                repo_root=REPO_ROOT,
                folder_id=fid,
                dry_run=args.dry_run,
            )
            extra = f" — {res['message']}" if "message" in res else ""
            print(f"  [{g.name:<13}] {res['status']}{extra}", flush=True)

    if backend == "drive-dir":
        print(
            f"[sync-drive] done: copied={total_copied} ({_fmt_bytes(total_bytes)}), "
            f"skipped={total_skipped}, privacy_blocked={total_blocked}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
