#!/usr/bin/env python3
"""Phase 4 CVAT verification importer: packs reviewed CVAT annotations into WebDataset .tar shards (U-20).

Reads a CVAT package directory produced by ``export_cvat_package`` (after human correction in CVAT):
  - ``annotations.json``
  - ``images/<page_id>.png``
  - ``masks_u32/<page_id>.u32.zlib`` (lossless multi-label uint32 if present)
    or ``masks/<page_id>.png`` (indexed class IDs 0..31 converted to uint32 bitmasks)

Writes WebDataset ``.tar`` shards ready for ``--real-train-dir`` in ``scripts/train.py`` with:
  - ``valid_mask.png`` = 255 everywhere (human-verified pixels have full confidence 1.0)
  - ``has_geom_gt = False`` (unless slur annotations are explicitly present)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dieza_unet_v7.constants import TARGET_INTERLINE, V7_CLASSES
from dieza_unet_v7.data.dataset import write_webdataset_shard
from dieza_unet_v7.data.masks import decompress_u32_mask
from dieza_unet_v7.training.self_train import V7_PRIORITY_ORDER


def _clip_indexed(mask_u8: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(mask_u8, dtype=np.uint8), 0, len(V7_CLASSES) - 1).astype(np.uint8)


def _indexed_png_to_u32(mask_u8: np.ndarray) -> np.ndarray:
    """Convert indexed uint8 class map (0..31) into uint32 bitmask (bit c = class c)."""
    clipped = _clip_indexed(mask_u8).astype(np.uint32)
    return np.left_shift(np.uint32(1), clipped)


def _project_u32_to_indexed(mask_u32: np.ndarray) -> np.ndarray:
    """Priority-ordered projection of uint32 [H, W] bitmask onto uint8 [H, W] in 0..31."""
    arr = np.asarray(mask_u32, dtype=np.uint32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    for cid in V7_PRIORITY_ORDER:
        bit = np.uint32(1) << np.uint32(cid)
        out[(arr & bit) != 0] = np.uint8(cid)
    return out


def merge_indexed_edits(
    orig_u32: np.ndarray,
    edited_u8: np.ndarray,
    baseline_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Diff-merge single-label indexed PNG edits onto a lossless uint32 multi-label mask.

    Untouched pixels keep all original multi-label bits (e.g. ``22|31`` stays ``22|31``).
    Pixels that differ from ``baseline_u8`` (the exported original indexed PNG snapshot if
    available, otherwise the priority projection of ``orig_u32``) are replaced cleanly with
    ``1 << edited_class`` so ``BG`` bit 0 stays mutually exclusive with foreground bits.
    Unlabeled ``0`` holes on human-verified pages are filled from ``edited_u8`` (``1 << 0``
    for background, ``1 << c`` for foreground).
    """
    orig = np.asarray(orig_u32, dtype=np.uint32)
    edited = _clip_indexed(edited_u8)
    if orig.ndim != 2 or edited.shape != orig.shape:
        raise ValueError(f"Mask shape mismatch: orig_u32={orig.shape}, edited_u8={edited.shape}")

    if baseline_u8 is not None:
        base = _clip_indexed(baseline_u8)
        if base.shape != orig.shape:
            raise ValueError(f"Mask shape mismatch: orig_u32={orig.shape}, baseline_u8={base.shape}")
    else:
        base = _project_u32_to_indexed(orig)

    changed = edited != base
    merged = orig.copy()
    if np.any(changed):
        merged[changed] = np.left_shift(np.uint32(1), edited[changed].astype(np.uint32))

    # Human-verified pixels cannot stay completely unlabeled (0); populate from indexed PNG.
    unlabeled = merged == np.uint32(0)
    if np.any(unlabeled):
        merged[unlabeled] = np.left_shift(np.uint32(1), edited[unlabeled].astype(np.uint32))

    return merged, int(np.count_nonzero(changed))


def _find_baseline_png(src: Path, entry: dict[str, Any], mask_path: Path | None) -> Path | None:
    mask_orig_rel = entry.get("mask_orig")
    if mask_orig_rel:
        cand = src / str(mask_orig_rel)
        if cand.is_file():
            return cand
    if mask_path is not None:
        cand = mask_path.parent.parent / "masks_orig" / mask_path.name
        if cand.is_file():
            return cand
    return None


def _read_png_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def import_cvat_package(
    cvat_dir: Path | str,
    out_dir: Path | str,
    *,
    shard_size: int = 100,
    prefer_indexed_edits: bool = False,
) -> dict[str, Any]:
    """Convert a verified CVAT directory into WebDataset ``.tar`` shards.

    When both ``masks_u32/<page_id>.u32.zlib`` and ``masks/<page_id>.png`` are present,
    indexed PNG edits are diff-merged onto the lossless uint32 mask regardless of
    ``prefer_indexed_edits`` (kept for CLI/API compatibility) so untouched multi-label
    overlaps are preserved while edited pixels take effect cleanly.
    """
    del prefer_indexed_edits
    src = Path(cvat_dir)
    dst = Path(out_dir)
    ann_path = src / "annotations.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing annotations.json in CVAT package: {ann_path}")

    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    pages = ann.get("pages", [])
    if not pages:
        raise ValueError(f"No pages found in {ann_path}")

    dst.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    total_edited_pixels = 0

    for idx, entry in enumerate(pages):
        page_id = str(entry.get("page_id") or f"cvat_{idx:05d}")
        img_path = src / str(entry["image"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing CVAT image: {img_path}")
        img_u8 = _read_png_u8(img_path)
        h, w = img_u8.shape

        mask_u32_rel = entry.get("mask_u32")
        mask_png_rel = entry.get("mask")
        mask_u32_path = (src / str(mask_u32_rel)) if mask_u32_rel else None
        mask_png_path = (src / str(mask_png_rel)) if mask_png_rel else None
        has_u32 = mask_u32_path is not None and mask_u32_path.is_file()
        has_png = mask_png_path is not None and mask_png_path.is_file()

        if has_u32 and has_png:
            assert mask_u32_path is not None and mask_png_path is not None
            orig_u32 = decompress_u32_mask(mask_u32_path.read_bytes(), shape=(h, w))
            edited_u8 = _read_png_u8(mask_png_path)
            baseline_path = _find_baseline_png(src, entry, mask_png_path)
            baseline_u8 = _read_png_u8(baseline_path) if baseline_path is not None else None
            mask_u32, num_edited = merge_indexed_edits(orig_u32, edited_u8, baseline_u8=baseline_u8)
            total_edited_pixels += num_edited
        elif has_u32:
            assert mask_u32_path is not None
            mask_u32 = decompress_u32_mask(mask_u32_path.read_bytes(), shape=(h, w))
        elif has_png:
            assert mask_png_path is not None
            mask_u8 = _read_png_u8(mask_png_path)
            if mask_u8.shape != (h, w):
                raise ValueError(f"Mask shape {mask_u8.shape} does not match image shape {(h, w)}")
            mask_u32 = _indexed_png_to_u32(mask_u8)
        else:
            raise FileNotFoundError(f"Page {page_id} has neither mask_u32 nor mask PNG")

        text_boxes: list[list[float]] = []
        text_strings: list[str] = []
        for tb in entry.get("text_boxes", []):
            if not isinstance(tb, dict):
                continue
            bbox = tb.get("bbox")
            text = str(tb.get("text", "")).strip()
            if bbox is not None and len(bbox) >= 4 and text:
                text_boxes.append([float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])])
                text_strings.append(text)

        slurs = list(entry.get("slurs", []))
        meta = {
            "source": str(entry.get("source", page_id)),
            "page_index": int(entry.get("page_index", idx)),
            "cvat_verified": True,
            "has_geom_gt": bool(slurs),
            "interline": float(entry.get("interline", TARGET_INTERLINE)),
            "text_boxes": text_boxes,
            "text_strings": text_strings,
            "slurs": slurs,
        }
        records.append(
            {
                "key": page_id,
                "image": img_u8,
                "mask_u32": mask_u32,
                "valid_mask": np.ones((h, w), dtype=np.float32),
                "meta": meta,
            }
        )

    shard_paths: list[Path] = []
    step = max(1, int(shard_size))
    for s0 in range(0, len(records), step):
        shard_path = dst / f"cvat_{len(shard_paths):05d}.tar"
        write_webdataset_shard(shard_path, records[s0 : s0 + step])
        shard_paths.append(shard_path)

    report = {
        "cvat_dir": str(src),
        "out_dir": str(dst),
        "num_pages": len(records),
        "num_text_boxes": sum(len(r["meta"]["text_boxes"]) for r in records),
        "num_edited_pixels": total_edited_pixels,
        "shards": [str(p) for p in shard_paths],
    }
    (dst / "cvat_import_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Import verified CVAT annotations into WebDataset .tar shards")
    p.add_argument("--cvat-dir", type=Path, required=True, help="Directory containing CVAT annotations.json")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for .tar shards")
    p.add_argument("--shard-size", type=int, default=100, help="Pages per .tar shard (default: 100)")
    p.add_argument(
        "--prefer-indexed-edits",
        action="store_true",
        help="Kept for compatibility; masks/<page_id>.png edits are diff-merged onto masks_u32 by default",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = import_cvat_package(
        args.cvat_dir,
        args.out_dir,
        shard_size=args.shard_size,
        prefer_indexed_edits=args.prefer_indexed_edits,
    )
    print(
        f"[import_cvat] imported {report['num_pages']} page(s) ({report['num_text_boxes']} text boxes) "
        f"-> {len(report['shards'])} shard(s) in {report['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
