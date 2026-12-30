#!/usr/bin/env python3
"""Phase 4 Noisy Student pseudo-labeling CLI for real choral scans & PDFs.

Runs TiledOnnxSegmenter (2D Hann window) over input PDFs/images, filters predictions by
confidence threshold, packs WebDataset .tar shards under ``<out-dir>/pseudo_shards/``,
exports top-K hardest pages for manual CVAT correction under ``<out-dir>/cvat_hardest/``,
and writes ``<out-dir>/pseudo_report.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dieza_unet_v7.constants import TARGET_INTERLINE
from dieza_unet_v7.data.dataset import write_webdataset_shard
from dieza_unet_v7.data.masks import compress_u32_mask, decompress_u32_mask
from dieza_unet_v7.export.baseline_eval import TiledOnnxSegmenter, render_pdf_pages
from dieza_unet_v7.training.self_train import (
    export_cvat_package,
    extract_candidate_text_boxes,
    generate_pseudo_label_from_logits,
    rank_hardest_pages,
)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
PDF_EXTENSIONS = frozenset({".pdf"})


def _sanitize_key(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    if cleaned:
        return cleaned
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"doc_{digest}"


def _discover_inputs(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix not in PDF_EXTENSIONS and suffix not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported input file extension: {input_path.name}")
        return [input_path]

    found: list[Path] = []
    for path in sorted(input_path.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in PDF_EXTENSIONS or suffix in IMAGE_EXTENSIONS:
            found.append(path)
    return found


def _load_input_pages(file_path: Path, dpi: int) -> list[np.ndarray]:
    suffix = file_path.suffix.lower()
    if suffix in PDF_EXTENSIONS:
        return render_pdf_pages(file_path, dpi=dpi)
    with Image.open(file_path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return [gray]


def estimate_staff_interline_px(gray_f32: np.ndarray, min_il: int = 8, max_il: int = 48) -> float | None:
    """Estimate dominant staff interline spacing (px) via horizontal ink-projection autocorrelation (U-20)."""
    h, w = gray_f32.shape
    if h < max_il * 3 or w < 64:
        return None
    proj = (gray_f32 < 0.75).mean(axis=1).astype(np.float64)
    # Remove slow vertical illumination trend
    proj = proj - float(proj.mean())
    if float(np.std(proj)) < 1e-4:
        return None

    # Autocorrelation over candidate interline lags
    ac = np.correlate(proj, proj, mode="full")[h - 1 :]
    if ac[0] <= 1e-9:
        return None
    ac = ac / ac[0]

    hi = min(max_il, h // 4)
    if hi <= min_il:
        return None
    window = ac[min_il : hi + 1]
    best_lag = min_il + int(np.argmax(window))
    # Require a clear periodic staff-line peak (ac[lag] and harmonic ac[2*lag] positive)
    if float(ac[best_lag]) < 0.15:
        return None
    if 2 * best_lag < len(ac) and float(ac[2 * best_lag]) < 0.05:
        return None
    return float(best_lag)


def rescale_page_to_interline(
    gray_f32: np.ndarray,
    *,
    target_interline: float = TARGET_INTERLINE,
    min_scale: float = 0.5,
    max_scale: float = 2.5,
) -> tuple[np.ndarray, float | None, float]:
    """Rescale a scanned/PDF page so staff interline spacing matches ``target_interline`` (U-20)."""
    est_il = estimate_staff_interline_px(gray_f32)
    if est_il is None or est_il <= 0.0:
        return gray_f32, None, 1.0
    scale = float(np.clip(float(target_interline) / est_il, min_scale, max_scale))
    if abs(scale - 1.0) < 0.05:
        return gray_f32, est_il, 1.0
    h, w = gray_f32.shape
    new_h = max(32, round(h * scale))
    new_w = max(32, round(w * scale))
    u8 = np.clip(np.round(gray_f32 * 255.0), 0, 255).astype(np.uint8)
    resized = Image.fromarray(u8, mode="L").resize((new_w, new_h), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0, est_il, scale


def _save_png_u8(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="L").save(path, format="PNG")


def _read_png_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _stage_page_arrays(
    stage_dir: Path,
    page_key: str,
    *,
    img_u8: np.ndarray,
    mask_u32: np.ndarray,
    confidence_weight: np.ndarray,
    pred_classes: np.ndarray,
) -> dict[str, Path]:
    """Persist compressed per-page arrays to temp staging dir so pass 1 keeps only metadata in RAM."""
    image_path = stage_dir / f"{page_key}.gray.png"
    mask_u32_path = stage_dir / f"{page_key}.mask.u32.zlib"
    valid_mask_path = stage_dir / f"{page_key}.valid_mask.png"
    pred_classes_path = stage_dir / f"{page_key}.pred_classes.png"

    _save_png_u8(image_path, img_u8)
    mask_u32_path.write_bytes(compress_u32_mask(mask_u32))
    vm_u8 = np.clip(np.rint(np.asarray(confidence_weight, dtype=np.float32) * 255.0), 0.0, 255.0).astype(
        np.uint8
    )
    _save_png_u8(valid_mask_path, vm_u8)
    _save_png_u8(pred_classes_path, pred_classes)
    return {
        "image_path": image_path,
        "mask_u32_path": mask_u32_path,
        "valid_mask_path": valid_mask_path,
        "pred_classes_path": pred_classes_path,
    }


def _iter_shard_records(entries: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Lazily reload staged pages one at a time while streaming into write_webdataset_shard."""
    for st in entries:
        h, w = int(st["height"]), int(st["width"])
        yield {
            "key": st["page_id"],
            "image": _read_png_u8(st["image_path"]),
            "mask_u32": decompress_u32_mask(st["mask_u32_path"].read_bytes(), shape=(h, w)),
            "valid_mask": _read_png_u8(st["valid_mask_path"]),
            "meta": st["shard_meta"],
        }


def _export_cvat_streaming(
    hardest_ranked: list[dict[str, Any]],
    staged_by_id: dict[str, dict[str, Any]],
    cvat_dir: Path,
) -> None:
    """Export top-K CVAT pages one at a time and save unedited masks_orig snapshots for diff-merge."""
    if not hardest_ranked:
        export_cvat_package([], cvat_dir)
        return

    masks_orig_dir = cvat_dir / "masks_orig"
    masks_orig_dir.mkdir(parents=True, exist_ok=True)
    merged_annotations: dict[str, Any] | None = None
    merged_pages: list[dict[str, Any]] = []

    for ranked_stat in hardest_ranked:
        page_id = str(ranked_stat["page_id"])
        st = staged_by_id[page_id]
        h, w = int(ranked_stat["height"]), int(ranked_stat["width"])
        page_payload = {
            **ranked_stat,
            "image": _read_png_u8(st["image_path"]),
            "mask_u32": decompress_u32_mask(st["mask_u32_path"].read_bytes(), shape=(h, w)),
            "pred_classes": _read_png_u8(st["pred_classes_path"]),
            "text_boxes": st["text_boxes"],
        }
        export_cvat_package([page_payload], cvat_dir)
        del page_payload

        ann = json.loads((cvat_dir / "annotations.json").read_text(encoding="utf-8"))
        if merged_annotations is None:
            merged_annotations = ann
        page_entry = ann["pages"][0]
        mask_src = cvat_dir / str(page_entry["mask"])
        mask_orig_rel = f"masks_orig/{mask_src.name}"
        shutil.copy2(mask_src, cvat_dir / mask_orig_rel)
        page_entry["mask_orig"] = mask_orig_rel
        merged_pages.append(page_entry)

    assert merged_annotations is not None
    merged_annotations["num_pages"] = len(merged_pages)
    merged_annotations["pages"] = merged_pages
    (cvat_dir / "annotations.json").write_text(
        json.dumps(merged_annotations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_pseudo_labeling(
    onnx_path: Path,
    input_path: Path,
    out_dir: Path,
    *,
    multilabel: bool = False,
    conf_thresh: float = 0.85,
    bg_conf_thresh: float = 0.90,
    cvat_top_k: int = 30,
    dpi: int = 200,
    tile_size: int = 1024,
    overlap: int = 128,
    shard_size: int = 200,
    rescale_interline: bool = True,
    exclude_cvat_from_shards: bool = True,
) -> dict[str, Any]:
    """Run 2-pass disk-streaming Hann-window ONNX pseudo-labeling pipeline."""
    onnx_path = Path(onnx_path)
    input_path = Path(input_path)
    out_dir = Path(out_dir)

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    input_files = _discover_inputs(input_path)
    if not input_files:
        raise FileNotFoundError(f"No PDF or image files found in {input_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "pseudo_shards"
    cvat_dir = out_dir / "cvat_hardest"
    shards_dir.mkdir(parents=True, exist_ok=True)

    segmenter = TiledOnnxSegmenter(
        onnx_path=onnx_path,
        tile_size=tile_size,
        overlap=overlap,
        blend="hann",
        activation="sigmoid" if multilabel else "softmax",
    )

    staged_pages: list[dict[str, Any]] = []
    page_reports: list[dict[str, Any]] = []
    global_idx = 0

    with tempfile.TemporaryDirectory(prefix=".pseudo_stage_", dir=out_dir) as stage_tmp:
        stage_dir = Path(stage_tmp)

        # Pass 1: infer one page at a time and persist compressed intermediates to stage_dir.
        for file_path in input_files:
            rendered_pages = _load_input_pages(file_path, dpi=dpi)
            stem = _sanitize_key(file_path.stem)

            for page_idx, raw_gray_f32 in enumerate(rendered_pages):
                if rescale_interline:
                    gray_f32, est_il, scale_factor = rescale_page_to_interline(
                        raw_gray_f32, target_interline=TARGET_INTERLINE
                    )
                else:
                    gray_f32, est_il, scale_factor = raw_gray_f32, None, 1.0

                seg_res = segmenter.predict(gray_f32)
                pseudo = generate_pseudo_label_from_logits(
                    seg_res["logits"],
                    multilabel=multilabel,
                    fg_conf_thresh=conf_thresh,
                    bg_conf_thresh=bg_conf_thresh,
                )

                h, w = gray_f32.shape
                img_u8 = np.clip(np.round(gray_f32 * 255.0), 0, 255).astype(np.uint8)
                page_key = f"{global_idx:06d}_{stem}_p{page_idx + 1:03d}"
                # Read Text bit 22 directly from uint32 bitmask in multilabel mode (fixes U-20 / #12)
                box_source = pseudo["mask_u32"] if multilabel else pseudo["pred_classes"]
                text_boxes = extract_candidate_text_boxes(box_source)

                confident_px_frac = round(1.0 - pseudo["uncertain_fraction"], 6)
                shard_meta = {
                    "source": file_path.name,
                    "page_index": page_idx,
                    "pseudo_label": True,
                    "has_geom_gt": False,
                    "multilabel": bool(multilabel),
                    "fg_conf_thresh": float(conf_thresh),
                    "bg_conf_thresh": float(bg_conf_thresh),
                    "mean_fg_confidence": round(pseudo["mean_fg_confidence"], 6),
                    "mean_entropy": round(pseudo["mean_entropy"], 6),
                    "fg_entropy": round(pseudo["fg_entropy"], 6),
                    "uncertain_fraction": round(pseudo["uncertain_fraction"], 6),
                    "confident_pixel_fraction": confident_px_frac,
                    "interline": TARGET_INTERLINE,
                    "estimated_raw_interline": round(est_il, 3) if est_il is not None else None,
                    "scale_factor": round(scale_factor, 4),
                    "text_boxes": [tb["bbox"] for tb in text_boxes],
                    "text_strings": ["" for _ in text_boxes],
                    "slurs": [],
                }

                staged_paths = _stage_page_arrays(
                    stage_dir,
                    page_key,
                    img_u8=img_u8,
                    mask_u32=pseudo["mask_u32"],
                    confidence_weight=pseudo["confidence_weight"],
                    pred_classes=pseudo["pred_classes"],
                )

                stat_entry = {
                    "page_id": page_key,
                    "source": file_path.name,
                    "page_index": page_idx,
                    "width": int(w),
                    "height": int(h),
                    "estimated_raw_interline": round(est_il, 3) if est_il is not None else None,
                    "scale_factor": round(scale_factor, 4),
                    "timing_ms": round(float(seg_res["timing_ms"]), 2),
                    "num_tiles": int(seg_res["num_tiles"]),
                    "mean_fg_confidence": round(pseudo["mean_fg_confidence"], 6),
                    "mean_entropy": round(pseudo["mean_entropy"], 6),
                    "fg_entropy": round(pseudo["fg_entropy"], 6),
                    "uncertain_fraction": round(pseudo["uncertain_fraction"], 6),
                    "confident_pixel_fraction": confident_px_frac,
                    "fg_pixel_fraction": round(pseudo["fg_pixel_fraction"], 6),
                    "num_candidate_text_boxes": len(text_boxes),
                }
                page_reports.append(stat_entry)
                staged_pages.append(
                    {
                        "page_id": page_key,
                        "width": int(w),
                        "height": int(h),
                        "shard_meta": shard_meta,
                        "text_boxes": text_boxes,
                        **staged_paths,
                    }
                )
                del seg_res, pseudo, gray_f32, img_u8
                global_idx += 1

            del rendered_pages

        # Pass 2: rank hardest pages from lightweight scores, export CVAT, then stream remaining shards.
        hardest_pages = rank_hardest_pages(page_reports, top_k=cvat_top_k)
        staged_by_id = {st["page_id"]: st for st in staged_pages}
        _export_cvat_streaming(hardest_pages, staged_by_id, cvat_dir)
        hardest_ids = {p["page_id"] for p in hardest_pages} if exclude_cvat_from_shards else set()

        kept_entries = [st for st in staged_pages if st["page_id"] not in hardest_ids]
        shard_paths: list[Path] = []
        step = max(1, int(shard_size))
        for s0 in range(0, len(kept_entries), step):
            chunk = kept_entries[s0 : s0 + step]
            shard_path = shards_dir / f"pseudo_{len(shard_paths):05d}.tar"
            write_webdataset_shard(shard_path, _iter_shard_records(chunk))
            shard_paths.append(shard_path)

    hardest_summary = [
        {
            "rank": p["difficulty_rank"],
            "page_id": p["page_id"],
            "source": p["source"],
            "page_index": p["page_index"],
            "difficulty_score": p["difficulty_score"],
            "mean_fg_confidence": p["mean_fg_confidence"],
            "mean_entropy": p["mean_entropy"],
            "fg_entropy": p["fg_entropy"],
            "uncertain_fraction": p["uncertain_fraction"],
        }
        for p in hardest_pages
    ]

    n_pages = len(page_reports)
    report: dict[str, Any] = {
        "onnx_model": str(onnx_path),
        "input": str(input_path),
        "out_dir": str(out_dir),
        "multilabel": bool(multilabel),
        "conf_thresh": float(conf_thresh),
        "bg_conf_thresh": float(bg_conf_thresh),
        "cvat_top_k": int(cvat_top_k),
        "dpi": int(dpi),
        "tile_size": int(tile_size),
        "overlap": int(overlap),
        "num_input_files": len(input_files),
        "num_pages": n_pages,
        "pseudo_shards": [str(p) for p in shard_paths],
        "cvat_dir": str(cvat_dir),
        "summary": {
            "mean_fg_confidence": round(
                float(np.mean([p["mean_fg_confidence"] for p in page_reports])), 6
            )
            if n_pages
            else 0.0,
            "mean_entropy": round(float(np.mean([p["mean_entropy"] for p in page_reports])), 6)
            if n_pages
            else 0.0,
            "mean_uncertain_fraction": round(
                float(np.mean([p["uncertain_fraction"] for p in page_reports])), 6
            )
            if n_pages
            else 0.0,
            "total_timing_ms": round(sum(float(p["timing_ms"]) for p in page_reports), 2),
        },
        "cvat_hardest_pages": hardest_summary,
        "pages": page_reports,
    }

    report_path = out_dir / "pseudo_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Noisy Student tiled ONNX pseudo-labeling and CVAT active-learning export."
    )
    parser.add_argument("--onnx", type=Path, required=True, help="Path to teacher ONNX model.")
    parser.add_argument("--input", type=Path, required=True, help="Input PDF, image, or directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for shards & CVAT.")
    parser.add_argument(
        "--multilabel",
        action="store_true",
        help="Use sigmoid multi-label activation (Phase 2+/v7.5+); omit for softmax (v6/v7.0).",
    )
    parser.add_argument(
        "--conf-thresh",
        type=float,
        default=0.85,
        help="Foreground confidence threshold (default: 0.85).",
    )
    parser.add_argument(
        "--bg-conf-thresh",
        type=float,
        default=0.90,
        help="Background confidence threshold (default: 0.90).",
    )
    parser.add_argument(
        "--cvat-top-k",
        type=int,
        default=30,
        help="Number of hardest pages to export for manual CVAT correction (default: 30).",
    )
    parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default: 200).")
    parser.add_argument("--tile-size", type=int, default=1024, help="Tile size in pixels (default: 1024).")
    parser.add_argument("--overlap", type=int, default=128, help="Tile overlap in pixels (default: 128).")
    parser.add_argument(
        "--shard-size",
        type=int,
        default=200,
        help="Max pages per WebDataset .tar shard (default: 200).",
    )
    parser.add_argument(
        "--no-rescale",
        action="store_true",
        help="Disable automatic rescaling to TARGET_INTERLINE=20.0",
    )
    parser.add_argument(
        "--include-cvat-in-shards",
        action="store_true",
        help="Keep cvat_top_k hardest pages inside pseudo_shards (default: excluded for manual review)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            pass

    args = parse_args(argv)
    report = run_pseudo_labeling(
        onnx_path=args.onnx,
        input_path=args.input,
        out_dir=args.out_dir,
        multilabel=args.multilabel,
        conf_thresh=args.conf_thresh,
        bg_conf_thresh=args.bg_conf_thresh,
        cvat_top_k=args.cvat_top_k,
        dpi=args.dpi,
        tile_size=args.tile_size,
        overlap=args.overlap,
        shard_size=args.shard_size,
        rescale_interline=not args.no_rescale,
        exclude_cvat_from_shards=not args.include_cvat_in_shards,
    )

    print(
        f"Pseudo-labeled {report['num_pages']} page(s) -> {len(report['pseudo_shards'])} shard(s) | "
        f"mean_fg_conf={report['summary']['mean_fg_confidence']:.4f}, "
        f"mean_entropy={report['summary']['mean_entropy']:.4f}, "
        f"uncertain={report['summary']['mean_uncertain_fraction'] * 100:.2f}%"
    )
    print(f"CVAT hardest package ({len(report['cvat_hardest_pages'])} pages): {report['cvat_dir']}")
    print(f"Report written: {Path(report['out_dir']) / 'pseudo_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
