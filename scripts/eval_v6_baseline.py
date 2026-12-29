"""Evaluate production dieza-unet-v6.onnx baseline on the 4-page Cherubic Hymn fixture.

Saves per-page JSON metrics and visual class overlays to runs/baseline_v6/ (gitignored)
and prints a summary table including Hann vs Mean tile seam A/B comparison.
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

from dieza_unet_v7.export.baseline_eval import (
    TiledOnnxSegmenter,
    compute_seam_diff_metrics,
    render_pdf_pages,
    save_class_overlay,
)

DEFAULT_MODEL = REPO_ROOT / "models" / "dieza-unet-v6.onnx"
DEFAULT_PDF = REPO_ROOT / "tests" / "fixtures" / "А. Висков - Херувимская песнь.pdf"
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "baseline_v6"

ACCIDENTAL_CLASSES = ("Sharp", "Flat", "Natural", "KeySharp", "KeyFlat")


def _save_seam_diff_overlay(
    gray_img: np.ndarray,
    hann_pred: np.ndarray,
    mean_pred: np.ndarray,
    overlap_mask: np.ndarray,
    out_png_path: Path,
) -> Path:
    base = np.clip(np.round(gray_img * 255.0), 0, 255).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    # Soft cyan tint for overlap zones
    rgb[overlap_mask, 0] = (rgb[overlap_mask, 0] * 0.88).astype(np.uint8)
    rgb[overlap_mask, 1] = np.minimum(255, rgb[overlap_mask, 1].astype(np.int32) + 12).astype(np.uint8)
    # Bright magenta for pixels where Hann and Mean disagree
    diff = hann_pred != mean_pred
    rgb[diff] = np.array([255, 0, 180], dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(out_png_path)
    return out_png_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run dieza-unet-v6.onnx baseline evaluation on a choral PDF score."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to ONNX model.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to input PDF score.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON + PNGs.")
    parser.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default: 200).")
    parser.add_argument("--tile-size", type=int, default=768, help="Tile size in pixels (default: 768).")
    parser.add_argument("--overlap", type=int, default=128, help="Tile overlap in pixels (default: 128).")
    return parser.parse_args()


def _format_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        ("Page", 6),
        ("Size (WxH)", 11),
        ("Time ms", 9),
        ("FG %", 7),
        ("Staff", 9),
        ("HeadBlk", 8),
        ("Stem", 8),
        ("Beam", 8),
        ("Text", 8),
        ("Accid", 7),
        ("SeamDiff px (%)", 17),
    ]
    sep = "+-" + "-+-".join("-" * w for _, w in headers) + "-+"
    head_line = "| " + " | ".join(f"{name:<{w}}" for name, w in headers) + " |"
    lines = [sep, head_line, sep]
    for r in rows:
        seam_str = f"{r['seam_diff_pixels']} ({r['seam_diff_pct']:.3f}%)"
        vals = [
            f"{r['page_label']:<{headers[0][1]}}",
            f"{r['size']:<{headers[1][1]}}",
            f"{r['timing_ms']:>{headers[2][1]}.1f}",
            f"{r['fg_pct']:>{headers[3][1]}.2f}",
            f"{r['staff']:>{headers[4][1]}d}",
            f"{r['head_black']:>{headers[5][1]}d}",
            f"{r['stem']:>{headers[6][1]}d}",
            f"{r['beam']:>{headers[7][1]}d}",
            f"{r['text']:>{headers[8][1]}d}",
            f"{r['accidental']:>{headers[9][1]}d}",
            f"{seam_str:>{headers[10][1]}}",
        ]
        lines.append("| " + " | ".join(vals) + " |")
    lines.append(sep)
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            return 1

    args = _parse_args()
    if not args.model.exists():
        print(f"ERROR: ONNX model not found: {args.model}", file=sys.stderr)
        return 1
    if not args.pdf.exists():
        print(f"ERROR: Input PDF not found: {args.pdf}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model   : {args.model}")
    print(f"PDF     : {args.pdf}")
    print(f"Out dir : {args.out_dir}")
    print(f"Params  : dpi={args.dpi}, tile_size={args.tile_size}, overlap={args.overlap}")

    pages = render_pdf_pages(args.pdf, dpi=args.dpi)
    print(f"Rendered {len(pages)} pages from PDF.")

    segmenter = TiledOnnxSegmenter(
        onnx_path=args.model,
        tile_size=args.tile_size,
        overlap=args.overlap,
        blend="hann",
    )

    page_reports: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    totals: dict[str, Any] = {
        "pixels": 0,
        "fg_pixels": 0,
        "timing_ms": 0.0,
        "staff": 0,
        "head_black": 0,
        "stem": 0,
        "beam": 0,
        "text": 0,
        "accidental": 0,
        "overlap_pixels": 0,
        "seam_diff_pixels": 0,
        "total_diff_pixels": 0,
    }

    for idx, gray in enumerate(pages, start=1):
        h, w = gray.shape
        ab = segmenter.predict_ab(gray)
        hann_res = ab["hann"]
        mean_res = ab["mean"]
        seam_metrics = compute_seam_diff_metrics(hann_res, mean_res)

        overlay_path = args.out_dir / f"page_{idx:02d}_hann_overlay.png"
        save_class_overlay(gray, hann_res["pred_classes"], overlay_path)

        seam_png_path = args.out_dir / f"page_{idx:02d}_seam_diff.png"
        _save_seam_diff_overlay(
            gray,
            hann_res["pred_classes"],
            mean_res["pred_classes"],
            hann_res["overlap_mask"],
            seam_png_path,
        )

        counts = hann_res["class_counts"]
        total_px = h * w
        bg_px = counts.get("BG", 0)
        fg_px = total_px - bg_px
        fg_pct = (fg_px / total_px) * 100.0 if total_px > 0 else 0.0
        acc_px = sum(counts.get(cls, 0) for cls in ACCIDENTAL_CLASSES)

        key_counts = {
            "Staff": counts.get("Staff", 0),
            "HeadBlack": counts.get("HeadBlack", 0),
            "Stem": counts.get("Stem", 0),
            "Beam": counts.get("Beam", 0),
            "Text": counts.get("Text", 0),
            "Accidental": acc_px,
        }

        page_reports.append(
            {
                "page": idx,
                "width": w,
                "height": h,
                "total_pixels": total_px,
                "fg_coverage_pct": round(fg_pct, 4),
                "timing_ms": round(hann_res["timing_ms"], 2),
                "num_tiles": hann_res["num_tiles"],
                "skipped_blank_tiles": hann_res["skipped_blank_tiles"],
                "key_class_pixels": key_counts,
                "hann_class_distribution": hann_res["class_distribution"],
                "mean_class_counts": mean_res["class_counts"],
                "hann_vs_mean_seam": seam_metrics,
                "overlay_png": str(overlay_path),
                "seam_diff_png": str(seam_png_path),
            }
        )

        table_rows.append(
            {
                "page_label": f"p{idx}",
                "size": f"{w}x{h}",
                "timing_ms": hann_res["timing_ms"],
                "fg_pct": fg_pct,
                "staff": key_counts["Staff"],
                "head_black": key_counts["HeadBlack"],
                "stem": key_counts["Stem"],
                "beam": key_counts["Beam"],
                "text": key_counts["Text"],
                "accidental": key_counts["Accidental"],
                "seam_diff_pixels": seam_metrics["seam_diff_pixels"],
                "seam_diff_pct": seam_metrics["seam_diff_pct"],
            }
        )

        totals["pixels"] += total_px
        totals["fg_pixels"] += fg_px
        totals["timing_ms"] += hann_res["timing_ms"]
        totals["staff"] += key_counts["Staff"]
        totals["head_black"] += key_counts["HeadBlack"]
        totals["stem"] += key_counts["Stem"]
        totals["beam"] += key_counts["Beam"]
        totals["text"] += key_counts["Text"]
        totals["accidental"] += key_counts["Accidental"]
        totals["overlap_pixels"] += seam_metrics["overlap_pixels"]
        totals["seam_diff_pixels"] += seam_metrics["seam_diff_pixels"]
        totals["total_diff_pixels"] += seam_metrics["total_diff_pixels"]

    agg_fg_pct = (totals["fg_pixels"] / totals["pixels"]) * 100.0 if totals["pixels"] else 0.0
    agg_seam_pct = (
        (totals["seam_diff_pixels"] / totals["overlap_pixels"]) * 100.0
        if totals["overlap_pixels"]
        else 0.0
    )
    table_rows.append(
        {
            "page_label": "TOTAL",
            "size": f"{len(pages)} pages",
            "timing_ms": totals["timing_ms"],
            "fg_pct": agg_fg_pct,
            "staff": totals["staff"],
            "head_black": totals["head_black"],
            "stem": totals["stem"],
            "beam": totals["beam"],
            "text": totals["text"],
            "accidental": totals["accidental"],
            "seam_diff_pixels": totals["seam_diff_pixels"],
            "seam_diff_pct": agg_seam_pct,
        }
    )

    summary_payload = {
        "model": str(args.model),
        "pdf": str(args.pdf),
        "dpi": args.dpi,
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "num_pages": len(pages),
        "totals": {
            "total_pixels": totals["pixels"],
            "fg_coverage_pct": round(agg_fg_pct, 4),
            "total_timing_ms": round(totals["timing_ms"], 2),
            "avg_page_timing_ms": round(totals["timing_ms"] / max(len(pages), 1), 2),
            "key_class_pixels": {
                "Staff": totals["staff"],
                "HeadBlack": totals["head_black"],
                "Stem": totals["stem"],
                "Beam": totals["beam"],
                "Text": totals["text"],
                "Accidental": totals["accidental"],
            },
            "overlap_pixels": totals["overlap_pixels"],
            "seam_diff_pixels": totals["seam_diff_pixels"],
            "seam_diff_pct": round(agg_seam_pct, 4),
            "total_diff_pixels": totals["total_diff_pixels"],
        },
        "pages": page_reports,
    }

    metrics_path = args.out_dir / "baseline_v6_metrics.json"
    metrics_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(_format_table(table_rows))
    print(f"\nSaved metrics JSON : {metrics_path}")
    print(f"Saved overlays dir : {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
