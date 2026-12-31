#!/usr/bin/env python3
"""Compare ONNX segmentation models on the same held-out pages, class by class.

Every model sees whole pages through the same tiling as ``dieza-omr`` and is scored in the 24 ``v6``
classes, so ``v6``, ``v7.0`` and the multi-label ``v7.5+`` are directly comparable:

    python scripts/compare_models.py --test-dir data/shards/test \
        --model v6=dieza-unet-v6.onnx --model v7.0=dieza-v7-vision.onnx --out compare.json

The pages are synthetic renders of the kind ``v7`` was trained on, so a win here is necessary but not
sufficient: the decision still needs real scans and the "Sosna" score.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dieza_unet_v7.constants import V6_CLASSES, V6_CORE_RARE_CLASSES, V7_CLASSES
from dieza_unet_v7.data.dataset import ChoralOmrDataset
from dieza_unet_v7.data.masks import project_u32_to_v6_u8
from dieza_unet_v7.export.baseline_eval import TiledOnnxSegmenter

N_CLASSES = len(V6_CLASSES)


def confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """``[24, 24]`` pixel counts: rows are ground truth, columns are predictions."""
    idx = gt.astype(np.int64).ravel() * N_CLASSES + pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)


def summarize(conf: np.ndarray) -> dict:
    """Per-class IoU and means over foreground classes that occur in the ground truth."""
    tp = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - tp
    present = conf.sum(1) > 0
    iou = {name: (float(tp[i] / union[i]) if present[i] else None) for i, name in enumerate(V6_CLASSES)}

    def _mean(names: tuple[str, ...]) -> float | None:
        vals = [iou[n] for n in names if iou[n] is not None]
        return float(np.mean(vals)) if vals else None

    return {"miou_fg": _mean(V6_CLASSES[1:]), "miou_rare": _mean(tuple(V6_CORE_RARE_CLASSES)), "iou": iou}


def pick_pages(ds: ChoralOmrDataset, max_pages: int) -> list[int]:
    """Evenly spaced page indices, the same for every model."""
    n = len(ds)
    if max_pages <= 0 or max_pages >= n:
        return list(range(n))
    return sorted({int(i) for i in np.linspace(0, n - 1, max_pages)})


def compare(models: dict[str, Path], test_dir: Path, max_pages: int, threads: int, blend: str) -> dict:
    tars = sorted(test_dir.glob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"No .tar shards in {test_dir}")
    ds = ChoralOmrDataset(tars, augment=False)
    pages = pick_pages(ds, max_pages)
    segmenters = {}
    for name, path in models.items():
        seg = TiledOnnxSegmenter(path, blend=blend, num_threads=threads)
        if seg.num_classes == len(V7_CLASSES):
            seg.activation = "sigmoid"
        segmenters[name] = seg

    conf = {name: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64) for name in models}
    page_scores: dict[str, list[float]] = {name: [] for name in models}
    for k, i in enumerate(pages):
        sample = ds._load_raw_sample(i)
        gt = project_u32_to_v6_u8(sample["mask_u32"])
        for name, seg in segmenters.items():
            out = seg.predict(sample["image"])
            pred = project_u32_to_v6_u8(out["mask_u32"]) if "mask_u32" in out else out["pred_classes"]
            c = confusion(gt, pred)
            conf[name] += c
            page_scores[name].append(summarize(c)["miou_fg"] or 0.0)
        print(f"[{k + 1}/{len(pages)}] " + " ".join(f"{n}={page_scores[n][-1]:.3f}" for n in models), flush=True)

    result = {"pages": len(pages), "blend": blend, "models": {}}
    for name, path in models.items():
        result["models"][name] = {"path": path.name, **summarize(conf[name]), "page_miou_fg": page_scores[name]}
    return result


def format_table(result: dict) -> str:
    names = list(result["models"])
    rows = [["class", *names]]
    for key in ("miou_fg", "miou_rare"):
        rows.append([key, *(_fmt(result["models"][n][key]) for n in names)])
    for cls in V6_CLASSES:
        rows.append([cls, *(_fmt(result["models"][n]["iou"][cls]) for n in names)])
    return "\n".join("  ".join(cell.ljust(12) for cell in row).rstrip() for row in rows)


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare ONNX models on held-out pages.")
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH", help="Repeat for every model.")
    p.add_argument("--test-dir", type=Path, required=True, help="Folder with held-out .tar shards.")
    p.add_argument("--max-pages", type=int, default=60, help="Evenly spaced pages to use; 0 = all.")
    p.add_argument("--threads", type=int, default=2, help="CPU threads per model.")
    p.add_argument("--blend", choices=("mean", "hann"), default="mean", help="Tile stitching; Go uses mean.")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models: dict[str, Path] = {}
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not sep or not Path(path).is_file():
            raise SystemExit(f"--model expects NAME=PATH to an existing file, got {spec!r}")
        models[name] = Path(path)
    t0 = time.monotonic()
    result = compare(models, args.test_dir, args.max_pages, args.threads, args.blend)
    print(format_table(result))
    print(f"{result['pages']} pages, {time.monotonic() - t0:.0f} s")
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
