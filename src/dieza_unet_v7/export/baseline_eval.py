"""Tiled ONNX inference, 2D Hann window blending, PDF rendering, and overlay visualization."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from PIL import Image

from dieza_unet_v7.constants import V6_CLASSES, V7_CLASSES
from dieza_unet_v7.data.masks import V6_PRIORITY_ORDER

_V7_PREVIEW_PRIORITY: tuple[int, ...] = (*V6_PRIORITY_ORDER, 24, 25, 26, 27, 28, 29, 30, 31)
# Geometry logit channels (GEOM_CHANNELS: slur_start=0, slur_end=1, stem_up=6, stem_down=7).
# Regression offset channels (2..5: dx/dy) stay 0.0 on blank tiles.
_GEOM_LOGIT_CHANNELS: tuple[int, ...] = (0, 1, 6, 7)
_BLANK_NEG_LOGIT: float = -10.0

# Distinct RGB palette for up to 32 OMR classes (index 0 = BG is kept transparent on overlays)
CLASS_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),        # 0  BG
    (56, 148, 224),   # 1  Staff
    (112, 198, 255),  # 2  Ledger
    (230, 38, 38),    # 3  HeadBlack
    (255, 118, 40),   # 4  HeadHalf
    (232, 52, 168),   # 5  HeadWhole
    (36, 176, 72),    # 6  Stem
    (138, 212, 36),   # 7  Beam
    (18, 206, 152),   # 8  Flag
    (168, 66, 240),   # 9  Sharp
    (216, 78, 226),   # 10 Flat
    (255, 84, 142),   # 11 Natural
    (150, 108, 72),   # 12 RestLong
    (186, 134, 66),   # 13 RestQuarter
    (214, 164, 96),   # 14 RestShort
    (42, 82, 232),    # 15 ClefG
    (74, 118, 255),   # 16 ClefF
    (0, 164, 168),    # 17 Barline
    (255, 220, 40),   # 18 Dot
    (128, 48, 204),   # 19 KeySharp
    (176, 62, 196),   # 20 KeyFlat
    (24, 128, 176),   # 21 Timesig
    (245, 168, 16),   # 22 Text
    (148, 148, 148),  # 23 Other
    (255, 64, 196),   # 24 Slur
    (255, 142, 204),  # 25 Tie
    (255, 156, 0),    # 26 Hairpin
    (224, 32, 96),    # 27 Dynamic
    (0, 214, 114),    # 28 Accent
    (102, 178, 255),  # 29 BarNumber
    (96, 86, 236),    # 30 ClefC
    (255, 236, 92),   # 31 TextDiacritic
)


def make_hann_window_2d(
    tile_size: int | tuple[int, int] = 768,
    floor: float = 1e-3,
) -> np.ndarray:
    """Create a 2D float32 Hann blending window with a non-zero edge floor.

    The non-zero floor (default 1e-3) guarantees boundary pixels never divide by zero
    even when covered by a single tile.
    """
    if isinstance(tile_size, int):
        h = w = tile_size
    else:
        h, w = int(tile_size[0]), int(tile_size[1])

    if h <= 0 or w <= 0:
        raise ValueError(f"tile_size dimensions must be positive, got {(h, w)}")
    if not (0.0 < floor < 1.0):
        raise ValueError(f"floor must be in (0, 1), got {floor}")

    win_h = np.ones(1, dtype=np.float64) if h == 1 else np.hanning(h)
    win_w = np.ones(1, dtype=np.float64) if w == 1 else np.hanning(w)
    win2d = np.outer(win_h, win_w)

    peak = float(win2d.max())
    if peak > 0.0:
        win2d = win2d / peak

    win2d = floor + (1.0 - floor) * win2d
    return win2d.astype(np.float32)


def _tile_starts(dim: int, tile: int, step: int) -> list[int]:
    """Compute sliding-window tile start coordinates matching dieza-omr/go/internal/ml/segment.go."""
    if dim <= tile:
        return [0]
    starts = list(range(0, dim - tile + 1, step))
    if not starts:
        starts = [0]
    if starts[-1] + tile < dim:
        starts.append(dim - tile)
    return starts


def _softmax_channels(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along channel axis 0 for logits [C, H, W]."""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=0, keepdims=True)).astype(np.float32)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def _prepare_grayscale_float32(gray_img: np.ndarray) -> np.ndarray:
    """Convert input grayscale image to float32 [H, W] in [0, 1] (white=1.0, ink=0.0).

    Matches C:\\go\\dieza-omr\\go\\internal\\ml\\segment.go normalization (`float32(gray) / 255.0`).
    """
    arr = np.asarray(gray_img)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image [H, W], got shape {arr.shape}")

    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32, copy=False)
        if arr.size > 0 and float(arr.max()) > 1.5:
            arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


class TiledOnnxSegmenter:
    """Sliding-window ONNX Runtime segmenter with 2D Hann or uniform Mean tile blending.

    Uses the exact pixel normalization of dieza-unet-v6.onnx (`dieza-omr/go/internal/ml/segment.go`):
    grayscale float32 in [0.0, 1.0] where white background = 1.0 and black ink = 0.0,
    padded with white (1.0) up to multiples of 32.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        tile_size: int = 768,
        overlap: int = 128,
        blend: Literal["hann", "mean"] = "hann",
        *,
        activation: Literal["softmax", "sigmoid"] = "softmax",
        pad_multiple: int = 32,
        skip_blank_tiles: bool = True,
        blank_dark_thresh: float = 0.002,
        hann_floor: float = 1e-3,
        class_names: Sequence[str] | None = None,
        num_threads: int | None = None,
    ) -> None:
        if blend not in ("hann", "mean"):
            raise ValueError(f"blend must be 'hann' or 'mean', got {blend!r}")
        if activation not in ("softmax", "sigmoid"):
            raise ValueError(f"activation must be 'softmax' or 'sigmoid', got {activation!r}")
        if tile_size <= 0 or overlap < 0 or overlap >= tile_size:
            raise ValueError(f"Invalid tile_size={tile_size}, overlap={overlap}")

        self.onnx_path = Path(onnx_path)
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.step = self.tile_size - self.overlap
        self.blend = blend
        self.activation = activation
        self.pad_multiple = int(pad_multiple)
        self.skip_blank_tiles = bool(skip_blank_tiles)
        self.blank_dark_thresh = float(blank_dark_thresh)
        self.hann_floor = float(hann_floor)

        opts = ort.SessionOptions()
        if num_threads is not None:
            opts.intra_op_num_threads = int(num_threads)
        self.session = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.output_name = self.output_names[0]
        self.has_geom_output = "geom" in self.output_names
        self.has_f4_output = "f4" in self.output_names
        self.multilabel_threshold = 0.5
        self.f4_stride = 4

        outputs_meta = self.session.get_outputs()
        out_shape = outputs_meta[0].shape
        self.num_classes: int | None = int(out_shape[1]) if len(out_shape) >= 2 and isinstance(out_shape[1], int) else None
        self.geom_channels: int | None = None
        self.f4_channels: int | None = None
        for meta in outputs_meta:
            if meta.name == "geom" and len(meta.shape) >= 2 and isinstance(meta.shape[1], int):
                self.geom_channels = int(meta.shape[1])
            elif meta.name == "f4" and len(meta.shape) >= 2 and isinstance(meta.shape[1], int):
                self.f4_channels = int(meta.shape[1])

        if class_names is not None:
            self._class_names: tuple[str, ...] | None = tuple(class_names)
        elif self.num_classes == len(V6_CLASSES):
            self._class_names = V6_CLASSES
        elif self.num_classes == len(V7_CLASSES):
            self._class_names = V7_CLASSES
        else:
            self._class_names = None

        self._hann_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_window(self, h: int, w: int, mode: Literal["hann", "mean"]) -> np.ndarray:
        if mode == "mean":
            return np.ones((h, w), dtype=np.float32)
        key = (h, w)
        win = self._hann_cache.get(key)
        if win is None:
            win = make_hann_window_2d((h, w), floor=self.hann_floor)
            self._hann_cache[key] = win
        return win

    def _resolve_class_names(self, num_classes: int) -> tuple[str, ...]:
        if self._class_names is not None and len(self._class_names) == num_classes:
            return self._class_names
        if num_classes == len(V6_CLASSES):
            return V6_CLASSES
        if num_classes == len(V7_CLASSES):
            return V7_CLASSES
        return tuple(f"class_{i}" for i in range(num_classes))

    def _finalize_result(
        self,
        acc_logits: np.ndarray,
        acc_probs: np.ndarray,
        acc_weight: np.ndarray,
        tile_hits: np.ndarray,
        orig_h: int,
        orig_w: int,
        blend_mode: str,
        timing_ms: float,
        num_tiles: int,
        skipped_blank: int,
        acc_geom: np.ndarray | None = None,
        acc_f4: np.ndarray | None = None,
        acc_f4_weight: np.ndarray | None = None,
    ) -> dict[str, Any]:
        safe_weight = np.maximum(acc_weight, np.float32(1e-8))[None, :, :]
        logits = (acc_logits / safe_weight)[:, :orig_h, :orig_w].astype(np.float32, copy=False)
        probs = (acc_probs / safe_weight)[:, :orig_h, :orig_w].astype(np.float32, copy=False)

        num_classes = probs.shape[0]
        mask_u32: np.ndarray | None = None
        if self.activation == "sigmoid":
            # Lossless multi-label uint32 bitmask (U-22): never collapse overlapping symbols via argmax
            thr = float(self.multilabel_threshold)
            mask_u32 = np.zeros((orig_h, orig_w), dtype=np.uint32)
            for cid in range(1, min(num_classes, 32)):
                active = probs[cid] >= thr
                if np.any(active):
                    mask_u32[active] |= np.uint32(1) << np.uint32(cid)
            mask_u32[mask_u32 == 0] = np.uint32(1)  # BG bit 0 where no FG class is active
            pred_classes = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for cid in _V7_PREVIEW_PRIORITY:
                if cid < num_classes:
                    pred_classes[probs[cid] >= thr] = np.uint8(cid)
        else:
            pred_classes = np.argmax(probs, axis=0).astype(np.uint8)
        overlap_mask = tile_hits[:orig_h, :orig_w] >= 2

        names = self._resolve_class_names(num_classes)
        total_px = orig_h * orig_w
        counts = np.bincount(pred_classes.ravel(), minlength=num_classes)

        class_counts: dict[str, int] = {}
        class_distribution: dict[str, dict[str, float | int]] = {}
        for idx, name in enumerate(names):
            cnt = int(counts[idx])
            frac = float(cnt / total_px) if total_px > 0 else 0.0
            class_counts[name] = cnt
            class_distribution[name] = {
                "pixels": cnt,
                "fraction": frac,
                "pct": round(frac * 100.0, 4),
            }

        res: dict[str, Any] = {
            "logits": logits,
            "probs": probs,
            "pred_classes": pred_classes,
            "class_counts": class_counts,
            "class_distribution": class_distribution,
            "timing_ms": float(timing_ms),
            "num_tiles": int(num_tiles),
            "skipped_blank_tiles": int(skipped_blank),
            "blend": blend_mode,
            "image_shape": (orig_h, orig_w),
            "overlap_mask": overlap_mask,
        }
        if mask_u32 is not None:
            res["mask_u32"] = mask_u32
        if acc_geom is not None:
            res["geom"] = (acc_geom / safe_weight)[:, :orig_h, :orig_w].astype(np.float32, copy=False)
        if acc_f4 is not None and acc_f4_weight is not None:
            h4_orig = max(1, (orig_h + self.f4_stride - 1) // self.f4_stride)
            w4_orig = max(1, (orig_w + self.f4_stride - 1) // self.f4_stride)
            safe_f4_w = np.maximum(acc_f4_weight, np.float32(1e-8))[None, :, :]
            # Store stitched F_4 in FP16 to keep full-page memory footprint compact (U-22)
            res["f4"] = (acc_f4 / safe_f4_w)[:, :h4_orig, :w4_orig].astype(np.float16)
        return res

    def _add_blank_cls(
        self,
        acc_logits: np.ndarray,
        acc_probs: np.ndarray,
        y: int,
        x: int,
        h_t: int,
        w_t: int,
        win: np.ndarray,
    ) -> None:
        n_classes = int(acc_logits.shape[0])
        acc_probs[0, y : y + h_t, x : x + w_t] += win
        acc_logits[0, y : y + h_t, x : x + w_t] += 10.0 * win
        if n_classes > 1:
            acc_logits[1:, y : y + h_t, x : x + w_t] += _BLANK_NEG_LOGIT * win[None, :, :]

    def _add_blank_geom(
        self,
        acc_geom: np.ndarray,
        y: int,
        x: int,
        h_t: int,
        w_t: int,
        win: np.ndarray,
    ) -> None:
        g_ch = int(acc_geom.shape[0])
        for ch in _GEOM_LOGIT_CHANNELS:
            if ch < g_ch:
                acc_geom[ch, y : y + h_t, x : x + w_t] += _BLANK_NEG_LOGIT * win

    def _add_blank_f4_weight(
        self,
        acc_f4_weight: np.ndarray,
        y: int,
        x: int,
        h_t: int,
        w_t: int,
        mode: Literal["hann", "mean"],
    ) -> None:
        y4, x4 = y // self.f4_stride, x // self.f4_stride
        h4_t, w4_t = h_t // self.f4_stride, w_t // self.f4_stride
        if h4_t > 0 and w4_t > 0:
            win4 = self._get_window(h4_t, w4_t, mode)
            acc_f4_weight[y4 : y4 + h4_t, x4 : x4 + w4_t] += win4

    def _run_tiles(
        self,
        gray_img: np.ndarray,
        modes: Sequence[Literal["hann", "mean"]],
    ) -> dict[str, dict[str, Any]]:
        t0 = time.perf_counter()
        img = _prepare_grayscale_float32(gray_img)
        h, w = img.shape

        pad_h = (self.pad_multiple - (h % self.pad_multiple)) % self.pad_multiple
        pad_w = (self.pad_multiple - (w % self.pad_multiple)) % self.pad_multiple
        hh, ww = h + pad_h, w + pad_w

        # Pad with white background (1.0), matching segment.go (uint8 255 / 255.0)
        padded = np.ones((hh, ww), dtype=np.float32)
        padded[:h, :w] = img

        ys = _tile_starts(hh, self.tile_size, self.step)
        xs = _tile_starts(ww, self.tile_size, self.step)
        jobs: list[tuple[int, int, int, int]] = []
        for y in ys:
            h_t = min(self.tile_size, hh - y)
            for x in xs:
                w_t = min(self.tile_size, ww - x)
                jobs.append((y, x, h_t, w_t))

        acc_logits: dict[str, np.ndarray | None] = {m: None for m in modes}
        acc_probs: dict[str, np.ndarray | None] = {m: None for m in modes}
        acc_geom: dict[str, np.ndarray | None] = {m: None for m in modes}
        acc_f4: dict[str, np.ndarray | None] = {m: None for m in modes}
        acc_f4_weight: dict[str, np.ndarray | None] = {m: None for m in modes}
        acc_weight: dict[str, np.ndarray] = {m: np.zeros((hh, ww), dtype=np.float32) for m in modes}
        tile_hits = np.zeros((hh, ww), dtype=np.int32)
        hh4, ww4 = hh // self.f4_stride, ww // self.f4_stride
        if self.has_f4_output:
            for m in modes:
                acc_f4_weight[m] = np.zeros((hh4, ww4), dtype=np.float32)
                if self.f4_channels is not None:
                    acc_f4[m] = np.zeros((self.f4_channels, hh4, ww4), dtype=np.float32)

        if self.has_geom_output and self.geom_channels is not None:
            for m in modes:
                acc_geom[m] = np.zeros((self.geom_channels, hh, ww), dtype=np.float32)

        n_classes = self.num_classes
        if n_classes is not None:
            for m in modes:
                acc_logits[m] = np.zeros((n_classes, hh, ww), dtype=np.float32)
                acc_probs[m] = np.zeros((n_classes, hh, ww), dtype=np.float32)

        skipped_blank = 0
        deferred_blank_jobs: list[tuple[int, int, int, int]] = []
        deferred_geom_blank_jobs: list[tuple[int, int, int, int]] = []

        for y, x, h_t, w_t in jobs:
            patch = padded[y : y + h_t, x : x + w_t]
            tile_hits[y : y + h_t, x : x + w_t] += 1

            # Blank tile fast-path matching segment.go (v < 128 -> patch < 128/255.0)
            dark_ratio = float(np.count_nonzero(patch < (128.0 / 255.0))) / float(h_t * w_t)
            if self.skip_blank_tiles and dark_ratio < self.blank_dark_thresh:
                skipped_blank += 1
                # Always accumulate tile weights (including f4 weight) so deferred blank jobs
                # never leave blank regions under-weighted in overlap seams (U-22 / H9).
                for m in modes:
                    win = self._get_window(h_t, w_t, m)
                    acc_weight[m][y : y + h_t, x : x + w_t] += win
                    if self.has_f4_output and acc_f4_weight[m] is not None:
                        self._add_blank_f4_weight(acc_f4_weight[m], y, x, h_t, w_t, m)
                    if acc_logits[m] is not None and acc_probs[m] is not None:
                        self._add_blank_cls(acc_logits[m], acc_probs[m], y, x, h_t, w_t, win)
                    if self.has_geom_output and acc_geom[m] is not None:
                        self._add_blank_geom(acc_geom[m], y, x, h_t, w_t, win)
                if n_classes is None:
                    deferred_blank_jobs.append((y, x, h_t, w_t))
                if self.has_geom_output and acc_geom[modes[0]] is None:
                    deferred_geom_blank_jobs.append((y, x, h_t, w_t))
                continue

            ort_in = patch[None, None, :, :].astype(np.float32, copy=False)
            raw_outs = self.session.run(self.output_names, {self.input_name: ort_in})
            out_dict = dict(zip(self.output_names, raw_outs))
            tile_logits = out_dict[self.output_name][0]
            if n_classes is None:
                n_classes = int(tile_logits.shape[0])
                for m in modes:
                    acc_logits[m] = np.zeros((n_classes, hh, ww), dtype=np.float32)
                    acc_probs[m] = np.zeros((n_classes, hh, ww), dtype=np.float32)
                for by, bx, bh, bw in deferred_blank_jobs:
                    for m in modes:
                        bwin = self._get_window(bh, bw, m)
                        self._add_blank_cls(acc_logits[m], acc_probs[m], by, bx, bh, bw, bwin)  # type: ignore[arg-type]
                deferred_blank_jobs.clear()

            tile_probs = _softmax_channels(tile_logits) if self.activation == "softmax" else _sigmoid(tile_logits)
            tile_geom = out_dict["geom"][0] if self.has_geom_output and "geom" in out_dict else None
            tile_f4 = out_dict["f4"][0] if self.has_f4_output and "f4" in out_dict else None

            if tile_geom is not None and acc_geom[modes[0]] is None:
                g_ch = int(tile_geom.shape[0])
                for m in modes:
                    acc_geom[m] = np.zeros((g_ch, hh, ww), dtype=np.float32)
                for by, bx, bh, bw in deferred_geom_blank_jobs:
                    for m in modes:
                        bwin = self._get_window(bh, bw, m)
                        self._add_blank_geom(acc_geom[m], by, bx, bh, bw, bwin)  # type: ignore[arg-type]
                deferred_geom_blank_jobs.clear()
            if tile_f4 is not None and acc_f4[modes[0]] is None:
                f4_ch = int(tile_f4.shape[0])
                for m in modes:
                    acc_f4[m] = np.zeros((f4_ch, hh4, ww4), dtype=np.float32)

            for m in modes:
                win = self._get_window(h_t, w_t, m)
                acc_logits[m][:, y : y + h_t, x : x + w_t] += tile_logits * win[None, :, :]  # type: ignore[index]
                acc_probs[m][:, y : y + h_t, x : x + w_t] += tile_probs * win[None, :, :]  # type: ignore[index]
                acc_weight[m][y : y + h_t, x : x + w_t] += win
                if tile_geom is not None and acc_geom[m] is not None:
                    acc_geom[m][:, y : y + h_t, x : x + w_t] += tile_geom * win[None, :, :]
                if tile_f4 is not None and acc_f4[m] is not None and acc_f4_weight[m] is not None:
                    y4, x4 = y // self.f4_stride, x // self.f4_stride
                    h4_t, w4_t = int(tile_f4.shape[1]), int(tile_f4.shape[2])
                    win4 = self._get_window(h4_t, w4_t, m)
                    acc_f4[m][:, y4 : y4 + h4_t, x4 : x4 + w4_t] += tile_f4 * win4[None, :, :]
                    acc_f4_weight[m][y4 : y4 + h4_t, x4 : x4 + w4_t] += win4

        # Edge case: completely blank image where one or more output channel counts are dynamic
        need_cls_probe = n_classes is None
        need_geom_probe = self.has_geom_output and acc_geom[modes[0]] is None
        need_f4_probe = self.has_f4_output and acc_f4[modes[0]] is None
        if need_cls_probe or need_geom_probe or need_f4_probe:
            probe_h = min(hh, self.pad_multiple)
            probe_w = min(ww, self.pad_multiple)
            probe_raw = self.session.run(
                self.output_names,
                {self.input_name: np.ones((1, 1, probe_h, probe_w), dtype=np.float32)},
            )
            probe_dict = dict(zip(self.output_names, probe_raw))
            if need_cls_probe:
                n_classes = int(probe_dict[self.output_name].shape[1])
                for m in modes:
                    acc_logits[m] = np.zeros((n_classes, hh, ww), dtype=np.float32)
                    acc_probs[m] = np.zeros((n_classes, hh, ww), dtype=np.float32)
                for by, bx, bh, bw in deferred_blank_jobs:
                    for m in modes:
                        bwin = self._get_window(bh, bw, m)
                        self._add_blank_cls(acc_logits[m], acc_probs[m], by, bx, bh, bw, bwin)  # type: ignore[arg-type]
                deferred_blank_jobs.clear()
            if need_geom_probe and "geom" in probe_dict:
                g_ch = int(probe_dict["geom"].shape[1])
                for m in modes:
                    acc_geom[m] = np.zeros((g_ch, hh, ww), dtype=np.float32)
                for by, bx, bh, bw in deferred_geom_blank_jobs:
                    for m in modes:
                        bwin = self._get_window(bh, bw, m)
                        self._add_blank_geom(acc_geom[m], by, bx, bh, bw, bwin)  # type: ignore[arg-type]
                deferred_geom_blank_jobs.clear()
            if need_f4_probe and "f4" in probe_dict:
                f4_ch = int(probe_dict["f4"].shape[1])
                for m in modes:
                    acc_f4[m] = np.zeros((f4_ch, hh4, ww4), dtype=np.float32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results: dict[str, dict[str, Any]] = {}
        for m in modes:
            results[m] = self._finalize_result(
                acc_logits=acc_logits[m],  # type: ignore[arg-type]
                acc_probs=acc_probs[m],  # type: ignore[arg-type]
                acc_weight=acc_weight[m],
                tile_hits=tile_hits,
                orig_h=h,
                orig_w=w,
                blend_mode=m,
                timing_ms=elapsed_ms,
                num_tiles=len(jobs),
                skipped_blank=skipped_blank,
                acc_geom=acc_geom[m],
                acc_f4=acc_f4[m],
                acc_f4_weight=acc_f4_weight[m],
            )
        return results

    def predict(self, gray_img: np.ndarray) -> dict[str, Any]:
        """Run tiled inference on a grayscale image [H, W] in [0, 1] (white=1.0, ink=0.0)."""
        return self._run_tiles(gray_img, modes=(self.blend,))[self.blend]

    def predict_ab(self, gray_img: np.ndarray) -> dict[str, dict[str, Any]]:
        """Run tiled inference once and compute both 'hann' and 'mean' blended outputs."""
        return self._run_tiles(gray_img, modes=("hann", "mean"))

    def __call__(self, gray_img: np.ndarray) -> dict[str, Any]:
        return self.predict(gray_img)


def render_pdf_pages(pdf_path: str | Path, dpi: int = 200) -> list[np.ndarray]:
    """Render all pages of a PDF to grayscale float32 [H, W] arrays in [0, 1] (white=1.0)."""
    import pypdfium2 as pdfium

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    scale = float(dpi) / 72.0
    pages: list[np.ndarray] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                try:
                    pil_img = bitmap.to_pil().convert("L")
                    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
                    pages.append(arr)
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        doc.close()
    return pages


def save_class_overlay(
    gray_img: np.ndarray,
    pred_classes: np.ndarray,
    out_png_path: str | Path,
    alpha: float = 0.55,
) -> Path:
    """Save a color-coded class overlay PNG on top of the grayscale score image."""
    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)

    gray = _prepare_grayscale_float32(gray_img)
    pred = np.asarray(pred_classes, dtype=np.int32)
    if gray.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gray_img={gray.shape} vs pred_classes={pred.shape}")

    base_u8 = np.clip(np.round(gray * 255.0), 0, 255).astype(np.uint8)
    rgb = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.float32)

    palette = np.array(CLASS_PALETTE, dtype=np.float32)
    max_cls = int(pred.max()) if pred.size > 0 else 0
    if max_cls >= len(palette):
        extra = np.array(
            [
                ((i * 67) % 255, (i * 131 + 40) % 255, (i * 197 + 80) % 255)
                for i in range(len(palette), max_cls + 1)
            ],
            dtype=np.float32,
        )
        palette = np.vstack([palette, extra])

    fg_mask = pred > 0
    if np.any(fg_mask):
        colors = palette[pred[fg_mask]]
        rgb[fg_mask] = (1.0 - alpha) * rgb[fg_mask] + alpha * colors

    out_u8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    Image.fromarray(out_u8, mode="RGB").save(out_png_path)
    return out_png_path


def compute_seam_diff_metrics(
    hann_res: dict[str, Any],
    mean_res: dict[str, Any],
) -> dict[str, Any]:
    """Compare Hann vs Mean tile blending on the full page and specifically in tile overlap seams."""
    pred_h = hann_res["pred_classes"]
    pred_m = mean_res["pred_classes"]
    probs_h = hann_res["probs"]
    probs_m = mean_res["probs"]
    overlap_mask = hann_res["overlap_mask"]

    diff_mask = pred_h != pred_m
    total_px = int(pred_h.size)
    total_diff_px = int(np.count_nonzero(diff_mask))

    overlap_px = int(np.count_nonzero(overlap_mask))
    seam_diff_px = int(np.count_nonzero(diff_mask & overlap_mask))

    if overlap_px > 0:
        prob_diff_overlap = np.abs(probs_h[:, overlap_mask] - probs_m[:, overlap_mask])
        seam_mean_l1 = float(prob_diff_overlap.sum(axis=0).mean())
        seam_max_abs = float(prob_diff_overlap.max())
    else:
        seam_mean_l1 = 0.0
        seam_max_abs = 0.0

    # Safe finite rounding
    def _pct(num: int, den: int) -> float:
        if den <= 0:
            return 0.0
        val = (num / den) * 100.0
        return round(val, 4) if math.isfinite(val) else 0.0

    return {
        "total_diff_pixels": total_diff_px,
        "total_diff_pct": _pct(total_diff_px, total_px),
        "overlap_pixels": overlap_px,
        "seam_diff_pixels": seam_diff_px,
        "seam_diff_pct": _pct(seam_diff_px, overlap_px),
        "seam_mean_prob_l1": round(seam_mean_l1, 6),
        "seam_max_prob_abs_diff": round(seam_max_abs, 6),
    }
