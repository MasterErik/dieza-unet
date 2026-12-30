"""Phase 4 Noisy Student self-training utilities: pseudo-labeling, CVAT active-learning export, and mixed datasets."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset

from dieza_unet_v7.constants import GEOM_CHANNELS, V7_CLASSES
from dieza_unet_v7.data.masks import V6_PRIORITY_ORDER, compress_u32_mask
from dieza_unet_v7.export.baseline_eval import CLASS_PALETTE

# Priority order for projecting 32-class uint32 bitmasks onto a single uint8 class ID (0..31)
# for CVAT indexed segmentation masks. Extra v7 classes sit above base staff/stem/barline layers.
V7_PRIORITY_ORDER: tuple[int, ...] = (
    *V6_PRIORITY_ORDER,
    24,  # Slur
    25,  # Tie
    26,  # Hairpin
    27,  # Dynamic
    28,  # Accent
    29,  # BarNumber
    30,  # ClefC
    31,  # TextDiacritic
)

_EPS = 1e-7


def _softmax_hw(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over channel axis 0 for logits [C, H, W]."""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=0, keepdims=True)).astype(np.float32)


def _sigmoid_hw(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for logits [C, H, W]."""
    clipped = np.clip(logits, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def _project_u32_to_v7_u8(mask_u32: np.ndarray) -> np.ndarray:
    """Priority-ordered projection of uint32 [H, W] bitmask onto uint8 [H, W] in 0..31."""
    arr = np.asarray(mask_u32, dtype=np.uint32)
    if arr.ndim != 2:
        raise ValueError(f"mask_u32 must be 2D [H, W], got shape {arr.shape}")
    out = np.zeros(arr.shape, dtype=np.uint8)
    for cid in V7_PRIORITY_ORDER:
        bit = np.uint32(1) << np.uint32(cid)
        out[(arr & bit) != 0] = np.uint8(cid)
    return out


def _project_multilabel_probs_to_u8(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Priority-ordered single-label projection of sigmoid probabilities [C, H, W] onto uint8 [H, W]."""
    num_classes, h, w = probs.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for cid in V7_PRIORITY_ORDER:
        if cid < num_classes:
            out[probs[cid] >= threshold] = np.uint8(cid)
    return out


def generate_pseudo_label_from_logits(
    logits: np.ndarray,
    multilabel: bool = False,
    fg_conf_thresh: float = 0.85,
    bg_conf_thresh: float = 0.90,
) -> dict[str, Any]:
    """Convert raw teacher logits [C, H, W] into confidence-filtered uint32 pseudo-labels.

    Uncertain pixels receive ``confidence_weight = 0.0`` and zeroed foreground bits in
    ``mask_u32`` so noisy pseudo-labels cannot poison student self-training.

    Args:
        logits: Model output logits of shape ``[C, H, W]`` (or ``[1, C, H, W]``).
        multilabel: ``False`` for softmax (v6/v7.0), ``True`` for multi-label sigmoid (v7.5+).
        fg_conf_thresh: Minimum foreground probability required for confident pseudo-labels.
        bg_conf_thresh: Minimum background probability required for confident background pixels.

    Returns:
        Dictionary with keys:
          - ``mask_u32``: ``uint32 [H, W]`` bitmask (bit ``c`` set for confident class ``c``).
          - ``confidence_weight``: ``float32 [H, W]`` (``1.0`` confident, ``0.0`` uncertain).
          - ``mean_fg_confidence``: mean confidence over predicted foreground pixels.
          - ``mean_entropy``: mean per-pixel predictive entropy (nats).
          - ``uncertain_fraction``: fraction of pixels with ``confidence_weight == 0.0``.
          - ``fg_entropy``: mean entropy restricted to predicted foreground pixels.
          - ``fg_pixel_fraction``: fraction of pixels predicted as foreground.
          - ``pred_classes``: ``uint8 [H, W]`` indexed class map for CVAT review / overlays.
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected logits of shape [C, H, W] or [1, C, H, W], got {arr.shape}")

    num_classes, h, w = arr.shape
    if not (1 <= num_classes <= 32):
        raise ValueError(f"num_classes must be in [1, 32] to fit uint32 bitmask, got {num_classes}")
    if not (0.0 < fg_conf_thresh < 1.0):
        raise ValueError(f"fg_conf_thresh must be in (0, 1), got {fg_conf_thresh}")
    if not (0.0 < bg_conf_thresh < 1.0):
        raise ValueError(f"bg_conf_thresh must be in (0, 1), got {bg_conf_thresh}")

    if not multilabel:
        probs = _softmax_hw(arr)
        pred_classes = np.argmax(probs, axis=0).astype(np.uint8)
        max_prob = np.max(probs, axis=0)

        is_bg = pred_classes == 0
        confident = np.where(is_bg, max_prob >= bg_conf_thresh, max_prob >= fg_conf_thresh)
        confidence_weight = confident.astype(np.float32)

        mask_u32 = np.zeros((h, w), dtype=np.uint32)
        if np.any(confident):
            mask_u32[confident] = np.uint32(1) << pred_classes[confident].astype(np.uint32)

        p_safe = np.clip(probs, _EPS, 1.0)
        entropy_map = -np.sum(probs * np.log(p_safe), axis=0, dtype=np.float32)
        mean_entropy = float(np.mean(entropy_map))

        fg_mask = pred_classes > 0
        fg_pixel_fraction = float(np.mean(fg_mask))
        if np.any(fg_mask):
            mean_fg_confidence = float(np.mean(max_prob[fg_mask]))
            fg_entropy = float(np.mean(entropy_map[fg_mask]))
        else:
            mean_fg_confidence = float(np.mean(max_prob))
            fg_entropy = mean_entropy

        uncertain_fraction = float(np.mean(~confident))
    else:
        probs = _sigmoid_hw(arr)
        p_safe = np.clip(probs, _EPS, 1.0 - _EPS)
        bin_entropy = -(p_safe * np.log(p_safe) + (1.0 - p_safe) * np.log(1.0 - p_safe))
        entropy_map = np.mean(bin_entropy, axis=0, dtype=np.float32)
        mean_entropy = float(np.mean(entropy_map))

        mask_u32 = np.zeros((h, w), dtype=np.uint32)
        if num_classes == 1:
            confident = probs[0] >= bg_conf_thresh
            confidence_weight = confident.astype(np.float32)
            mask_u32[confident] = np.uint32(1)
            pred_classes = np.zeros((h, w), dtype=np.uint8)
            mean_fg_confidence = float(np.mean(probs[0]))
            fg_entropy = mean_entropy
            fg_pixel_fraction = 0.0
            uncertain_fraction = float(np.mean(~confident))
        else:
            fg_probs = probs[1:]
            max_fg = np.max(fg_probs, axis=0)
            # In multi-label sigmoid mode (do_bg=False), BG probability is derived from 1 - max(fg_probs)
            # rather than raw probs[0] (fixes U-10 / #12 / #23 where probs[0]=0.30, fg~0.007 looked uncertain).
            bg_prob = 1.0 - max_fg
            fg_pos = fg_probs >= fg_conf_thresh
            fg_low_thresh = 1.0 - fg_conf_thresh
            fg_uncertain = np.any((fg_probs > fg_low_thresh) & (fg_probs < fg_conf_thresh), axis=0)
            has_fg = np.any(fg_pos, axis=0)

            confident_fg = has_fg & (~fg_uncertain)
            confident_bg = (~has_fg) & (~fg_uncertain) & (bg_prob >= bg_conf_thresh)
            confident = confident_fg | confident_bg
            confidence_weight = confident.astype(np.float32)

            if np.any(confident_bg):
                mask_u32[confident_bg] |= np.uint32(1)
            if np.any(confident_fg):
                for cid in range(1, num_classes):
                    active_c = fg_pos[cid - 1] & confident_fg
                    if np.any(active_c):
                        mask_u32[active_c] |= np.uint32(1) << np.uint32(cid)

            pred_classes = _project_multilabel_probs_to_u8(probs, threshold=0.5)
            fg_mask = max_fg >= 0.5
            fg_pixel_fraction = float(np.mean(fg_mask))

            active_fg_vals = fg_probs[fg_probs >= 0.5]
            if active_fg_vals.size > 0:
                mean_fg_confidence = float(np.mean(active_fg_vals))
            elif np.any(fg_mask):
                mean_fg_confidence = float(np.mean(max_fg[fg_mask]))
            else:
                mean_fg_confidence = float(np.mean(bg_prob))

            fg_entropy = float(np.mean(entropy_map[fg_mask])) if np.any(fg_mask) else mean_entropy
            uncertain_fraction = float(np.mean(~confident))

    return {
        "mask_u32": mask_u32,
        "confidence_weight": confidence_weight,
        "mean_fg_confidence": float(mean_fg_confidence),
        "mean_entropy": float(mean_entropy),
        "uncertain_fraction": float(uncertain_fraction),
        "fg_entropy": float(fg_entropy),
        "fg_pixel_fraction": float(fg_pixel_fraction),
        "pred_classes": pred_classes,
    }


def _compute_difficulty_score(stat: Mapping[str, Any]) -> float:
    """Compute scalar active-learning difficulty score (higher = harder scan page)."""
    entropy = float(stat.get("fg_entropy", stat.get("mean_entropy", 0.0)))
    fg_uncertainty = 1.0 - float(stat.get("mean_fg_confidence", 1.0))
    uncertain_frac = float(stat.get("uncertain_fraction", 0.0))
    return 0.45 * entropy + 0.35 * fg_uncertainty + 0.20 * uncertain_frac


def rank_hardest_pages(page_stats: list[dict[str, Any]], top_k: int = 30) -> list[dict[str, Any]]:
    """Rank real scan pages by highest foreground uncertainty/entropy for CVAT manual correction.

    Returns up to ``top_k`` shallow copies sorted from hardest to easiest, annotated with
    ``difficulty_score`` and 1-based ``difficulty_rank``.
    """
    k = max(0, int(top_k))
    if k == 0 or not page_stats:
        return []

    scored: list[tuple[float, float, float, int, dict[str, Any]]] = []
    for idx, stat in enumerate(page_stats):
        score = _compute_difficulty_score(stat)
        mean_ent = float(stat.get("mean_entropy", 0.0))
        uncert = float(stat.get("uncertain_fraction", 0.0))
        scored.append((score, mean_ent, uncert, -idx, stat))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    ranked: list[dict[str, Any]] = []
    for rank_idx, (score, _, _, _, orig) in enumerate(scored[:k], start=1):
        entry = dict(orig)
        entry["difficulty_score"] = round(float(score), 6)
        entry["difficulty_rank"] = rank_idx
        ranked.append(entry)
    return ranked


def extract_candidate_text_boxes(
    pred_classes: np.ndarray,
    *,
    text_class_id: int = 22,
    include_diacritics: bool = True,
    is_bitmask: bool | None = None,
    dilate_x: int = 8,
    dilate_y: int = 2,
    min_area: int = 24,
    max_boxes: int = 250,
) -> list[dict[str, Any]]:
    """Extract lightweight candidate text bounding boxes from predicted Text mask for CVAT (U-20 / #12).

    Accepts either a 2D ``uint32`` multi-label bitmask (reads bit ``text_class_id`` directly so
    overlapping Slur/Tie/Accent/TextDiacritic bits never hide text!) or a 2D ``uint8`` indexed map.
    """
    cls_map = np.asarray(pred_classes)
    if cls_map.ndim != 2:
        raise ValueError(f"pred_classes must be 2D [H, W], got shape {cls_map.shape}")

    use_bitmask = (cls_map.dtype == np.uint32) if is_bitmask is None else bool(is_bitmask)
    if use_bitmask:
        bits = np.uint32(1) << np.uint32(int(text_class_id))
        if include_diacritics and int(text_class_id) == 22:
            bits |= np.uint32(1) << np.uint32(31)  # TextDiacritic
        text_mask = (cls_map.astype(np.uint32, copy=False) & bits) != 0
    else:
        text_mask = cls_map == int(text_class_id)
    if not np.any(text_mask):
        return []

    # Merge nearby glyph fragments into word/syllable boxes via light anisotropic dilation
    if dilate_x > 1 or dilate_y > 1:
        structure = np.ones((max(1, dilate_y * 2 + 1), max(1, dilate_x * 2 + 1)), dtype=bool)
        grouped = ndimage.binary_dilation(text_mask, structure=structure)
    else:
        grouped = text_mask

    labeled, num_features = ndimage.label(grouped)
    if num_features == 0:
        return []

    slices = ndimage.find_objects(labeled)
    boxes: list[dict[str, Any]] = []
    for comp_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        y_slc, x_slc = slc
        sub_text = text_mask[y_slc, x_slc] & (labeled[y_slc, x_slc] == comp_id)
        pixel_count = int(np.count_nonzero(sub_text))
        if pixel_count < min_area:
            continue
        ys, xs = np.nonzero(sub_text)
        x1 = int(x_slc.start + int(xs.min()))
        y1 = int(y_slc.start + int(ys.min()))
        x2 = int(x_slc.start + int(xs.max()) + 1)
        y2 = int(y_slc.start + int(ys.max()) + 1)
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            continue
        boxes.append(
            {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "text": "",
                "label": V7_CLASSES[text_class_id],
                "pixel_count": pixel_count,
                "needs_review": True,
            }
        )

    boxes.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return boxes[:max_boxes]


def _sanitize_page_id(raw_id: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(raw_id)).strip("_-")
    return cleaned or fallback


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image [H, W], got shape {arr.shape}")

    if arr.dtype == np.uint8:
        return arr
    arr_f = arr.astype(np.float32, copy=False)
    if arr_f.size > 0 and float(arr_f.max()) <= 1.5:
        arr_f = arr_f * 255.0
    return np.clip(np.round(arr_f), 0, 255).astype(np.uint8)


def _resolve_indexed_mask(page: Mapping[str, Any], shape: tuple[int, int]) -> np.ndarray:
    if page.get("pred_classes") is not None:
        mask = np.asarray(page["pred_classes"], dtype=np.uint8)
    elif page.get("mask_u32") is not None:
        mask = _project_u32_to_v7_u8(np.asarray(page["mask_u32"], dtype=np.uint32))
    elif page.get("mask") is not None:
        mask = np.asarray(page["mask"], dtype=np.uint8)
    else:
        mask = np.zeros(shape, dtype=np.uint8)

    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match image shape {shape}")
    return np.clip(mask, 0, len(V7_CLASSES) - 1).astype(np.uint8)


def export_cvat_package(pages: list[dict[str, Any]], out_dir: Path | str) -> Path:
    """Export CVAT-ready images, indexed class PNG masks, and annotations.json.

    Directory layout written under ``out_dir``:
      - ``images/<page_id>.png`` — grayscale scan page image (uint8)
      - ``masks/<page_id>.png``  — indexed class ID mask (uint8, values ``0..31`` matching ``V7_CLASSES``)
      - ``annotations.json``     — ``V7_CLASSES`` legend, per-page difficulty scores, and ``text_boxes``

    Args:
        pages: Sequence of page dicts containing ``image`` and ``pred_classes`` / ``mask_u32`` / ``mask``
            plus optional difficulty stats and ``text_boxes``.
        out_dir: Destination directory for the CVAT package.

    Returns:
        Path to ``out_dir``.
    """
    dst = Path(out_dir)
    images_dir = dst / "images"
    masks_dir = dst / "masks"
    masks_u32_dir = dst / "masks_u32"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    class_legend = [
        {
            "id": idx,
            "name": name,
            "rgb": list(CLASS_PALETTE[idx]) if idx < len(CLASS_PALETTE) else [128, 128, 128],
        }
        for idx, name in enumerate(V7_CLASSES)
    ]

    used_ids: set[str] = set()
    page_entries: list[dict[str, Any]] = []

    for idx, page in enumerate(pages):
        raw_id = str(page.get("page_id") or page.get("key") or f"page_{idx + 1:04d}")
        page_id = _sanitize_page_id(raw_id, fallback=f"page_{idx + 1:04d}")
        if page_id in used_ids:
            page_id = f"{page_id}_{idx + 1:04d}"
        used_ids.add(page_id)

        img_u8 = _to_uint8_gray(page["image"])
        h, w = img_u8.shape
        mask_u8 = _resolve_indexed_mask(page, (h, w))

        img_rel = f"images/{page_id}.png"
        mask_rel = f"masks/{page_id}.png"
        Image.fromarray(img_u8, mode="L").save(dst / img_rel, format="PNG")
        Image.fromarray(mask_u8, mode="L").save(dst / mask_rel, format="PNG")

        # Lossless multi-label uint32 export alongside indexed CVAT PNG preview (U-20 / #12)
        mask_u32_rel: str | None = None
        if page.get("mask_u32") is not None:
            masks_u32_dir.mkdir(parents=True, exist_ok=True)
            mask_u32_arr = np.asarray(page["mask_u32"], dtype=np.uint32)
            mask_u32_rel = f"masks_u32/{page_id}.u32.zlib"
            (dst / mask_u32_rel).write_bytes(compress_u32_mask(mask_u32_arr))

        if "text_boxes" in page and page["text_boxes"] is not None:
            raw_boxes = list(page["text_boxes"])
            text_boxes: list[dict[str, Any]] = []
            for tb in raw_boxes:
                if isinstance(tb, Mapping):
                    text_boxes.append(dict(tb))
                elif isinstance(tb, (list, tuple)) and len(tb) >= 4:
                    text_boxes.append(
                        {
                            "bbox": [float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])],
                            "text": "",
                            "label": "Text",
                            "needs_review": True,
                        }
                    )
        else:
            box_src = (
                np.asarray(page["mask_u32"], dtype=np.uint32)
                if page.get("mask_u32") is not None
                else mask_u8
            )
            text_boxes = extract_candidate_text_boxes(box_src)

        diff_score = (
            float(page["difficulty_score"])
            if "difficulty_score" in page
            else round(_compute_difficulty_score(page), 6)
        )

        page_entry: dict[str, Any] = {
            "page_id": page_id,
            "rank": int(page.get("difficulty_rank", idx + 1)),
            "image": img_rel,
            "mask": mask_rel,
            "width": int(w),
            "height": int(h),
            "source": str(page.get("source", page.get("source_file", ""))),
            "page_index": int(page.get("page_index", idx)),
            "difficulty_score": round(diff_score, 6),
            "mean_fg_confidence": round(float(page.get("mean_fg_confidence", 0.0)), 6),
            "mean_entropy": round(float(page.get("mean_entropy", 0.0)), 6),
            "fg_entropy": round(float(page.get("fg_entropy", page.get("mean_entropy", 0.0))), 6),
            "uncertain_fraction": round(float(page.get("uncertain_fraction", 0.0)), 6),
            "text_boxes": text_boxes,
        }
        if mask_u32_rel is not None:
            page_entry["mask_u32"] = mask_u32_rel
        page_entries.append(page_entry)

    annotations = {
        "format": "dieza-cvat-v1",
        "num_pages": len(page_entries),
        "num_classes": len(V7_CLASSES),
        "class_legend": class_legend,
        "classes": {str(idx): name for idx, name in enumerate(V7_CLASSES)},
        "pages": page_entries,
    }

    (dst / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return dst


def _tiled_permuted_indices(pool_size: int, count: int, rng: np.random.Generator) -> list[int]:
    """Deterministically sample ``count`` indices from ``[0, pool_size)`` with uniform coverage."""
    if count <= 0:
        return []
    out: list[int] = []
    while len(out) < count:
        perm = rng.permutation(pool_size).tolist()
        out.extend(perm)
    return out[:count]


class MixedSyntheticRealDataset(Dataset):
    """Deterministic epoch-balanced mixture of synthetic PDMX and real pseudo-labeled/CVAT scans.

    Mixes ``synthetic_ratio`` (default ``0.70``) synthetic samples and ``1 - synthetic_ratio``
    (default ``0.30``) real samples per epoch while preserving the exact sample dict schema
    expected by ``choral_collate_fn``.
    """

    def __init__(
        self,
        synthetic_ds: Dataset | Sequence[Mapping[str, Any]],
        real_ds: Dataset | Sequence[Mapping[str, Any]],
        synthetic_ratio: float = 0.70,
        epoch_length: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        ratio = float(synthetic_ratio)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"synthetic_ratio must be in [0.0, 1.0], got {synthetic_ratio}")

        synth_len = len(synthetic_ds)  # type: ignore[arg-type]
        real_len = len(real_ds)  # type: ignore[arg-type]

        if ratio > 0.0 and synth_len == 0:
            raise ValueError("synthetic_ds cannot be empty when synthetic_ratio > 0")
        if ratio < 1.0 and real_len == 0:
            raise ValueError("real_ds cannot be empty when synthetic_ratio < 1")

        self.synthetic_ds = synthetic_ds
        self.real_ds = real_ds
        self.synthetic_ratio = ratio
        self.real_ratio = 1.0 - ratio
        self.seed = int(seed)

        if epoch_length is None:
            if ratio == 1.0:
                self.epoch_length = synth_len
            elif ratio == 0.0:
                self.epoch_length = real_len
            else:
                self.epoch_length = synth_len + real_len
        else:
            if int(epoch_length) <= 0:
                raise ValueError(f"epoch_length must be positive, got {epoch_length}")
            self.epoch_length = int(epoch_length)

        self.epoch = 0
        self._schedule: list[tuple[Literal["synthetic", "real"], int]] = []
        self.num_synthetic = 0
        self.num_real = 0
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Rebuild the deterministic synthetic/real index schedule for ``epoch``."""
        self.epoch = int(epoch)
        n_total = self.epoch_length
        n_synth = round(n_total * self.synthetic_ratio)
        n_real = n_total - n_synth

        rng = np.random.default_rng(self.seed + self.epoch * 7_919)
        synth_indices = _tiled_permuted_indices(len(self.synthetic_ds), n_synth, rng)  # type: ignore[arg-type]
        real_indices = _tiled_permuted_indices(len(self.real_ds), n_real, rng)  # type: ignore[arg-type]

        entries: list[tuple[Literal["synthetic", "real"], int]] = [
            ("synthetic", idx) for idx in synth_indices
        ] + [
            ("real", idx) for idx in real_indices
        ]
        order = rng.permutation(len(entries)).tolist()
        self._schedule = [entries[i] for i in order]
        self.num_synthetic = n_synth
        self.num_real = n_real

    def source_at(self, idx: int) -> Literal["synthetic", "real"]:
        """Return whether schedule slot ``idx`` draws from 'synthetic' or 'real'."""
        return self._schedule[idx][0]

    def __len__(self) -> int:
        return len(self._schedule)

    @staticmethod
    def _normalize_item(raw: Mapping[str, Any]) -> dict[str, Any]:
        """Ensure exact sample dict format required by choral_collate_fn."""
        image = torch.as_tensor(raw["image"], dtype=torch.float32)
        mask = raw["mask"]
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask)

        h, w = int(image.shape[-2]), int(image.shape[-1])

        overlap_w = raw.get("overlap_weight")
        if overlap_w is None:
            overlap_t = torch.ones((h, w), dtype=torch.float32)
        else:
            overlap_t = torch.as_tensor(overlap_w, dtype=torch.float32).clone()

        # Keep confidence_weight SEPARATE from overlap_weight so DiezaMultiTaskLoss pools them
        # independently before multiplying (fixes U-09 / U-20 / #8 Deep Supervision poisoning).
        conf_w = raw.get("confidence_weight")
        conf_t = (
            torch.as_tensor(conf_w, dtype=torch.float32).clone()
            if conf_w is not None
            else torch.ones((h, w), dtype=torch.float32)
        )

        geom = raw.get("geom")
        geom_t = (
            torch.as_tensor(geom, dtype=torch.float32)
            if geom is not None
            else torch.zeros((len(GEOM_CHANNELS), h, w), dtype=torch.float32)
        )

        geom_mask = raw.get("geom_mask")
        geom_mask_t = (
            torch.as_tensor(geom_mask, dtype=torch.float32)
            if geom_mask is not None
            else torch.zeros((2, h, w), dtype=torch.float32)
        )
        has_geom_gt = bool(raw.get("has_geom_gt", geom is not None))

        text_boxes = raw.get("text_boxes")
        if text_boxes is None:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
        else:
            boxes_t = torch.as_tensor(text_boxes, dtype=torch.float32).reshape(-1, 4)

        text_strings = list(raw.get("text_strings", []))

        return {
            "image": image,
            "mask": mask,
            "overlap_weight": overlap_t,
            "confidence_weight": conf_t,
            "geom": geom_t,
            "geom_mask": geom_mask_t,
            "has_geom_gt": has_geom_gt,
            "text_boxes": boxes_t,
            "text_strings": text_strings,
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        source, inner_idx = self._schedule[idx]
        raw = self.synthetic_ds[inner_idx] if source == "synthetic" else self.real_ds[inner_idx]
        return self._normalize_item(raw)


__all__ = [
    "V7_PRIORITY_ORDER",
    "MixedSyntheticRealDataset",
    "export_cvat_package",
    "extract_candidate_text_boxes",
    "generate_pseudo_label_from_logits",
    "rank_hardest_pages",
]
