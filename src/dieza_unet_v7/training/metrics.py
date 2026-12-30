"""Evaluation metrics for dieza-unet-v7+: per-class IoU, mIoU_rare, CER/WER, composite score."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dieza_unet_v7.constants import RARE_TRACKED_CLASSES, TARGET_INTERLINE, V6_CLASSES, V7_CLASSES


def _resolve_class_names(num_classes: int, class_names: Sequence[str] | None = None) -> tuple[str, ...]:
    if class_names is not None:
        if len(class_names) != num_classes:
            raise ValueError(f"Expected {num_classes} class_names, got {len(class_names)}")
        return tuple(class_names)
    if num_classes == len(V6_CLASSES):
        return V6_CLASSES
    if num_classes == len(V7_CLASSES):
        return V7_CLASSES
    if num_classes < len(V7_CLASSES):
        return V7_CLASSES[:num_classes]
    return tuple(f"class_{i}" for i in range(num_classes))


def _to_binary_masks(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    multilabel: bool,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert preds and targets to boolean [B, C, H, W] tensors for intersection/union."""
    preds_t = torch.as_tensor(preds)
    targets_t = torch.as_tensor(targets, device=preds_t.device)

    if multilabel:
        if preds_t.ndim != 4 or preds_t.shape[1] != num_classes:
            raise ValueError(
                f"Expected multilabel preds [B, {num_classes}, H, W], got {tuple(preds_t.shape)}"
            )
        if preds_t.dtype == torch.bool:
            pred_bin = preds_t
        else:
            p_float = preds_t.float()
            # Auto-apply sigmoid if raw logits outside [0, 1] are provided
            if p_float.numel() > 0 and (p_float.min().item() < 0.0 or p_float.max().item() > 1.0):
                p_float = torch.sigmoid(p_float)
            pred_bin = p_float >= threshold

        if targets_t.ndim == 3:
            target_bin = (
                F.one_hot(targets_t.long(), num_classes=num_classes).permute(0, 3, 1, 2).bool()
            )
        elif targets_t.ndim == 4 and targets_t.shape[1] == num_classes:
            target_bin = targets_t.bool() if targets_t.dtype == torch.bool else (targets_t.float() >= 0.5)
        else:
            raise ValueError(
                f"Expected multilabel targets [B, {num_classes}, H, W] or [B, H, W], got {tuple(targets_t.shape)}"
            )
        return pred_bin, target_bin

    # Single-label softmax mode
    if preds_t.ndim == 4:
        pred_idx = preds_t.argmax(dim=1)
    elif preds_t.ndim == 3:
        pred_idx = preds_t.long()
    else:
        raise ValueError(f"Expected preds [B, C, H, W] or [B, H, W], got {tuple(preds_t.shape)}")

    if targets_t.ndim == 4:
        target_idx = targets_t.argmax(dim=1)
    elif targets_t.ndim == 3:
        target_idx = targets_t.long()
    else:
        raise ValueError(f"Expected targets [B, H, W] or [B, C, H, W], got {tuple(targets_t.shape)}")

    pred_bin = F.one_hot(pred_idx.clamp(0, num_classes - 1), num_classes=num_classes).permute(0, 3, 1, 2).bool()
    target_bin = (
        F.one_hot(target_idx.clamp(0, num_classes - 1), num_classes=num_classes).permute(0, 3, 1, 2).bool()
    )
    return pred_bin, target_bin


class IoUAccumulator:
    """Streaming per-class intersection/union accumulator across an entire validation epoch."""

    def __init__(
        self,
        num_classes: int,
        multilabel: bool = False,
        threshold: float = 0.5,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.multilabel = bool(multilabel)
        self.threshold = float(threshold)
        self.class_names = _resolve_class_names(self.num_classes, class_names)
        self.intersection = torch.zeros(self.num_classes, dtype=torch.float64)
        self.union = torch.zeros(self.num_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        pred_bin, target_bin = _to_binary_masks(
            preds, targets, self.num_classes, self.multilabel, self.threshold
        )
        inter = (pred_bin & target_bin).sum(dim=(0, 2, 3)).cpu().to(torch.float64)
        union = (pred_bin | target_bin).sum(dim=(0, 2, 3)).cpu().to(torch.float64)
        self.intersection += inter
        self.union += union

    def compute(self) -> dict[str, float]:
        ious: dict[str, float] = {}
        for idx, name in enumerate(self.class_names):
            u = self.union[idx].item()
            if u > 0.0:
                ious[name] = float(self.intersection[idx].item() / u)
        return ious


@torch.no_grad()
def compute_class_iou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    multilabel: bool = False,
    threshold: float = 0.5,
    class_names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute per-class IoU for all classes present (union > 0) in preds or targets.

    Args:
        preds: Single-label [B, C, H, W] logits or [B, H, W] indices; or multi-label [B, C, H, W] probs/logits/bool.
        targets: Single-label [B, H, W] indices or [B, C, H, W] one-hot; or multi-label [B, C, H, W] binary mask.
        num_classes: Number of classes (24 for v7.0, 32 for v7.5+).
        multilabel: Whether to evaluate independent per-channel binary predictions.
        threshold: Probability threshold for multi-label predictions.
        class_names: Optional explicit class name sequence of length num_classes.

    Returns:
        Mapping from class name to IoU in [0.0, 1.0] for each class with union > 0.
    """
    acc = IoUAccumulator(
        num_classes=num_classes,
        multilabel=multilabel,
        threshold=threshold,
        class_names=class_names,
    )
    acc.update(preds, targets)
    return acc.compute()


def compute_rare_miou(class_ious: Mapping[str, float]) -> float:
    """Average IoU strictly over RARE_TRACKED_CLASSES present in class_ious.

    NEVER includes 'BG' (background), even if present in class_ious.
    Returns 0.0 if no tracked rare class has a finite IoU value.
    """
    values: list[float] = []
    for cls_name in RARE_TRACKED_CLASSES:
        if cls_name == "BG":
            continue
        if cls_name in class_ious:
            val = float(class_ious[cls_name])
            if not math.isnan(val) and not math.isinf(val):
                values.append(val)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance between two sequences (strings or word lists)."""
    if a == b:
        return 0
    len_a, len_b = len(a), len(b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    # Keep DP row size O(min(len_a, len_b))
    if len_a < len_b:
        a, b = b, a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        ai = a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[len_b]


def compute_cer_wer(
    pred_strings: Sequence[str],
    target_strings: Sequence[str],
) -> dict[str, float]:
    """Compute corpus-level Character Error Rate (CER) and Word Error Rate (WER)."""
    if len(pred_strings) != len(target_strings):
        raise ValueError(
            f"pred_strings ({len(pred_strings)}) and target_strings ({len(target_strings)}) must have equal length"
        )
    if len(target_strings) == 0:
        return {"cer": 0.0, "wer": 0.0}

    char_edits = 0
    total_chars = 0
    word_edits = 0
    total_words = 0

    for pred, target in zip(pred_strings, target_strings):
        char_edits += edit_distance(pred, target)
        total_chars += len(target)

        pred_words = pred.split()
        target_words = target.split()
        word_edits += edit_distance(pred_words, target_words)
        total_words += len(target_words)

    if total_chars == 0:
        cer = 0.0 if char_edits == 0 else 1.0
    else:
        cer = char_edits / total_chars

    if total_words == 0:
        wer = 0.0 if word_edits == 0 else 1.0
    else:
        wer = word_edits / total_words

    return {"cer": float(cer), "wer": float(wer)}


def composite_checkpoint_score(miou_rare: float, cer_text: float | None = None) -> float:
    """Checkpoint selection metric per docs/DIEZA_UNET_V7_PLAN.md.

    When text head is active (cer_text is not None):
        0.6 * miou_rare + 0.4 * (1.0 - cer_text)
    Otherwise:
        miou_rare
    """
    if cer_text is None:
        return float(miou_rare)
    return float(0.6 * float(miou_rare) + 0.4 * (1.0 - float(cer_text)))


def _extract_peaks_2d(hm: torch.Tensor, thresh: float = 0.3) -> list[tuple[int, int, float]]:
    """Extract 3x3 local-maxima peaks above ``thresh`` from a 2D heatmap ``[H, W]``."""
    h4 = hm.unsqueeze(0).unsqueeze(0)
    pooled = F.max_pool2d(h4, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
    is_peak = (hm == pooled) & (hm >= thresh)
    ys, xs = torch.nonzero(is_peak, as_tuple=True)
    if ys.numel() == 0:
        return []
    scores = hm[ys, xs]
    order = torch.argsort(scores, descending=True)
    return [
        (int(xs[i].item()), int(ys[i].item()), float(scores[i].item()))
        for i in order.tolist()
    ]


def _greedy_match_points(
    pred_pts: Sequence[tuple[float, float]],
    gt_pts: Sequence[tuple[float, float]],
    max_dist: float,
) -> tuple[int, int, int]:
    """Greedy bipartite point matching within ``max_dist`` pixels -> (tp, fp, fn)."""
    used_gt: set[int] = set()
    tp = 0
    for px, py in pred_pts:
        best_j = -1
        best_d = max_dist + 1e-6
        for j, (gx, gy) in enumerate(gt_pts):
            if j in used_gt:
                continue
            d = math.hypot(px - gx, py - gy)
            if d <= max_dist and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_gt.add(best_j)
            tp += 1
    fp = len(pred_pts) - tp
    fn = len(gt_pts) - tp
    return tp, fp, fn


@torch.no_grad()
def evaluate_geometry_predictions(
    geom_logits: torch.Tensor,
    geom_targets: torch.Tensor,
    geom_mask: torch.Tensor | None = None,
    has_geom_gt: torch.Tensor | None = None,
    *,
    peak_thresh: float = 0.3,
    match_dist_px: float = 6.0,
    interline: float = TARGET_INTERLINE,
) -> dict[str, float]:
    """Evaluate Head 2 (8-ch) predictions: endpoint F1, pair-target F1, offset MAE (px), stem IoU (U-25)."""
    logits_f32 = geom_logits.detach().float().cpu()
    targets_f32 = geom_targets.detach().float().cpu()
    if has_geom_gt is not None:
        valid = has_geom_gt.detach().cpu().bool().reshape(-1)
        if not bool(valid.any().item()):
            return {}
        logits_f32 = logits_f32[valid]
        targets_f32 = targets_f32[valid]
        if geom_mask is not None:
            geom_mask = geom_mask.detach().cpu()[valid]
    elif geom_mask is not None:
        geom_mask = geom_mask.detach().cpu()

    b = logits_f32.shape[0]
    ep_tp = ep_fp = ep_fn = 0
    pair_tp = pair_fp = pair_fn = 0

    hm_probs = torch.sigmoid(logits_f32[:, 0:2])
    for bi in range(b):
        for ch_idx, off_slice in ((0, slice(2, 4)), (1, slice(4, 6))):
            pred_peaks = _extract_peaks_2d(hm_probs[bi, ch_idx], thresh=peak_thresh)
            gt_peaks = _extract_peaks_2d(targets_f32[bi, ch_idx], thresh=0.999)

            tp, fp, fn = _greedy_match_points(
                [(x, y) for x, y, _ in pred_peaks],
                [(x, y) for x, y, _ in gt_peaks],
                max_dist=match_dist_px,
            )
            ep_tp += tp
            ep_fp += fp
            ep_fn += fn

            # Pair-of-endpoints evaluation: both endpoint AND predicted target notehead match within match_dist_px
            pred_pairs: list[tuple[float, float, float, float]] = []
            for px, py, _ in pred_peaks:
                dx = float(logits_f32[bi, off_slice.start, py, px].item()) * interline
                dy = float(logits_f32[bi, off_slice.start + 1, py, px].item()) * interline
                pred_pairs.append((px, py, px + dx, py + dy))

            gt_pairs: list[tuple[float, float, float, float]] = []
            for gx, gy, _ in gt_peaks:
                if geom_mask is not None:
                    m_val = (
                        float(geom_mask[bi, ch_idx, gy, gx].item())
                        if geom_mask.ndim == 4 and geom_mask.shape[1] == 2
                        else float(geom_mask[bi, gy, gx].item() if geom_mask.ndim == 3 else geom_mask[bi, 0, gy, gx].item())
                    )
                    if m_val < 0.5:
                        continue
                gdx = float(targets_f32[bi, off_slice.start, gy, gx].item()) * interline
                gdy = float(targets_f32[bi, off_slice.start + 1, gy, gx].item()) * interline
                gt_pairs.append((gx, gy, gx + gdx, gy + gdy))

            used_gt: set[int] = set()
            p_tp = 0
            for px, py, ptx, pty in pred_pairs:
                best_j = -1
                best_d = match_dist_px + 1e-6
                for j, (gx, gy, gtx, gty) in enumerate(gt_pairs):
                    if j in used_gt:
                        continue
                    d_ep = math.hypot(px - gx, py - gy)
                    d_tgt = math.hypot(ptx - gtx, pty - gty)
                    d_max = max(d_ep, d_tgt)
                    if d_max <= match_dist_px and d_max < best_d:
                        best_d = d_max
                        best_j = j
                if best_j >= 0:
                    used_gt.add(best_j)
                    p_tp += 1
            pair_tp += p_tp
            pair_fp += max(0, len(pred_pairs) - p_tp)
            pair_fn += max(0, len(gt_pairs) - p_tp)

    # Offset MAE in pixels over masked pixels
    if geom_mask is None:
        start_m = (targets_f32[:, 0:1] > 0.5).float()
        end_m = (targets_f32[:, 1:2] > 0.5).float()
    elif geom_mask.ndim == 4 and geom_mask.shape[1] == 2:
        start_m = geom_mask[:, 0:1].float()
        end_m = geom_mask[:, 1:2].float()
    else:
        m = geom_mask.unsqueeze(1).float() if geom_mask.ndim == 3 else geom_mask.float()
        start_m = m
        end_m = m

    err_start = (logits_f32[:, 2:4] - targets_f32[:, 2:4]).abs() * start_m.expand_as(logits_f32[:, 2:4])
    err_end = (logits_f32[:, 4:6] - targets_f32[:, 4:6]).abs() * end_m.expand_as(logits_f32[:, 4:6])
    mask_sum = float((start_m.expand_as(logits_f32[:, 2:4]).sum() + end_m.expand_as(logits_f32[:, 4:6]).sum()).item())
    offset_mae_px = (
        float((err_start.sum() + err_end.sum()).item()) / mask_sum * float(interline)
        if mask_sum > 0.0
        else 0.0
    )

    # Stem up/down IoU
    stem_pred = torch.sigmoid(logits_f32[:, 6:8]) >= 0.5
    stem_gt = targets_f32[:, 6:8] >= 0.5
    stem_ious: list[float] = []
    per_stem: dict[str, float] = {}
    for idx, name in ((0, "geom_stem_up_iou"), (1, "geom_stem_down_iou")):
        inter = float((stem_pred[:, idx] & stem_gt[:, idx]).sum().item())
        union = float((stem_pred[:, idx] | stem_gt[:, idx]).sum().item())
        if union > 0.0:
            iou_v = inter / union
            per_stem[name] = iou_v
            stem_ious.append(iou_v)

    def _f1(tp_v: int, fp_v: int, fn_v: int) -> float:
        denom = 2 * tp_v + fp_v + fn_v
        return float(2 * tp_v / denom) if denom > 0 else 1.0

    return {
        "geom_endpoint_f1": _f1(ep_tp, ep_fp, ep_fn),
        "geom_pair_f1": _f1(pair_tp, pair_fp, pair_fn),
        "geom_offset_mae_px": float(offset_mae_px),
        "geom_stem_miou": float(sum(stem_ious) / len(stem_ious)) if stem_ious else 0.0,
        **per_stem,
    }


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def evaluate_predicted_box_ocr(
    pred_boxes: Sequence[Sequence[float]],
    pred_texts: Sequence[str],
    gt_boxes: Sequence[Sequence[float]],
    gt_texts: Sequence[str],
    *,
    iou_thresh: float = 0.4,
) -> dict[str, float]:
    """Evaluate full-page predicted-box OCR (separate from oracle-box CER, U-25).

    Matches predicted text boxes to GT boxes by IoU >= ``iou_thresh``; unmatched GT boxes count
    as empty predictions (full deletions) and unmatched predicted boxes count as insertions.
    """
    used_pred: set[int] = set()
    aligned_preds: list[str] = []
    aligned_gts: list[str] = []
    matched = 0

    for g_box, g_text in zip(gt_boxes, gt_texts):
        best_i = -1
        best_iou = iou_thresh - 1e-9
        for i, p_box in enumerate(pred_boxes):
            if i in used_pred:
                continue
            iou = _box_iou(p_box, g_box)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_i = i
        if best_i >= 0:
            used_pred.add(best_i)
            matched += 1
            aligned_preds.append(str(pred_texts[best_i]))
            aligned_gts.append(str(g_text))
        else:
            aligned_preds.append("")
            aligned_gts.append(str(g_text))

    # Count false-positive predicted boxes as insertions against empty GT strings
    for i, p_text in enumerate(pred_texts):
        if i not in used_pred and str(p_text).strip():
            aligned_preds.append(str(p_text))
            aligned_gts.append("")

    ocr = compute_cer_wer(aligned_preds, aligned_gts)
    recall = float(matched / len(gt_boxes)) if gt_boxes else 1.0
    precision = float(matched / len(pred_boxes)) if pred_boxes else (1.0 if not gt_boxes else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        "pred_box_cer": ocr["cer"],
        "pred_box_wer": ocr["wer"],
        "box_precision": precision,
        "box_recall": recall,
        "box_f1": f1,
    }


def measure_system_tile_coverage(
    system_heights_px: Sequence[float],
    tile_sizes: Sequence[int] = (768, 1024),
) -> dict[str, Any]:
    """Measure what fraction of choral system heights fit inside each candidate tile size (U-25)."""
    arr = np.asarray([float(v) for v in system_heights_px if float(v) > 0.0], dtype=np.float64)
    if arr.size == 0:
        return {
            "num_systems": 0,
            "p50_height_px": 0.0,
            "p90_height_px": 0.0,
            "p95_height_px": 0.0,
            "fit_fraction": {str(int(ts)): 1.0 for ts in tile_sizes},
        }
    return {
        "num_systems": int(arr.size),
        "p50_height_px": round(float(np.percentile(arr, 50)), 2),
        "p90_height_px": round(float(np.percentile(arr, 90)), 2),
        "p95_height_px": round(float(np.percentile(arr, 95)), 2),
        "max_height_px": round(float(arr.max()), 2),
        "fit_fraction": {
            str(int(ts)): round(float(np.mean(arr <= float(ts))), 4) for ts in tile_sizes
        },
    }
