"""Evaluation metrics for dieza-unet-v7+: per-class IoU, raw TP/FP/FN, V6-fold anchors, overlap F1, geometry, CER/WER."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dieza_unet_v7.constants import (
    RARE_TRACKED_CLASSES,
    TARGET_INTERLINE,
    V6_CLASSES,
    V6_CORE_RARE_CLASSES,
    V6_PRIORITY_ORDER,
    V7_CLASSES,
    V7_EXTRA_CLASSES,
    V7_TO_V6_FOLD,
)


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


def project_multilabel_to_v6_indices(bin_mask: torch.Tensor) -> torch.Tensor:
    """Project boolean ``[B, C, H, W]`` (``C >= 24``) masks to single-label ``[B, H, W]`` V6 indices (0..23).

    Mirrors ``dieza_unet_v7.data.masks.project_u32_to_v6_u8`` bit-for-bit: folds v7-only classes
    24..30 via ``V7_TO_V6_FOLD`` onto their V6 parent before applying ``V6_PRIORITY_ORDER``.
    """
    if bin_mask.ndim != 4 or bin_mask.shape[1] < len(V6_CLASSES):
        raise ValueError(
            f"Expected [B, C>=24, H, W] binary mask for V6 projection, got {tuple(bin_mask.shape)}"
        )
    folded = bin_mask[:, : len(V6_CLASSES)].bool().clone()
    num_c = int(bin_mask.shape[1])
    for src, dst in V7_TO_V6_FOLD.items():
        if src < num_c:
            folded[:, dst] |= bin_mask[:, src].bool()

    b, _, h, w = folded.shape
    out = torch.zeros((b, h, w), dtype=torch.long, device=folded.device)
    for cid in V6_PRIORITY_ORDER:
        out = torch.where(folded[:, cid], torch.full_like(out, cid), out)
    return out


def compute_metrics_from_raw_counts(
    raw_counts: Mapping[str, Mapping[str, int | float]],
) -> dict[str, dict[str, float]]:
    """Recompute per-class IoU, Precision, Recall, and F1 from raw ``{cls: {tp, fp, fn}}`` counts."""
    metrics: dict[str, dict[str, float]] = {}
    for cls_name, counts in raw_counts.items():
        tp = float(counts.get("tp", 0))
        fp = float(counts.get("fp", 0))
        fn = float(counts.get("fn", 0))
        union = tp + fp + fn
        if union <= 0.0:
            continue
        iou = tp / union
        precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0.0 else 0.0
        metrics[cls_name] = {
            "iou": float(iou),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    return metrics


def _mean_present_class_iou(
    class_ious: Mapping[str, float],
    target_classes: Sequence[str],
    *,
    empty_value: float | None = 0.0,
) -> float | None:
    values: list[float] = []
    for cls_name in target_classes:
        if cls_name == "BG":
            continue
        if cls_name in class_ious:
            val = float(class_ious[cls_name])
            if not math.isnan(val) and not math.isinf(val):
                values.append(val)
    if not values:
        return empty_value
    return float(sum(values) / len(values))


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
    """Streaming per-class TP/FP/FN, IoU, V6-fold anchor, and overlap-zone accumulator."""

    def __init__(
        self,
        num_classes: int,
        multilabel: bool = False,
        threshold: float = 0.5,
        class_names: Sequence[str] | None = None,
        *,
        track_v6_fold: bool = True,
        track_overlap: bool | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.multilabel = bool(multilabel)
        self.threshold = float(threshold)
        self.class_names = _resolve_class_names(self.num_classes, class_names)
        self.tp = torch.zeros(self.num_classes, dtype=torch.int64)
        self.fp = torch.zeros(self.num_classes, dtype=torch.int64)
        self.fn = torch.zeros(self.num_classes, dtype=torch.int64)
        self.intersection = torch.zeros(self.num_classes, dtype=torch.float64)
        self.union = torch.zeros(self.num_classes, dtype=torch.float64)

        self.track_v6_fold = bool(
            track_v6_fold
            and self.num_classes >= len(V6_CLASSES)
            and self.class_names[: len(V6_CLASSES)] == V6_CLASSES
        )
        self._v6_direct_alias = self.track_v6_fold and self.num_classes == len(V6_CLASSES) and not self.multilabel
        if self.track_v6_fold and not self._v6_direct_alias:
            self.v6_tp = torch.zeros(len(V6_CLASSES), dtype=torch.int64)
            self.v6_fp = torch.zeros(len(V6_CLASSES), dtype=torch.int64)
            self.v6_fn = torch.zeros(len(V6_CLASSES), dtype=torch.int64)
        else:
            self.v6_tp = None
            self.v6_fp = None
            self.v6_fn = None

        self.track_overlap = bool(self.multilabel if track_overlap is None else track_overlap) and self.num_classes > 1
        self.overlap_tp = 0
        self.overlap_fp = 0
        self.overlap_fn = 0
        self.overlap_pixels = 0

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        pred_bin, target_bin = _to_binary_masks(
            preds, targets, self.num_classes, self.multilabel, self.threshold
        )
        tp = (pred_bin & target_bin).sum(dim=(0, 2, 3)).cpu().to(torch.int64)
        fp = (pred_bin & ~target_bin).sum(dim=(0, 2, 3)).cpu().to(torch.int64)
        fn = (~pred_bin & target_bin).sum(dim=(0, 2, 3)).cpu().to(torch.int64)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.intersection += tp.to(torch.float64)
        self.union += (tp + fp + fn).to(torch.float64)

        if self.track_v6_fold and not self._v6_direct_alias:
            assert self.v6_tp is not None and self.v6_fp is not None and self.v6_fn is not None
            pred_v6_idx = project_multilabel_to_v6_indices(pred_bin)
            target_v6_idx = project_multilabel_to_v6_indices(target_bin)
            pred_v6 = F.one_hot(pred_v6_idx, num_classes=len(V6_CLASSES)).permute(0, 3, 1, 2).bool()
            target_v6 = F.one_hot(target_v6_idx, num_classes=len(V6_CLASSES)).permute(0, 3, 1, 2).bool()
            self.v6_tp += (pred_v6 & target_v6).sum(dim=(0, 2, 3)).cpu().to(torch.int64)
            self.v6_fp += (pred_v6 & ~target_v6).sum(dim=(0, 2, 3)).cpu().to(torch.int64)
            self.v6_fn += (~pred_v6 & target_v6).sum(dim=(0, 2, 3)).cpu().to(torch.int64)

        if self.track_overlap:
            # Foreground channels 1..C-1 on pixels where GT has >= 2 overlapping symbols
            fg_pred = pred_bin[:, 1:]
            fg_tgt = target_bin[:, 1:]
            ov_mask = fg_tgt.sum(dim=1) >= 2  # [B, H, W]
            ov_px = int(ov_mask.sum().item())
            if ov_px > 0:
                self.overlap_pixels += ov_px
                m = ov_mask.unsqueeze(1)
                self.overlap_tp += int((fg_pred & fg_tgt & m).sum().item())
                self.overlap_fp += int((fg_pred & ~fg_tgt & m).sum().item())
                self.overlap_fn += int((~fg_pred & fg_tgt & m).sum().item())

    def compute(self) -> dict[str, float]:
        ious: dict[str, float] = {}
        for idx, name in enumerate(self.class_names):
            u = self.union[idx].item()
            if u > 0.0:
                ious[name] = float(self.intersection[idx].item() / u)
        return ious

    def compute_raw_counts(self) -> dict[str, dict[str, int]]:
        return {
            name: {
                "tp": int(self.tp[idx].item()),
                "fp": int(self.fp[idx].item()),
                "fn": int(self.fn[idx].item()),
            }
            for idx, name in enumerate(self.class_names)
        }

    def compute_per_class_metrics(self) -> dict[str, dict[str, float]]:
        return compute_metrics_from_raw_counts(self.compute_raw_counts())

    def compute_v6_fold_raw_counts(self) -> dict[str, dict[str, int]] | None:
        if not self.track_v6_fold:
            return None
        if self._v6_direct_alias:
            return self.compute_raw_counts()
        assert self.v6_tp is not None and self.v6_fp is not None and self.v6_fn is not None
        return {
            name: {
                "tp": int(self.v6_tp[idx].item()),
                "fp": int(self.v6_fp[idx].item()),
                "fn": int(self.v6_fn[idx].item()),
            }
            for idx, name in enumerate(V6_CLASSES)
        }

    def compute_v6_fold_ious(self) -> dict[str, float]:
        raw = self.compute_v6_fold_raw_counts()
        if raw is None:
            return {}
        return {name: m["iou"] for name, m in compute_metrics_from_raw_counts(raw).items()}

    def compute_overlap_raw_counts(self) -> dict[str, int] | None:
        if not self.track_overlap:
            return None
        return {
            "tp": int(self.overlap_tp),
            "fp": int(self.overlap_fp),
            "fn": int(self.overlap_fn),
            "pixels": int(self.overlap_pixels),
        }

    def compute_overlap_f1(self) -> float | None:
        if not self.track_overlap:
            return None
        denom = 2 * self.overlap_tp + self.overlap_fp + self.overlap_fn
        if denom <= 0:
            return None
        return float((2 * self.overlap_tp) / denom)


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
        track_v6_fold=False,
        track_overlap=False,
    )
    acc.update(preds, targets)
    return acc.compute()


def compute_rare_miou(
    class_ious: Mapping[str, float],
    *,
    rare_classes: Sequence[str] | None = None,
) -> float:
    """Average IoU strictly over rare tracked classes present in class_ious.

    NEVER includes 'BG' (background), even if present in class_ious.
    Returns 0.0 if no tracked rare class has a finite IoU value.
    """
    target = tuple(c for c in (rare_classes if rare_classes is not None else RARE_TRACKED_CLASSES) if c != "BG")
    val = _mean_present_class_iou(class_ious, target, empty_value=0.0)
    return float(val if val is not None else 0.0)


def compute_v6_core5_miou(
    class_ious: Mapping[str, float],
    *,
    core_classes: Sequence[str] | None = None,
) -> float:
    """Average IoU over the 5 invariant V6 core rare classes (Sharp, Flat, Natural, Dot, Flag)."""
    target = tuple(c for c in (core_classes if core_classes is not None else V6_CORE_RARE_CLASSES) if c != "BG")
    val = _mean_present_class_iou(class_ious, target, empty_value=0.0)
    return float(val if val is not None else 0.0)


def compute_v6_all23_miou(class_ious: Mapping[str, float]) -> float:
    """Average IoU over all 23 foreground V6 classes (excluding BG)."""
    val = _mean_present_class_iou(class_ious, V6_CLASSES[1:], empty_value=0.0)
    return float(val if val is not None else 0.0)


def compute_v7_extra8_miou(class_ious: Mapping[str, float]) -> float | None:
    """Average IoU over the 8 v7-only classes (24..31), or None when absent (e.g., Phase 1 v7.0)."""
    return _mean_present_class_iou(class_ious, V7_EXTRA_CLASSES, empty_value=None)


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
    *,
    return_counts: bool = False,
) -> dict[str, Any]:
    """Compute corpus-level Character Error Rate (CER) and Word Error Rate (WER).

    When ``return_counts=True``, also includes raw sufficient statistics
    (``char_edits``, ``total_chars``, ``word_edits``, ``total_words``) for retrospective recomputation.
    """
    if len(pred_strings) != len(target_strings):
        raise ValueError(
            f"pred_strings ({len(pred_strings)}) and target_strings ({len(target_strings)}) must have equal length"
        )
    if len(target_strings) == 0:
        out: dict[str, Any] = {"cer": 0.0, "wer": 0.0}
        if return_counts:
            out.update({"char_edits": 0, "total_chars": 0, "word_edits": 0, "total_words": 0})
        return out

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

    res: dict[str, Any] = {"cer": float(cer), "wer": float(wer)}
    if return_counts:
        res.update(
            {
                "char_edits": int(char_edits),
                "total_chars": int(total_chars),
                "word_edits": int(word_edits),
                "total_words": int(total_words),
            }
        )
    return res


def composite_checkpoint_score(
    miou_rare: float,
    cer_text: float | None = None,
    *,
    text_weight: float = 0.4,
) -> float:
    """Checkpoint selection metric per docs/DIEZA_UNET_V7_PLAN.md.

    When text head is active (cer_text is not None):
        (1 - text_weight) * miou_rare + text_weight * (1.0 - cer_text)   (default: 0.6 / 0.4)
    Otherwise:
        miou_rare
    """
    if cer_text is None:
        return float(miou_rare)
    tw = float(text_weight)
    return float((1.0 - tw) * float(miou_rare) + tw * (1.0 - float(cer_text)))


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


class GeometryAccumulator:
    """Streaming corpus-level accumulator for Head 2 (8-ch) geometry metrics and raw TP/FP/FN counts."""

    def __init__(
        self,
        *,
        peak_thresh: float = 0.3,
        match_dist_px: float = 6.0,
        interline: float = TARGET_INTERLINE,
    ) -> None:
        self.peak_thresh = float(peak_thresh)
        self.match_dist_px = float(match_dist_px)
        self.interline = float(interline)

        self.num_samples = 0
        self.ep_tp = 0
        self.ep_fp = 0
        self.ep_fn = 0
        self.pair_tp = 0
        self.pair_fp = 0
        self.pair_fn = 0
        self.offset_abs_sum_px = 0.0
        self.offset_count = 0
        self.stem_up_tp = 0
        self.stem_up_fp = 0
        self.stem_up_fn = 0
        self.stem_down_tp = 0
        self.stem_down_fp = 0
        self.stem_down_fn = 0

    @property
    def has_samples(self) -> bool:
        return self.num_samples > 0

    @torch.no_grad()
    def update(
        self,
        geom_logits: torch.Tensor,
        geom_targets: torch.Tensor,
        geom_mask: torch.Tensor | None = None,
        has_geom_gt: torch.Tensor | None = None,
    ) -> None:
        logits_f32 = geom_logits.detach().float().cpu()
        targets_f32 = geom_targets.detach().float().cpu()
        if has_geom_gt is not None:
            valid = has_geom_gt.detach().cpu().bool().reshape(-1)
            if not bool(valid.any().item()):
                return
            logits_f32 = logits_f32[valid]
            targets_f32 = targets_f32[valid]
            if geom_mask is not None:
                geom_mask = geom_mask.detach().cpu()[valid]
        elif geom_mask is not None:
            geom_mask = geom_mask.detach().cpu()

        b = int(logits_f32.shape[0])
        if b == 0:
            return
        self.num_samples += b

        hm_probs = torch.sigmoid(logits_f32[:, 0:2])
        for bi in range(b):
            for ch_idx, off_slice in ((0, slice(2, 4)), (1, slice(4, 6))):
                pred_peaks = _extract_peaks_2d(hm_probs[bi, ch_idx], thresh=self.peak_thresh)
                gt_peaks = _extract_peaks_2d(targets_f32[bi, ch_idx], thresh=0.999)

                tp, fp, fn = _greedy_match_points(
                    [(x, y) for x, y, _ in pred_peaks],
                    [(x, y) for x, y, _ in gt_peaks],
                    max_dist=self.match_dist_px,
                )
                self.ep_tp += tp
                self.ep_fp += fp
                self.ep_fn += fn

                # Pair-of-endpoints evaluation: both endpoint AND predicted target notehead match within match_dist_px
                pred_pairs: list[tuple[float, float, float, float]] = []
                for px, py, _ in pred_peaks:
                    dx = float(logits_f32[bi, off_slice.start, py, px].item()) * self.interline
                    dy = float(logits_f32[bi, off_slice.start + 1, py, px].item()) * self.interline
                    pred_pairs.append((px, py, px + dx, py + dy))

                gt_pairs: list[tuple[float, float, float, float]] = []
                masked_gt: list[tuple[int, int]] = []
                for gx, gy, _ in gt_peaks:
                    if geom_mask is not None:
                        m_val = (
                            float(geom_mask[bi, ch_idx, gy, gx].item())
                            if geom_mask.ndim == 4 and geom_mask.shape[1] == 2
                            else float(
                                geom_mask[bi, gy, gx].item()
                                if geom_mask.ndim == 3
                                else geom_mask[bi, 0, gy, gx].item()
                            )
                        )
                        if m_val < 0.5:
                            masked_gt.append((gx, gy))
                            continue
                    gdx = float(targets_f32[bi, off_slice.start, gy, gx].item()) * self.interline
                    gdy = float(targets_f32[bi, off_slice.start + 1, gy, gx].item()) * self.interline
                    gt_pairs.append((gx, gy, gx + gdx, gy + gdy))

                used_gt: set[int] = set()
                p_tp = 0
                unmatched: list[tuple[float, float]] = []
                for px, py, ptx, pty in pred_pairs:
                    best_j = -1
                    best_d = self.match_dist_px + 1e-6
                    for j, (gx, gy, gtx, gty) in enumerate(gt_pairs):
                        if j in used_gt:
                            continue
                        d_ep = math.hypot(px - gx, py - gy)
                        d_tgt = math.hypot(ptx - gtx, pty - gty)
                        d_max = max(d_ep, d_tgt)
                        if d_max <= self.match_dist_px and d_max < best_d:
                            best_d = d_max
                            best_j = j
                    if best_j >= 0:
                        used_gt.add(best_j)
                        p_tp += 1
                    else:
                        unmatched.append((px, py))
                # A correct endpoint whose target note is unknown (masked GT, e.g. a slur broken across
                # systems) is neither right nor wrong as a pair, so it must not count as a false positive.
                ignored, _, _ = _greedy_match_points(unmatched, masked_gt, max_dist=self.match_dist_px)
                self.pair_tp += p_tp
                self.pair_fp += max(0, len(unmatched) - ignored)
                self.pair_fn += max(0, len(gt_pairs) - p_tp)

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
        mask_sum = round(
            float(
                (start_m.expand_as(logits_f32[:, 2:4]).sum() + end_m.expand_as(logits_f32[:, 4:6]).sum()).item()
            )
        )
        if mask_sum > 0:
            self.offset_abs_sum_px += float((err_start.sum() + err_end.sum()).item()) * self.interline
            self.offset_count += mask_sum

        # Stem up/down TP/FP/FN
        stem_pred = torch.sigmoid(logits_f32[:, 6:8]) >= 0.5
        stem_gt = targets_f32[:, 6:8] >= 0.5
        self.stem_up_tp += int((stem_pred[:, 0] & stem_gt[:, 0]).sum().item())
        self.stem_up_fp += int((stem_pred[:, 0] & ~stem_gt[:, 0]).sum().item())
        self.stem_up_fn += int((~stem_pred[:, 0] & stem_gt[:, 0]).sum().item())
        self.stem_down_tp += int((stem_pred[:, 1] & stem_gt[:, 1]).sum().item())
        self.stem_down_fp += int((stem_pred[:, 1] & ~stem_gt[:, 1]).sum().item())
        self.stem_down_fn += int((~stem_pred[:, 1] & stem_gt[:, 1]).sum().item())

    def compute_raw_counts(self) -> dict[str, int | float]:
        return {
            "num_samples": int(self.num_samples),
            "ep_tp": int(self.ep_tp),
            "ep_fp": int(self.ep_fp),
            "ep_fn": int(self.ep_fn),
            "pair_tp": int(self.pair_tp),
            "pair_fp": int(self.pair_fp),
            "pair_fn": int(self.pair_fn),
            "offset_abs_sum_px": round(float(self.offset_abs_sum_px), 4),
            "offset_count": int(self.offset_count),
            "stem_up_tp": int(self.stem_up_tp),
            "stem_up_fp": int(self.stem_up_fp),
            "stem_up_fn": int(self.stem_up_fn),
            "stem_down_tp": int(self.stem_down_tp),
            "stem_down_fp": int(self.stem_down_fp),
            "stem_down_fn": int(self.stem_down_fn),
        }

    def compute(self) -> dict[str, float]:
        if not self.has_samples:
            return {}

        def _f1(tp_v: int, fp_v: int, fn_v: int) -> float:
            denom = 2 * tp_v + fp_v + fn_v
            return float(2 * tp_v / denom) if denom > 0 else 1.0

        offset_mae_px = (
            float(self.offset_abs_sum_px / self.offset_count) if self.offset_count > 0 else 0.0
        )

        stem_ious: list[float] = []
        per_stem: dict[str, float] = {}
        for name, tp_v, fp_v, fn_v in (
            ("geom_stem_up_iou", self.stem_up_tp, self.stem_up_fp, self.stem_up_fn),
            ("geom_stem_down_iou", self.stem_down_tp, self.stem_down_fp, self.stem_down_fn),
        ):
            union = tp_v + fp_v + fn_v
            if union > 0:
                iou_v = float(tp_v / union)
                per_stem[name] = iou_v
                stem_ious.append(iou_v)

        return {
            "geom_endpoint_f1": _f1(self.ep_tp, self.ep_fp, self.ep_fn),
            "geom_pair_f1": _f1(self.pair_tp, self.pair_fp, self.pair_fn),
            "geom_offset_mae_px": float(offset_mae_px),
            "geom_stem_miou": float(sum(stem_ious) / len(stem_ious)) if stem_ious else 0.0,
            **per_stem,
        }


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
    return_counts: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, int | float]]:
    """Evaluate Head 2 (8-ch) predictions: endpoint F1, pair-target F1, offset MAE (px), stem IoU (U-25)."""
    acc = GeometryAccumulator(
        peak_thresh=peak_thresh,
        match_dist_px=match_dist_px,
        interline=interline,
    )
    acc.update(geom_logits, geom_targets, geom_mask=geom_mask, has_geom_gt=has_geom_gt)
    metrics = acc.compute()
    if return_counts:
        return metrics, (acc.compute_raw_counts() if acc.has_samples else {})
    return metrics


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

    One tile/page; use :func:`evaluate_predicted_box_ocr_tiles` for a corpus.
    Matches predicted text boxes to GT boxes by IoU >= ``iou_thresh``; unmatched GT boxes count
    as empty predictions (full deletions) and unmatched predicted boxes count as insertions.
    """
    return evaluate_predicted_box_ocr_tiles(
        [(pred_boxes, pred_texts, gt_boxes, gt_texts)], iou_thresh=iou_thresh
    )


def _align_predicted_boxes(
    pred_boxes: Sequence[Sequence[float]],
    pred_texts: Sequence[str],
    gt_boxes: Sequence[Sequence[float]],
    gt_texts: Sequence[str],
    iou_thresh: float,
) -> tuple[list[str], list[str], int]:
    """Pair predicted and GT strings by box IoU -> (aligned predictions, aligned GT, matched boxes)."""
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
    return aligned_preds, aligned_gts, matched


def evaluate_predicted_box_ocr_tiles(
    tiles: Sequence[
        tuple[Sequence[Sequence[float]], Sequence[str], Sequence[Sequence[float]], Sequence[str]]
    ],
    *,
    iou_thresh: float = 0.4,
) -> dict[str, float]:
    """Corpus-level predicted-box OCR over ``(pred_boxes, pred_texts, gt_boxes, gt_texts)`` tiles (U-25)."""
    all_preds: list[str] = []
    all_gts: list[str] = []
    matched = n_pred = n_gt = 0
    for pred_boxes, pred_texts, gt_boxes, gt_texts in tiles:
        preds, gts, hits = _align_predicted_boxes(pred_boxes, pred_texts, gt_boxes, gt_texts, iou_thresh)
        all_preds.extend(preds)
        all_gts.extend(gts)
        matched += hits
        n_pred += len(pred_boxes)
        n_gt += len(gt_boxes)

    ocr = compute_cer_wer(all_preds, all_gts)
    recall = float(matched / n_gt) if n_gt else 1.0
    precision = float(matched / n_pred) if n_pred else (1.0 if not n_gt else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        "pred_box_cer": ocr["cer"],
        "pred_box_wer": ocr["wer"],
        "box_precision": precision,
        "box_recall": recall,
        "box_f1": f1,
    }


# Russian, Church Slavonic, and European choral diacritics (explicitly guarantees ё/й/ѣ/і/ѳ/ѵ)
DIACRITIC_CHARS: frozenset[str] = frozenset(
    "ёЁйЙѣѢіІѳѲѵѴѕЅєЄїЇўЎ"
    "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜÝÞß"
    "àáâãäåæçèéêëìíîïñòóôõöøùúûüýþÿ"
    "ĄąĆćČčĎďĘęĚěŁłŃńŇňŘřŚśŠšŤťŮůŹźŻżŽž"
)


def _count_aligned_diacritics(
    pred: str,
    target: str,
    diacritic_chars: AbstractSet[str],
) -> tuple[int, int]:
    """Align ``(pred, target)`` via Levenshtein DP backtrace and return ``(hits, total)``."""
    total = sum(1 for ch in target if ch in diacritic_chars)
    if total == 0:
        return 0, 0
    if pred == target:
        return total, total
    if not pred:
        return 0, total

    m, n = len(pred), len(target)
    dp: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        pi = pred[i - 1]
        prev_row = dp[i - 1]
        curr_row = dp[i]
        for j in range(1, n + 1):
            cost = 0 if pi == target[j - 1] else 1
            sub = prev_row[j - 1] + cost
            ins = prev_row[j] + 1
            dele = curr_row[j - 1] + 1
            curr_row[j] = min(sub, ins, dele)

    hits = 0
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and pred[i - 1] == target[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            if target[j - 1] in diacritic_chars:
                hits += 1
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            j -= 1
        else:
            i -= 1
    return hits, total


def compute_diacritic_accuracy(
    pred_strings: Sequence[str],
    target_strings: Sequence[str],
    *,
    diacritic_chars: AbstractSet[str] = DIACRITIC_CHARS,
    return_counts: bool = False,
) -> float | None | dict[str, Any]:
    """Compute Levenshtein-aligned character recall over diacritic glyphs in ``target_strings``.

    Uses standard Levenshtein DP backtrace (match/sub/del/ins) per ``(pred, target)`` pair so
    insertions or deletions earlier in a word do not falsely misalign later diacritics.
    """
    if len(pred_strings) != len(target_strings):
        raise ValueError(
            f"pred_strings ({len(pred_strings)}) and target_strings ({len(target_strings)}) must have equal length"
        )

    diacritic_hits = 0
    diacritic_total = 0
    for pred, target in zip(pred_strings, target_strings):
        hits, total = _count_aligned_diacritics(str(pred), str(target), diacritic_chars)
        diacritic_hits += hits
        diacritic_total += total

    acc: float | None = None if diacritic_total == 0 else float(diacritic_hits / diacritic_total)
    if return_counts:
        return {
            "diacritic_acc": acc,
            "diacritic_hits": int(diacritic_hits),
            "diacritic_total": int(diacritic_total),
        }
    return acc


@torch.no_grad()
def compute_ctc_blank_ratio(
    char_logits: torch.Tensor,
    input_lengths: torch.Tensor | Sequence[int] | None = None,
    *,
    blank_id: int = 0,
    return_counts: bool = False,
) -> float | dict[str, Any]:
    """Compute fraction of CTC blank timesteps from batch-first ``char_logits`` of shape ``[N, T, V]``.

    When ``input_lengths`` is provided (shape ``[N]``), only timesteps ``0 <= t < min(int(length), T)``
    are counted per row so right-padded timesteps do not distort blank collapse diagnostics.
    """
    if char_logits.ndim != 3:
        raise ValueError(
            f"Expected char_logits of shape [N, T, V], got {tuple(char_logits.shape)}"
        )

    n, t, v = int(char_logits.shape[0]), int(char_logits.shape[1]), int(char_logits.shape[2])
    lengths_t: torch.Tensor | None = None
    if input_lengths is not None:
        if isinstance(input_lengths, torch.Tensor):
            lengths_t = input_lengths.detach().to(device=char_logits.device, dtype=torch.long).reshape(-1)
        else:
            lengths_t = torch.tensor(
                [int(x) for x in input_lengths],
                device=char_logits.device,
                dtype=torch.long,
            ).reshape(-1)
        if int(lengths_t.shape[0]) != n:
            raise ValueError(
                f"input_lengths length ({int(lengths_t.shape[0])}) != char_logits batch size ({n})"
            )

    if n == 0 or t == 0 or v == 0:
        blank_steps = 0
        total_steps = 0
    else:
        pred_ids = char_logits.detach().argmax(dim=-1)
        is_blank = pred_ids == int(blank_id)
        if lengths_t is not None:
            clamped = lengths_t.clamp(min=0, max=t)
            time_idx = torch.arange(t, device=char_logits.device, dtype=torch.long).unsqueeze(0)
            valid_mask = time_idx < clamped.unsqueeze(1)
            total_steps = int(valid_mask.sum().item())
            blank_steps = int((is_blank & valid_mask).sum().item())
        else:
            total_steps = int(n * t)
            blank_steps = int(is_blank.sum().item())

    ratio = float(blank_steps / total_steps) if total_steps > 0 else 0.0
    if return_counts:
        return {
            "ctc_blank_ratio": ratio,
            "blank_steps": int(blank_steps),
            "total_steps": int(total_steps),
        }
    return ratio


def compute_ctc_empty_pred_ratio(
    preds: Sequence[str],
    targets: Sequence[str],
    *,
    return_counts: bool = False,
) -> float | None | dict[str, Any]:
    """Compute empty-prediction ratio and pred/gt length ratio over non-empty GT targets (Point #7).

    Evaluates strictly over pairs with ``len(gt) > 0``:
      - ``empty_preds``: count of pairs where ``len(pred) == 0``
      - ``nonempty_gt_count``: count of pairs where ``len(gt) > 0``
      - ``empty_pred_ratio``: ``empty_preds / nonempty_gt_count`` (or ``None`` if ``nonempty_gt_count == 0``)
      - ``pred_char_sum`` / ``gt_char_sum``: summed character lengths over non-empty GT pairs
      - ``pred_gt_len_ratio``: ``pred_char_sum / gt_char_sum`` (or ``None`` if ``gt_char_sum == 0``)
    """
    if len(preds) != len(targets):
        raise ValueError(
            f"preds ({len(preds)}) and targets ({len(targets)}) must have equal length"
        )

    empty_preds = 0
    nonempty_gt_count = 0
    pred_char_sum = 0
    gt_char_sum = 0

    for pred, gt in zip(preds, targets):
        pred_s = str(pred)
        gt_s = str(gt)
        if len(gt_s) > 0:
            nonempty_gt_count += 1
            if len(pred_s) == 0:
                empty_preds += 1
            pred_char_sum += len(pred_s)
            gt_char_sum += len(gt_s)

    empty_pred_ratio: float | None = (
        float(empty_preds / nonempty_gt_count) if nonempty_gt_count > 0 else None
    )
    pred_gt_len_ratio: float | None = (
        float(pred_char_sum / gt_char_sum) if gt_char_sum > 0 else None
    )

    if return_counts:
        return {
            "empty_pred_ratio": empty_pred_ratio,
            "empty_preds": int(empty_preds),
            "nonempty_gt_count": int(nonempty_gt_count),
            "pred_char_sum": int(pred_char_sum),
            "gt_char_sum": int(gt_char_sum),
            "pred_gt_len_ratio": pred_gt_len_ratio,
        }
    return empty_pred_ratio


def collect_worst_ocr_examples(
    pred_strings: Sequence[str],
    target_strings: Sequence[str],
    *,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Collect the ``top_k`` highest-CER erroneous ``(pred, gt)`` OCR pairs for diagnostics."""
    if len(pred_strings) != len(target_strings):
        raise ValueError(
            f"pred_strings ({len(pred_strings)}) and target_strings ({len(target_strings)}) must have equal length"
        )
    if top_k <= 0:
        return []

    scored: list[tuple[float, int, str, dict[str, Any]]] = []
    for pred, gt in zip(pred_strings, target_strings):
        pred_s = str(pred)
        gt_s = str(gt)
        char_edits = edit_distance(pred_s, gt_s)
        if char_edits <= 0:
            continue
        len_gt = len(gt_s)
        cer = float(char_edits / max(1, len_gt))
        scored.append(
            (
                cer,
                char_edits,
                gt_s,
                {
                    "gt": gt_s,
                    "pred": pred_s,
                    "char_edits": int(char_edits),
                    "len_gt": int(len_gt),
                    "cer": round(cer, 4),
                },
            )
        )

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored[:top_k]]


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
