"""Evaluation metrics for dieza-unet-v7+: per-class IoU, mIoU_rare, CER/WER, composite score."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from dieza_unet_v7.constants import RARE_TRACKED_CLASSES, V6_CLASSES, V7_CLASSES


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
        inter = (pred_bin & target_bin).sum(dim=(0, 2, 3)).to(dtype=torch.float64, device="cpu")
        union = (pred_bin | target_bin).sum(dim=(0, 2, 3)).to(dtype=torch.float64, device="cpu")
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
