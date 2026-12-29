"""Multi-task nnU-Net-grade losses for dieza-unet-v7+.

Includes:
- FocalTverskyLoss: softmax (v7.0 drop-in) or sigmoid (v7.5+ multi-label) with per-pixel overlap weighting.
- GeometryHeadLoss: CenterNet focal heatmap (slur endpoints) + masked SmoothL1 (2D offsets) + BCE (stems).
- ChoralCTCLoss: label_smoothing=0.0 CTC loss + encode_text_targets + ctc_greedy_decode.
- DiezaMultiTaskLoss: unified OMR + Deep Supervision (0.4 decay) + Geometry + Choral CTC loss.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from dieza_unet_v7.constants import CHAR_TO_ID, CTC_BLANK, ID_TO_CHAR, TEXT_UNK

_CTC_BLANK_ID = CHAR_TO_ID[CTC_BLANK]
_TEXT_UNK_ID = CHAR_TO_ID[TEXT_UNK]


def encode_text_targets(strings: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode choral text strings into concatenated CTC target IDs and lengths.

    Args:
        strings: Sequence of target strings (Cyrillic, Church Slavonic, European Latin, etc.).

    Returns:
        targets: 1D int64 tensor of concatenated character IDs (length = sum(target_lengths)).
        target_lengths: 1D int64 tensor of per-string lengths, shape [N].
    """
    encoded: list[int] = []
    lengths: list[int] = []
    for text in strings:
        ids = [CHAR_TO_ID.get(ch, _TEXT_UNK_ID) for ch in text]
        encoded.extend(ids)
        lengths.append(len(ids))
    targets = torch.tensor(encoded, dtype=torch.long)
    target_lengths = torch.tensor(lengths, dtype=torch.long)
    return targets, target_lengths


def ctc_greedy_decode(char_logits: torch.Tensor) -> list[str]:
    """Greedy CTC decoding from batch-first character logits.

    Collapses consecutive repeated indices and removes blank (index 0).

    Args:
        char_logits: Tensor of shape [N, T, V] (float32/fp16/bf16).

    Returns:
        List of N decoded strings preserving exact Unicode glyphs (ё, ѣ, ѳ, ѵ, ł, é, ...).
    """
    if char_logits.ndim != 3:
        raise ValueError(f"Expected char_logits of shape [N, T, V], got {tuple(char_logits.shape)}")
    if char_logits.shape[0] == 0:
        return []

    pred_ids = char_logits.detach().argmax(dim=-1).cpu().tolist()
    decoded: list[str] = []
    for seq in pred_ids:
        chars: list[str] = []
        prev_idx = -1
        for idx in seq:
            if idx != prev_idx and idx != _CTC_BLANK_ID:
                chars.append(ID_TO_CHAR.get(idx, TEXT_UNK))
            prev_idx = idx
        decoded.append("".join(chars))
    return decoded


class FocalTverskyLoss(nn.Module):
    """Combined Focal (CE or BCE) + Tversky loss with optional overlap-pixel weighting.

    All internal computations run in float32 for numerical stability under FP16/BF16 AMP.

    Args:
        mode: 'softmax' (single-label v7.0) or 'sigmoid' (multi-label v7.5+).
        alpha: False-positive penalty weight in Tversky index (default 0.3).
        beta: False-negative penalty weight in Tversky index (default 0.7; boosts recall on rare symbols).
        gamma: Focusing parameter for Focal loss (default 2.0).
        focal_weight: Weight of the Focal component (default 0.5).
        tversky_weight: Weight of the Tversky component (default 0.5).
        smooth: Laplace smoothing constant for Tversky denominator (default 1.0).
        eps: Numerical epsilon for clamping probabilities and denominators.
    """

    def __init__(
        self,
        mode: str = "softmax",
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 2.0,
        focal_weight: float = 0.5,
        tversky_weight: float = 0.5,
        smooth: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in ("softmax", "sigmoid"):
            raise ValueError(f"FocalTverskyLoss mode must be 'softmax' or 'sigmoid', got {mode!r}")
        self.mode = mode
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.focal_weight = float(focal_weight)
        self.tversky_weight = float(tversky_weight)
        self.smooth = float(smooth)
        self.eps = float(eps)

    def _prepare_weight(
        self,
        overlap_weight: torch.Tensor | None,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if overlap_weight is None:
            return None, None
        w = overlap_weight.to(device=device, dtype=torch.float32)
        if w.ndim == 3:
            if w.shape != (batch_size, height, width):
                raise ValueError(
                    f"overlap_weight shape {tuple(w.shape)} does not match ({batch_size}, {height}, {width})"
                )
            return w, w.unsqueeze(1)
        if w.ndim == 4 and w.shape[1] == 1:
            if w.shape != (batch_size, 1, height, width):
                raise ValueError(
                    f"overlap_weight shape {tuple(w.shape)} does not match ({batch_size}, 1, {height}, {width})"
                )
            return w.squeeze(1), w
        raise ValueError(f"Expected overlap_weight of shape [B, H, W] or [B, 1, H, W], got {tuple(w.shape)}")

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        overlap_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"Expected logits of shape [B, C, H, W], got {tuple(logits.shape)}")
        b, c, h, w = logits.shape
        logits_f32 = logits.float()
        w3, w4 = self._prepare_weight(overlap_weight, b, h, w, logits.device)

        if self.mode == "softmax":
            log_probs = F.log_softmax(logits_f32, dim=1)
            probs = log_probs.exp()
            if targets.ndim == 3:
                targets_idx = targets.to(device=logits.device, dtype=torch.long)
                ce = F.nll_loss(log_probs, targets_idx, reduction="none")
                pt = torch.exp(-ce).clamp(min=self.eps, max=1.0)
                focal_map = ((1.0 - pt) ** self.gamma) * ce

                if w3 is not None:
                    focal_loss = (focal_map * w3).sum() / w3.sum().clamp_min(self.eps)
                    w_flat = w3.reshape(-1)
                    wp_sum = (probs * w4).sum(dim=(0, 2, 3))
                else:
                    focal_loss = focal_map.mean()
                    w_flat = None
                    wp_sum = probs.sum(dim=(0, 2, 3))

                # Memory-efficient exact Tversky without allocating [B, H, W, C] int64 one_hot
                idx_flat = targets_idx.reshape(-1)
                p_y = probs.gather(1, targets_idx.unsqueeze(1)).squeeze(1).reshape(-1)
                tp = torch.zeros(c, device=logits.device, dtype=torch.float32)
                wy = torch.zeros(c, device=logits.device, dtype=torch.float32)
                if w_flat is not None:
                    tp = tp.scatter_add(0, idx_flat, p_y * w_flat)
                    wy = wy.scatter_add(0, idx_flat, w_flat)
                else:
                    tp = tp.scatter_add(0, idx_flat, p_y)
                    wy = wy.scatter_add(0, idx_flat, torch.ones_like(p_y))
                fp = (wp_sum - tp).clamp_min(0.0)
                fn = (wy - tp).clamp_min(0.0)
            elif targets.ndim == 4:
                targets_oh = targets.to(device=logits.device, dtype=torch.float32)
                ce = -(targets_oh * log_probs).sum(dim=1)
                pt = (targets_oh * probs).sum(dim=1).clamp(min=self.eps, max=1.0)
                focal_map = ((1.0 - pt) ** self.gamma) * ce
                if w3 is not None:
                    focal_loss = (focal_map * w3).sum() / w3.sum().clamp_min(self.eps)
                    wp = probs * w4
                    tp = (wp * targets_oh).sum(dim=(0, 2, 3))
                    fp = (wp.sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
                    fn = ((w4 * targets_oh).sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
                else:
                    focal_loss = focal_map.mean()
                    tp = (probs * targets_oh).sum(dim=(0, 2, 3))
                    fp = (probs.sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
                    fn = (targets_oh.sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
            else:
                raise ValueError(f"Expected softmax targets [B, H, W] or [B, C, H, W], got {tuple(targets.shape)}")
        else:
            probs = torch.sigmoid(logits_f32)
            if targets.ndim == 3:
                targets_idx = targets.to(device=logits.device, dtype=torch.long)
                targets_oh = torch.zeros_like(probs)
                targets_oh.scatter_(1, targets_idx.unsqueeze(1), 1.0)
            elif targets.ndim == 4:
                targets_oh = targets.to(device=logits.device, dtype=torch.float32)
            else:
                raise ValueError(f"Expected sigmoid targets [B, C, H, W] or [B, H, W], got {tuple(targets.shape)}")

            bce = F.binary_cross_entropy_with_logits(logits_f32, targets_oh, reduction="none")
            pt = torch.exp(-bce).clamp(min=self.eps, max=1.0)
            focal_map = ((1.0 - pt) ** self.gamma) * bce
            if w4 is not None:
                focal_loss = (focal_map * w4).sum() / (w4.sum() * c).clamp_min(self.eps)
                wp = probs * w4
                tp = (wp * targets_oh).sum(dim=(0, 2, 3))
                fp = (wp.sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
                fn = ((w4 * targets_oh).sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
            else:
                focal_loss = focal_map.mean()
                tp = (probs * targets_oh).sum(dim=(0, 2, 3))
                fp = (probs.sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)
                fn = (targets_oh.sum(dim=(0, 2, 3)) - tp).clamp_min(0.0)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        tversky_loss = (1.0 - tversky).mean()

        return self.focal_weight * focal_loss + self.tversky_weight * tversky_loss


class GeometryHeadLoss(nn.Module):
    """Multi-channel loss for Head 2 (Geometry & Association, 6 channels).

    Channels:
        0, 1 (slur_start, slur_end): CenterNet penalty-reduced focal heatmap loss.
        2, 3 (slur_offset_x, slur_offset_y): Masked SmoothL1Loss using geom_mask.
        4, 5 (stem_up, stem_down): BCEWithLogitsLoss.
    """

    def __init__(
        self,
        focal_alpha: float = 2.0,
        focal_beta: float = 4.0,
        heatmap_weight: float = 1.0,
        offset_weight: float = 1.0,
        stem_weight: float = 1.0,
        smooth_l1_beta: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.focal_alpha = float(focal_alpha)
        self.focal_beta = float(focal_beta)
        self.heatmap_weight = float(heatmap_weight)
        self.offset_weight = float(offset_weight)
        self.stem_weight = float(stem_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.eps = float(eps)

    def _centernet_focal_loss(self, hm_logits: torch.Tensor, hm_gt: torch.Tensor) -> torch.Tensor:
        hm_pred = torch.sigmoid(hm_logits).clamp(min=self.eps, max=1.0 - self.eps)
        gt = hm_gt.clamp(min=0.0, max=1.0)

        pos_mask = gt >= 0.999
        neg_mask = ~pos_mask

        pos_loss = -((1.0 - hm_pred) ** self.focal_alpha) * torch.log(hm_pred) * pos_mask.float()
        neg_weights = (1.0 - gt) ** self.focal_beta
        neg_loss = -neg_weights * (hm_pred ** self.focal_alpha) * torch.log(1.0 - hm_pred) * neg_mask.float()

        num_pos = pos_mask.float().sum()
        if num_pos > 0:
            return (pos_loss.sum() + neg_loss.sum()) / num_pos
        return neg_loss.mean()

    def forward(
        self,
        geom_logits: torch.Tensor,
        geom_targets: torch.Tensor,
        geom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if geom_logits.ndim != 4 or geom_logits.shape[1] != 6:
            raise ValueError(f"Expected geom_logits of shape [B, 6, H, W], got {tuple(geom_logits.shape)}")
        if geom_targets.shape != geom_logits.shape:
            raise ValueError(
                f"geom_targets shape {tuple(geom_targets.shape)} != geom_logits shape {tuple(geom_logits.shape)}"
            )

        logits_f32 = geom_logits.float()
        targets_f32 = geom_targets.to(device=geom_logits.device, dtype=torch.float32)

        # Channels 0, 1: CenterNet focal heatmap loss
        hm_loss = self._centernet_focal_loss(logits_f32[:, 0:2], targets_f32[:, 0:2])

        # Channels 2, 3: Masked SmoothL1Loss for 2D offsets
        off_pred = logits_f32[:, 2:4]
        off_gt = targets_f32[:, 2:4]
        if geom_mask is None:
            mask = (targets_f32[:, 0:2].max(dim=1, keepdim=True).values > 0.5).float()
        else:
            mask = geom_mask.to(device=geom_logits.device, dtype=torch.float32)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            elif mask.ndim != 4 or mask.shape[1] not in (1, 2):
                raise ValueError(
                    f"Expected geom_mask [B, H, W], [B, 1, H, W], or [B, 2, H, W], got {tuple(mask.shape)}"
                )

        mask_exp = mask.expand_as(off_pred)
        sl1 = F.smooth_l1_loss(off_pred, off_gt, reduction="none", beta=self.smooth_l1_beta)
        denom = mask_exp.sum()
        if denom > 0:
            offset_loss = (sl1 * mask_exp).sum() / denom
        else:
            offset_loss = off_pred.sum() * 0.0

        # Channels 4, 5: Stem direction BCEWithLogitsLoss
        stem_loss = F.binary_cross_entropy_with_logits(logits_f32[:, 4:6], targets_f32[:, 4:6])

        return (
            self.heatmap_weight * hm_loss
            + self.offset_weight * offset_loss
            + self.stem_weight * stem_loss
        )


class ChoralCTCLoss(nn.Module):
    """CTC loss for Head 3 (built-in choral lyrics recognition).

    Strictly enforces label_smoothing=0.0 so rare Cyrillic/Church-Slavonic/diacritic glyphs
    (ё, ѣ, ѳ, ѵ, ł, é) are never smoothed away.
    """

    def __init__(
        self,
        blank: int = _CTC_BLANK_ID,
        zero_infinity: bool = True,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if float(label_smoothing) != 0.0:
            raise ValueError(
                f"ChoralCTCLoss strictly requires label_smoothing=0.0 (got {label_smoothing}) "
                "to preserve rare glyphs (ѣ/ѳ/ѵ/ё)."
            )
        self.label_smoothing = 0.0
        self.blank = int(blank)
        self.ctc = nn.CTCLoss(blank=self.blank, reduction="mean", zero_infinity=zero_infinity)

    @staticmethod
    def encode_text_targets(strings: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        return encode_text_targets(strings)

    @staticmethod
    def ctc_greedy_decode(char_logits: torch.Tensor) -> list[str]:
        return ctc_greedy_decode(char_logits)

    def forward(
        self,
        char_logits: torch.Tensor,
        targets: torch.Tensor | Sequence[str],
        target_lengths: torch.Tensor | None = None,
        input_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if char_logits.ndim != 3:
            raise ValueError(f"Expected char_logits of shape [N, T, V], got {tuple(char_logits.shape)}")

        n, t, _ = char_logits.shape
        if n == 0:
            return char_logits.float().sum() * 0.0

        if not isinstance(targets, torch.Tensor):
            targets_t, lengths_t = encode_text_targets(targets)
        else:
            targets_t = targets.to(dtype=torch.long)
            if target_lengths is None:
                if targets_t.ndim == 2:
                    lengths_t = (targets_t != self.blank).sum(dim=1).to(dtype=torch.long)
                    targets_t = targets_t[targets_t != self.blank]
                else:
                    raise ValueError("target_lengths must be provided when targets is a 1D tensor")
            else:
                lengths_t = target_lengths.to(dtype=torch.long)

        if lengths_t.shape[0] != n:
            raise ValueError(f"Batch mismatch: char_logits N={n} vs target_lengths N={lengths_t.shape[0]}")

        # Compute log_softmax in float32 [T, N, V] for AMP safety
        log_probs = F.log_softmax(char_logits.float(), dim=-1).transpose(0, 1).contiguous()

        if input_lengths is None:
            in_lengths = torch.full((n,), t, dtype=torch.long, device=char_logits.device)
        else:
            in_lengths = input_lengths.to(device=char_logits.device, dtype=torch.long)

        targets_t = targets_t.to(device=char_logits.device, dtype=torch.long)
        lengths_t = lengths_t.to(device=char_logits.device, dtype=torch.long)

        if targets_t.numel() == 0:
            return log_probs.sum() * 0.0

        return self.ctc(log_probs, targets_t, in_lengths, lengths_t)


class DiezaMultiTaskLoss(nn.Module):
    """Unified Multi-Task loss combining OMR + Deep Supervision + Geometry + Choral CTC."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = cfg.get("model", {})
        train_cfg = cfg.get("train", {})
        data_cfg = cfg.get("data", {})

        activation = str(model_cfg.get("activation", "softmax")).lower()
        self.mode = "sigmoid" if activation == "sigmoid" else "softmax"
        self.ds_decay = float(train_cfg.get("ds_weight_decay", 0.4))
        self.overlap_pixel_weight = float(data_cfg.get("overlap_pixel_weight", 1.0))

        self.omr_loss = FocalTverskyLoss(
            mode=self.mode,
            alpha=float(train_cfg.get("tversky_alpha", 0.3)),
            beta=float(train_cfg.get("tversky_beta", 0.7)),
            gamma=float(train_cfg.get("focal_gamma", 2.0)),
            focal_weight=float(train_cfg.get("focal_weight", 0.5)),
            tversky_weight=float(train_cfg.get("tversky_weight", 0.5)),
        )

        self.geom_loss_weight = float(
            train_cfg.get("geom_loss_weight", 0.5 if model_cfg.get("geom_head", False) else 0.0)
        )
        self.text_loss_weight = float(
            train_cfg.get("text_loss_weight", 0.8 if model_cfg.get("text_head", False) else 0.0)
        )

        self.geom_loss = GeometryHeadLoss()
        self.text_loss = ChoralCTCLoss(
            label_smoothing=float(train_cfg.get("text_label_smoothing", 0.0))
        )

    @staticmethod
    def _resize_mask_nearest(tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if tensor.shape[-2:] == size:
            return tensor
        if tensor.ndim == 3:
            out = F.interpolate(tensor.unsqueeze(1).float(), size=size, mode="nearest").squeeze(1)
            return out.to(dtype=tensor.dtype)
        return F.interpolate(tensor.float(), size=size, mode="nearest").to(dtype=tensor.dtype)

    def _resolve_overlap_weight(
        self,
        batch: dict[str, Any],
        targets: torch.Tensor,
    ) -> torch.Tensor | None:
        ow = batch.get("overlap_weight")
        if ow is not None:
            return ow
        if self.mode == "sigmoid" and self.overlap_pixel_weight > 1.0 and targets.ndim == 4 and targets.shape[1] > 2:
            # Exclude BG channel 0 when counting overlapping musical symbols
            active_symbols = (targets[:, 1:].float() > 0.5).sum(dim=1)
            return torch.where(
                active_symbols >= 2,
                torch.full_like(active_symbols, self.overlap_pixel_weight, dtype=torch.float32),
                torch.ones_like(active_symbols, dtype=torch.float32),
            )
        return None

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        logits = outputs["logits"]
        zero = logits.float().sum() * 0.0

        targets = batch.get("mask")
        if targets is None:
            targets = batch.get("masks")
        if targets is None:
            targets = batch.get("target")
        if targets is None:
            raise KeyError("Batch must contain 'mask', 'masks', or 'target' for OMR loss")

        overlap_weight = self._resolve_overlap_weight(batch, targets)
        loss_omr = self.omr_loss(logits, targets, overlap_weight=overlap_weight)

        # Deep Supervision with 0.4 geometric decay across scales
        loss_ds = zero
        ds_logits = outputs.get("ds_logits")
        if ds_logits:
            ds_accum = zero
            for idx, ds_pred in enumerate(ds_logits):
                weight = self.ds_decay ** (idx + 1)
                ds_size = (ds_pred.shape[-2], ds_pred.shape[-1])
                ds_target = self._resize_mask_nearest(targets, ds_size)
                ds_ow = (
                    self._resize_mask_nearest(overlap_weight, ds_size)
                    if overlap_weight is not None
                    else None
                )
                ds_accum = ds_accum + weight * self.omr_loss(ds_pred, ds_target, overlap_weight=ds_ow)
            loss_ds = ds_accum

        # Head 2: Geometry loss
        loss_geom = zero
        geom_targets = batch.get("geom")
        if geom_targets is None:
            geom_targets = batch.get("geom_targets")
        if self.geom_loss_weight > 0.0 and "geom" in outputs and geom_targets is not None:
            loss_geom = self.geom_loss(
                outputs["geom"],
                geom_targets,
                geom_mask=batch.get("geom_mask"),
            )

        # Head 3: Choral CTC text loss
        loss_text = zero
        text_targets = batch.get("text_targets")
        if text_targets is None:
            text_targets = batch.get("text_strings")
        if text_targets is None:
            text_targets = batch.get("texts")
        if (
            self.text_loss_weight > 0.0
            and "char_logits" in outputs
            and outputs["char_logits"].numel() > 0
            and text_targets is not None
            and len(text_targets) > 0
        ):
            loss_text = self.text_loss(
                outputs["char_logits"],
                text_targets,
                target_lengths=batch.get("text_target_lengths"),
                input_lengths=batch.get("text_input_lengths"),
            )

        total = (
            loss_omr
            + loss_ds
            + self.geom_loss_weight * loss_geom
            + self.text_loss_weight * loss_text
        )

        return {
            "loss": total,
            "loss_omr": loss_omr.detach(),
            "loss_ds": loss_ds.detach(),
            "loss_geom": loss_geom.detach(),
            "loss_text": loss_text.detach(),
        }
