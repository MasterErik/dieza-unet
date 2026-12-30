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

from dieza_unet_v7.constants import CHAR_TO_ID, CTC_BLANK, ID_TO_CHAR, TEXT_UNK, V6_CLASSES
from dieza_unet_v7.data.masks import V6_PRIORITY_ORDER

_CTC_BLANK_ID = CHAR_TO_ID[CTC_BLANK]
_TEXT_UNK_ID = CHAR_TO_ID[TEXT_UNK]
_STAFF_CLASS_ID = V6_CLASSES.index("Staff")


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


def ctc_greedy_decode(
    char_logits: torch.Tensor,
    input_lengths: torch.Tensor | Sequence[int] | None = None,
) -> list[str]:
    """Greedy CTC decoding from batch-first character logits.

    Collapses consecutive repeated indices and removes blank (index 0).
    When ``input_lengths`` is provided, timesteps ``>= input_lengths[i]`` (right-pad) are ignored.

    Args:
        char_logits: Tensor of shape [N, T, V] (float32/fp16/bf16).
        input_lengths: Optional length per sequence of shape [N].

    Returns:
        List of N decoded strings preserving exact Unicode glyphs (ё, ѣ, ѳ, ѵ, ł, é, ...).
    """
    if char_logits.ndim != 3:
        raise ValueError(f"Expected char_logits of shape [N, T, V], got {tuple(char_logits.shape)}")
    if char_logits.shape[0] == 0:
        return []

    pred_ids = char_logits.detach().argmax(dim=-1).cpu().tolist()
    lengths_list: list[int] | None = None
    if input_lengths is not None:
        if isinstance(input_lengths, torch.Tensor):
            lengths_list = [int(v) for v in input_lengths.detach().cpu().tolist()]
        else:
            lengths_list = [int(v) for v in input_lengths]

    decoded: list[str] = []
    for row_idx, seq in enumerate(pred_ids):
        limit = len(seq) if lengths_list is None else max(0, min(len(seq), lengths_list[row_idx]))
        chars: list[str] = []
        prev_idx = -1
        for idx in seq[:limit]:
            if idx != prev_idx and idx != _CTC_BLANK_ID:
                if idx == _TEXT_UNK_ID:
                    chars.append("\ufffd")
                else:
                    chars.append(ID_TO_CHAR.get(idx, "\ufffd"))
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
        do_bg: bool | None = None,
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
        # Exclude BG (channel 0) from Sigmoid Tversky averaging by default (U-10)
        self.do_bg = (mode == "softmax") if do_bg is None else bool(do_bg)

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
                else:
                    focal_loss = focal_map.mean()

                # Direct float32 tp/fp/fn without float64 casting, [B, H, W, C] one_hot, or
                # wp_sum - tp / wy - tp cancellation (U-F04 / U-30). Row-wise scatter_add keeps
                # reduction error near float32 epsilon with only [H, C] scratch memory.
                tp = torch.zeros(c, device=logits.device, dtype=torch.float32)
                fp = torch.zeros(c, device=logits.device, dtype=torch.float32)
                fn = torch.zeros(c, device=logits.device, dtype=torch.float32)
                zeros_hc = torch.zeros((h, c), device=logits.device, dtype=torch.float32)
                for bi in range(b):
                    idx_bi = targets_idx[bi]
                    idx_bi_1 = idx_bi.unsqueeze(0)
                    p_bi = probs[bi]
                    wp_bi = p_bi * w4[bi] if w4 is not None else p_bi
                    fp = fp + wp_bi.scatter(0, idx_bi_1, 0.0).sum(dim=(1, 2))
                    p_y_bi = p_bi.gather(0, idx_bi_1).squeeze(0)
                    fn_y_bi = 1.0 - p_y_bi
                    if w3 is not None:
                        w_bi = w3[bi]
                        p_y_bi = p_y_bi * w_bi
                        fn_y_bi = fn_y_bi * w_bi
                    tp = tp + zeros_hc.scatter_add(1, idx_bi, p_y_bi).sum(dim=0)
                    fn = fn + zeros_hc.scatter_add(1, idx_bi, fn_y_bi).sum(dim=0)
            elif targets.ndim == 4:
                targets_oh = targets.to(device=logits.device, dtype=torch.float32)
                ce = -(targets_oh * log_probs).sum(dim=1)
                pt = (targets_oh * probs).sum(dim=1).clamp(min=self.eps, max=1.0)
                focal_map = ((1.0 - pt) ** self.gamma) * ce
                if w3 is not None:
                    focal_loss = (focal_map * w3).sum() / w3.sum().clamp_min(self.eps)
                    wp = probs * w4
                    tp = (wp * targets_oh).sum(dim=(0, 2, 3))
                    fp = (wp * (1.0 - targets_oh)).sum(dim=(0, 2, 3))
                    fn = ((1.0 - probs) * w4 * targets_oh).sum(dim=(0, 2, 3))
                else:
                    focal_loss = focal_map.mean()
                    tp = (probs * targets_oh).sum(dim=(0, 2, 3))
                    fp = (probs * (1.0 - targets_oh)).sum(dim=(0, 2, 3))
                    fn = ((1.0 - probs) * targets_oh).sum(dim=(0, 2, 3))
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
            # Compute fp and fn directly (eliminates ~3.19% FP32 cancellation error from sum(p)-tp, U-30)
            if w4 is not None:
                focal_loss = (focal_map * w4).sum() / (w4.sum() * c).clamp_min(self.eps)
                wp = probs * w4
                tp = (wp * targets_oh).sum(dim=(0, 2, 3))
                fp = (wp * (1.0 - targets_oh)).sum(dim=(0, 2, 3))
                fn = ((1.0 - probs) * w4 * targets_oh).sum(dim=(0, 2, 3))
            else:
                focal_loss = focal_map.mean()
                tp = (probs * targets_oh).sum(dim=(0, 2, 3))
                fp = (probs * (1.0 - targets_oh)).sum(dim=(0, 2, 3))
                fn = ((1.0 - probs) * targets_oh).sum(dim=(0, 2, 3))

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        if not self.do_bg and c > 1:
            tversky = tversky[1:]
        tversky_loss = (1.0 - tversky).mean()

        return self.focal_weight * focal_loss + self.tversky_weight * tversky_loss


class GeometryHeadLoss(nn.Module):
    """Multi-channel loss for Head 2 (Geometry & Association, 8 channels, U-12/U-13/U-14).

    Channels:
        0, 1 (slur_start, slur_end): CenterNet penalty-reduced focal heatmap loss (atomic neg_loss.sum()).
        2, 3 (slur_start_dx, slur_start_dy): Masked SmoothL1Loss using geom_mask[:, 0:1].
        4, 5 (slur_end_dx, slur_end_dy): Masked SmoothL1Loss using geom_mask[:, 1:2].
        6, 7 (stem_up, stem_down): BCEWithLogitsLoss with positive-class weight (stems < 0.5% px).
    """

    def __init__(
        self,
        focal_alpha: float = 2.0,
        focal_beta: float = 4.0,
        heatmap_weight: float = 1.0,
        offset_weight: float = 1.0,
        stem_weight: float = 1.0,
        smooth_l1_beta: float = 0.1,
        stem_pos_weight: float = 15.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.focal_alpha = float(focal_alpha)
        self.focal_beta = float(focal_beta)
        self.heatmap_weight = float(heatmap_weight)
        self.offset_weight = float(offset_weight)
        self.stem_weight = float(stem_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.stem_pos_weight = float(stem_pos_weight)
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
        # Standard CenterNet empty-tile loss: sum() paired atomically with bias=-4.6 init (U-13)
        return neg_loss.sum()

    def forward(
        self,
        geom_logits: torch.Tensor,
        geom_targets: torch.Tensor,
        geom_mask: torch.Tensor | None = None,
        has_geom_gt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if geom_logits.ndim != 4 or geom_logits.shape[1] != 8:
            raise ValueError(f"Expected geom_logits of shape [B, 8, H, W], got {tuple(geom_logits.shape)}")
        if geom_targets.shape != geom_logits.shape:
            raise ValueError(
                f"geom_targets shape {tuple(geom_targets.shape)} != geom_logits shape {tuple(geom_logits.shape)}"
            )

        # Gate ENTIRE GeometryHeadLoss (including neg_loss & stem_loss) by has_geom_gt (U-20 / #12)
        if has_geom_gt is not None:
            valid = has_geom_gt.to(device=geom_logits.device, dtype=torch.bool).reshape(-1)
            if valid.shape[0] != geom_logits.shape[0]:
                raise ValueError(
                    f"has_geom_gt length {valid.shape[0]} != batch size {geom_logits.shape[0]}"
                )
            if not bool(valid.any().item()):
                return geom_logits.float().sum() * 0.0
            geom_logits = geom_logits[valid]
            geom_targets = geom_targets[valid]
            if geom_mask is not None:
                geom_mask = geom_mask[valid]

        logits_f32 = geom_logits.float()
        targets_f32 = geom_targets.to(device=geom_logits.device, dtype=torch.float32)

        # Channels 0, 1: CenterNet focal heatmap loss
        hm_loss = self._centernet_focal_loss(logits_f32[:, 0:2], targets_f32[:, 0:2])

        # Channels 2:4 (start offsets) and 4:6 (end offsets): Masked SmoothL1Loss
        if geom_mask is None:
            start_mask = (targets_f32[:, 0:1] > 0.5).float()
            end_mask = (targets_f32[:, 1:2] > 0.5).float()
        else:
            mask = geom_mask.to(device=geom_logits.device, dtype=torch.float32)
            if mask.ndim == 3:
                start_mask = mask.unsqueeze(1)
                end_mask = start_mask
            elif mask.ndim == 4 and mask.shape[1] == 1:
                start_mask = mask
                end_mask = mask
            elif mask.ndim == 4 and mask.shape[1] == 2:
                start_mask = mask[:, 0:1]
                end_mask = mask[:, 1:2]
            else:
                raise ValueError(
                    f"Expected geom_mask [B, H, W], [B, 1, H, W], or [B, 2, H, W], got {tuple(mask.shape)}"
                )

        start_mask_exp = start_mask.expand_as(logits_f32[:, 2:4])
        end_mask_exp = end_mask.expand_as(logits_f32[:, 4:6])
        sl1_start = F.smooth_l1_loss(
            logits_f32[:, 2:4], targets_f32[:, 2:4], reduction="none", beta=self.smooth_l1_beta
        )
        sl1_end = F.smooth_l1_loss(
            logits_f32[:, 4:6], targets_f32[:, 4:6], reduction="none", beta=self.smooth_l1_beta
        )
        denom = start_mask_exp.sum() + end_mask_exp.sum()
        if denom > 0:
            offset_loss = ((sl1_start * start_mask_exp).sum() + (sl1_end * end_mask_exp).sum()) / denom
        else:
            offset_loss = logits_f32[:, 2:6].sum() * 0.0

        # Channels 6, 7: Stem direction BCEWithLogitsLoss with pos_weight (stems < 0.5% px, U-14)
        pos_w = torch.full(
            (2, 1, 1),
            self.stem_pos_weight,
            device=logits_f32.device,
            dtype=torch.float32,
        )
        stem_loss = F.binary_cross_entropy_with_logits(
            logits_f32[:, 6:8], targets_f32[:, 6:8], pos_weight=pos_w
        )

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

        self.geom_loss = GeometryHeadLoss(
            smooth_l1_beta=float(train_cfg.get("smooth_l1_beta", 0.1)),
            stem_pos_weight=float(train_cfg.get("stem_pos_weight", 15.0)),
        )
        self.text_loss = ChoralCTCLoss(
            label_smoothing=float(train_cfg.get("text_label_smoothing", 0.0))
        )

    @staticmethod
    def _normalize_weight_4d(weight: torch.Tensor, name: str) -> torch.Tensor:
        if weight.ndim == 3:
            return weight.unsqueeze(1).float()
        if weight.ndim == 4 and weight.shape[1] == 1:
            return weight.float()
        raise ValueError(
            f"Expected {name} of shape [B, H, W] or [B, 1, H, W], got {tuple(weight.shape)}"
        )

    @staticmethod
    def _downsample_targets_for_ds(
        targets: torch.Tensor,
        size: tuple[int, int],
        num_classes: int,
        scale_idx: int,
    ) -> torch.Tensor:
        """Stroke-preserving Deep Supervision downsampling (U-09).

        - Softmax 3D int64 [B, H, W]: per-class binary pooling projected via V6_PRIORITY_ORDER
          so thin symbols survive without Other(23) overwriting them. At 1/8 scale (scale_idx >= 2),
          the >= 0.25 adaptive_avg_pool2d threshold is restricted to Staff (class 1) so adjacent
          staff lines don't merge while 1 px Dot/Slur/etc. strokes survive via max pooling.
        - Sigmoid 4D float32 [B, C, H, W]: adaptive_max_pool2d on FG channels 1..C-1; at 1/8 scale
          (scale_idx >= 2), only Staff (class 1, fg index 0) uses adaptive_avg_pool2d >= 0.25,
          with BG channel 0 strictly recomputed as ``1 - max(fg_ds)``.
        """
        if targets.shape[-2:] == size:
            return targets

        if targets.ndim == 3:
            b = targets.shape[0]
            device = targets.device
            out = torch.zeros((b, size[0], size[1]), dtype=targets.dtype, device=device)
            # Apply in V6_PRIORITY_ORDER (lowest -> highest) so higher-priority thin symbols win
            priority = [c for c in V6_PRIORITY_ORDER if 0 < c < num_classes]
            remaining = [c for c in range(1, num_classes) if c not in priority]
            for cid in priority + remaining:
                cls_bin = (targets == cid).unsqueeze(1).float()
                if scale_idx >= 2 and cid == _STAFF_CLASS_ID:
                    pooled = F.adaptive_avg_pool2d(cls_bin, size).squeeze(1) >= 0.25
                else:
                    pooled = F.adaptive_max_pool2d(cls_bin, size).squeeze(1) > 0.5
                out = torch.where(pooled, torch.full_like(out, cid), out)
            return out

        # 4D multi-label [B, C, H, W]
        t_f = targets.float()
        if t_f.shape[1] <= 1:
            return F.adaptive_max_pool2d(t_f, size).to(dtype=targets.dtype)

        fg = t_f[:, 1:]
        if scale_idx >= 2:
            # Restrict >= 0.25 density threshold on 1/8 scale to Staff (class 1, fg index 0)
            # so 2.5px staff spacing doesn't merge while 1 px Dot/Slur strokes survive.
            staff_ds = (F.adaptive_avg_pool2d(fg[:, 0:1], size) >= 0.25).float()
            if fg.shape[1] > 1:
                other_fg_ds = F.adaptive_max_pool2d(fg[:, 1:], size)
                fg_ds = torch.cat([staff_ds, other_fg_ds], dim=1)
            else:
                fg_ds = staff_ds
        else:
            fg_ds = F.adaptive_max_pool2d(fg, size)
        bg_ds = (1.0 - fg_ds.max(dim=1, keepdim=True).values).clamp(0.0, 1.0)
        return torch.cat([bg_ds, fg_ds], dim=1).to(dtype=targets.dtype)

    @classmethod
    def _downsample_weights_for_ds(
        cls,
        overlap_weight: torch.Tensor | None,
        confidence_weight: torch.Tensor | None,
        size: tuple[int, int],
    ) -> torch.Tensor | None:
        """Pool overlap_weight and confidence_weight SEPARATELY before multiplying (U-09 / U-20).

        Normalizes both inputs to [B, 1, H, W] before combining so mixed [B, H, W] / [B, 1, H, W]
        shapes never broadcast to [B, B, H, W]. Prevents max_pool from pulling an uncertain (0.0)
        cell up to 3.0 via a single confident pixel.
        """
        ds_ow: torch.Tensor | None = None
        if overlap_weight is not None:
            ow_4d = cls._normalize_weight_4d(overlap_weight, "overlap_weight")
            ds_ow = F.adaptive_avg_pool2d(ow_4d, size)

        ds_conf: torch.Tensor | None = None
        if confidence_weight is not None:
            cw_4d = cls._normalize_weight_4d(confidence_weight, "confidence_weight")
            avg_c = F.adaptive_avg_pool2d(cw_4d, size)
            # Conservative gate: cells dominated by uncertain pixels (< 0.75 avg confidence) drop to 0.0
            ds_conf = torch.where(avg_c >= 0.75, avg_c, torch.zeros_like(avg_c))

        if ds_ow is not None and ds_conf is not None:
            ds_conf = ds_conf.to(device=ds_ow.device)
            if ds_ow.shape != ds_conf.shape:
                raise ValueError(
                    f"Downsampled overlap_weight shape {tuple(ds_ow.shape)} does not match "
                    f"confidence_weight shape {tuple(ds_conf.shape)}"
                )
            return ds_ow * ds_conf
        return ds_ow if ds_ow is not None else ds_conf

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
        confidence_weight = batch.get("confidence_weight")
        if overlap_weight is not None and confidence_weight is not None:
            ow_4d = self._normalize_weight_4d(overlap_weight, "overlap_weight")
            cw_4d = self._normalize_weight_4d(confidence_weight, "confidence_weight").to(
                device=ow_4d.device
            )
            if ow_4d.shape != cw_4d.shape:
                raise ValueError(
                    f"overlap_weight shape {tuple(ow_4d.shape)} does not match "
                    f"confidence_weight shape {tuple(cw_4d.shape)}"
                )
            full_weight: torch.Tensor | None = ow_4d * cw_4d
        elif overlap_weight is not None:
            full_weight = overlap_weight
        else:
            full_weight = confidence_weight

        loss_omr = self.omr_loss(logits, targets, overlap_weight=full_weight)

        # Deep Supervision with 0.4 geometric decay across scales (stroke-preserving + separate conf_w pooling)
        loss_ds = zero
        ds_logits = outputs.get("ds_logits")
        if ds_logits:
            ds_accum = zero
            num_classes = int(logits.shape[1])
            for idx, ds_pred in enumerate(ds_logits):
                weight = self.ds_decay ** (idx + 1)
                ds_size = (ds_pred.shape[-2], ds_pred.shape[-1])
                ds_target = self._downsample_targets_for_ds(
                    targets, ds_size, num_classes=num_classes, scale_idx=idx
                )
                ds_ow = self._downsample_weights_for_ds(overlap_weight, confidence_weight, ds_size)
                ds_accum = ds_accum + weight * self.omr_loss(ds_pred, ds_target, overlap_weight=ds_ow)
            loss_ds = ds_accum

        # Head 2: Geometry loss (gated per-sample by has_geom_gt so pseudo-labeled scans skip it, U-20)
        loss_geom = zero
        geom_targets = batch.get("geom")
        if geom_targets is None:
            geom_targets = batch.get("geom_targets")
        if self.geom_loss_weight > 0.0 and "geom" in outputs and geom_targets is not None:
            loss_geom = self.geom_loss(
                outputs["geom"],
                geom_targets,
                geom_mask=batch.get("geom_mask"),
                has_geom_gt=batch.get("has_geom_gt"),
            )

        # Head 3: Choral CTC text loss (uses width-bucketed text_input_lengths when available, U-15)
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
            in_lengths = outputs.get("text_input_lengths")
            if in_lengths is None:
                in_lengths = batch.get("text_input_lengths")
            loss_text = self.text_loss(
                outputs["char_logits"],
                text_targets,
                target_lengths=batch.get("text_target_lengths"),
                input_lengths=in_lengths,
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
