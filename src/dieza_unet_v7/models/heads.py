"""Task heads for dieza-unet-v7+: OMR segmentation, geometry, deep supervision, and text OCR."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import roi_align

from dieza_unet_v7.constants import CHORAL_ALPHABET, GEOM_CHANNELS
from dieza_unet_v7.models.blocks import LayerNorm2d, RepConvBlock

DEFAULT_TEXT_ROI_BUCKETS: tuple[int, ...] = (48, 96, 192, 384)


class OMRSegmentationHead(nn.Module):
    """OMR pixel-level segmentation head (24-class softmax-ready or 32-class sigmoid-ready)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        activation: str = "softmax",
        use_rep_blocks: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.activation = activation
        self.refine: nn.Module = (
            RepConvBlock(in_channels, in_channels, kernel_size=3, stride=1, activation=True)
            if use_rep_blocks
            else nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=False),
            )
        )
        self.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.refine(x))


class GeometryHead(nn.Module):
    """8-channel geometry & association head (slur endpoints, separate start/end offsets, stem dir)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = len(GEOM_CHANNELS),
        use_rep_blocks: bool = True,
        heatmap_prior_bias: float = -4.6,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.refine: nn.Module = (
            RepConvBlock(in_channels, in_channels, kernel_size=3, stride=1, activation=True)
            if use_rep_blocks
            else nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.SiLU(inplace=False),
            )
        )
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        # Initialize CenterNet heatmap prior log-odds (-4.6 => p ~= 0.01) atomically with neg_loss.sum() (U-13)
        if self.proj.bias is not None and out_channels >= 2:
            with torch.no_grad():
                self.proj.bias[:2].fill_(float(heatmap_prior_bias))

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.refine(x))


class DeepSupervisionHead(nn.Module):
    """Auxiliary 1x1 classifier used at F_2, F_4, and F_8 during training (stripped at export)."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class ONNXSafeTransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer Encoder layer using pure matmul/softmax for ONNX opset 17 export."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim_feedforward, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """Apply Pre-LN Multi-Head Self-Attention + FFN.

        Args:
            x: Sequence tensor ``[N, T, D]``.
            key_padding_mask: Optional ``bool`` tensor ``[N, T]`` where ``True`` marks padded
                positions to exclude from attention keys (PyTorch convention, U-15).
        """
        # x: [N, T, D]
        n, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.reshape(n, t, self.nhead, self.head_dim).permute(0, 2, 1, 3)  # [N, H, T, Dh]
        k = k.reshape(n, t, self.nhead, self.head_dim).permute(0, 2, 3, 1)  # [N, H, Dh, T]
        v = v.reshape(n, t, self.nhead, self.head_dim).permute(0, 2, 1, 3)  # [N, H, T, Dh]

        scores = torch.matmul(q, k) * self.scale  # [N, H, T, T]
        if key_padding_mask is not None:
            kpm = key_padding_mask.to(device=scores.device, dtype=torch.bool)
            # Guard against all-masked rows (prevents softmax NaN, U-15).
            # Uses pure bool logic (And/Not) so ONNX does not emit Where(bool),
            # which ONNXRuntime CPU does not implement; -1e4 is exact in both FP16 and FP32.
            all_masked = kpm.all(dim=-1, keepdim=True)
            safe_kpm = torch.logical_and(kpm, torch.logical_not(all_masked))
            mask_4d = safe_kpm.unsqueeze(1).unsqueeze(2)  # [N, 1, 1, T]
            fill_val = -1e4
            scores = torch.where(mask_4d, scores.new_full((), fill_val), scores)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v)  # [N, H, T, Dh]
        ctx = ctx.permute(0, 2, 1, 3).reshape(n, t, d)
        x = x + self.drop(self.out_proj(ctx))

        h2 = self.norm2(x)
        h2 = self.fc2(self.drop(self.act(self.fc1(h2))))
        return x + self.drop(h2)


def _build_sinusoidal_pos_encoding(max_len: int, d_model: int) -> Tensor:
    pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


def _choose_roi_width_and_bucket(
    box_w: float,
    box_h: float,
    roi_h: int,
    buckets: Sequence[int],
) -> tuple[int, int]:
    """Compute valid width (rounded up to multiple of 4, >=4) and enclosing bucket W_roi (U-15)."""
    max_b = int(max(buckets))
    aspect = max(float(box_w), 1.0) / max(float(box_h), 1.0)
    raw_w = roi_h * aspect
    w_valid = max(4, min(max_b, int(math.ceil(raw_w / 4.0) * 4)))
    for b in buckets:
        if w_valid <= int(b):
            return w_valid, int(b)
    return max_b, max_b


def split_wide_text_box_by_ink(
    gray_img: np.ndarray,
    box: Sequence[float],
    *,
    max_aspect: float = 24.0,
    ink_thresh: float = 0.85,
) -> list[list[float]]:
    """Split ultra-wide text boxes (w/h > max_aspect, e.g. page-wide titles) at ink valleys (U-15)."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw = x2 - x1
    bh = max(y2 - y1, 1.0)
    if bw / bh <= max_aspect or bw <= 16.0:
        return [[x1, y1, x2, y2]]

    h, w = gray_img.shape[:2]
    ix1, iy1 = max(0, math.floor(x1)), max(0, math.floor(y1))
    ix2, iy2 = min(w, math.ceil(x2)), min(h, math.ceil(y2))
    if ix2 <= ix1 + 4 or iy2 <= iy1 + 1:
        return [[x1, y1, x2, y2]]

    crop = gray_img[iy1:iy2, ix1:ix2]
    arr = crop.astype(np.float32) / 255.0 if crop.dtype == np.uint8 else crop.astype(np.float32)
    ink_col = (arr < ink_thresh).mean(axis=0)  # [bw_int]

    max_chunk_w = max(8.0, bh * (max_aspect * 0.85))
    chunks: list[list[float]] = []
    cur = 0
    total = len(ink_col)
    while cur < total:
        target_end = cur + round(max_chunk_w)
        if target_end >= total:
            chunks.append([float(ix1 + cur), y1, float(ix1 + total), y2])
            break
        # Search for minimum-ink valley in [60%, 100%] of chunk window
        lo = cur + max(4, round(max_chunk_w * 0.6))
        hi = min(total - 1, target_end)
        split_at = lo + int(np.argmin(ink_col[lo : hi + 1]))
        if split_at <= cur:
            split_at = target_end
        chunks.append([float(ix1 + cur), y1, float(ix1 + split_at), y2])
        cur = split_at
    return chunks


def _roi_align_single_numpy(
    feat: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pooled_h: int,
    pooled_w: int,
    spatial_scale: float,
) -> np.ndarray:
    """Exact NumPy RoIAlign matching torchvision.ops.roi_align(aligned=True, sampling_ratio=0) (U-15)."""
    c, h, w = feat.shape
    roi_start_w = float(x1) * spatial_scale - 0.5
    roi_start_h = float(y1) * spatial_scale - 0.5
    roi_end_w = float(x2) * spatial_scale - 0.5
    roi_end_h = float(y2) * spatial_scale - 0.5

    roi_width = max(roi_end_w - roi_start_w, 0.0)
    roi_height = max(roi_end_h - roi_start_h, 0.0)
    # Match torchvision.ops.roi_align(aligned=True, sampling_ratio=0) on degenerate/inverted boxes (U-15 / M8)
    if roi_width <= 0.0 or roi_height <= 0.0:
        return np.zeros((c, pooled_h, pooled_w), dtype=np.float32)
    bin_size_h = roi_height / float(pooled_h)
    bin_size_w = roi_width / float(pooled_w)

    grid_h = max(1, math.ceil(roi_height / float(pooled_h)))
    grid_w = max(1, math.ceil(roi_width / float(pooled_w)))

    ph = np.arange(pooled_h, dtype=np.float64)[:, None]
    iy = np.arange(grid_h, dtype=np.float64)[None, :]
    ys = roi_start_h + ph * bin_size_h + (iy + 0.5) * (bin_size_h / float(grid_h))  # [pooled_h, grid_h]

    pw = np.arange(pooled_w, dtype=np.float64)[:, None]
    ix = np.arange(grid_w, dtype=np.float64)[None, :]
    xs = roi_start_w + pw * bin_size_w + (ix + 0.5) * (bin_size_w / float(grid_w))  # [pooled_w, grid_w]

    ys_flat = ys.reshape(-1)  # [Hy]
    xs_flat = xs.reshape(-1)  # [Wx]

    valid_y = (ys_flat >= -1.0) & (ys_flat <= float(h))
    valid_x = (xs_flat >= -1.0) & (xs_flat <= float(w))

    yc = np.clip(ys_flat, 0.0, max(0.0, float(h - 1)))
    xc = np.clip(xs_flat, 0.0, max(0.0, float(w - 1)))

    y_low = np.floor(yc).astype(np.int64)
    x_low = np.floor(xc).astype(np.int64)
    y_high = np.minimum(y_low + 1, h - 1)
    x_high = np.minimum(x_low + 1, w - 1)

    ly = yc - y_low
    lx = xc - x_low
    hy = 1.0 - ly
    hx = 1.0 - lx

    # Set weights to 0 for out-of-bounds samples
    wy_low = np.where(valid_y, hy, 0.0).astype(np.float32)
    wy_high = np.where(valid_y, ly, 0.0).astype(np.float32)
    wx_low = np.where(valid_x, hx, 0.0).astype(np.float32)
    wx_high = np.where(valid_x, lx, 0.0).astype(np.float32)

    # Bilinear interpolation: [C, Hy, Wx]
    v1 = feat[:, y_low[:, None], x_low[None, :]]
    v2 = feat[:, y_low[:, None], x_high[None, :]]
    v3 = feat[:, y_high[:, None], x_low[None, :]]
    v4 = feat[:, y_high[:, None], x_high[None, :]]

    sampled = (
        v1 * (wy_low[None, :, None] * wx_low[None, None, :])
        + v2 * (wy_low[None, :, None] * wx_high[None, None, :])
        + v3 * (wy_high[None, :, None] * wx_low[None, None, :])
        + v4 * (wy_high[None, :, None] * wx_high[None, None, :])
    )
    return sampled.reshape(c, pooled_h, grid_h, pooled_w, grid_w).mean(axis=(2, 4)).astype(np.float32)


def extract_bucketed_rois_numpy(
    f4: np.ndarray,
    boxes: np.ndarray,
    *,
    roi_h: int = 16,
    roi_buckets: Sequence[int] = DEFAULT_TEXT_ROI_BUCKETS,
    feature_stride: int = 4,
) -> list[dict[str, np.ndarray]]:
    """Extract width-bucketed RoIs + ``key_padding_mask`` in NumPy for external-RoI ONNX (U-15).

    Uses exact ``half_pixel`` (-0.5) and ``sampling_ratio=0`` matching PyTorch ``roi_align``.
    Returns one bucket dict per active width bucket containing:
      - ``indices``: ``int64 [K]`` original box indices
      - ``roi``: ``float32 [K, C_f4, roi_h, W_roi]`` (replicate-padded on the right)
      - ``key_padding_mask``: ``bool [K, T]`` (``True`` = padded timestep, ``T = W_roi // 4``)
      - ``input_lengths``: ``int64 [K]`` valid timestep counts ``W_valid // 4``
      - ``bucket_w``: int ``W_roi``
    """
    f4_f32 = np.asarray(f4, dtype=np.float32)
    boxes_f32 = np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
    if boxes_f32.shape[0] == 0:
        return []

    buckets_sorted = tuple(sorted(int(b) for b in roi_buckets))
    spatial_scale = 1.0 / float(feature_stride)
    grouped: dict[int, list[tuple[int, np.ndarray, int]]] = {}

    for idx, row in enumerate(boxes_f32):
        b_idx = round(float(row[0]))
        x1, y1, x2, y2 = float(row[1]), float(row[2]), float(row[3]), float(row[4])
        w_valid, bucket_w = _choose_roi_width_and_bucket(x2 - x1, y2 - y1, roi_h, buckets_sorted)
        roi_valid = _roi_align_single_numpy(
            f4_f32[b_idx], x1, y1, x2, y2, roi_h, w_valid, spatial_scale
        )
        if w_valid < bucket_w:
            pad_w = bucket_w - w_valid
            roi_padded = np.pad(roi_valid, ((0, 0), (0, 0), (0, pad_w)), mode="edge")
        else:
            roi_padded = roi_valid
        grouped.setdefault(bucket_w, []).append((idx, roi_padded, w_valid // 4))

    results: list[dict[str, np.ndarray]] = []
    for bucket_w in sorted(grouped.keys()):
        items = grouped[bucket_w]
        t_bucket = bucket_w // 4
        indices = np.asarray([it[0] for it in items], dtype=np.int64)
        roi_arr = np.stack([it[1] for it in items], axis=0).astype(np.float32)
        in_lens = np.asarray([it[2] for it in items], dtype=np.int64)
        kpm = np.zeros((len(items), t_bucket), dtype=np.bool_)
        for r_i, t_val in enumerate(in_lens):
            if t_val < t_bucket:
                kpm[r_i, t_val:] = True
        results.append(
            {
                "indices": indices,
                "roi": roi_arr,
                "key_padding_mask": kpm,
                "input_lengths": in_lens,
                "bucket_w": np.int64(bucket_w),
            }
        )
    return results


class _TextRoiExportWrapper(nn.Module):
    """Canonical external-RoI ONNX wrapper: ``(roi [N, C, H_roi, W_roi], key_padding_mask [N, T]) -> char_logits``."""

    def __init__(self, text_head: DiezaUNetV7TextHead) -> None:
        super().__init__()
        self.text_head = text_head

    def forward(self, roi: Tensor, key_padding_mask: Tensor) -> Tensor:
        return self.text_head.forward_from_roi(roi, key_padding_mask=key_padding_mask)


class DiezaUNetV7TextHead(nn.Module):
    """Built-in choral lyrics recognition head operating on stride-4 vision features F_4.

    Pipeline (U-15 / U-16):
      1. Width-bucketed ``roi_align`` in strict ``float32`` (``aligned=True``, ``sampling_ratio=0``,
         ``H_roi=16``, ``W_roi ∈ {48, 96, 192, 384}``, ``W_valid`` rounded up to multiple of 4,
         replicate-padded on the right inside each bucket).
      2. Strided Conv2d + ``LayerNorm2d`` stack downsampling height ``H_roi -> 1`` and width ``W_roi -> T = W_roi // 4``
         (per-pixel channel-only ``LayerNorm2d`` avoids both BatchNorm running-stats drift and
         GroupNorm spatial leakage from right-padded columns into valid timesteps).
      3. 1D positional encoding + ONNX-safe Transformer Encoder with explicit ``key_padding_mask``.
      4. Linear projection to ``len(CHORAL_ALPHABET)`` (index 0 = CTC blank).
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 256,
        num_layers: int = 3,
        nhead: int = 8,
        roi_size: tuple[int, int] = (16, 160),
        roi_buckets: Sequence[int] | None = DEFAULT_TEXT_ROI_BUCKETS,
        feature_stride: int = 4,
        vocab_size: int = len(CHORAL_ALPHABET),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.roi_h = int(roi_size[0])
        self.roi_w = int(roi_size[1])
        self.roi_buckets: tuple[int, ...] = (
            tuple(sorted(int(b) for b in roi_buckets))
            if roi_buckets is not None and len(roi_buckets) > 0
            else (self.roi_w,)
        )
        self.use_width_bucketing = roi_buckets is not None and len(roi_buckets) > 0
        self.feature_stride = int(feature_stride)
        self.spatial_scale = 1.0 / float(self.feature_stride)
        self.vocab_size = int(vocab_size)
        self.seq_len = max(1, self.roi_w // 4)

        mid_channels = max(d_model // 2, in_channels)
        # Height: 16 -> 8 -> 4 -> 2 -> 1; Width: W_roi -> W_roi//2 -> W_roi//4 (T = W_roi // 4)
        self.conv_encoder = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            LayerNorm2d(mid_channels),
            nn.SiLU(inplace=False),
            nn.Conv2d(mid_channels, d_model, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            LayerNorm2d(d_model),
            nn.SiLU(inplace=False),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            LayerNorm2d(d_model),
            nn.SiLU(inplace=False),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            LayerNorm2d(d_model),
            nn.SiLU(inplace=False),
        )

        max_bucket_t = max(1, max(self.roi_buckets) // 4)
        max_pos_len = max(256, max_bucket_t + 16, self.seq_len + 16)
        self.register_buffer(
            "pos_embed",
            _build_sinusoidal_pos_encoding(max_pos_len, d_model),
            persistent=False,
        )

        self.transformer = nn.ModuleList(
            [
                ONNXSafeTransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 4,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, self.vocab_size)

    def export_roi_wrapper(self) -> nn.Module:
        """Return canonical external-RoI ONNX wrapper accepting ``(roi, key_padding_mask)``."""
        return _TextRoiExportWrapper(self)

    def forward_from_roi(
        self,
        roi: Tensor,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Decode pre-extracted RoI features ``[N, C_f4, H_roi, W_roi]`` into ``[N, T, V]``."""
        if key_padding_mask is not None:
            # Zero invalid right-pad columns before every conv stage so padded pixels
            # never leak into valid timesteps via the [4t-11, 4t+11] receptive halo (U-15 / M4).
            # Uses Where(bool, float, float) to also neutralize inf/NaN right-pad values.
            kpm = key_padding_mask.to(device=roi.device, dtype=torch.bool)
            valid_t = torch.logical_not(kpm)  # [N, T]
            n_boxes = kpm.shape[0]
            valid_w4 = valid_t.unsqueeze(-1).expand(-1, -1, 4).reshape(n_boxes, 1, 1, -1)
            valid_w2 = valid_t.unsqueeze(-1).expand(-1, -1, 2).reshape(n_boxes, 1, 1, -1)
            valid_t_4d = valid_t.unsqueeze(1).unsqueeze(2)
            # Stage 0: W -> W//2, Stage 1: W//2 -> T, Stages 2-3: T -> T (bias=False convs)
            stage_masks = (valid_w4, valid_w2, valid_t_4d, valid_t_4d)
            h = roi
            for stage_idx, stage_mask in enumerate(stage_masks):
                base = stage_idx * 3
                h = torch.where(stage_mask, h, h.new_zeros(()))
                h = self.conv_encoder[base + 2](
                    self.conv_encoder[base + 1](self.conv_encoder[base](h))
                )
            feat = h
        else:
            feat = self.conv_encoder(roi)  # [N, D, H', T] (H' == 1 for H_roi == 16)
        feat = feat.mean(dim=2)  # [N, D, T]
        seq = feat.permute(0, 2, 1)  # [N, T, D]

        t = seq.shape[1]
        max_pos_len = self.pos_embed.shape[1]
        if not torch.onnx.is_in_onnx_export() and t > max_pos_len:
            raise ValueError(
                f"TextHead sequence length T={t} (W_roi={roi.shape[-1]}) exceeds "
                f"pos_embed max_pos_len={max_pos_len} (max supported W_roi={max_pos_len * 4})"
            )
        seq = seq + self.pos_embed[:, :t, :].to(device=seq.device, dtype=seq.dtype)

        for layer in self.transformer:
            seq = layer(seq, key_padding_mask=key_padding_mask)

        seq = self.norm(seq)
        return self.classifier(seq)  # [N, T, vocab_size]

    def _roi_align_fp32(
        self,
        f4: Tensor,
        boxes: Tensor,
        output_size: tuple[int, int],
    ) -> Tensor:
        """Run RoIAlign strictly in float32 (aligned=True, sampling_ratio=0) to prevent FP16/BF16 jitter (U-16)."""
        dev_type = f4.device.type if f4.device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            roi_f32 = roi_align(
                f4.float(),
                boxes.to(device=f4.device, dtype=torch.float32),
                output_size=output_size,
                spatial_scale=self.spatial_scale,
                sampling_ratio=0,
                aligned=True,
            )
        return roi_f32.to(dtype=f4.dtype)

    def forward_with_lengths(
        self,
        f4: Tensor,
        boxes: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Width-bucketed forward returning ``(char_logits [N, T_max, V], input_lengths [N], kpm [N, T_max])``."""
        n = int(boxes.shape[0])
        if n == 0:
            empty_logits = f4.new_zeros((0, self.seq_len, self.vocab_size))
            empty_lens = torch.zeros((0,), dtype=torch.long, device=f4.device)
            empty_kpm = torch.zeros((0, self.seq_len), dtype=torch.bool, device=f4.device)
            return empty_logits, empty_lens, empty_kpm

        if not self.use_width_bucketing:
            roi = self._roi_align_fp32(f4, boxes, (self.roi_h, self.roi_w))
            logits = self.forward_from_roi(roi, key_padding_mask=None)
            t = int(logits.shape[1])
            lengths = torch.full((n,), t, dtype=torch.long, device=f4.device)
            kpm = torch.zeros((n, t), dtype=torch.bool, device=f4.device)
            return logits, lengths, kpm

        # Group boxes by (bucket_w, w_valid) so each roi_align & bucket transformer pass is vectorized
        boxes_cpu = boxes.detach().float().cpu().tolist()
        by_bucket: dict[int, dict[int, list[int]]] = {}
        for idx, row in enumerate(boxes_cpu):
            bw = float(row[3]) - float(row[1])
            bh = float(row[4]) - float(row[2])
            w_valid, bucket_w = _choose_roi_width_and_bucket(bw, bh, self.roi_h, self.roi_buckets)
            by_bucket.setdefault(bucket_w, {}).setdefault(w_valid, []).append(idx)

        max_t = max(b // 4 for b in by_bucket)
        out_logits = f4.new_zeros((n, max_t, self.vocab_size))
        out_lengths = torch.zeros((n,), dtype=torch.long, device=f4.device)
        out_kpm = torch.ones((n, max_t), dtype=torch.bool, device=f4.device)

        for bucket_w, width_groups in by_bucket.items():
            t_bucket = bucket_w // 4
            bucket_indices: list[int] = []
            bucket_rois: list[Tensor] = []
            bucket_t_valid: list[int] = []

            for w_valid, orig_indices in width_groups.items():
                idx_t = torch.tensor(orig_indices, dtype=torch.long, device=f4.device)
                sub_boxes = boxes.index_select(0, idx_t)
                roi_v = self._roi_align_fp32(f4, sub_boxes, (self.roi_h, w_valid))
                if w_valid < bucket_w:
                    roi_v = F.pad(roi_v, (0, bucket_w - w_valid, 0, 0), mode="replicate")
                bucket_rois.append(roi_v)
                bucket_indices.extend(orig_indices)
                bucket_t_valid.extend([w_valid // 4] * len(orig_indices))

            roi_batch = torch.cat(bucket_rois, dim=0)  # [K, C_f4, H_roi, bucket_w]
            t_valid_t = torch.tensor(bucket_t_valid, dtype=torch.long, device=f4.device)
            t_arange = torch.arange(t_bucket, device=f4.device).unsqueeze(0)
            kpm_bucket = t_arange >= t_valid_t.unsqueeze(1)  # True = padded

            logits_bucket = self.forward_from_roi(roi_batch, key_padding_mask=kpm_bucket)  # [K, t_bucket, V]
            b_idx_t = torch.tensor(bucket_indices, dtype=torch.long, device=f4.device)
            out_logits[b_idx_t, :t_bucket, :] = logits_bucket.to(dtype=out_logits.dtype)
            out_lengths[b_idx_t] = t_valid_t
            out_kpm[b_idx_t, :t_bucket] = kpm_bucket

        return out_logits, out_lengths, out_kpm

    def forward(self, f4: Tensor, boxes: Tensor) -> Tensor:
        """Recognize text sequences for input pixel-coordinate boxes ``[N, 5]``.

        Args:
            f4: Stride-4 feature map of shape ``[B, C_f4, H//4, W//4]``.
            boxes: Float tensor of shape ``[N, 5]`` as ``(batch_idx, x1, y1, x2, y2)``
                in input image pixel coordinates.

        Returns:
            ``char_logits`` tensor of shape ``[N, T, vocab_size]`` (batch-first).
        """
        if torch.onnx.is_in_onnx_export():
            # Legacy single-size trace fallback; prefer export_roi_wrapper() for width-bucketed ONNX!
            roi = self._roi_align_fp32(f4, boxes, (self.roi_h, self.roi_w))
            return self.forward_from_roi(roi, key_padding_mask=None)

        char_logits, _, _ = self.forward_with_lengths(f4, boxes)
        return char_logits
