"""Task heads for dieza-unet-v7+: OMR segmentation, geometry, deep supervision, and text OCR."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torchvision.ops import roi_align

from dieza_unet_v7.constants import CHORAL_ALPHABET, GEOM_CHANNELS
from dieza_unet_v7.models.blocks import RepConvBlock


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
    """6-channel geometry & association head (slur endpoints, 2D offsets, stem direction)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = len(GEOM_CHANNELS),
        use_rep_blocks: bool = True,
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

    def forward(self, x: Tensor) -> Tensor:
        # x: [N, T, D]
        n, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.reshape(n, t, self.nhead, self.head_dim).permute(0, 2, 1, 3)  # [N, H, T, Dh]
        k = k.reshape(n, t, self.nhead, self.head_dim).permute(0, 2, 3, 1)  # [N, H, Dh, T]
        v = v.reshape(n, t, self.nhead, self.head_dim).permute(0, 2, 1, 3)  # [N, H, T, Dh]

        attn = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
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


class DiezaUNetV7TextHead(nn.Module):
    """Built-in choral lyrics recognition head operating on stride-4 vision features F_4.

    Pipeline:
      1. ``roi_align(f4, boxes, output_size=(H_roi, W_roi), spatial_scale=1/4, aligned=True)``
      2. Strided Conv2d stack downsampling height ``H_roi -> 1`` and width ``W_roi -> T = W_roi // 4``
      3. 1D positional encoding + Transformer Encoder
      4. Linear projection to ``len(CHORAL_ALPHABET)`` (263 classes, index 0 = CTC blank)
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 256,
        num_layers: int = 3,
        nhead: int = 8,
        roi_size: tuple[int, int] = (16, 160),
        feature_stride: int = 4,
        vocab_size: int = len(CHORAL_ALPHABET),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.roi_h = int(roi_size[0])
        self.roi_w = int(roi_size[1])
        self.feature_stride = int(feature_stride)
        self.spatial_scale = 1.0 / float(self.feature_stride)
        self.vocab_size = int(vocab_size)
        self.seq_len = max(1, self.roi_w // 4)

        mid_channels = max(d_model // 2, in_channels)
        # Height: 16 -> 8 -> 4 -> 2 -> 1; Width: 160 -> 80 -> 40 -> 40 -> 40 (T = W_roi // 4)
        self.conv_encoder = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=False),
            nn.Conv2d(mid_channels, d_model, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=False),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=False),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=False),
        )

        max_pos_len = max(256, self.seq_len + 16)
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

    def forward(self, f4: Tensor, boxes: Tensor) -> Tensor:
        """Recognize text sequences for input pixel-coordinate boxes ``[N, 5]``.

        Args:
            f4: Stride-4 feature map of shape ``[B, C_f4, H//4, W//4]``.
            boxes: Float tensor of shape ``[N, 5]`` as ``(batch_idx, x1, y1, x2, y2)``
                in input image pixel coordinates.

        Returns:
            ``char_logits`` tensor of shape ``[N, T, vocab_size]`` (batch-first).
        """
        if not torch.onnx.is_in_onnx_export() and boxes.shape[0] == 0:
            return f4.new_zeros((0, self.seq_len, self.vocab_size))

        boxes_cast = boxes.to(device=f4.device, dtype=f4.dtype)
        roi = roi_align(
            f4,
            boxes_cast,
            output_size=(self.roi_h, self.roi_w),
            spatial_scale=self.spatial_scale,
            aligned=True,
        )  # [N, C_f4, H_roi, W_roi]

        feat = self.conv_encoder(roi)  # [N, D, H', T] (H' == 1 for H_roi == 16)
        feat = feat.mean(dim=2)  # [N, D, T]
        seq = feat.permute(0, 2, 1)  # [N, T, D]

        t = seq.shape[1]
        seq = seq + self.pos_embed[:, :t, :].to(dtype=seq.dtype)

        for layer in self.transformer:
            seq = layer(seq)

        seq = self.norm(seq)
        return self.classifier(seq)  # [N, T, vocab_size]
