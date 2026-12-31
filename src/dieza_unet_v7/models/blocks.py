"""Core ONNX-opset-17-safe building blocks for dieza-unet-v7+."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm over dim=1 using pure mean/pow/sqrt (ONNX opset 17 safe)."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Compute statistics, normalization, and affine transform in float32 so FP16
        # never overflows (|x - mean| >= 256 -> var=inf -> zeros, U-08 / U-15).
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        diff = x_f - mean
        var = diff.pow(2).mean(dim=1, keepdim=True)
        x_norm = diff / torch.sqrt(var + self.eps)
        out = x_norm * self.weight.float() + self.bias.float()
        return out.to(dtype=x.dtype)


class GRN(nn.Module):
    """Global Response Normalization (ConvNeXt V2), ONNX opset 17 & FP16/BF16 safe.

    Uses spatial RMS (`sqrt(mean(x^2))`) instead of raw L2 sum so large tiles do not
    overflow in FP16 while remaining scale-equivalent after channel-wise division.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Upcast to float32 for RMS, x * nx, and affine scale/shift so FP16 never overflows
        # (|x| >= 256 -> x^2 = inf; x * nx > 65504 -> inf/nan, U-29).
        x_f = x.float()
        gx = torch.sqrt(torch.mean(x_f.pow(2), dim=(2, 3), keepdim=True) + self.eps)
        nx_f = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        gamma_f = self.gamma.float()
        beta_f = self.beta.float()
        out = gamma_f * (x_f * nx_f) + beta_f + x_f
        return out.to(dtype=x.dtype)


class CoordAtt(nn.Module):
    """Coordinate Attention with dynamic-H/W-safe mean pooling along X and Y axes."""

    def __init__(self, channels: int, reduction: int = 16, min_mid_channels: int = 8) -> None:
        super().__init__()
        mid_channels = max(min_mid_channels, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU(inplace=False)
        self.conv_h = nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        h = x.shape[2]
        x_h = torch.mean(x, dim=3, keepdim=True)  # [B, C, H, 1]
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)  # [B, C, W, 1]

        y = torch.cat([x_h, x_w], dim=2)  # [B, C, H + W, 1]
        y = self.act(self.bn1(self.conv1(y)))

        y_h = y[:, :, :h, :]  # [B, mid, H, 1]
        y_w = y[:, :, h:, :].permute(0, 1, 3, 2)  # [B, mid, 1, W]

        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


def _fuse_conv_bn_double(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[Tensor, Tensor]:
    """Fold Conv2d (no bias) + BatchNorm2d into (weight, bias) in float64."""
    w = conv.weight.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    std = torch.sqrt(var + bn.eps)
    scale = gamma / std
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    if conv.bias is not None:
        b_conv = conv.bias.detach().to(torch.float64)
    else:
        b_conv = torch.zeros_like(mean)
    b_fused = beta + (b_conv - mean) * scale
    return w_fused, b_fused


def _pad_kernel_to(kernel: Tensor, target_k: int) -> Tensor:
    kh, kw = kernel.shape[2], kernel.shape[3]
    pad_h = (target_k - kh) // 2
    pad_w = (target_k - kw) // 2
    if pad_h == 0 and pad_w == 0:
        return kernel
    return F.pad(kernel, [pad_w, pad_w, pad_h, pad_h])


class RepConvBlock(nn.Module):
    """RepVGG-style multi-branch conv block that mathematically fuses into one Conv2d.

    Training branches:
      - 3x3 Conv + BN
      - 1x1 Conv + BN
      - Optional 1xK + Kx1 strip Conv + BN (when ``use_strip=True`` and ``stride == 1``)
      - Identity BN (when ``in_channels == out_channels`` and ``stride == 1``)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        use_strip: bool = False,
        strip_kernel: int = 7,
        activation: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size != 3:
            raise ValueError(f"RepConvBlock expects kernel_size=3, got {kernel_size}")
        if use_strip and (strip_kernel < 3 or strip_kernel % 2 == 0):
            raise ValueError(f"strip_kernel must be an odd integer >= 3, got {strip_kernel}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.use_strip = bool(use_strip and stride == 1)
        self.strip_kernel = strip_kernel
        self.fused = False

        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        if self.use_strip:
            pad_s = strip_kernel // 2
            self.branch_1xk: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(1, strip_kernel),
                    stride=1,
                    padding=(0, pad_s),
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
            self.branch_kx1: nn.Sequential | None = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(strip_kernel, 1),
                    stride=1,
                    padding=(pad_s, 0),
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.branch_1xk = None
            self.branch_kx1 = None

        if in_channels == out_channels and stride == 1:
            self.branch_id: nn.BatchNorm2d | None = nn.BatchNorm2d(in_channels)
        else:
            self.branch_id = None

        self.fused_conv: nn.Conv2d | None = None
        self.act: nn.Module = nn.SiLU(inplace=False) if activation else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        if self.fused:
            assert self.fused_conv is not None
            return self.act(self.fused_conv(x))

        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.branch_1xk is not None:
            out = out + self.branch_1xk(x)
        if self.branch_kx1 is not None:
            out = out + self.branch_kx1(x)
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.act(out)

    def _get_equivalent_kernel_bias(self) -> tuple[Tensor, Tensor]:
        target_k = self.strip_kernel if self.use_strip else self.kernel_size

        w3, b3 = _fuse_conv_bn_double(self.branch_3x3[0], self.branch_3x3[1])
        w1, b1 = _fuse_conv_bn_double(self.branch_1x1[0], self.branch_1x1[1])

        w_total = _pad_kernel_to(w3, target_k) + _pad_kernel_to(w1, target_k)
        b_total = b3 + b1

        if self.branch_1xk is not None:
            w_h, b_h = _fuse_conv_bn_double(self.branch_1xk[0], self.branch_1xk[1])
            w_total = w_total + _pad_kernel_to(w_h, target_k)
            b_total = b_total + b_h

        if self.branch_kx1 is not None:
            w_v, b_v = _fuse_conv_bn_double(self.branch_kx1[0], self.branch_kx1[1])
            w_total = w_total + _pad_kernel_to(w_v, target_k)
            b_total = b_total + b_v

        if self.branch_id is not None:
            bn = self.branch_id
            in_per_group = self.in_channels // self.groups
            id_kernel = torch.zeros(
                (self.out_channels, in_per_group, target_k, target_k),
                dtype=torch.float64,
                device=w_total.device,
            )
            center = target_k // 2
            for i in range(self.out_channels):
                id_kernel[i, i % in_per_group, center, center] = 1.0

            gamma = bn.weight.detach().to(torch.float64)
            beta = bn.bias.detach().to(torch.float64)
            mean = bn.running_mean.detach().to(torch.float64)
            var = bn.running_var.detach().to(torch.float64)
            std = torch.sqrt(var + bn.eps)
            scale = gamma / std
            w_id = id_kernel * scale.reshape(-1, 1, 1, 1)
            b_id = beta - mean * scale
            w_total = w_total + w_id
            b_total = b_total + b_id

        orig_dtype = self.branch_3x3[0].weight.dtype
        return w_total.to(orig_dtype), b_total.to(orig_dtype)

    def fuse(self) -> RepConvBlock:
        """Collapse all parallel branches + BatchNorm2d into a single Conv2d with bias."""
        if self.fused:
            return self

        target_k = self.strip_kernel if self.use_strip else self.kernel_size
        weight, bias = self._get_equivalent_kernel_bias()
        device = weight.device
        dtype = weight.dtype

        fused_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=target_k,
            stride=self.stride,
            padding=target_k // 2,
            groups=self.groups,
            bias=True,
            device=device,
            dtype=dtype,
        )
        with torch.no_grad():
            fused_conv.weight.copy_(weight)
            fused_conv.bias.copy_(bias)

        self.fused_conv = fused_conv
        self.fused = True

        # Remove training branches completely so exported graph / state is clean.
        for attr in ("branch_3x3", "branch_1x1", "branch_1xk", "branch_kx1", "branch_id"):
            if hasattr(self, attr):
                delattr(self, attr)

        return self


class StripConvNeXtBlock(nn.Module):
    """Anisotropic ConvNeXt-V2 block with parallel 7x7 + 1xK + Kx1 DW convs, GRN, and CoordAtt."""

    def __init__(
        self,
        dim: int,
        strip_kernel: int = 15,
        use_strip_conv: bool = True,
        use_coord_att: bool = True,
        use_rep_blocks: bool = True,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 0.1,
        use_rep_refine: bool = True,
        use_grn: bool = True,
    ) -> None:
        super().__init__()
        self.use_strip_conv = use_strip_conv

        self.dw_7x7 = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        if use_strip_conv:
            pad_s = strip_kernel // 2
            self.dw_1xk: nn.Conv2d | None = nn.Conv2d(
                dim, dim, kernel_size=(1, strip_kernel), padding=(0, pad_s), groups=dim, bias=False
            )
            self.dw_kx1: nn.Conv2d | None = nn.Conv2d(
                dim, dim, kernel_size=(strip_kernel, 1), padding=(pad_s, 0), groups=dim, bias=False
            )
        else:
            self.dw_1xk = None
            self.dw_kx1 = None

        self.norm = LayerNorm2d(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.pw1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.act = nn.GELU()
        self.grn: nn.Module = GRN(hidden_dim) if use_grn else nn.Identity()
        self.pw2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)

        self.rep_refine: nn.Module = (
            RepConvBlock(dim, dim, kernel_size=3, stride=1, groups=dim, use_strip=False, activation=False)
            if use_rep_blocks and use_rep_refine
            else nn.Identity()
        )
        self.coord_att: nn.Module = CoordAtt(dim) if use_coord_att else nn.Identity()
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale_init))

    def forward(self, x: Tensor) -> Tensor:
        h = self.dw_7x7(x)
        if self.use_strip_conv and self.dw_1xk is not None and self.dw_kx1 is not None:
            h = h + self.dw_1xk(x) + self.dw_kx1(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.grn(h)
        h = self.pw2(h)
        h = self.rep_refine(h)
        h = self.coord_att(h)
        return x + self.gamma * h


class AxialAttentionBlock(nn.Module):
    """Row & Column Multi-Head Self-Attention block, dynamic H/W & ONNX opset 17 safe.

    Uses Conditional Positional Encoding (depthwise 3x3 conv) plus clamped 1D learnable
    relative positional biases along both row (W) and column (H) axes (U-11).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_rel_dist: int = 64,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.max_rel_dist = int(max_rel_dist)

        # Shift-equivariant dynamic 2D positional encoding
        self.cpe = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

        # 1D relative positional bias tables: [num_heads, 2 * max_rel_dist + 1] (U-11)
        table_len = 2 * self.max_rel_dist + 1
        self.rel_bias_row = nn.Parameter(torch.zeros(num_heads, table_len))
        self.rel_bias_col = nn.Parameter(torch.zeros(num_heads, table_len))

        # Row attention (along W)
        self.norm_row = LayerNorm2d(dim)
        self.qkv_row = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.proj_row = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        # Column attention (along H)
        self.norm_col = LayerNorm2d(dim)
        self.qkv_col = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.proj_col = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        # Feed-forward network
        self.norm_ffn = LayerNorm2d(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.ffn_fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.ffn_dw = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.ffn_act = nn.GELU()
        self.ffn_fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)

        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.proj_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _compute_1d_rel_bias(self, table: Tensor, length: int, device: torch.device) -> Tensor:
        """Build [1, num_heads, L, L] clamped relative positional bias (dynamic L, ONNX opset 17 safe)."""
        pos = torch.arange(length, device=device, dtype=torch.long)
        rel = pos.unsqueeze(1) - pos.unsqueeze(0)  # [L, L] in [-(L-1), +(L-1)]
        rel_idx = torch.clamp(rel, -self.max_rel_dist, self.max_rel_dist) + self.max_rel_dist
        # Gather along last dim of table [H, 2*M+1] -> [H, L*L] -> [1, H, L, L]
        bias = torch.index_select(table, 1, rel_idx.reshape(-1)).reshape(self.num_heads, length, length)
        return bias.unsqueeze(0)

    def _row_attention(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_row(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # [B, C, H, W] -> [B*H, heads, W, head_dim]
        q = q.permute(0, 2, 3, 1).reshape(b * h, w, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.permute(0, 2, 3, 1).reshape(b * h, w, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        v = v.permute(0, 2, 3, 1).reshape(b * h, w, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = torch.matmul(q, k) * self.scale
        scores = scores + self._compute_1d_rel_bias(self.rel_bias_row, w, x.device).to(dtype=scores.dtype)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)  # [B*H, heads, W, head_dim]
        out = out.permute(0, 2, 1, 3).reshape(b, h, w, c).permute(0, 3, 1, 2)
        return self.proj_drop(self.proj_row(out))

    def _col_attention(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_col(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # [B, C, H, W] -> [B*W, heads, H, head_dim]
        q = q.permute(0, 3, 2, 1).reshape(b * w, h, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.permute(0, 3, 2, 1).reshape(b * w, h, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        v = v.permute(0, 3, 2, 1).reshape(b * w, h, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scores = torch.matmul(q, k) * self.scale
        scores = scores + self._compute_1d_rel_bias(self.rel_bias_col, h, x.device).to(dtype=scores.dtype)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)  # [B*W, heads, H, head_dim]
        out = out.permute(0, 2, 1, 3).reshape(b, w, h, c).permute(0, 3, 2, 1)
        return self.proj_drop(self.proj_col(out))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.cpe(x)
        x = x + self._row_attention(self.norm_row(x))
        x = x + self._col_attention(self.norm_col(x))

        h = self.norm_ffn(x)
        h = self.ffn_fc1(h)
        h = self.ffn_dw(h)
        h = self.ffn_act(h)
        h = self.ffn_fc2(h)
        return x + self.proj_drop(h)
