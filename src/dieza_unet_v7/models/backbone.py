"""Multi-scale anisotropic encoder and FPN/U-Net decoder for dieza-unet-v7+."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dieza_unet_v7.models.blocks import (
    AxialAttentionBlock,
    CoordAtt,
    RepConvBlock,
    StripConvNeXtBlock,
)


def _make_conv_block(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
    use_rep_blocks: bool = True,
    use_strip: bool = False,
) -> nn.Module:
    if use_rep_blocks:
        return RepConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            use_strip=use_strip,
            activation=True,
        )
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=False),
    )


class SoftConvStem(nn.Module):
    """Subpixel-preserving convolutional stem producing F_1, F_2, and F_4.

    Avoids aggressive patchification so thin staff lines, flags, and Cyrillic 'ё' dots
    remain intact in high-resolution skip features.
    """

    def __init__(
        self,
        in_channels: int,
        c1: int,
        c2: int,
        c4: int,
        use_rep_blocks: bool = True,
    ) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            _make_conv_block(in_channels, c1, stride=1, use_rep_blocks=use_rep_blocks),
            _make_conv_block(c1, c1, stride=1, use_rep_blocks=use_rep_blocks),
        )
        self.stage2 = nn.Sequential(
            _make_conv_block(c1, c2, stride=2, use_rep_blocks=use_rep_blocks),
            _make_conv_block(c2, c2, stride=1, use_rep_blocks=use_rep_blocks),
        )
        self.stage4_down = _make_conv_block(c2, c4, stride=2, use_rep_blocks=use_rep_blocks)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f4 = self.stage4_down(f2)
        return f1, f2, f4


class AnisotropicEncoder(nn.Module):
    """Multi-scale anisotropic encoder producing (F_1, F_2, F_4, F_8, F_16).

    Channel mapping from ``encoder_channels = [C2, C4, C8, C16]``:
      - F_1  (stride 1):  C1 = max(24, C2 // 2)
      - F_2  (stride 2):  C2
      - F_4  (stride 4):  C4
      - F_8  (stride 8):  C8
      - F_16 (stride 16): C16 + bottleneck AxialAttention stack
    """

    def __init__(
        self,
        in_channels: int = 1,
        encoder_channels: Sequence[int] = (48, 96, 192, 384),
        stage_depths: Sequence[int] = (2, 3, 4),
        use_strip_conv: bool = True,
        strip_kernel: int = 15,
        use_rep_blocks: bool = True,
        use_coord_att: bool = True,
        bottleneck_attention_layers: int = 2,
        mlp_ratio: float = 4.0,
        strip_rep_refine: bool = True,
        use_grn: bool = True,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError(f"encoder_channels must have length 4, got {len(encoder_channels)}")
        if len(stage_depths) != 3:
            raise ValueError(f"stage_depths must have length 3 (for F_4, F_8, F_16), got {len(stage_depths)}")

        c2, c4, c8, c16 = (int(c) for c in encoder_channels)
        c1 = max(24, c2 // 2)
        self.out_channels: tuple[int, int, int, int, int] = (c1, c2, c4, c8, c16)

        self.stem = SoftConvStem(
            in_channels=in_channels,
            c1=c1,
            c2=c2,
            c4=c4,
            use_rep_blocks=use_rep_blocks,
        )

        # Stage F_4
        self.stage_f4 = nn.Sequential(
            *[
                StripConvNeXtBlock(
                    dim=c4,
                    strip_kernel=strip_kernel,
                    use_strip_conv=use_strip_conv,
                    use_coord_att=use_coord_att,
                    use_rep_blocks=use_rep_blocks,
                    mlp_ratio=mlp_ratio,
                    use_rep_refine=strip_rep_refine,
                    use_grn=use_grn,
                )
                for _ in range(stage_depths[0])
            ],
            _make_conv_block(c4, c4, stride=1, use_rep_blocks=use_rep_blocks),
        )

        # Downsample F_4 -> F_8 + Stage F_8
        self.down_f8 = _make_conv_block(c4, c8, stride=2, use_rep_blocks=use_rep_blocks)
        self.stage_f8 = nn.Sequential(
            *[
                StripConvNeXtBlock(
                    dim=c8,
                    strip_kernel=strip_kernel,
                    use_strip_conv=use_strip_conv,
                    use_coord_att=use_coord_att,
                    use_rep_blocks=use_rep_blocks,
                    mlp_ratio=mlp_ratio,
                    use_rep_refine=strip_rep_refine,
                    use_grn=use_grn,
                )
                for _ in range(stage_depths[1])
            ],
            _make_conv_block(c8, c8, stride=1, use_rep_blocks=use_rep_blocks),
        )

        # Downsample F_8 -> F_16 + Stage F_16
        self.down_f16 = _make_conv_block(c8, c16, stride=2, use_rep_blocks=use_rep_blocks)
        self.stage_f16 = nn.Sequential(
            *[
                StripConvNeXtBlock(
                    dim=c16,
                    strip_kernel=strip_kernel,
                    use_strip_conv=use_strip_conv,
                    use_coord_att=use_coord_att,
                    use_rep_blocks=use_rep_blocks,
                    mlp_ratio=mlp_ratio,
                    use_rep_refine=strip_rep_refine,
                    use_grn=use_grn,
                )
                for _ in range(stage_depths[2])
            ],
            _make_conv_block(c16, c16, stride=1, use_rep_blocks=use_rep_blocks),
        )

        # Bottleneck Axial Self-Attention layers at F_16
        num_heads = 8 if c16 % 8 == 0 else (4 if c16 % 4 == 0 else 1)
        self.bottleneck_attn = nn.Sequential(
            *[
                AxialAttentionBlock(
                    dim=c16,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(bottleneck_attention_layers)
            ]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        f1, f2, f4_in = self.stem(x)
        f4 = self.stage_f4(f4_in)
        f8 = self.stage_f8(self.down_f8(f4))
        f16 = self.stage_f16(self.down_f16(f8))
        f16 = self.bottleneck_attn(f16)
        return f1, f2, f4, f8, f16


class DecoderStage(nn.Module):
    """Bilinear upsample to exact skip spatial size + skip concat + dual conv fusion."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_rep_blocks: bool = True,
        use_coord_att: bool = True,
    ) -> None:
        super().__init__()
        self.fuse_conv1 = _make_conv_block(
            in_channels + skip_channels,
            out_channels,
            stride=1,
            use_rep_blocks=use_rep_blocks,
        )
        self.fuse_conv2 = _make_conv_block(
            out_channels,
            out_channels,
            stride=1,
            use_rep_blocks=use_rep_blocks,
        )
        self.coord_att: nn.Module = CoordAtt(out_channels) if use_coord_att else nn.Identity()

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x_up = F.interpolate(
            x,
            size=(skip.shape[2], skip.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        h = torch.cat([x_up, skip], dim=1)
        h = self.fuse_conv1(h)
        h = self.fuse_conv2(h)
        return self.coord_att(h)


class FPNUNetDecoder(nn.Module):
    """Feature Pyramid / U-Net decoder reconstructing F_8, F_4, F_2, and full-res F_1."""

    def __init__(
        self,
        encoder_out_channels: Sequence[int],
        use_rep_blocks: bool = True,
        use_coord_att: bool = True,
        narrow_d1: bool = False,
    ) -> None:
        super().__init__()
        c1, c2, c4, c8, c16 = (int(c) for c in encoder_out_channels)
        c_d1 = c1 if narrow_d1 else c2
        self.out_channels: tuple[int, int, int, int] = (c_d1, c2, c4, c8)  # (d1, d2, d4, d8)

        self.up_f8 = DecoderStage(c16, c8, c8, use_rep_blocks=use_rep_blocks, use_coord_att=use_coord_att)
        self.up_f4 = DecoderStage(c8, c4, c4, use_rep_blocks=use_rep_blocks, use_coord_att=use_coord_att)
        self.up_f2 = DecoderStage(c4, c2, c2, use_rep_blocks=use_rep_blocks, use_coord_att=use_coord_att)
        self.up_f1 = DecoderStage(c2, c1, c_d1, use_rep_blocks=use_rep_blocks, use_coord_att=False)

    def forward(
        self,
        features: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        f1, f2, f4, f8, f16 = features
        d8 = self.up_f8(f16, f8)
        d4 = self.up_f4(d8, f4)
        d2 = self.up_f2(d4, f2)
        d1 = self.up_f1(d2, f1)
        return d1, d2, d4, d8
