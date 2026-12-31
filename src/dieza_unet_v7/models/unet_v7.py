"""Top-level DiezaUNetV7Vision, DiezaUNetV7, config loader, and model factory."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from torch import Tensor, nn

from dieza_unet_v7.constants import CHORAL_ALPHABET, GEOM_CHANNELS
from dieza_unet_v7.models.backbone import AnisotropicEncoder, FPNUNetDecoder
from dieza_unet_v7.models.blocks import RepConvBlock
from dieza_unet_v7.models.heads import (
    DeepSupervisionHead,
    DiezaUNetV7TextHead,
    GeometryHead,
    OMRSegmentationHead,
)


class _VisionExportWrapper(nn.Module):
    """Clean ONNX-exportable wrapper around DiezaUNetV7Vision returning tensor or tuple."""

    def __init__(self, vision: DiezaUNetV7Vision) -> None:
        super().__init__()
        self.vision = vision
        self.has_geom = vision.geom_head is not None
        self.has_text = vision.has_text_head

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, ...]:
        out = self.vision(x, return_f4=self.has_text)
        logits = out["logits"]
        if not self.has_geom and not self.has_text:
            return logits
        if self.has_geom and not self.has_text:
            return (logits, out["geom"])
        if self.has_geom and self.has_text:
            return (logits, out["geom"], out["f4"])
        return (logits, out["f4"])


class DiezaUNetV7Vision(nn.Module):
    """Shared vision encoder-decoder + OMR segmentation & optional geometry heads."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 24,
        activation: str = "softmax",
        encoder_channels: Sequence[int] = (48, 96, 192, 384),
        stage_depths: Sequence[int] = (2, 3, 4),
        use_strip_conv: bool = True,
        strip_kernel: int = 15,
        use_rep_blocks: bool = True,
        use_coord_att: bool = True,
        bottleneck_attention_layers: int = 2,
        deep_supervision: bool = True,
        geom_head: bool = False,
        geom_channels: int = len(GEOM_CHANNELS),
        text_head: bool = False,
        mlp_ratio: float = 4.0,
        narrow_d1: bool = False,
        omr_head_refine: bool = True,
        geom_head_refine: bool = True,
        strip_rep_refine: bool = True,
        decoder_coord_att: bool = True,
        use_grn: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.activation = str(activation)
        self.deep_supervision = bool(deep_supervision)
        self.has_text_head = bool(text_head)
        self._ds_stripped = False

        self.encoder = AnisotropicEncoder(
            in_channels=self.in_channels,
            encoder_channels=encoder_channels,
            stage_depths=stage_depths,
            use_strip_conv=use_strip_conv,
            strip_kernel=strip_kernel,
            use_rep_blocks=use_rep_blocks,
            use_coord_att=use_coord_att,
            bottleneck_attention_layers=bottleneck_attention_layers,
            mlp_ratio=mlp_ratio,
            strip_rep_refine=strip_rep_refine,
            use_grn=use_grn,
        )
        self.decoder = FPNUNetDecoder(
            encoder_out_channels=self.encoder.out_channels,
            use_rep_blocks=use_rep_blocks,
            use_coord_att=use_coord_att and decoder_coord_att,
            narrow_d1=narrow_d1,
        )

        c_d1, c_d2, c_d4, c_d8 = self.decoder.out_channels
        self.f4_channels = c_d4

        self.omr_head = OMRSegmentationHead(
            in_channels=c_d1,
            num_classes=self.num_classes,
            activation=self.activation,
            use_rep_blocks=use_rep_blocks,
            use_refine=omr_head_refine,
        )

        self.geom_head: GeometryHead | None = (
            GeometryHead(
                in_channels=c_d1,
                out_channels=int(geom_channels),
                use_rep_blocks=use_rep_blocks,
                use_refine=geom_head_refine,
            )
            if geom_head
            else None
        )

        if self.deep_supervision:
            self.ds_heads: nn.ModuleList | None = nn.ModuleList(
                [
                    DeepSupervisionHead(c_d2, self.num_classes),  # F_2
                    DeepSupervisionHead(c_d4, self.num_classes),  # F_4
                    DeepSupervisionHead(c_d8, self.num_classes),  # F_8
                ]
            )
        else:
            self.ds_heads = None

    def forward(self, x: Tensor, return_f4: bool = False) -> dict[str, Any]:
        feats = self.encoder(x)
        d1, d2, d4, d8 = self.decoder(feats)

        out: dict[str, Any] = {
            "logits": self.omr_head(d1),
        }
        if self.geom_head is not None:
            out["geom"] = self.geom_head(d1)
        if self.has_text_head or return_f4:
            out["f4"] = d4
        if (
            self.training
            and self.deep_supervision
            and not self._ds_stripped
            and self.ds_heads is not None
        ):
            out["ds_logits"] = [
                self.ds_heads[0](d2),
                self.ds_heads[1](d4),
                self.ds_heads[2](d8),
            ]
        return out

    def fuse_for_export(self) -> DiezaUNetV7Vision:
        """Fuse all RepConvBlock layers in-place and permanently strip deep supervision."""
        self.eval()
        for module in self.modules():
            if isinstance(module, RepConvBlock):
                module.fuse()
        self.deep_supervision = False
        self._ds_stripped = True
        self.ds_heads = None
        return self

    def export_wrapper(self) -> nn.Module:
        """Return a clean ONNX-exportable module matching the v6/v7 output tuple contract."""
        return _VisionExportWrapper(self)


class DiezaUNetV7(nn.Module):
    """Full multi-task DiezaUNetV7 model combining Vision backbone/heads and optional TextHead."""

    def __init__(
        self,
        vision: DiezaUNetV7Vision,
        text_head: DiezaUNetV7TextHead | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.text_head = text_head
        self.config: dict[str, Any] = copy.deepcopy(config) if config is not None else {}

    def forward(self, x: Tensor, boxes: Tensor | None = None) -> dict[str, Any]:
        out = self.vision(x, return_f4=(self.text_head is not None))
        if self.text_head is not None and boxes is not None and boxes.numel() > 0:
            char_logits, input_lengths, kpm = self.text_head.forward_with_lengths(out["f4"], boxes)
            out["char_logits"] = char_logits
            out["text_input_lengths"] = input_lengths
            out["text_key_padding_mask"] = kpm
        return out

    def fuse_for_export(self) -> DiezaUNetV7:
        """Fuse all RepConvBlocks in vision (and text head if any) and strip deep supervision."""
        self.vision.fuse_for_export()
        if self.text_head is not None:
            self.text_head.eval()
            for module in self.text_head.modules():
                if isinstance(module, RepConvBlock):
                    module.fuse()
        return self


def load_config(path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML config file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {cfg_path}, got {type(data).__name__}")
    return data


def build_model_from_config(cfg: dict[str, Any] | str | Path) -> DiezaUNetV7:
    """Instantiate DiezaUNetV7 from a loaded YAML dict, flat model dict, or YAML file path."""
    if isinstance(cfg, (str, Path)):
        full_cfg = load_config(cfg)
    else:
        full_cfg = copy.deepcopy(cfg)

    model_cfg = full_cfg.get("model", full_cfg)
    if not isinstance(model_cfg, dict):
        raise TypeError("Config 'model' section must be a mapping.")

    use_text_head = bool(model_cfg.get("text_head", False))
    vision = DiezaUNetV7Vision(
        in_channels=int(model_cfg.get("in_channels", 1)),
        num_classes=int(model_cfg.get("num_classes", 24)),
        activation=str(model_cfg.get("activation", "softmax")),
        encoder_channels=tuple(model_cfg.get("encoder_channels", (48, 96, 192, 384))),
        stage_depths=tuple(model_cfg.get("stage_depths", (2, 3, 4))),
        use_strip_conv=bool(model_cfg.get("use_strip_conv", True)),
        strip_kernel=int(model_cfg.get("strip_kernel", 15)),
        use_rep_blocks=bool(model_cfg.get("use_rep_blocks", True)),
        use_coord_att=bool(model_cfg.get("use_coord_att", True)),
        bottleneck_attention_layers=int(model_cfg.get("bottleneck_attention_layers", 2)),
        deep_supervision=bool(model_cfg.get("deep_supervision", True)),
        geom_head=bool(model_cfg.get("geom_head", False)),
        geom_channels=int(model_cfg.get("geom_channels", len(GEOM_CHANNELS))),
        text_head=use_text_head,
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
        # Stage C1 ablation switches (docs/CLEANUP.md §4); defaults keep the v7.0 topology.
        narrow_d1=bool(model_cfg.get("narrow_d1", False)),
        omr_head_refine=bool(model_cfg.get("omr_head_refine", True)),
        geom_head_refine=bool(model_cfg.get("geom_head_refine", True)),
        strip_rep_refine=bool(model_cfg.get("strip_rep_refine", True)),
        decoder_coord_att=bool(model_cfg.get("decoder_coord_att", True)),
        use_grn=bool(model_cfg.get("use_grn", True)),
    )

    text_head: DiezaUNetV7TextHead | None = None
    if use_text_head:
        roi_size_raw = model_cfg.get("text_roi_size", (16, 160))
        roi_size = (int(roi_size_raw[0]), int(roi_size_raw[1]))
        roi_buckets_raw = model_cfg.get("text_roi_buckets", (48, 96, 192, 384))
        roi_buckets = tuple(int(b) for b in roi_buckets_raw) if roi_buckets_raw else None
        text_head = DiezaUNetV7TextHead(
            in_channels=vision.f4_channels,
            d_model=int(model_cfg.get("text_d_model", 256)),
            num_layers=int(model_cfg.get("text_decoder_layers", 3)),
            nhead=int(model_cfg.get("text_decoder_heads", 8)),
            roi_size=roi_size,
            roi_buckets=roi_buckets,
            feature_stride=int(model_cfg.get("text_feature_stride", 4)),
            vocab_size=int(model_cfg.get("text_vocab_size", len(CHORAL_ALPHABET))),
            dropout=float(model_cfg.get("text_dropout", 0.1)),
        )

    return DiezaUNetV7(vision=vision, text_head=text_head, config=full_cfg)
