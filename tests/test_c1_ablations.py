"""Stage C1 cleanup switches: defaults keep v7.0 weights, every candidate trains and exports."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from dieza_unet_v7.export.onnx_export import export_vision_onnx
from dieza_unet_v7.models.blocks import GRN, CoordAtt, StripConvNeXtBlock
from dieza_unet_v7.models.unet_v7 import build_model_from_config

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = yaml.safe_load((ROOT / "configs/ablations/c1.yaml").read_text(encoding="utf-8"))["variants"]


def _profile_module():
    spec = importlib.util.spec_from_file_location("profile_c1", ROOT / "scripts/profile_c1.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_config() -> dict:
    return {
        "experiment": "tiny",
        "model": {
            "num_classes": 24,
            "encoder_channels": [48, 48, 64, 64],
            "stage_depths": [1, 1, 1],
            "bottleneck_attention_layers": 2,
            "geom_head": True,
        },
    }


@pytest.mark.parametrize("name", list(VARIANTS))
def test_candidate_trains_and_passes_onnx_parity(name: str, tmp_path: Path) -> None:
    model = build_model_from_config(_profile_module().variant_config(_tiny_config(), VARIANTS[name]))
    out = model(torch.rand(2, 1, 64, 64))
    assert out["logits"].shape == (2, 24, 64, 64)
    assert out["geom"].shape == (2, 8, 64, 64)
    out["logits"].mean().backward()
    assert export_vision_onnx(model, tmp_path / "m.onnx")["max_abs_diff"] < 1e-4


def test_switches_remove_exactly_their_blocks() -> None:
    cfg = _tiny_config()
    cfg["model"].update(VARIANTS["c1_all"], geom_head_refine=False)
    vision = build_model_from_config(cfg).vision
    assert vision.decoder.out_channels[0] == vision.encoder.out_channels[0]
    assert isinstance(vision.omr_head.refine, nn.Identity)
    assert isinstance(vision.geom_head.refine, nn.Identity)
    assert not any(isinstance(m, GRN) for m in vision.modules())
    assert not any(isinstance(m, CoordAtt) for m in vision.decoder.modules())
    assert any(isinstance(m, CoordAtt) for m in vision.encoder.modules())
    strips = [m for m in vision.modules() if isinstance(m, StripConvNeXtBlock)]
    assert strips
    assert all(isinstance(m.rep_refine, nn.Identity) for m in strips)


def test_profiler_counts_and_writes_configs(tmp_path: Path) -> None:
    prof = _profile_module()
    assert prof.count_macs(nn.Conv2d(1, 4, 3, padding=1), 8) == 4 * 8 * 8 * 9

    base = build_model_from_config(_tiny_config())
    share, missed = prof.transfer_share(base, base.state_dict())
    assert share == 1.0
    assert missed == {}
    narrow = build_model_from_config(prof.variant_config(_tiny_config(), {"narrow_d1": True}))
    share, missed = prof.transfer_share(narrow, base.state_dict())
    assert 0.5 < share < 1.0
    assert "vision.decoder.up_f1" in missed

    cfg_path = tmp_path / "base.yaml"
    cfg_path.write_text(yaml.safe_dump(_tiny_config()), encoding="utf-8")
    argv = ["--config", str(cfg_path), "--variants", str(ROOT / "configs/ablations/c1.yaml")]
    assert prof.main([*argv, "--only", "no_grn", "--write-configs", str(tmp_path / "out")]) == 0
    written = yaml.safe_load((tmp_path / "out/base_c1_no_grn.yaml").read_text(encoding="utf-8"))
    assert written["model"]["use_grn"] is False
    assert written["experiment"] == "tiny_c1_no_grn"


def test_c1c_variants_and_profiler_native_tile(tmp_path: Path) -> None:
    import json

    prof = _profile_module()
    c1c = yaml.safe_load((ROOT / "configs/ablations/c1c.yaml").read_text(encoding="utf-8"))
    assert c1c["variants"]["geom_head_1x1"] == {"geom_head_refine": False}
    assert c1c["variants"]["bottleneck_attn_half_large"] == {"bottleneck_attention_layers": 2}
    assert c1c["variants"]["bottleneck_attn_half_base"] == {"bottleneck_attention_layers": 1}

    geom_model = build_model_from_config(prof.variant_config(_tiny_config(), c1c["variants"]["geom_head_1x1"]))
    assert isinstance(geom_model.vision.geom_head.refine, nn.Identity)
    out = geom_model(torch.rand(1, 1, 64, 64))
    out["geom"].mean().backward()
    assert export_vision_onnx(geom_model, tmp_path / "g.onnx")["max_abs_diff"] < 1e-4

    large_cfg = {**_tiny_config(), "data": {"tile_size": 1024}}
    large_cfg["model"]["bottleneck_attention_layers"] = 4
    large_path = tmp_path / "large.yaml"
    large_path.write_text(yaml.safe_dump(large_cfg), encoding="utf-8")
    report_path = tmp_path / "rep.json"
    assert prof.main([
        "--config", str(large_path),
        "--variants", str(ROOT / "configs/ablations/c1c.yaml"),
        "--only", "bottleneck_attn_half_large",
        "--no-onnx",
        "--out", str(report_path),
    ]) == 0
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["tile"] == 1024
