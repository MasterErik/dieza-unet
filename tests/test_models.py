"""Unit tests for dieza-unet-v7+ modular architecture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dieza_unet_v7.constants import CHORAL_ALPHABET, GEOM_CHANNELS, V6_CLASSES, V7_CLASSES
from dieza_unet_v7.models import (
    DiezaUNetV7,
    DiezaUNetV7TextHead,
    DiezaUNetV7Vision,
    RepConvBlock,
    build_model_from_config,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"
ALL_CONFIGS = [
    ("v7_0_base_dropin.yaml", len(V6_CLASSES), False, False),
    ("v7_5_multilabel_base.yaml", len(V7_CLASSES), True, False),
    ("v7_8_multitask_large.yaml", len(V7_CLASSES), True, True),
]


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _make_tiny_vision(geom_head: bool, text_head: bool) -> DiezaUNetV7Vision:
    return DiezaUNetV7Vision(
        in_channels=1,
        num_classes=32 if geom_head else 24,
        activation="sigmoid" if geom_head else "softmax",
        encoder_channels=(16, 32, 48, 64),
        stage_depths=(1, 1, 1),
        use_strip_conv=True,
        strip_kernel=7,
        use_rep_blocks=True,
        use_coord_att=True,
        bottleneck_attention_layers=1,
        deep_supervision=True,
        geom_head=geom_head,
        geom_channels=len(GEOM_CHANNELS),
        text_head=text_head,
        mlp_ratio=2.0,
    )


@pytest.mark.parametrize("cfg_name,expected_classes,has_geom,has_text", ALL_CONFIGS)
def test_all_configs_build_forward_and_backward(
    cfg_name: str,
    expected_classes: int,
    has_geom: bool,
    has_text: bool,
) -> None:
    torch.manual_seed(42)
    cfg = load_config(CONFIG_DIR / cfg_name)
    model = build_model_from_config(cfg)

    assert isinstance(model, DiezaUNetV7)
    assert isinstance(model.vision, DiezaUNetV7Vision)
    assert isinstance(model.config, dict)
    if has_text:
        assert isinstance(model.text_head, DiezaUNetV7TextHead)
    else:
        assert model.text_head is None

    model.train()
    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    boxes = torch.tensor(
        [
            [0.0, 4.0, 8.0, 48.0, 24.0],
            [1.0, 8.0, 16.0, 56.0, 40.0],
            [1.0, 2.0, 32.0, 60.0, 56.0],
        ],
        dtype=torch.float32,
    )

    out = model(x, boxes=boxes if has_text else None)

    assert out["logits"].shape == (2, expected_classes, 64, 64)
    assert ("geom" in out) is has_geom
    if has_geom:
        assert out["geom"].shape == (2, len(GEOM_CHANNELS), 64, 64)

    assert ("f4" in out) is has_text
    assert ("char_logits" in out) is has_text
    if has_text:
        assert out["f4"].shape == (2, model.vision.f4_channels, 16, 16)
        assert out["char_logits"].shape == (3, 40, len(CHORAL_ALPHABET))

    assert "ds_logits" in out
    assert len(out["ds_logits"]) == 3
    assert out["ds_logits"][0].shape == (2, expected_classes, 32, 32)
    assert out["ds_logits"][1].shape == (2, expected_classes, 16, 16)
    assert out["ds_logits"][2].shape == (2, expected_classes, 8, 8)

    # Verify gradient flow through every active branch
    loss = out["logits"].mean()
    loss = loss + sum(ds.mean() for ds in out["ds_logits"])
    if has_geom:
        loss = loss + out["geom"].mean()
    if has_text:
        loss = loss + out["char_logits"].mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0

    # Ensure key submodules received gradients
    encoder_grads = [p.grad for p in model.vision.encoder.parameters() if p.grad is not None]
    assert len(encoder_grads) > 0
    if has_text and model.text_head is not None:
        text_grads = [p.grad for p in model.text_head.parameters() if p.grad is not None]
        assert len(text_grads) > 0
        assert all(torch.isfinite(g).all() for g in text_grads)


def test_dynamic_hw_shapes() -> None:
    torch.manual_seed(0)
    # Test small, rectangular, non-multiple-of-16, and full 768x768 tile sizes
    tiny = _make_tiny_vision(geom_head=True, text_head=True).eval()
    with torch.no_grad():
        for h, w in [(64, 64), (96, 128), (67, 83)]:
            x = torch.randn(1, 1, h, w)
            out = tiny(x)
            assert out["logits"].shape == (1, 32, h, w)
            assert out["geom"].shape == (1, 6, h, w)
            if h % 4 == 0 and w % 4 == 0:
                assert out["f4"].shape == (1, tiny.f4_channels, h // 4, w // 4)

    # Verify full v7.0 Base model on 768x768 tile
    v7_base = build_model_from_config(load_config(CONFIG_DIR / "v7_0_base_dropin.yaml"))
    v7_base.fuse_for_export()
    with torch.no_grad():
        x_tile = torch.randn(1, 1, 768, 768)
        out_tile = v7_base(x_tile)
        assert out_tile["logits"].shape == (1, 24, 768, 768)


@pytest.mark.parametrize(
    "in_c,out_c,stride,groups,use_strip",
    [
        (16, 16, 1, 1, False),
        (16, 16, 1, 1, True),
        (16, 24, 1, 1, True),
        (16, 32, 2, 1, False),
        (16, 16, 1, 16, True),
    ],
)
def test_repconv_block_fuse_numerical_equivalence(
    in_c: int,
    out_c: int,
    stride: int,
    groups: int,
    use_strip: bool,
) -> None:
    torch.manual_seed(123)
    block = RepConvBlock(
        in_channels=in_c,
        out_channels=out_c,
        kernel_size=3,
        stride=stride,
        groups=groups,
        use_strip=use_strip,
        strip_kernel=7,
        activation=True,
    )

    # Populate non-trivial BN running_mean / running_var and affine weights
    block.train()
    for _ in range(3):
        _ = block(torch.randn(2, in_c, 24, 28) * 2.5 + 0.7)
    with torch.no_grad():
        for m in block.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 2.0)
                m.bias.uniform_(-1.0, 1.0)

    block.eval()
    x = torch.randn(2, in_c, 25, 29)
    with torch.no_grad():
        y_before = block(x)

    block.fuse()
    assert block.fused is True
    assert block.fused_conv is not None
    for attr in ("branch_3x3", "branch_1x1", "branch_1xk", "branch_kx1", "branch_id"):
        assert not hasattr(block, attr)

    with torch.no_grad():
        y_after = block(x)

    max_diff = (y_before - y_after).abs().max().item()
    assert max_diff < 1e-5, f"RepConvBlock fuse max_abs_diff={max_diff:.2e} >= 1e-5"

    # Calling fuse() again must be idempotent
    block.fuse()
    with torch.no_grad():
        y_after2 = block(x)
    assert torch.equal(y_after, y_after2)


def test_vision_fuse_for_export_equivalence_and_ds_strip() -> None:
    torch.manual_seed(7)
    vision = _make_tiny_vision(geom_head=True, text_head=True)

    # Train mode: deep supervision present & populate BN stats
    vision.train()
    x_train = torch.randn(2, 1, 64, 64) * 1.8 - 0.3
    out_train = vision(x_train)
    assert "ds_logits" in out_train and len(out_train["ds_logits"]) == 3

    # Eval mode: deep supervision absent
    vision.eval()
    x = torch.randn(1, 1, 64, 80)
    with torch.no_grad():
        out_before = vision(x)
    assert "ds_logits" not in out_before

    # Fuse for export
    vision.fuse_for_export()
    rep_blocks = [m for m in vision.modules() if isinstance(m, RepConvBlock)]
    assert len(rep_blocks) > 0
    assert all(b.fused and not hasattr(b, "branch_3x3") for b in rep_blocks)
    assert vision.deep_supervision is False
    assert vision.ds_heads is None

    with torch.no_grad():
        out_after = vision(x)

    for key in ("logits", "geom", "f4"):
        max_diff = (out_before[key] - out_after[key]).abs().max().item()
        assert max_diff < 1e-4, f"{key} fuse_for_export max_abs_diff={max_diff:.2e} >= 1e-4"

    # Even if switched back to train(), deep supervision stays permanently stripped
    vision.train()
    out_post_train = vision(x_train)
    assert "ds_logits" not in out_post_train


@pytest.mark.parametrize(
    "geom_head,text_head,expected_kind",
    [
        (False, False, "tensor"),
        (True, False, "tuple2_geom"),
        (True, True, "tuple3"),
        (False, True, "tuple2_f4"),
    ],
)
def test_export_wrapper_contracts(geom_head: bool, text_head: bool, expected_kind: str) -> None:
    vision = _make_tiny_vision(geom_head=geom_head, text_head=text_head)
    vision.fuse_for_export()
    wrapper = vision.export_wrapper().eval()
    x = torch.randn(1, 1, 64, 64)

    with torch.no_grad():
        res = wrapper(x)

    if expected_kind == "tensor":
        assert isinstance(res, torch.Tensor)
        assert res.shape == (1, 24, 64, 64)
    elif expected_kind == "tuple2_geom":
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (1, 32, 64, 64)
        assert res[1].shape == (1, 6, 64, 64)
    elif expected_kind == "tuple3":
        assert isinstance(res, tuple) and len(res) == 3
        assert res[0].shape == (1, 32, 64, 64)
        assert res[1].shape == (1, 6, 64, 64)
        assert res[2].shape == (1, vision.f4_channels, 16, 16)
    else:
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (1, 24, 64, 64)
        assert res[1].shape == (1, vision.f4_channels, 16, 16)


def test_text_head_boxes_and_empty() -> None:
    torch.manual_seed(99)
    assert len(CHORAL_ALPHABET) == 263

    text_head = DiezaUNetV7TextHead(
        in_channels=128,
        d_model=128,
        num_layers=2,
        nhead=4,
        roi_size=(16, 160),
        feature_stride=4,
    )
    f4 = torch.randn(2, 128, 32, 48, requires_grad=True)
    boxes = torch.tensor(
        [
            [0.0, 8.0, 12.0, 120.0, 40.0],
            [0.0, 20.0, 60.0, 180.0, 96.0],
            [1.0, 4.0, 16.0, 150.0, 52.0],
            [1.0, 10.0, 80.0, 170.0, 120.0],
        ],
        dtype=torch.float32,
    )

    char_logits = text_head(f4, boxes)
    assert char_logits.dtype == torch.float32
    assert char_logits.shape == (4, 40, 263)

    char_logits.mean().backward()
    assert f4.grad is not None and f4.grad.abs().sum().item() > 0.0

    # Empty boxes returns [0, T, 263]
    empty_boxes = torch.zeros((0, 5), dtype=torch.float32)
    empty_out = text_head(f4.detach(), empty_boxes)
    assert empty_out.shape == (0, 40, 263)

    # Full DiezaUNetV7 skips char_logits when boxes is None or empty
    vision = _make_tiny_vision(geom_head=True, text_head=True)
    full = DiezaUNetV7(
        vision=vision,
        text_head=DiezaUNetV7TextHead(in_channels=vision.f4_channels, d_model=64, num_layers=1, nhead=4),
    ).eval()
    with torch.no_grad():
        out_none = full(torch.randn(1, 1, 64, 64), boxes=None)
        out_empty = full(torch.randn(1, 1, 64, 64), boxes=empty_boxes)
    assert "char_logits" not in out_none
    assert "char_logits" not in out_empty
    assert "f4" in out_none


def test_parameter_counts() -> None:
    m_v70 = build_model_from_config(load_config(CONFIG_DIR / "v7_0_base_dropin.yaml"))
    m_v75 = build_model_from_config(load_config(CONFIG_DIR / "v7_5_multilabel_base.yaml"))
    m_v78 = build_model_from_config(load_config(CONFIG_DIR / "v7_8_multitask_large.yaml"))

    p_v70 = _count_params(m_v70)
    p_v75 = _count_params(m_v75)
    p_v78 = _count_params(m_v78)

    # v7-Base should be within ~10M-30M, and v7-Large strictly larger than Base
    assert 10_000_000 <= p_v70 <= 30_000_000, f"v7.0 Base params={p_v70:,} out of [10M, 30M]"
    assert 10_000_000 <= p_v75 <= 30_000_000, f"v7.5 Base params={p_v75:,} out of [10M, 30M]"
    assert p_v78 > p_v75 > p_v70, f"Expected Large ({p_v78:,}) > v7.5 ({p_v75:,}) > v7.0 ({p_v70:,})"


def test_onnx_opset17_dynamic_hw_export_and_ort_parity(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    vision = _make_tiny_vision(geom_head=True, text_head=True)
    vision.fuse_for_export()
    wrapper = vision.export_wrapper().eval()

    vision_onnx = tmp_path / "vision_tiny.onnx"
    dummy_x = torch.randn(1, 1, 64, 64)
    torch.onnx.export(
        wrapper,
        (dummy_x,),
        str(vision_onnx),
        opset_version=17,
        input_names=["input"],
        output_names=["logits", "geom", "f4"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "logits": {0: "batch", 2: "height", 3: "width"},
            "geom": {0: "batch", 2: "height", 3: "width"},
            "f4": {0: "batch", 2: "h4", 3: "w4"},
        },
        dynamo=False,
    )

    sess = ort.InferenceSession(str(vision_onnx), providers=["CPUExecutionProvider"])
    for h, w in [(64, 64), (96, 128)]:
        x = torch.randn(1, 1, h, w)
        with torch.no_grad():
            pt_logits, pt_geom, pt_f4 = wrapper(x)
        ort_logits, ort_geom, ort_f4 = sess.run(None, {"input": x.numpy()})

        for name, pt_t, ort_a in [
            ("logits", pt_logits, ort_logits),
            ("geom", pt_geom, ort_geom),
            ("f4", pt_f4, ort_f4),
        ]:
            diff = float(np.max(np.abs(pt_t.numpy() - ort_a)))
            assert diff < 1e-4, f"ORT parity failed for {name} on {h}x{w}: max_abs_diff={diff:.2e}"

    # Export and verify DiezaUNetV7TextHead with dynamic N boxes
    text_head = DiezaUNetV7TextHead(
        in_channels=vision.f4_channels,
        d_model=64,
        num_layers=2,
        nhead=4,
        roi_size=(16, 160),
        feature_stride=4,
    ).eval()
    text_onnx = tmp_path / "text_tiny.onnx"
    dummy_f4 = torch.randn(1, vision.f4_channels, 24, 32)
    dummy_boxes = torch.tensor([[0.0, 4.0, 8.0, 96.0, 40.0]], dtype=torch.float32)

    torch.onnx.export(
        text_head,
        (dummy_f4, dummy_boxes),
        str(text_onnx),
        opset_version=17,
        input_names=["f4", "boxes"],
        output_names=["char_logits"],
        dynamic_axes={
            "f4": {0: "batch", 2: "h4", 3: "w4"},
            "boxes": {0: "num_boxes"},
            "char_logits": {0: "num_boxes"},
        },
        dynamo=False,
    )

    text_sess = ort.InferenceSession(str(text_onnx), providers=["CPUExecutionProvider"])
    test_boxes = torch.tensor(
        [
            [0.0, 4.0, 8.0, 96.0, 40.0],
            [0.0, 12.0, 44.0, 116.0, 84.0],
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        pt_chars = text_head(dummy_f4, test_boxes)
    (ort_chars,) = text_sess.run(None, {"f4": dummy_f4.numpy(), "boxes": test_boxes.numpy()})
    assert ort_chars.shape == (2, 40, len(CHORAL_ALPHABET))
    diff_text = float(np.max(np.abs(pt_chars.numpy() - ort_chars)))
    assert diff_text < 1e-4, f"TextHead ORT parity failed: max_abs_diff={diff_text:.2e}"
