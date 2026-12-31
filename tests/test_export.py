"""Unit tests for ONNX opset 17 export, ORT parity, Hann windowing, and tiled inference."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
import torchvision.ops as tv_ops
from PIL import Image
from torch import nn

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dieza_unet_v7.constants import CHORAL_ALPHABET, V6_CLASSES
from dieza_unet_v7.export import (
    TiledOnnxSegmenter,
    compute_seam_diff_metrics,
    export_text_onnx,
    export_vision_onnx,
    make_hann_window_2d,
    save_class_overlay,
    verify_ort_parity,
)


class _DummyFusableVision(nn.Module):
    """Tiny vision module implementing the DiezaUNetV7Vision export contract."""

    def __init__(
        self,
        num_classes: int = 24,
        geom_head: bool = False,
        text_head: bool = False,
        f4_channels: int = 16,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.geom_head = geom_head
        self.text_head = text_head
        self.f4_channels = f4_channels
        self.fused = False
        self.deep_supervision = True

        self.branch3 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.branch1 = nn.Conv2d(1, 8, kernel_size=1, padding=0)
        self.fused_conv: nn.Conv2d | None = None

        self.seg_out = nn.Conv2d(8, num_classes, kernel_size=1)
        self.geom_out = nn.Conv2d(8, 8, kernel_size=1) if geom_head else None
        self.f4_proj = nn.Conv2d(8, f4_channels, kernel_size=3, stride=4, padding=1) if text_head else None

    def fuse_for_export(self) -> _DummyFusableVision:
        if self.fused:
            return self
        fused = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        w1_padded = F.pad(self.branch1.weight, [1, 1, 1, 1])
        with torch.no_grad():
            fused.weight.copy_(self.branch3.weight + w1_padded)
            fused.bias.copy_(self.branch3.bias + self.branch1.bias)
        self.fused_conv = fused
        self.fused = True
        self.deep_supervision = False
        return self

    def forward(self, x: torch.Tensor, return_f4: bool = False) -> dict[str, torch.Tensor]:
        if self.fused and self.fused_conv is not None:
            feat = F.relu(self.fused_conv(x))
        else:
            feat = F.relu(self.branch3(x) + self.branch1(x))

        out: dict[str, torch.Tensor] = {"logits": self.seg_out(feat)}
        if self.geom_out is not None:
            out["geom"] = self.geom_out(feat)
        if (self.text_head or return_f4) and self.f4_proj is not None:
            out["f4"] = self.f4_proj(feat)
        return out

    def export_wrapper(self) -> nn.Module:
        class _Wrapper(nn.Module):
            def __init__(self, model: _DummyFusableVision) -> None:
                super().__init__()
                self.model = model

            def forward(self, x: torch.Tensor):
                res = self.model(x, return_f4=self.model.text_head)
                if self.model.geom_head and self.model.text_head:
                    return res["logits"], res["geom"], res["f4"]
                if self.model.geom_head:
                    return res["logits"], res["geom"]
                if self.model.text_head:
                    return res["logits"], res["f4"]
                return res["logits"]

        return _Wrapper(self)


class _DummyTextHead(nn.Module):
    """Tiny RoIAlign text head matching DiezaUNetV7TextHead contract."""

    def __init__(self, f4_channels: int = 16, vocab_size: int = len(CHORAL_ALPHABET)) -> None:
        super().__init__()
        self.conv = nn.Conv2d(f4_channels, 12, kernel_size=3, padding=1)
        self.fc = nn.Linear(12, vocab_size)

    def forward(self, f4: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        roi = tv_ops.roi_align(f4, boxes, output_size=(8, 32), spatial_scale=1.0 / 4.0, aligned=True)
        feat = F.relu(self.conv(roi)).mean(dim=2).transpose(1, 2)  # [N, 32, 12]
        return self.fc(feat)


def test_export_vision_onnx_single_output_dropin(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(0)
    model = _DummyFusableVision(num_classes=24, geom_head=False, text_head=False)
    out_onnx = tmp_path / "v7_dropin.onnx"

    report = export_vision_onnx(
        model,
        out_onnx,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 64, 64), (1, 1, 128, 160), (2, 1, 96, 128)),
        atol=1e-4,
    )

    # Original model must NOT be mutated by deepcopy fusion
    assert model.fused is False
    assert model.deep_supervision is True

    assert out_onnx.exists()
    assert report["opset"] == 17
    assert report["fused"] is True
    assert report["input_names"] == ["input"]
    assert report["output_names"] == ["logits"]
    assert report["file_size_bytes"] > 0
    assert report["max_abs_diff"] < 1e-4

    onnx_model = onnx.load(str(out_onnx))
    assert any(op.version == 17 for op in onnx_model.opset_import)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name == "input"
    assert sess.get_inputs()[0].shape == ["b", 1, "h", "w"]
    assert [o.name for o in sess.get_outputs()] == ["logits"]
    assert sess.get_outputs()[0].shape == ["b", 24, "h", "w"]


@pytest.mark.parametrize(
    ("geom_head", "text_head", "expected_outputs"),
    [
        (True, False, ["logits", "geom"]),
        (True, True, ["logits", "geom", "f4"]),
        (False, True, ["logits", "f4"]),
    ],
)
def test_export_vision_onnx_multi_output(
    tmp_path: pathlib.Path,
    geom_head: bool,
    text_head: bool,
    expected_outputs: list[str],
) -> None:
    torch.manual_seed(7)
    model = _DummyFusableVision(
        num_classes=32,
        geom_head=geom_head,
        text_head=text_head,
        f4_channels=16,
    )
    out_onnx = tmp_path / f"v7_g{int(geom_head)}_t{int(text_head)}.onnx"

    report = export_vision_onnx(
        model,
        out_onnx,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 64, 64), (1, 1, 128, 160)),
        atol=1e-4,
    )

    assert report["opset"] == 17
    assert report["output_names"] == expected_outputs
    assert report["max_abs_diff"] < 1e-4

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    assert [o.name for o in sess.get_outputs()] == expected_outputs
    outs = sess.run(expected_outputs, {"input": np.random.randn(2, 1, 96, 128).astype(np.float32)})
    out_map = dict(zip(expected_outputs, outs))
    assert out_map["logits"].shape == (2, 32, 96, 128)
    if geom_head:
        assert out_map["geom"].shape == (2, 8, 96, 128)
    if text_head:
        assert out_map["f4"].shape == (2, 16, 24, 32)


def test_export_text_onnx_and_parity(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(11)
    head = _DummyTextHead(f4_channels=16)
    out_onnx = tmp_path / "v7_text.onnx"

    report = export_text_onnx(head, out_onnx, f4_channels=16, opset=17, atol=1e-4)

    assert out_onnx.exists()
    assert report["opset"] == 17
    assert report["input_names"] == ["f4", "boxes"]
    assert report["output_names"] == ["char_logits"]
    assert report["file_size_bytes"] > 0
    assert report["max_abs_diff"] < 1e-4

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["f4", "boxes"]
    assert [o.name for o in sess.get_outputs()] == ["char_logits"]

    # Dynamic batch + dynamic num_boxes smoke test
    f4 = np.random.randn(2, 16, 24, 36).astype(np.float32)
    boxes = np.array([[0, 0, 0, 48, 24], [1, 8, 12, 96, 48]], dtype=np.float32)
    char_logits = sess.run(["char_logits"], {"f4": f4, "boxes": boxes})[0]
    assert char_logits.shape == (2, 32, len(CHORAL_ALPHABET))


def test_verify_ort_parity_catches_mismatch(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(3)
    model = nn.Sequential(nn.Conv2d(1, 4, kernel_size=3, padding=1)).eval()
    out_onnx = tmp_path / "tiny.onnx"
    export_vision_onnx(model, out_onnx, opset=17, fuse=False, verify_shapes=((1, 1, 32, 32),))

    # Mutate weights after export -> parity check MUST fail
    with torch.no_grad():
        model[0].weight.add_(0.5)

    with pytest.raises(AssertionError, match="ORT parity check failed"):
        verify_ort_parity(
            pt_module=model,
            onnx_path=out_onnx,
            sample_inputs=torch.randn(1, 1, 32, 32),
            input_names=["input"],
            output_names=["logits"],
            atol=1e-4,
        )


def test_make_hann_window_2d_properties() -> None:
    win = make_hann_window_2d(768)
    assert win.shape == (768, 768)
    assert win.dtype == np.float32
    assert float(win.min()) == pytest.approx(1e-3, abs=1e-6)
    assert float(win.max()) == pytest.approx(1.0, abs=1e-6)
    # Corners are strictly positive (never divide by zero)
    assert win[0, 0] >= 1e-3
    assert win[0, -1] >= 1e-3
    assert win[-1, 0] >= 1e-3
    assert win[-1, -1] >= 1e-3
    # Symmetry
    assert np.allclose(win, win[::-1, :], atol=1e-6)
    assert np.allclose(win, win[:, ::-1], atol=1e-6)

    rect = make_hann_window_2d((64, 96))
    assert rect.shape == (64, 96)
    assert rect.dtype == np.float32
    assert float(rect.min()) >= 1e-3


def test_tiled_onnx_segmenter_synthetic_and_overlay(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(5)
    model = _DummyFusableVision(num_classes=24, geom_head=False, text_head=False)
    out_onnx = tmp_path / "tiny_v6_like.onnx"
    export_vision_onnx(model, out_onnx, opset=17, fuse=True, verify_shapes=((1, 1, 64, 64),))

    # Create non-multiple-of-32 image spanning multiple 64x64 tiles with 16px overlap
    rng = np.random.default_rng(123)
    img = rng.uniform(0.0, 1.0, size=(110, 135)).astype(np.float32)

    seg_hann = TiledOnnxSegmenter(out_onnx, tile_size=64, overlap=16, blend="hann")
    seg_mean = TiledOnnxSegmenter(out_onnx, tile_size=64, overlap=16, blend="mean")

    res_hann = seg_hann.predict(img)
    res_mean = seg_mean.predict(img)
    res_ab = seg_hann.predict_ab(img)

    assert res_hann["logits"].shape == (24, 110, 135)
    assert res_hann["probs"].shape == (24, 110, 135)
    assert res_hann["pred_classes"].shape == (110, 135)
    assert res_hann["pred_classes"].dtype == np.uint8
    assert np.allclose(res_hann["probs"].sum(axis=0), 1.0, atol=1e-5)
    assert sum(res_hann["class_counts"].values()) == 110 * 135
    assert set(res_hann["class_counts"].keys()) == set(V6_CLASSES)
    assert res_hann["timing_ms"] >= 0.0
    assert res_hann["num_tiles"] == 9  # padded 128x160 -> 3x3 tiles of 64 (step 48)
    assert np.any(res_hann["overlap_mask"])

    # predict_ab must match independent hann and mean runs exactly
    assert np.allclose(res_ab["hann"]["probs"], res_hann["probs"], atol=1e-6)
    assert np.allclose(res_ab["mean"]["probs"], res_mean["probs"], atol=1e-6)
    assert np.array_equal(res_ab["hann"]["pred_classes"], res_hann["pred_classes"])
    assert np.array_equal(res_ab["mean"]["pred_classes"], res_mean["pred_classes"])

    seam = compute_seam_diff_metrics(res_hann, res_mean)
    assert seam["overlap_pixels"] > 0

    overlay_png = tmp_path / "overlay.png"
    save_class_overlay(img, res_hann["pred_classes"], overlay_png)
    assert overlay_png.exists()
    with Image.open(overlay_png) as pil_im:
        assert pil_im.size == (135, 110)
        assert pil_im.mode == "RGB"


@pytest.mark.skipif(
    not (REPO_ROOT / "models" / "dieza-unet-v6.onnx").exists(),
    reason="models/dieza-unet-v6.onnx not present locally",
)
def test_tiled_segmenter_real_v6_smoke(tmp_path: pathlib.Path) -> None:
    model_path = REPO_ROOT / "models" / "dieza-unet-v6.onnx"

    # Synthetic 256x256 score patch: white background (1.0), 5 horizontal staff lines (0.0), noteheads
    patch = np.ones((256, 256), dtype=np.float32)
    for line_idx in range(5):
        y = 80 + line_idx * 20
        patch[y : y + 2, 16:240] = 0.0
    # Draw two notehead blobs + stems
    yy, xx = np.ogrid[:256, :256]
    for cx, cy in ((80, 120), (160, 100)):
        mask = ((xx - cx) / 11.0) ** 2 + ((yy - cy) / 8.0) ** 2 <= 1.0
        patch[mask] = 0.0
        patch[cy - 60 : cy, cx + 9 : cx + 11] = 0.0

    seg = TiledOnnxSegmenter(model_path, tile_size=192, overlap=64, blend="hann")
    ab = seg.predict_ab(patch)
    hann_res = ab["hann"]
    mean_res = ab["mean"]

    assert hann_res["logits"].shape == (24, 256, 256)
    assert hann_res["probs"].shape == (24, 256, 256)
    assert hann_res["pred_classes"].shape == (256, 256)
    assert np.allclose(hann_res["probs"].sum(axis=0), 1.0, atol=1e-4)
    # Model should detect staff lines and noteheads/stems on white=1.0/ink=0.0 synthetic patch
    assert hann_res["class_counts"]["Staff"] > 500
    assert hann_res["class_counts"]["HeadBlack"] > 50
    assert hann_res["class_counts"]["Stem"] > 30

    seam = compute_seam_diff_metrics(hann_res, mean_res)
    assert seam["overlap_pixels"] > 0

    out_png = tmp_path / "v6_smoke_overlay.png"
    save_class_overlay(patch, hann_res["pred_classes"], out_png)
    assert out_png.exists()


def test_real_dieza_unet_v7_vision_and_text_onnx_export(tmp_path: pathlib.Path) -> None:
    """End-to-end export + ORT parity check against real DiezaUNetV7Vision & DiezaUNetV7TextHead."""
    from dieza_unet_v7.models import build_model_from_config

    torch.manual_seed(42)
    cfg = {
        "model": {
            "in_channels": 1,
            "num_classes": 32,
            "activation": "sigmoid",
            "encoder_channels": [16, 32, 64, 96],
            "stage_depths": [1, 1, 1],
            "use_strip_conv": True,
            "strip_kernel": 7,
            "use_rep_blocks": True,
            "use_coord_att": True,
            "bottleneck_attention_layers": 1,
            "deep_supervision": True,
            "geom_head": True,
            "geom_channels": 8,
            "text_head": True,
            "text_d_model": 32,
            "text_decoder_layers": 1,
            "text_decoder_heads": 4,
            "text_roi_size": [8, 32],
            "text_feature_stride": 4,
        }
    }
    model = build_model_from_config(cfg)

    vision_onnx = tmp_path / "real_v7_vision.onnx"
    v_report = export_vision_onnx(
        model,
        vision_onnx,
        opset=17,
        fuse=True,
        verify_shapes=((1, 1, 64, 64), (1, 1, 96, 128)),
        atol=1e-4,
    )
    assert model.vision.deep_supervision is True  # original not mutated
    assert v_report["opset"] == 17
    assert v_report["fused"] is True
    assert v_report["output_names"] == ["logits", "geom", "f4"]
    assert v_report["max_abs_diff"] < 1e-4

    assert model.text_head is not None
    text_onnx = tmp_path / "real_v7_text.onnx"
    t_report = export_text_onnx(
        model.text_head,
        text_onnx,
        f4_channels=model.vision.f4_channels,
        opset=17,
        atol=1e-4,
    )
    assert t_report["opset"] == 17
    assert t_report["mode"] == "roi"
    assert t_report["input_names"] == ["roi", "key_padding_mask"]
    assert t_report["output_names"] == ["char_logits"]
    assert t_report["max_abs_diff"] < 1e-4

    # U-22: TiledOnnxSegmenter in multi-label sigmoid mode outputs lossless mask_u32 + geom + FP16 f4
    seg_ml = TiledOnnxSegmenter(
        vision_onnx, tile_size=64, overlap=16, blend="hann", activation="sigmoid"
    )
    page = np.random.default_rng(19).uniform(0.0, 1.0, size=(96, 112)).astype(np.float32)
    res_ml = seg_ml.predict(page)
    assert res_ml["mask_u32"].shape == (96, 112) and res_ml["mask_u32"].dtype == np.uint32
    assert res_ml["geom"].shape == (8, 96, 112) and res_ml["geom"].dtype == np.float32
    assert res_ml["f4"].shape == (model.vision.f4_channels, 24, 28) and res_ml["f4"].dtype == np.float16


def test_tiled_segmenter_blank_tile_geom_and_all_blank(tmp_path: pathlib.Path) -> None:
    """U-22 (H9): blank tiles emit strong negative geom logits (-10.0) and all-blank pages keep geom/f4."""
    torch.manual_seed(17)
    model = _DummyFusableVision(num_classes=32, geom_head=True, text_head=True, f4_channels=16)
    out_onnx = tmp_path / "v7_blank.onnx"
    export_vision_onnx(model, out_onnx, opset=17, fuse=True, verify_shapes=((1, 1, 64, 64),))

    seg = TiledOnnxSegmenter(out_onnx, tile_size=64, overlap=16, blend="hann", activation="sigmoid")

    # 1. Mixed page: dark ink only in bottom-right tile so top-left tile is skipped as blank
    mixed = np.ones((112, 112), dtype=np.float32)
    mixed[88:110, 88:110] = 0.0
    res_mixed = seg.predict(mixed)
    assert res_mixed["skipped_blank_tiles"] > 0
    assert res_mixed["geom"].shape == (8, 112, 112)
    assert res_mixed["f4"].shape == (16, 28, 28) and res_mixed["f4"].dtype == np.float16
    blank_geom = res_mixed["geom"][:, 8, 8]
    for ch in (0, 1, 6, 7):
        assert blank_geom[ch] == pytest.approx(-10.0, abs=1e-4)
        prob = 1.0 / (1.0 + np.exp(-float(blank_geom[ch])))
        assert prob < 1e-3
    assert np.allclose(blank_geom[2:6], 0.0, atol=1e-6)

    # 2. All-blank page must still emit geom and f4 with negative geom logits
    blank_page = np.ones((96, 112), dtype=np.float32)
    res_blank = seg.predict(blank_page)
    assert res_blank["skipped_blank_tiles"] == res_blank["num_tiles"]
    assert "geom" in res_blank and res_blank["geom"].shape == (8, 96, 112)
    assert "f4" in res_blank and res_blank["f4"].shape == (16, 24, 28) and res_blank["f4"].dtype == np.float16
    assert np.allclose(res_blank["geom"][[0, 1, 6, 7]], -10.0, atol=1e-4)
    assert np.allclose(res_blank["geom"][2:6], 0.0, atol=1e-6)
    assert np.max(1.0 / (1.0 + np.exp(-res_blank["geom"][[0, 1, 6, 7]]))) < 1e-3
    assert np.all(res_blank["f4"] == 0.0)


def test_tiled_segmenter_deferred_blank_jobs_update_f4_weight_and_geom(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U-22 (H9): deferred blank tiles (dynamic output channels) update acc_f4_weight and geom logits."""

    class _FakeIO:
        def __init__(self, name: str, shape: list[object]) -> None:
            self.name = name
            self.shape = shape

    class _FakeDynamicSession:
        def __init__(self, *_args, **_kwargs) -> None:
            self.calls = 0

        def get_inputs(self) -> list[_FakeIO]:
            return [_FakeIO("input", ["b", 1, "h", "w"])]

        def get_outputs(self) -> list[_FakeIO]:
            return [
                _FakeIO("logits", ["b", "c", "h", "w"]),
                _FakeIO("geom", ["b", "g", "h", "w"]),
                _FakeIO("f4", ["b", "f", "h4", "w4"]),
            ]

        def run(self, output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls += 1
            x = feeds["input"]
            _, _, hh, ww = x.shape
            outs = {
                "logits": np.full((1, 32, hh, ww), -2.0, dtype=np.float32),
                "geom": np.full((1, 8, hh, ww), 1.5, dtype=np.float32),
                "f4": np.full((1, 6, hh // 4, ww // 4), 2.0, dtype=np.float32),
            }
            return [outs[name] for name in output_names]

    monkeypatch.setattr(ort, "InferenceSession", _FakeDynamicSession)
    seg = TiledOnnxSegmenter(
        tmp_path / "dynamic_stub.onnx", tile_size=64, overlap=16, blend="mean", activation="sigmoid"
    )

    # 64x128 with step 48 -> tiles at x=0, x=48, x=64. Put ink only at x in [104, 128)
    # so tile 0 (x=0..64) is blank & deferred, tile 1 (x=48..112) runs and overlaps tile 0 on x=[48, 64).
    mixed = np.ones((64, 128), dtype=np.float32)
    mixed[:, 104:128] = 0.0
    res_mixed = seg.predict(mixed)
    assert res_mixed["skipped_blank_tiles"] == 1
    assert res_mixed["geom"].shape == (8, 64, 128)
    assert res_mixed["f4"].shape == (6, 16, 32)
    # Purely blank region x=4 (< 48): geom logits must be -10.0, dx/dy must be 0.0
    assert np.allclose(res_mixed["geom"][[0, 1, 6, 7], :, 4], -10.0, atol=1e-4)
    assert np.allclose(res_mixed["geom"][2:6, :, 4], 0.0, atol=1e-6)
    # Overlap region x4=13 (x=52, covered by blank tile 0 + non-blank tile 1 with equal mean weight 1.0):
    # acc_f4 = 2.0, acc_f4_weight = 2.0 -> 1.0 (NOT 2.0!).
    assert float(res_mixed["f4"][0, 4, 13]) == pytest.approx(1.0, abs=1e-2)

    # All-blank dynamic-channel page must probe once and still emit geom + f4
    res_blank = seg.predict(np.ones((64, 96), dtype=np.float32))
    assert "geom" in res_blank and res_blank["geom"].shape == (8, 64, 96)
    assert "f4" in res_blank and res_blank["f4"].shape == (6, 16, 24) and res_blank["f4"].dtype == np.float16
    assert np.allclose(res_blank["geom"][[0, 1, 6, 7]], -10.0, atol=1e-4)
    assert np.allclose(res_blank["geom"][2:6], 0.0, atol=1e-6)
    assert np.all(res_blank["f4"] == 0.0)


def test_roi_align_numpy_degenerate_and_inverted_boxes() -> None:
    """U-15 (M8): _roi_align_single_numpy matches torchvision.ops.roi_align on degenerate/inverted boxes."""
    from dieza_unet_v7.models.heads import _roi_align_single_numpy

    rng = np.random.default_rng(7)
    feat_np = rng.standard_normal((8, 16, 24)).astype(np.float32)
    feat_t = torch.from_numpy(feat_np).unsqueeze(0)

    tv_cases = [
        ("normal", (4.0, 4.0, 40.0, 20.0)),
        ("subpixel", (4.3, 2.7, 19.9, 15.1)),
        ("degen_x", (10.0, 4.0, 10.0, 20.0)),
        ("degen_y", (4.0, 10.0, 40.0, 10.0)),
        ("degen_both", (10.0, 10.0, 10.0, 10.0)),
        ("invert_x", (40.0, 4.0, 10.0, 20.0)),
        ("invert_y_small", (4.0, 12.0, 40.0, 8.0)),
        ("invert_both", (40.0, 20.0, 10.0, 4.0)),
        ("tiny_x", (10.0, 4.0, 10.1, 20.0)),
        ("tiny_y", (4.0, 10.0, 40.0, 10.1)),
    ]
    for name, (x1, y1, x2, y2) in tv_cases:
        boxes = torch.tensor([[0.0, x1, y1, x2, y2]], dtype=torch.float32)
        pt = tv_ops.roi_align(
            feat_t, boxes, output_size=(4, 8), spatial_scale=0.25, sampling_ratio=0, aligned=True
        )[0].numpy()
        got = _roi_align_single_numpy(feat_np, x1, y1, x2, y2, 4, 8, 0.25)
        assert got.shape == pt.shape and got.dtype == np.float32
        assert np.allclose(got, pt, atol=1e-6), f"{name}: max_diff={np.max(np.abs(got - pt)):.3e}"

    # Larger inverted-y box (where torchvision 0.29 CPU raises RuntimeError: vector too long)
    # must safely clamp roi_height=0 and return finite zeros.
    inv_y = _roi_align_single_numpy(feat_np, 4.0, 20.0, 40.0, 4.0, 4, 8, 0.25)
    assert inv_y.shape == (8, 4, 8) and inv_y.dtype == np.float32
    assert np.all(inv_y == 0.0)


def test_text_head_onnx_parity_with_varied_right_pad_garbage(tmp_path: pathlib.Path) -> None:
    """U-15 (M4): FP32 PyTorch vs ORT parity < 1e-4 and zero sensitivity to right-pad at x >= w_valid."""
    from dieza_unet_v7.models import DiezaUNetV7TextHead

    torch.manual_seed(31)
    head = DiezaUNetV7TextHead(
        in_channels=16,
        d_model=32,
        num_layers=2,
        nhead=4,
        roi_size=(16, 160),
        roi_buckets=(48, 96, 192, 384),
        feature_stride=4,
    ).eval()

    text_onnx = tmp_path / "text_right_pad.onnx"
    report = export_text_onnx(head, text_onnx, f4_channels=16, opset=17, atol=1e-4, mode="roi")
    assert report["max_abs_diff"] < 1e-4

    sess = ort.InferenceSession(str(text_onnx), providers=["CPUExecutionProvider"])
    wrapper = head.export_roi_wrapper().eval()

    rng = np.random.default_rng(99)
    base_roi = rng.standard_normal((2, 16, 16, 96)).astype(np.float32)
    kpm = np.zeros((2, 24), dtype=np.bool_)
    kpm[0, 16:] = True  # w_valid = 64
    kpm[1, 10:] = True  # w_valid = 40

    (ort_base,) = sess.run(["char_logits"], {"roi": base_roi, "key_padding_mask": kpm})
    with torch.no_grad():
        pt_base = wrapper(torch.from_numpy(base_roi), torch.from_numpy(kpm)).numpy()
    assert float(np.max(np.abs(pt_base - ort_base))) < 1e-4

    for fill_val in (50.0, -999.0, 1e4):
        mutated = base_roi.copy()
        mutated[0, :, :, 64:] = fill_val
        mutated[1, :, :, 40:] = -fill_val
        (ort_mut,) = sess.run(["char_logits"], {"roi": mutated, "key_padding_mask": kpm})
        with torch.no_grad():
            pt_mut = wrapper(torch.from_numpy(mutated), torch.from_numpy(kpm)).numpy()
        assert float(np.max(np.abs(pt_mut - ort_mut))) < 1e-4
        assert float(np.max(np.abs(ort_mut - ort_base))) == 0.0
        assert float(np.max(np.abs(pt_mut - pt_base))) == 0.0

    # Even inf / NaN in right-pad at x >= w_valid must produce finite, identical ORT outputs
    nan_inf_roi = base_roi.copy()
    nan_inf_roi[0, :, :, 64:] = np.nan
    nan_inf_roi[1, :, :, 40:] = np.inf
    (ort_nan_inf,) = sess.run(["char_logits"], {"roi": nan_inf_roi, "key_padding_mask": kpm})
    assert np.all(np.isfinite(ort_nan_inf))
    assert float(np.max(np.abs(ort_nan_inf - ort_base))) == 0.0


def test_text_onnx_matches_pytorch_on_every_width_bucket(tmp_path: pathlib.Path) -> None:
    """C2: page features + boxes -> external RoIAlign -> ONNX equals PyTorch for all widths 48..384."""
    from dieza_unet_v7.models import DiezaUNetV7TextHead
    from dieza_unet_v7.models.heads import extract_bucketed_rois_numpy

    buckets = (48, 96, 192, 384)
    torch.manual_seed(53)
    head = DiezaUNetV7TextHead(
        in_channels=16, d_model=32, num_layers=2, nhead=4, roi_buckets=buckets, feature_stride=4
    ).eval()
    text_onnx = tmp_path / "text_all_buckets.onnx"
    report = export_text_onnx(head, text_onnx, f4_channels=16, opset=17, atol=1e-4)
    assert set(report["parity"]) == {"trace_sample", *(f"bucket{b}_n3" for b in buckets)}

    # Box height 16 px keeps width in px == valid RoI width; the last box is wider than the widest bucket
    widths = (3, 30, 48, 50, 96, 100, 190, 192, 200, 380, 384, 600)
    f4 = torch.randn(2, 16, 64, 160, generator=torch.Generator().manual_seed(7))
    boxes = torch.tensor(
        [[i % 2, 4.0, 4.0 + 18 * i, 4.0 + w, 20.0 + 18 * i] for i, w in enumerate(widths)], dtype=torch.float32
    )
    with torch.no_grad():
        want, want_lens, _ = head.forward_with_lengths(f4, boxes)

    sess = ort.InferenceSession(str(text_onnx), providers=["CPUExecutionProvider"])
    seen: dict[int, list[int]] = {}
    for part in extract_bucketed_rois_numpy(f4.numpy(), boxes.numpy(), roi_buckets=buckets):
        (got,) = sess.run(["char_logits"], {"roi": part["roi"], "key_padding_mask": part["key_padding_mask"]})
        seen[int(part["bucket_w"])] = part["indices"].tolist()
        for row, idx in enumerate(part["indices"].tolist()):
            steps = int(part["input_lengths"][row])
            assert steps == int(want_lens[idx])
            assert np.abs(got[row, :steps] - want[idx, :steps].numpy()).max() < 1e-4, f"width {widths[idx]}"
    assert sorted(seen) == list(buckets)
    assert sorted(i for idxs in seen.values() for i in idxs) == list(range(len(widths)))

    # A page without text: nothing to run, and PyTorch returns an empty result of the same layout
    no_boxes = np.zeros((0, 5), dtype=np.float32)
    assert extract_bucketed_rois_numpy(f4.numpy(), no_boxes, roi_buckets=buckets) == []
    assert head(f4, torch.from_numpy(no_boxes)).shape[0] == 0
