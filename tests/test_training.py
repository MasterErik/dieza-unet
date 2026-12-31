"""Comprehensive unit tests for dieza_unet_v7.training, scripts/train.py, and Colab notebook."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from dieza_unet_v7.constants import (
    CHAR_TO_ID,
    CHORAL_ALPHABET,
    CTC_BLANK,
    RARE_TRACKED_CLASSES,
    TEXT_UNK,
    V6_CLASSES,
    V7_CLASSES,
)
from dieza_unet_v7.models import build_model_from_config, load_config
from dieza_unet_v7.training import (
    ChoralCTCLoss,
    DiezaMultiTaskLoss,
    DiezaTrainer,
    FocalTverskyLoss,
    GeometryHeadLoss,
    ModelEMA,
    composite_checkpoint_score,
    compute_cer_wer,
    compute_class_iou,
    compute_rare_miou,
    ctc_greedy_decode,
    edit_distance,
    encode_text_targets,
    evaluate_geometry_predictions,
    evaluate_predicted_box_ocr,
    measure_system_tile_coverage,
)
from dieza_unet_v7.training.trainer import _resolve_precision, _select_text_rois_with_quota

# ---------------------------------------------------------------------------
# 1. FocalTverskyLoss tests
# ---------------------------------------------------------------------------


def test_focal_tversky_softmax_and_overlap_weight():
    torch.manual_seed(0)
    loss_fn = FocalTverskyLoss(mode="softmax", alpha=0.3, beta=0.7, gamma=2.0)

    logits = torch.randn(2, 24, 16, 16, requires_grad=True)
    targets = torch.randint(0, 24, (2, 16, 16), dtype=torch.long)
    overlap_weight = torch.ones(2, 16, 16, dtype=torch.float32)
    overlap_weight[:, 4:8, 4:8] = 3.0

    loss_plain = loss_fn(logits, targets)
    loss_weighted = loss_fn(logits, targets, overlap_weight=overlap_weight)

    assert torch.isfinite(loss_plain) and loss_plain.item() > 0.0
    assert torch.isfinite(loss_weighted) and loss_weighted.item() > 0.0
    assert not torch.isclose(loss_plain, loss_weighted)

    # 4D one-hot targets must match 3D class index targets closely
    targets_oh = torch.nn.functional.one_hot(targets, num_classes=24).permute(0, 3, 1, 2).float()
    loss_oh = loss_fn(logits, targets_oh, overlap_weight=overlap_weight)
    assert torch.isclose(loss_weighted, loss_oh, atol=1e-5)

    loss_weighted.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_focal_tversky_sigmoid_multilabel_and_amp_stability():
    torch.manual_seed(1)
    loss_fn = FocalTverskyLoss(mode="sigmoid", alpha=0.3, beta=0.7, gamma=2.0)

    # Overlapping multi-label targets (e.g., Staff + Slur + Dynamic on same pixels)
    targets = torch.zeros(2, 32, 16, 16, dtype=torch.float32)
    targets[:, 1, 2:14, :] = 1.0   # Staff
    targets[:, 24, 4:12, 4:12] = 1.0  # Slur
    targets[:, 27, 6:10, 6:10] = 1.0  # Dynamic
    overlap_weight = torch.where(targets[:, 1:].sum(dim=1) >= 2, 3.0, 1.0)

    # Extreme FP16 logits to test AMP numerical stability
    logits_fp16 = (torch.randn(2, 32, 16, 16) * 12.0).to(torch.float16).requires_grad_(True)
    loss_fp16 = loss_fn(logits_fp16, targets, overlap_weight=overlap_weight)
    assert torch.isfinite(loss_fp16) and loss_fp16.dtype == torch.float32
    loss_fp16.backward()
    assert logits_fp16.grad is not None and torch.isfinite(logits_fp16.grad).all()

    # BF16 check
    logits_bf16 = (torch.randn(2, 32, 16, 16) * 12.0).to(torch.bfloat16).requires_grad_(True)
    loss_bf16 = loss_fn(logits_bf16, targets, overlap_weight=overlap_weight)
    assert torch.isfinite(loss_bf16) and loss_bf16.dtype == torch.float32

    # Perfect prediction yields lower loss than wrong prediction
    good_logits = torch.where(targets > 0.5, torch.tensor(6.0), torch.tensor(-6.0))
    bad_logits = -good_logits
    assert loss_fn(good_logits, targets) < loss_fn(bad_logits, targets)

    with pytest.raises(ValueError):
        FocalTverskyLoss(mode="invalid")


# ---------------------------------------------------------------------------
# 2. GeometryHeadLoss tests
# ---------------------------------------------------------------------------


def test_geometry_head_loss_channels_and_masking():
    torch.manual_seed(2)
    loss_fn = GeometryHeadLoss(smooth_l1_beta=0.1, stem_pos_weight=15.0)

    geom_targets = torch.zeros(2, 8, 16, 16, dtype=torch.float32)
    # Channel 0, 1: slur start/end peaks
    geom_targets[0, 0, 4, 4] = 1.0
    geom_targets[0, 1, 4, 12] = 1.0
    geom_targets[1, 0, 8, 3] = 1.0
    # Channel 2, 3: start offsets; 4, 5: end offsets
    geom_targets[0, 2, 4, 4] = 0.5
    geom_targets[0, 3, 4, 4] = -0.25
    geom_targets[0, 4, 4, 12] = -0.5
    geom_targets[0, 5, 4, 12] = 0.25
    # Channel 6, 7: stem_up / stem_down
    geom_targets[:, 6, 2:10, 6] = 1.0
    geom_targets[:, 7, 6:14, 10] = 1.0

    geom_mask = torch.zeros(2, 2, 16, 16, dtype=torch.float32)
    geom_mask[0, 0, 4, 4] = 1.0
    geom_mask[0, 1, 4, 12] = 1.0

    geom_logits = torch.randn(2, 8, 16, 16, requires_grad=True)
    loss_val = loss_fn(geom_logits, geom_targets, geom_mask=geom_mask)
    assert torch.isfinite(loss_val) and loss_val.item() > 0.0
    loss_val.backward()
    assert geom_logits.grad is not None and torch.isfinite(geom_logits.grad).all()

    # Modifying unmasked offset channels (2:6) MUST NOT affect the loss
    with torch.no_grad():
        perturbed = geom_logits.detach().clone()
        perturbed[1, 2:6, :, :] += 50.0  # batch 1 has geom_mask == 0 everywhere
        perturbed[0, 2:4, 4, 12] += 50.0  # end pixel does not affect start mask
        perturbed[0, 4:6, 4, 4] += 50.0   # start pixel does not affect end mask
        loss_a = loss_fn(geom_logits.detach(), geom_targets, geom_mask=geom_mask)
        loss_b = loss_fn(perturbed, geom_targets, geom_mask=geom_mask)
        assert torch.isclose(loss_a, loss_b, atol=1e-6)

    # Empty heatmaps with bias=-4.6 init must use neg_loss.sum() cleanly without explosion (U-13)
    empty_targets = torch.zeros(1, 8, 8, 8)
    empty_mask = torch.zeros(1, 2, 8, 8)
    empty_logits = torch.full((1, 8, 8, 8), -4.6, requires_grad=True)
    loss_empty = loss_fn(empty_logits, empty_targets, geom_mask=empty_mask)
    assert torch.isfinite(loss_empty) and 0.0 < loss_empty.item() < 1.0
    loss_empty.backward()
    assert empty_logits.grad is not None and torch.isfinite(empty_logits.grad).all()

    # has_geom_gt=False must zero ENTIRE GeometryHeadLoss (including neg_loss & stem_loss, U-20 / #12)
    gated_zero = loss_fn(
        geom_logits.detach(),
        geom_targets,
        geom_mask=geom_mask,
        has_geom_gt=torch.tensor([False, False]),
    )
    assert gated_zero.item() == pytest.approx(0.0, abs=1e-7)


# ---------------------------------------------------------------------------
# 3. ChoralCTCLoss + greedy decode tests
# ---------------------------------------------------------------------------


def test_choral_ctc_loss_and_greedy_decode_roundtrip():
    with pytest.raises(ValueError):
        ChoralCTCLoss(label_smoothing=0.1)

    ctc = ChoralCTCLoss(label_smoothing=0.0)
    assert ctc.label_smoothing == 0.0

    # Must preserve Cyrillic ё, Church-Slavonic ѣ/ѳ/ѵ, European diacritics ł/é, and repeated chars
    choral_strings = [
        "ёлка",
        "вѣра",
        "ѳеодоръ",
        "мѵро",
        "słońce",
        "Più élan",
        "Аллилуія",
    ]
    targets, target_lengths = encode_text_targets(choral_strings)
    assert target_lengths.tolist() == [len(s) for s in choral_strings]
    assert targets.numel() == sum(len(s) for s in choral_strings)

    # Construct synthetic logits [N, T, V] with CTC blanks separating repeated letters
    vocab_size = len(CHORAL_ALPHABET)
    max_t = 32
    n = len(choral_strings)
    logits = torch.full((n, max_t, vocab_size), -10.0, dtype=torch.float32)
    blank_id = CHAR_TO_ID[CTC_BLANK]
    logits[:, :, blank_id] = 10.0  # default blank everywhere

    for i, text in enumerate(choral_strings):
        t_pos = 0
        for ch in text:
            cid = CHAR_TO_ID[ch]
            # Emit character for 2 frames (testing collapse) followed by a blank frame
            logits[i, t_pos : t_pos + 2, blank_id] = -10.0
            logits[i, t_pos : t_pos + 2, cid] = 10.0
            t_pos += 3

    decoded = ctc_greedy_decode(logits)
    assert decoded == choral_strings

    # U-17: TEXT_UNK decodes to single char '\ufffd' (not 5-char '<unk>') and input_lengths trims right-pad
    unk_logits = torch.full((1, 4, vocab_size), -10.0)
    unk_logits[0, 0, CHAR_TO_ID[TEXT_UNK]] = 10.0
    unk_logits[0, 1, blank_id] = 10.0
    unk_logits[0, 2, CHAR_TO_ID["ё"]] = 10.0
    unk_logits[0, 3, CHAR_TO_ID["а"]] = 10.0
    assert ctc_greedy_decode(unk_logits) == ["\ufffdёа"]
    assert ctc_greedy_decode(unk_logits, input_lengths=[3]) == ["\ufffdё"]

    # Loss & backward pass (both string targets and encoded targets, plus FP16 input)
    logits_req = logits.clone().requires_grad_(True)
    loss_from_str = ctc(logits_req, choral_strings)
    loss_from_ids = ctc(logits_req, targets, target_lengths)
    assert torch.isfinite(loss_from_str) and loss_from_str.item() >= 0.0
    assert torch.isclose(loss_from_str, loss_from_ids, atol=1e-6)
    loss_from_str.backward()
    assert logits_req.grad is not None and torch.isfinite(logits_req.grad).all()

    logits_fp16 = torch.randn(2, 24, vocab_size, dtype=torch.float16, requires_grad=True)
    loss_fp16 = ctc(logits_fp16, ["ёжъ", "вѣра"])
    assert torch.isfinite(loss_fp16) and loss_fp16.dtype == torch.float32


# ---------------------------------------------------------------------------
# 4. DiezaMultiTaskLoss tests
# ---------------------------------------------------------------------------


def test_multitask_loss_deep_supervision_geom_and_text():
    cfg = load_config(REPO_ROOT / "configs" / "v7_8_multitask_large.yaml")
    criterion = DiezaMultiTaskLoss(cfg)

    b, c, h, w = 2, 32, 32, 32
    logits = torch.randn(b, c, h, w, requires_grad=True)
    ds_logits = [
        torch.randn(b, c, h // 2, w // 2, requires_grad=True),
        torch.randn(b, c, h // 4, w // 4, requires_grad=True),
    ]
    geom = torch.randn(b, 8, h, w, requires_grad=True)
    char_logits = torch.randn(2, 24, len(CHORAL_ALPHABET), requires_grad=True)

    mask = torch.zeros(b, c, h, w)
    mask[:, 0] = 1.0
    mask[:, 9, 4:10, 4:10] = 1.0   # Sharp
    mask[:, 24, 4:10, 4:10] = 1.0  # Slur overlapping Sharp
    geom_gt = torch.zeros(b, 8, h, w)
    geom_gt[0, 0, 5, 5] = 1.0
    geom_mask = torch.zeros(b, 2, h, w)
    geom_mask[0, 0, 5, 5] = 1.0

    outputs = {"logits": logits, "ds_logits": ds_logits, "geom": geom, "char_logits": char_logits}
    batch = {
        "mask": mask,
        "geom": geom_gt,
        "geom_mask": geom_mask,
        "text_targets": ["ёлка", "вѣра"],
    }

    res = criterion(outputs, batch)
    assert set(res.keys()) == {"loss", "loss_omr", "loss_ds", "loss_geom", "loss_text"}
    for k, v in res.items():
        assert torch.isfinite(v), f"{k} is not finite"
        assert v.item() > 0.0, f"{k} expected > 0"

    # Verify exact 0.4 geometric decay on deep supervision with stroke-preserving pooling
    ow_full = criterion._resolve_overlap_weight(batch, mask)
    expected_ds = (
        0.4 * criterion.omr_loss(
            ds_logits[0],
            criterion._downsample_targets_for_ds(mask, (h // 2, w // 2), num_classes=c, scale_idx=0),
            overlap_weight=criterion._downsample_weights_for_ds(ow_full, None, (h // 2, w // 2)),
        )
        + 0.16 * criterion.omr_loss(
            ds_logits[1],
            criterion._downsample_targets_for_ds(mask, (h // 4, w // 4), num_classes=c, scale_idx=1),
            overlap_weight=criterion._downsample_weights_for_ds(ow_full, None, (h // 4, w // 4)),
        )
    )
    assert torch.isclose(res["loss_ds"], expected_ds.detach(), atol=1e-5)

    res["loss"].backward()
    assert logits.grad is not None and geom.grad is not None and char_logits.grad is not None
    assert all(d.grad is not None for d in ds_logits)

    # U-09 / U-20 (#8): separate pooling prevents 1 confident pixel (3.0) from rescuing 63 uncertain pixels (0.0)
    ow_cell = torch.ones(1, 8, 8)
    ow_cell[0, 0, 0] = 3.0
    cw_cell = torch.zeros(1, 8, 8)
    cw_cell[0, 0, 0] = 1.0
    ds_w = criterion._downsample_weights_for_ds(ow_cell, cw_cell, (1, 1))
    assert ds_w is not None and float(ds_w.item()) == 0.0

    # U-10: sigmoid FocalTverskyLoss excludes BG from Tversky averaging by default
    assert criterion.omr_loss.do_bg is False
    assert FocalTverskyLoss(mode="softmax").do_bg is True


def test_multitask_loss_mixed_weight_ndim_b2():
    """U-09 (H4): mixed [B, H, W] and [B, 1, H, W] weights never broadcast to [B, B, H, W]."""
    torch.manual_seed(7)
    b, h, w = 2, 32, 32

    for activation, num_classes in (("softmax", 24), ("sigmoid", 32)):
        cfg = {
            "model": {"num_classes": num_classes, "activation": activation},
            "data": {"overlap_pixel_weight": 3.0 if activation == "sigmoid" else 1.0},
            "train": {"ds_weight_decay": 0.4},
        }
        criterion = DiezaMultiTaskLoss(cfg)

        logits = torch.randn(b, num_classes, h, w, requires_grad=True)
        ds_logits = [
            torch.randn(b, num_classes, h // 2, w // 2, requires_grad=True),
            torch.randn(b, num_classes, h // 4, w // 4, requires_grad=True),
            torch.randn(b, num_classes, h // 8, w // 8, requires_grad=True),
        ]
        if activation == "softmax":
            mask = torch.zeros(b, h, w, dtype=torch.long)
            mask[:, 4:10, 4:10] = 9
            mask[1, 16:20, :] = 1
        else:
            mask = torch.zeros(b, num_classes, h, w, dtype=torch.float32)
            mask[:, 0] = 1.0
            mask[:, 9, 4:10, 4:10] = 1.0
            mask[:, 24, 4:10, 4:10] = 1.0

        ow_3d = torch.ones(b, h, w, dtype=torch.float32)
        ow_3d[0, 4:10, 4:10] = 3.0
        cw_3d = torch.ones(b, h, w, dtype=torch.float32)
        cw_3d[1, 0:8, 0:8] = 0.0

        outputs = {"logits": logits, "ds_logits": ds_logits}
        ref = criterion(outputs, {"mask": mask, "overlap_weight": ow_3d, "confidence_weight": cw_3d})
        mix_a = criterion(
            outputs, {"mask": mask, "overlap_weight": ow_3d, "confidence_weight": cw_3d.unsqueeze(1)}
        )
        mix_b = criterion(
            outputs, {"mask": mask, "overlap_weight": ow_3d.unsqueeze(1), "confidence_weight": cw_3d}
        )

        for key in ("loss", "loss_omr", "loss_ds"):
            assert torch.isfinite(mix_a[key]) and torch.isfinite(mix_b[key])
            assert torch.isclose(mix_a[key], ref[key], atol=1e-6), f"{activation} mix_a {key}"
            assert torch.isclose(mix_b[key], ref[key], atol=1e-6), f"{activation} mix_b {key}"

        ds_w_a = criterion._downsample_weights_for_ds(ow_3d, cw_3d.unsqueeze(1), (h // 8, w // 8))
        ds_w_b = criterion._downsample_weights_for_ds(ow_3d.unsqueeze(1), cw_3d, (h // 8, w // 8))
        assert ds_w_a is not None and ds_w_a.shape == (b, 1, h // 8, w // 8)
        assert ds_w_b is not None and ds_w_b.shape == (b, 1, h // 8, w // 8)
        assert torch.allclose(ds_w_a, ds_w_b)

        mix_a["loss"].backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        assert all(d.grad is not None and torch.isfinite(d.grad).all() for d in ds_logits)

        with pytest.raises(ValueError, match="overlap_weight"):
            criterion._downsample_weights_for_ds(torch.ones(b, 2, h, w), cw_3d, (h // 2, w // 2))
        with pytest.raises(ValueError, match="does not match"):
            criterion(
                outputs,
                {"mask": mask, "overlap_weight": ow_3d, "confidence_weight": torch.ones(b + 1, 1, h, w)},
            )


def test_downsample_targets_ds_one_eighth_preserves_thin_strokes():
    """U-09 (M5): at 1/8 scale, >= 0.25 density threshold applies only to Staff (1)."""
    num_classes = len(V7_CLASSES)
    h, w = 64, 64
    ds_size = (h // 8, w // 8)

    # 3D softmax path
    t3 = torch.zeros(1, h, w, dtype=torch.long)
    t3[0, 0, :] = 1       # 1 px Staff line -> 8/64 = 0.125 < 0.25 (suppressed at 1/8)
    t3[0, 16:18, :] = 1   # 2 px interior Staff line -> 16/64 = 0.25 (kept at 1/8)
    t3[0, 35, 35] = 18    # 1 px Dot in cell (4, 4) -> 1/64 (kept via max pool)
    t3[0, 43, 43] = 24    # 1 px Slur in cell (5, 5) -> 1/64 (kept via max pool)
    out3 = DiezaMultiTaskLoss._downsample_targets_for_ds(t3, ds_size, num_classes=num_classes, scale_idx=2)
    assert out3.shape == (1, *ds_size)
    assert int((out3[0, 0] == 1).sum().item()) == 0
    assert int((out3[0, 2] == 1).sum().item()) == ds_size[1]
    assert int(out3[0, 4, 4].item()) == 18
    assert int(out3[0, 5, 5].item()) == 24

    # 4D sigmoid path
    t4 = torch.zeros(1, num_classes, h, w, dtype=torch.float32)
    t4[0, 0] = 1.0
    t4[0, 1, 0, :] = 1.0
    t4[0, 1, 16:18, :] = 1.0
    t4[0, 18, 35, 35] = 1.0
    t4[0, 24, 43, 43] = 1.0
    t4[0, 0] = (1.0 - t4[0, 1:].max(dim=0).values).clamp(0.0, 1.0)
    out4 = DiezaMultiTaskLoss._downsample_targets_for_ds(t4, ds_size, num_classes=num_classes, scale_idx=2)
    assert out4.shape == (1, num_classes, *ds_size)
    assert float(out4[0, 1, 0].sum().item()) == 0.0
    assert float(out4[0, 1, 2].sum().item()) == float(ds_size[1])
    assert float(out4[0, 18, 4, 4].item()) == 1.0
    assert float(out4[0, 24, 5, 5].item()) == 1.0
    expected_bg = (1.0 - out4[:, 1:].max(dim=1, keepdim=True).values).clamp(0.0, 1.0)
    assert torch.allclose(out4[:, 0:1], expected_bg)

    # 4D edge case with only BG + Staff channels (C=2)
    t2 = torch.zeros(1, 2, h, w, dtype=torch.float32)
    t2[0, 1, 0, :] = 1.0
    t2[0, 1, 16:18, :] = 1.0
    t2[0, 0] = 1.0 - t2[0, 1]
    out2 = DiezaMultiTaskLoss._downsample_targets_for_ds(t2, ds_size, num_classes=2, scale_idx=2)
    assert out2.shape == (1, 2, *ds_size)
    assert float(out2[0, 1, 0].sum().item()) == 0.0
    assert float(out2[0, 1, 2].sum().item()) == float(ds_size[1])


def test_focal_tversky_softmax_3d_accuracy_without_float64(monkeypatch: pytest.MonkeyPatch):
    """U-30 (M6): 3D softmax avoids float64 allocation and cancellation at 512x512."""
    torch.manual_seed(11)
    b, c, h, w = 1, 24, 512, 512
    logits_base = torch.randn(b, c, h, w, dtype=torch.float32) * 2.0
    logits_base[:, 0] += 10.0  # strongly imbalanced BG (~0.9999)
    targets = torch.zeros(b, h, w, dtype=torch.long)
    targets[:, ::20, :] = 1
    targets[:, 5:10, 5:10] = 9
    targets[:, 20, 20] = 18
    ow = torch.ones(b, h, w, dtype=torch.float32)
    ow[:, 5:10, 5:10] = 3.0

    # Pure FN-sensitive Tversky reference in float64 (alpha=0, beta=1, focal_weight=0)
    with torch.no_grad():
        lp64 = torch.nn.functional.log_softmax(logits_base.double(), dim=1)
        p64 = lp64.exp()
        oh64 = torch.nn.functional.one_hot(targets, c).permute(0, 3, 1, 2).double()
        w64 = ow.unsqueeze(1).double()
        tp_ref = (p64 * w64 * oh64).sum(dim=(0, 2, 3))
        fp_ref = (p64 * w64 * (1.0 - oh64)).sum(dim=(0, 2, 3))
        fn_ref = ((1.0 - p64) * w64 * oh64).sum(dim=(0, 2, 3))
        fn_only_ref = (1.0 - (tp_ref + 1.0) / (tp_ref + fn_ref + 1.0)).mean()
        comb_tv_ref = (1.0 - (tp_ref + 1.0) / (tp_ref + 0.3 * fp_ref + 0.7 * fn_ref + 1.0)).mean()

    # Forbid any float64 conversion or saved tensor inside FocalTverskyLoss
    orig_to = torch.Tensor.to
    saw_float64: list[str] = []

    def _checked_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        dtype_arg = kwargs.get("dtype")
        if args and isinstance(args[0], torch.dtype):
            dtype_arg = args[0]
        if dtype_arg == torch.float64:
            saw_float64.append("to(float64)")
        return orig_to(self, *args, **kwargs)

    def _pack(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.float64:
            saw_float64.append("saved(float64)")
        return t

    monkeypatch.setattr(torch.Tensor, "to", _checked_to)
    fn_only_loss = FocalTverskyLoss(
        mode="softmax", alpha=0.0, beta=1.0, focal_weight=0.0, tversky_weight=1.0, smooth=1.0
    )
    comb_loss_fn = FocalTverskyLoss(
        mode="softmax", alpha=0.3, beta=0.7, gamma=2.0, focal_weight=0.0, tversky_weight=1.0, smooth=1.0
    )

    logits_fn = logits_base.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        val_fn_only = fn_only_loss(logits_fn, targets, overlap_weight=ow)
        val_fn_only.backward()
    assert not saw_float64, f"Unexpected float64 usage: {saw_float64}"
    rel_err_fn_loss = abs(float(val_fn_only.detach().double() - fn_only_ref)) / float(fn_only_ref.abs())
    assert rel_err_fn_loss < 1e-5
    assert logits_fn.grad is not None and torch.isfinite(logits_fn.grad).all()

    logits_comb = logits_base.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        val_comb = comb_loss_fn(logits_comb, targets, overlap_weight=ow)
        val_comb.backward()
    assert not saw_float64, f"Unexpected float64 usage: {saw_float64}"
    assert abs(float(val_comb.detach().double() - comb_tv_ref)) < 1e-6
    assert logits_comb.grad is not None and torch.isfinite(logits_comb.grad).all()

    # Unweighted path matches 4D one-hot reference too
    targets_oh = torch.nn.functional.one_hot(targets, c).permute(0, 3, 1, 2).float()
    val_unw = comb_loss_fn(logits_base, targets)
    val_unw_oh = comb_loss_fn(logits_base, targets_oh)
    assert torch.isclose(val_unw, val_unw_oh, atol=1e-6)

    # All-BG target isolates FN catastrophic cancellation (old f32 sub gives ~1.67e-2 rel err)
    targets_bg = torch.zeros(b, h, w, dtype=torch.long)
    with torch.no_grad():
        lp64_bg = torch.nn.functional.log_softmax(logits_base.double(), dim=1)
        p64_bg = lp64_bg.exp()
        tp_bg = p64_bg[:, 0].sum()
        fn_bg = (1.0 - p64_bg[:, 0]).sum()
        # Classes 1..C-1 have tp=fn=0 -> tversky=1.0, so mean(1-tversky) == bg_err / C
        bg_fn_ref = (1.0 - (tp_bg + 1.0) / (tp_bg + fn_bg + 1.0)) / c
    logits_bg = logits_base.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        val_bg = fn_only_loss(logits_bg, targets_bg)
        val_bg.backward()
    assert not saw_float64, f"Unexpected float64 usage: {saw_float64}"
    bg_rel_err = abs(float(val_bg.detach().double() - bg_fn_ref)) / float(bg_fn_ref.abs())
    assert bg_rel_err < 1e-5
    assert logits_bg.grad is not None and torch.isfinite(logits_bg.grad).all()


# ---------------------------------------------------------------------------
# 5. Metrics tests
# ---------------------------------------------------------------------------


def test_metrics_iou_rare_excludes_bg_and_multilabel():
    # Single-label 24 classes: BG (0), Staff (1), Sharp (9), Flat (10)
    targets = torch.zeros(1, 4, 4, dtype=torch.long)
    targets[0, 0, :] = 1   # Staff: 4 px
    targets[0, 1, :2] = 9  # Sharp: 2 px
    targets[0, 2, :2] = 10  # Flat: 2 px

    preds = targets.clone()
    preds[0, 1, 1] = 0  # Miss 1 of 2 Sharp px -> Sharp IoU = 1/2 = 0.5
    # Flat exact -> Flat IoU = 1.0

    ious = compute_class_iou(preds, targets, num_classes=len(V6_CLASSES), multilabel=False)
    assert ious["Sharp"] == pytest.approx(0.5)
    assert ious["Flat"] == pytest.approx(1.0)
    assert "BG" in ious

    # mIoU_rare averages strictly over present RARE_TRACKED_CLASSES (Sharp=0.5, Flat=1.0 -> 0.75)
    rare_miou = compute_rare_miou(ious)
    assert rare_miou == pytest.approx(0.75)

    # Mutating BG IoU MUST NEVER affect compute_rare_miou
    ious_bg_zero = {**ious, "BG": 0.0}
    ious_bg_one = {**ious, "BG": 1.0}
    assert compute_rare_miou(ious_bg_zero) == pytest.approx(rare_miou)
    assert compute_rare_miou(ious_bg_one) == pytest.approx(rare_miou)
    assert "BG" not in RARE_TRACKED_CLASSES

    # Multi-label 32 classes with overlapping Slur (24) and Dynamic (27) on same pixel
    ml_target = torch.zeros(1, len(V7_CLASSES), 4, 4, dtype=torch.float32)
    ml_target[0, 24, 0, 0:2] = 1.0  # Slur
    ml_target[0, 27, 0, 0:2] = 1.0  # Dynamic overlapping Slur
    ml_pred = ml_target.clone()
    ml_pred[0, 27, 0, 1] = 0.0  # Dynamic IoU = 1/2 = 0.5, Slur IoU = 1.0

    ml_ious = compute_class_iou(ml_pred, ml_target, num_classes=len(V7_CLASSES), multilabel=True)
    assert ml_ious["Slur"] == pytest.approx(1.0)
    assert ml_ious["Dynamic"] == pytest.approx(0.5)
    assert compute_rare_miou(ml_ious) == pytest.approx(0.75)


def test_metrics_cer_wer_and_composite_score():
    assert edit_distance("ёлка", "ёлка") == 0
    assert edit_distance("вѣра", "вера") == 1
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3

    exact = compute_cer_wer(["Поётъ хоръ", "Słońce"], ["Поётъ хоръ", "Słońce"])
    assert exact["cer"] == pytest.approx(0.0)
    assert exact["wer"] == pytest.approx(0.0)

    # 1 char substitution in "вѣра" (4 chars) + 0 in "хоръ" (4 chars) -> CER = 1/8 = 0.125
    # 1 wrong word out of 2 words -> WER = 1/2 = 0.5
    m = compute_cer_wer(["вера хоръ"], ["вѣра хоръ"])
    assert m["cer"] == pytest.approx(1.0 / 9.0)
    assert m["wer"] == pytest.approx(0.5)

    # Composite checkpoint score
    assert composite_checkpoint_score(0.82, cer_text=None) == pytest.approx(0.82)
    assert composite_checkpoint_score(0.80, cer_text=0.10) == pytest.approx(0.6 * 0.80 + 0.4 * 0.90)


# ---------------------------------------------------------------------------
# 6. ModelEMA tests
# ---------------------------------------------------------------------------


def test_model_ema_update_and_state_dict_roundtrip():
    torch.manual_seed(3)
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4))
    ema = ModelEMA(model, decay=0.9)

    assert not ema.module.training
    assert all(not p.requires_grad for p in ema.module.parameters())

    orig_w = model[0].weight.detach().clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
        # Run a forward pass in train mode to mutate BatchNorm running stats
        model.train()
        _ = model(torch.randn(2, 1, 8, 8))

    ema.update(model)
    d = 2.0 / 11.0  # first update of the ramp: (1 + n) / (10 + n)
    expected_w = d * orig_w + (1.0 - d) * (orig_w + 1.0)
    assert torch.allclose(ema.module[0].weight, expected_w, atol=1e-6)
    assert torch.allclose(ema.module[1].running_mean, model[1].running_mean)
    assert ema.num_updates == 1
    assert not ema.module.training

    # Save & restore state_dict
    sd = ema.state_dict()
    ema2 = ModelEMA(nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4)), decay=0.5)
    ema2.load_state_dict(sd)
    assert ema2.decay == pytest.approx(0.9)
    assert ema2.num_updates == 1
    assert torch.allclose(ema2.module[0].weight, ema.module[0].weight)
    assert not ema2.module.training


# ---------------------------------------------------------------------------
# 7. DiezaTrainer 2-step train + val + checkpoint resume tests
# ---------------------------------------------------------------------------


class _TinyDummyMultiTaskModel(nn.Module):
    """Tiny fast dummy model matching the DiezaUNetV7 contract for trainer unit tests."""

    def __init__(self, num_classes: int = 32, with_geom: bool = True, with_text: bool = True):
        super().__init__()
        self.with_geom = with_geom
        self.with_text = with_text
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU())
        self.omr_head = nn.Conv2d(16, num_classes, 1)
        self.ds_head = nn.Conv2d(16, num_classes, 1)
        self.geom_head = nn.Conv2d(16, 8, 1) if with_geom else None
        self.text_proj = nn.Linear(16, len(CHORAL_ALPHABET)) if with_text else None

    def forward(self, x: torch.Tensor, boxes: torch.Tensor | None = None) -> dict[str, Any]:
        feat = self.stem(x)
        out: dict[str, Any] = {"logits": self.omr_head(feat)}
        if self.training:
            half = nn.functional.avg_pool2d(feat, 2)
            out["ds_logits"] = [self.ds_head(half)]
        if self.geom_head is not None:
            out["geom"] = self.geom_head(feat)
        if self.text_proj is not None and boxes is not None and boxes.numel() > 0:
            n = boxes.shape[0]
            pooled = feat.mean(dim=(2, 3))  # [B, 16]
            b_idx = boxes[:, 0].long().clamp(0, x.shape[0] - 1)
            box_feats = pooled[b_idx].unsqueeze(1).expand(n, 16, 16)  # [N, T=16, 16]
            out["char_logits"] = self.text_proj(box_feats)  # [N, T=16, V]
        return out


class _TinySynthDataset(Dataset):
    def __init__(self, n: int = 4, num_classes: int = 32, multilabel: bool = True):
        self.n = n
        self.num_classes = num_classes
        self.multilabel = multilabel

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, Any]:
        h, w = 16, 16
        img = torch.rand(1, h, w)
        if self.multilabel:
            mask = torch.zeros(self.num_classes, h, w)
            mask[0] = 1.0
            mask[9, 2:6, 2:6] = 1.0   # Sharp
            mask[24, 4:8, 4:8] = 1.0  # Slur overlapping Sharp
        else:
            mask = torch.zeros(h, w, dtype=torch.long)
            mask[2:6, 2:6] = 9
        geom = torch.zeros(8, h, w)
        geom[0, 3, 3] = 1.0
        geom[2, 3, 3] = 0.2
        geom_mask = torch.zeros(2, h, w)
        geom_mask[0, 3, 3] = 1.0
        return {
            "image": img,
            "mask": mask,
            "geom": geom,
            "geom_mask": geom_mask,
            "boxes": torch.tensor([[0.0, 2.0, 2.0, 14.0, 12.0]], dtype=torch.float32),
            "text_targets": ["ёлка" if idx % 2 == 0 else "вѣра"],
        }


def _tiny_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    boxes = []
    texts = []
    for i, item in enumerate(items):
        b = item["boxes"].clone()
        b[:, 0] = float(i)
        boxes.append(b)
        texts.extend(item["text_targets"])
    return {
        "image": torch.stack([it["image"] for it in items]),
        "mask": torch.stack([it["mask"] for it in items]),
        "geom": torch.stack([it["geom"] for it in items]),
        "geom_mask": torch.stack([it["geom_mask"] for it in items]),
        "boxes": torch.cat(boxes, dim=0),
        "text_targets": texts,
    }


def test_dieza_trainer_two_step_loop_and_resume_roundtrip(tmp_path: pathlib.Path):
    torch.manual_seed(4)
    cfg = {
        "experiment": "unit_test_multitask",
        "model": {
            "num_classes": 32,
            "activation": "sigmoid",
            "geom_head": True,
            "text_head": True,
        },
        "data": {"overlap_pixel_weight": 3.0},
        "train": {
            "precision": "fp32",
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 1,
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "ema_decay": 0.9,
            "geom_loss_weight": 0.5,
            "text_loss_weight": 0.8,
            "text_label_smoothing": 0.0,
        },
    }

    ds = _TinySynthDataset(n=4, num_classes=32, multilabel=True)
    train_loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_tiny_collate)
    val_loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_tiny_collate)

    visual_calls: list[int] = []

    def _vis_cb(ema_mod, epoch, out_dir, val_metrics):
        visual_calls.append(epoch)

    out_dir = tmp_path / "run1"
    model = _TinyDummyMultiTaskModel(num_classes=32, with_geom=True, with_text=True)
    trainer = DiezaTrainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=out_dir,
        device="cpu",
        visual_callback=_vis_cb,
        visual_every=1,
    )

    summary = trainer.fit(epochs=1, max_train_steps=2, max_val_steps=2)
    assert trainer.global_step == 2
    assert visual_calls == [0]
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "history.jsonl").exists()
    assert summary["history"][0]["cer"] is not None
    assert summary["history"][0]["wer"] is not None

    # Resume into a brand new trainer instance for epoch 2
    model_resumed = _TinyDummyMultiTaskModel(num_classes=32, with_geom=True, with_text=True)
    trainer2 = DiezaTrainer(
        model=model_resumed,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=out_dir,
        device="cpu",
    )
    ckpt = trainer2.resume_from(out_dir / "last.pt")
    assert ckpt["epoch"] == 0
    assert trainer2.start_epoch == 1
    assert trainer2.global_step == 2
    assert trainer2.best_score == pytest.approx(trainer.best_score)

    # Verify EMA weights restored identically
    for p1, p2 in zip(trainer.ema.module.parameters(), trainer2.ema.module.parameters()):
        assert torch.allclose(p1, p2)

    summary2 = trainer2.fit(epochs=2, max_train_steps=2, max_val_steps=2)
    assert trainer2.global_step == 4
    assert len(summary2["history"]) == 1
    assert summary2["history"][0]["epoch"] == 1


def test_dieza_trainer_grad_accum_and_phase1_softmax_score(tmp_path: pathlib.Path):
    torch.manual_seed(5)
    cfg = {
        "experiment": "unit_test_phase1",
        "model": {
            "num_classes": 24,
            "activation": "softmax",
            "geom_head": False,
            "text_head": False,
        },
        "train": {
            "precision": "fp32",
            "epochs": 1,
            "batch_size": 2,
            "grad_accum": 2,
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "ema_decay": 0.9,
        },
    }
    ds = _TinySynthDataset(n=4, num_classes=24, multilabel=False)
    train_loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_tiny_collate)
    val_loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_tiny_collate)

    model = _TinyDummyMultiTaskModel(num_classes=24, with_geom=False, with_text=False)
    trainer = DiezaTrainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=tmp_path / "phase1",
        device="cpu",
    )
    summary = trainer.fit(epochs=1, max_train_steps=2, max_val_steps=2)
    # 2 micro-steps with grad_accum=2 => exactly 1 optimizer & EMA step
    assert trainer.global_step == 1
    assert trainer.ema.num_updates == 1
    rec = summary["history"][0]
    assert rec["cer"] is None
    assert rec["score"] == pytest.approx(rec["miou_rare"])


def test_pretrained_transfer_xpu_precision_and_extra_metrics(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    # U-31: Intel XPU BF16 precision resolution
    monkeypatch.setattr(torch.xpu, "is_bf16_supported", lambda *_: True, raising=False)
    assert _resolve_precision(torch.device("xpu"), "bf16") == (torch.bfloat16, True, False)
    monkeypatch.setattr(torch.xpu, "is_bf16_supported", lambda *_: False, raising=False)
    assert _resolve_precision(torch.device("xpu"), "bf16") == (torch.float16, True, True)
    assert _resolve_precision(torch.device("cpu"), "bf16") == (torch.float32, False, False)

    # U-18: v7.0_base -> v7.5_base warm-start via load_pretrained_weights
    cfg70 = {
        "model": {
            "in_channels": 1, "num_classes": 24, "activation": "softmax",
            "encoder_channels": [16, 32, 48, 64], "stage_depths": [1, 1, 1],
            "strip_kernel": 7, "bottleneck_attention_layers": 2,
            "deep_supervision": True, "geom_head": False, "text_head": False,
        },
        "train": {"precision": "fp32", "epochs": 1},
    }
    cfg75 = {
        "model": {
            "in_channels": 1, "num_classes": 32, "activation": "sigmoid",
            "encoder_channels": [16, 32, 48, 64], "stage_depths": [1, 1, 1],
            "strip_kernel": 7, "bottleneck_attention_layers": 2,
            "deep_supervision": True, "geom_head": True, "geom_channels": 8, "text_head": False,
        },
        "train": {"precision": "fp32", "epochs": 1},
    }
    m70 = build_model_from_config(cfg70)
    ckpt70 = tmp_path / "v70_best.pt"
    torch.save({"model": m70.state_dict(), "ema": {"module": m70.state_dict(), "num_updates": 50}}, ckpt70)

    m75 = build_model_from_config(cfg75)
    ds_dummy = _TinySynthDataset(n=2, num_classes=32, multilabel=True)
    loader = DataLoader(ds_dummy, batch_size=2, collate_fn=_tiny_collate)
    tr75 = DiezaTrainer(m75, cfg75, loader, loader, out_dir=tmp_path / "v75_run", device="cpu")
    rep = tr75.load_pretrained_weights(ckpt70, prefer_ema=True)
    assert rep["transfer_ratio"] > 0.90
    assert "vision.omr_head.classifier.bias" in rep["expanded_keys"]
    assert tr75.ema.num_updates == 0
    assert tr75.start_epoch == 0
    # Extra classes 24..31 bias initialized to -4.6
    assert torch.allclose(
        m75.vision.omr_head.classifier.bias[24:],
        torch.full((8,), -4.6),
        atol=1e-5,
    )
    with pytest.raises(FileNotFoundError):
        tr75.load_pretrained_weights(tmp_path / "does_not_exist.pt")

    # U-25: GeometryHead metrics, predicted-box OCR, and system tile coverage
    gt = torch.zeros(1, 8, 32, 32)
    gt[0, 0, 10, 10] = 1.0
    gt[0, 2, 10, 10] = 0.5  # +10 px
    gt[0, 6, 5:15, 20] = 1.0
    pred = torch.full((1, 8, 32, 32), -6.0)
    pred[0, 0, 10, 10] = 6.0
    pred[0, 2, 10, 10] = 0.5
    pred[0, 3, 10, 10] = 0.0
    pred[0, 6, 5:15, 20] = 6.0
    gm = evaluate_geometry_predictions(pred, gt)
    assert gm["geom_endpoint_f1"] == pytest.approx(1.0)
    assert gm["geom_pair_f1"] == pytest.approx(1.0)
    assert gm["geom_offset_mae_px"] == pytest.approx(0.0, abs=1e-4)
    assert gm["geom_stem_miou"] == pytest.approx(1.0)

    ocr_p = evaluate_predicted_box_ocr(
        pred_boxes=[[0, 0, 40, 20], [50, 0, 90, 20]],
        pred_texts=["ёлка", "хлѣбъ"],
        gt_boxes=[[0, 0, 40, 20], [50, 0, 90, 20]],
        gt_texts=["ёлка", "хлѣбъ"],
    )
    assert ocr_p["pred_box_cer"] == pytest.approx(0.0)
    assert ocr_p["box_f1"] == pytest.approx(1.0)

    cov = measure_system_tile_coverage([520.0, 680.0, 810.0, 950.0], tile_sizes=(768, 1024))
    assert cov["fit_fraction"]["768"] == pytest.approx(0.5)
    assert cov["fit_fraction"]["1024"] == pytest.approx(1.0)

    # U-17: quota-based RoI subsampling caps priority slots at 50%
    many_boxes = torch.zeros((20, 5))
    many_texts = ["ёлка"] * 12 + ["мама"] * 8
    sel_b, sel_t, _ = _select_text_rois_with_quota(many_boxes, many_texts, max_rois=10, priority_quota=0.5)
    assert sel_b.shape[0] == 10 and sel_t is not None and len(sel_t) == 10
    assert sel_t.count("ёлка") == 5 and sel_t.count("мама") == 5


def test_train_cli_parser_accepts_required_flags():
    from scripts.train import parse_args

    args = parse_args(
        [
            "--config",
            "configs/v7_0_base_dropin.yaml",
            "--train-dir",
            "data/train",
            "--val-dir",
            "data/val",
            "--out-dir",
            "runs/v7_0",
            "--resume",
            "runs/v7_0/last.pt",
            "--epochs",
            "5",
            "--smoke-steps",
            "2",
            "--export-onnx",
        ]
    )
    assert args.config == pathlib.Path("configs/v7_0_base_dropin.yaml")
    assert args.train_dir == pathlib.Path("data/train")
    assert args.val_dir == pathlib.Path("data/val")
    assert args.out_dir == pathlib.Path("runs/v7_0")
    assert args.resume == pathlib.Path("runs/v7_0/last.pt")
    assert args.epochs == 5
    assert args.smoke_steps == 2
    assert args.export_onnx is True


# ---------------------------------------------------------------------------
# 8. Colab notebook JSON structure validation
# ---------------------------------------------------------------------------


def test_colab_notebook_is_valid_json_with_expected_cells():
    nb_path = REPO_ROOT / "notebooks" / "train_colab.ipynb"
    assert nb_path.exists(), "notebooks/train_colab.ipynb is missing"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert isinstance(nb["cells"], list)

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 6, f"Expected 6 code cells, got {len(code_cells)}"

    sources = ["".join(c.get("source", [])) for c in code_cells]

    # Cell 1: GPU/precision/batch preset detection + Google Drive mount
    assert "torch.cuda.is_bf16_supported" in sources[0]
    assert "A100" in sources[0] and "L4" in sources[0] and "T4" in sources[0]
    assert "RECOMMENDED_BATCH_SIZE" in sources[0]
    assert "RECOMMENDED_GRAD_ACCUM" in sources[0]
    assert "drive.mount" in sources[0]

    # Cell 2: Clone/pull MasterErik/dieza-unet.git + pip install -e .[train,data] + extras
    assert "https://github.com/MasterErik/dieza-unet.git" in sources[1]
    assert ".[train,data]" in sources[1]
    assert "onnxconverter-common" in sources[1]
    assert "requests" in sources[1]

    # Cell 3: Data acquisition with 3 selectable DATA_MODE options
    assert "DATA_MODE" in sources[2]
    assert "drive_shards" in sources[2]
    assert "build_pdmx_in_colab" in sources[2]
    assert "smoke_synthetic" in sources[2]
    assert "/content/data/shards" in sources[2]
    assert "https://zenodo.org/api/records/14648209/files" in sources[2]
    assert "scripts/prepare_pdmx.py" in sources[2]
    assert "--pdmx-csv" in sources[2]
    assert "--build-shards" in sources[2]
    assert "MAX_SCORES" in sources[2]
    assert "MAX_PAGES_PER_SCORE" in sources[2]
    assert "CYRILLIC_PROB" in sources[2]
    assert "BACKUP_SHARDS_TO_DRIVE" in sources[2]

    # Cell 4: Select any of all 4 phase configs + run scripts/train.py with auto-resume
    assert "v7_0_base_dropin.yaml" in sources[3]
    assert "v7_5_multilabel_base.yaml" in sources[3]
    assert "v7_8_multitask_large.yaml" in sources[3]
    assert "v8_0_realscan_large.yaml" in sources[3]
    assert "scripts/train.py" in sources[3]
    assert "--resume" in sources[3]
    assert "last.pt" in sources[3]

    # Cell 5: Production ONNX export via scripts/export_model.py + FP16/INT8 + ORT parity < 1e-4 + Drive copy
    assert "scripts/export_model.py" in sources[4]
    assert "best.pt" in sources[4]
    assert "--fp16" in sources[4]
    assert "--int8" in sources[4]
    assert "--benchmark" in sources[4]
    assert "--atol" in sources[4]
    assert "1e-4" in sources[4]
    assert "export_report.json" in sources[4]
    assert "DRIVE_EXPORT_DIR" in sources[4]

    # Cell 6: Visual overlay sanity check + metrics history from history.jsonl
    assert "history.jsonl" in sources[5]
    assert "val_epoch_" in sources[5]
    assert "Image.open" in sources[5]

    # Every code cell must be syntactically valid Python
    import ast

    for idx, src in enumerate(sources):
        ast.parse(src, filename=f"train_colab.ipynb#cell_{idx + 1}")


def test_pair_f1_ignores_correct_endpoint_with_masked_target():
    """U-25 (M7): a found endpoint whose target note is unknown is not a false positive pair."""
    gt = torch.zeros(1, 8, 64, 64)
    pred = torch.full((1, 8, 64, 64), -6.0)
    pred[:, 2:6] = 0.0
    mask = torch.zeros(1, 2, 64, 64)
    for x, known in ((10, True), (40, False)):
        gt[0, 0, 20, x] = 1.0
        pred[0, 0, 20, x] = 6.0
        mask[0, 0, 20, x] = float(known)
    assert evaluate_geometry_predictions(pred, gt, mask)["geom_pair_f1"] == pytest.approx(1.0)
    # An invented endpoint far from any GT still counts against the model
    pred[0, 0, 55, 55] = 6.0
    assert evaluate_geometry_predictions(pred, gt, mask)["geom_pair_f1"] == pytest.approx(2 / 3)


def test_text_roi_cut_keeps_tensor_only_targets_aligned():
    """U-17 (M9): boxes and tensor-only targets are cut to the same rows."""
    from types import SimpleNamespace

    boxes = torch.stack([torch.tensor([0.0, i, 0.0, i + 1.0, 5.0]) for i in range(6)])
    lengths = torch.tensor([1, 2, 3, 1, 2, 3])
    flat = torch.cat([torch.full((int(n),), i + 2) for i, n in enumerate(lengths)])
    stub = SimpleNamespace(max_text_rois_per_batch=4, _roi_rng=np.random.default_rng(0))
    out = DiezaTrainer._prepare_train_text_batch(
        stub, {"text_boxes": boxes, "text_targets": flat, "text_target_lengths": lengths}
    )
    kept = out["text_boxes"][:, 1].long()
    assert len(kept) == 4
    assert torch.equal(out["text_target_lengths"], lengths[kept])
    assert torch.equal(out["text_targets"], torch.cat([flat[flat == int(i) + 2] for i in kept]))
    with pytest.raises(ValueError, match="text_target_lengths"):
        DiezaTrainer._prepare_train_text_batch(stub, {"text_boxes": boxes, "text_targets": flat})


def test_softmax_heads_become_log_odds_for_sigmoid():
    """U-18: after the shift a class passes sigmoid 0.5 exactly where it beat background."""
    from dieza_unet_v7.training.trainer import _softmax_heads_to_log_odds

    torch.manual_seed(0)
    head = torch.nn.Conv2d(8, 24, 1)
    with torch.no_grad():
        head.bias += 7.0  # softmax is blind to a common offset, sigmoid is not
    x = torch.randn(1, 8, 16, 16)
    old = head(x)
    state = {f"omr_head.classifier.{k}": v for k, v in head.state_dict().items()}
    new = _softmax_heads_to_log_odds(state)
    head.load_state_dict({k.rsplit(".", 1)[1]: v for k, v in new.items()})
    shifted = head(x)
    assert torch.allclose(shifted[:, 1:], old[:, 1:] - old[:, :1], atol=1e-4)
    assert torch.equal(shifted[:, 1:] > 1e-3, (old[:, 1:] - old[:, :1]) > 1e-3)


def test_bias_not_copied_without_its_weight(tmp_path: pathlib.Path):
    """U-18 (L1): a head bias from a model of another width is dropped together with its weight."""
    def _cfg(width: list[int], classes: int) -> dict:
        return {
            "model": {
                "in_channels": 1, "num_classes": classes, "activation": "sigmoid",
                "encoder_channels": width, "stage_depths": [1, 1, 1], "strip_kernel": 7,
                "bottleneck_attention_layers": 1, "deep_supervision": True, "geom_head": False, "text_head": False,
            },
            "train": {"precision": "fp32", "epochs": 1},
        }

    src = build_model_from_config(_cfg([16, 32, 48, 64], 24))
    torch.save({"model": src.state_dict()}, tmp_path / "src.pt")
    ds = _TinySynthDataset(n=2, num_classes=32, multilabel=True)
    loader = DataLoader(ds, batch_size=2, collate_fn=_tiny_collate)
    cfg = _cfg([24, 40, 56, 72], 32)
    trainer = DiezaTrainer(build_model_from_config(cfg), cfg, loader, loader, out_dir=tmp_path / "r", device="cpu")
    rep = trainer.load_pretrained_weights(tmp_path / "src.pt")
    assert rep["expanded_keys"] == []


def test_validation_reads_text_from_predicted_boxes(tmp_path: pathlib.Path):
    """U-25 (L3): reading quality is also measured on boxes found by the model itself."""
    from types import SimpleNamespace

    from dieza_unet_v7.constants import CHAR_TO_ID

    word = "мир"

    class _Head:
        def forward_with_lengths(self, f4: torch.Tensor, rois: torch.Tensor):
            logits = torch.full((len(rois), 5, len(CHORAL_ALPHABET)), -5.0)
            for t, ch in enumerate(word):
                logits[:, t, CHAR_TO_ID[ch]] = 5.0
            logits[:, 3:, 0] = 5.0
            return logits, torch.full((len(rois),), 5), None

    logits = torch.zeros(1, 32, 128, 128) - 5.0
    logits[0, 22, 60:80, 20:70] = 5.0
    stub = SimpleNamespace(multilabel=True, cfg={}, max_text_rois_per_batch=16)
    tiles = DiezaTrainer._read_predicted_text(
        stub, SimpleNamespace(text_head=_Head()), {"logits": logits, "f4": torch.zeros(1, 4, 32, 32)},
        torch.tensor([[0.0, 20.0, 51.0, 70.0, 80.0]]), [word],
    )
    from dieza_unet_v7.training.metrics import evaluate_predicted_box_ocr_tiles

    res = evaluate_predicted_box_ocr_tiles(tiles)
    assert res["pred_box_cer"] == 0.0 and res["box_f1"] == 1.0


def test_ema_forgets_random_init_within_first_epoch():
    """The averaged copy follows the model early on instead of staying near its random start."""
    from dieza_unet_v7.training.ema import ModelEMA

    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    ema = ModelEMA(model, decay=0.999)
    torch.nn.init.ones_(model.weight)
    for _ in range(300):
        ema.update(model)
    assert ema.module.weight.item() > 0.99
