"""End-to-end integration tests across all 4 dieza-unet-v7+ modules and all 3 training phases.

Exercises the complete pipeline on CPU:
  1. Synthetic WebDataset .tar shard generation via ``scripts/prepare_pdmx.py --smoke-synthetic``.
  2. Loading via ``ChoralOmrDataset`` + ``choral_collate_fn``.
  3. Building real ``DiezaUNetV7`` models from ``v7_0_base_dropin.yaml``,
     ``v7_5_multilabel_base.yaml``, and ``v7_8_multitask_large.yaml`` (scaled channels + tile_size=128).
  4. Running 2 training steps via ``DiezaTrainer`` (finite losses, EMA updates, checkpoint save & resume).
  5. Exporting EMA weights to ONNX opset 17 (RepConv fused, Deep Supervision stripped) and
     verifying ``onnxruntime`` parity ``max_abs_diff < 1e-4``.
  6. Exact drop-in contract verification for ``v7.0`` against ``dieza-unet-v6.onnx``
     (1 input ``input``, 1 output ``logits`` with 24 channels) + tiled inference smoke check.
"""

from __future__ import annotations

import copy
import math
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch.utils.data import DataLoader

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from dieza_unet_v7.constants import CHORAL_ALPHABET, GEOM_CHANNELS, V6_CLASSES, V7_CLASSES
from dieza_unet_v7.data import ChoralOmrDataset, choral_collate_fn
from dieza_unet_v7.export import (
    TiledOnnxSegmenter,
    export_text_onnx,
    export_vision_onnx,
)
from dieza_unet_v7.models import (
    RepConvBlock,
    build_model_from_config,
    extract_bucketed_rois_numpy,
    load_config,
)
from dieza_unet_v7.training import DiezaTrainer


@pytest.fixture(scope="module")
def synthetic_tar_shards(tmp_path_factory: pytest.TempPathFactory) -> list[pathlib.Path]:
    """Generate a tiny synthetic WebDataset .tar shard via scripts/prepare_pdmx.py --smoke-synthetic."""
    shard_dir = tmp_path_factory.mktemp("pdmx_smoke_shards")
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "prepare_pdmx.py"),
        "--smoke-synthetic",
        "--out-dir",
        str(shard_dir),
        "--num-samples",
        "4",
        "--tile-size",
        "384",
        "--seed",
        "123",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"prepare_pdmx.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    tar_paths = sorted(shard_dir.glob("*.tar"))
    assert tar_paths, f"No .tar shards produced in {shard_dir}"
    assert (shard_dir / "manifest.json").exists()
    return tar_paths


def _make_fast_cpu_cfg(config_filename: str, tile_size: int = 128) -> dict[str, Any]:
    """Load an official phase YAML config and scale down widths/depths for fast CPU E2E runs."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / config_filename))
    cfg["model"]["encoder_channels"] = [16, 32, 64, 96]
    cfg["model"]["stage_depths"] = [1, 1, 1]
    cfg["model"]["strip_kernel"] = 7
    cfg["model"]["bottleneck_attention_layers"] = 1
    if cfg["model"].get("text_head", False):
        cfg["model"]["text_d_model"] = 32
        cfg["model"]["text_decoder_layers"] = 1
        cfg["model"]["text_decoder_heads"] = 4
        cfg["model"]["text_roi_size"] = [16, 64]

    cfg["data"]["tile_size"] = tile_size
    cfg["train"]["precision"] = "fp32"
    cfg["train"]["batch_size"] = 2
    cfg["train"]["grad_accum"] = 1
    cfg["train"]["epochs"] = 1
    cfg["train"]["ema_decay"] = 0.5
    return cfg


def _assert_all_repconv_fused(module: torch.nn.Module) -> int:
    rep_blocks = [m for m in module.modules() if isinstance(m, RepConvBlock)]
    assert len(rep_blocks) > 0, "Expected at least one RepConvBlock in DiezaUNetV7Vision"
    for block in rep_blocks:
        assert getattr(block, "fused", False) is True, "RepConvBlock was not fused after fuse_for_export()"
    return len(rep_blocks)


@pytest.mark.parametrize(
    ("config_name", "expected_classes", "expected_outputs", "has_geom", "has_text"),
    [
        ("v7_0_base_dropin.yaml", len(V6_CLASSES), ["logits"], False, False),
        ("v7_5_multilabel_base.yaml", len(V7_CLASSES), ["logits", "geom"], True, False),
        ("v7_8_multitask_large.yaml", len(V7_CLASSES), ["logits", "geom", "f4"], True, True),
    ],
)
def test_e2e_full_pipeline_all_phases(
    synthetic_tar_shards: list[pathlib.Path],
    tmp_path: pathlib.Path,
    config_name: str,
    expected_classes: int,
    expected_outputs: list[str],
    has_geom: bool,
    has_text: bool,
) -> None:
    """Complete E2E test: WebDataset -> ChoralOmrDataset -> DiezaTrainer -> Resume -> ONNX + ORT parity."""
    torch.manual_seed(42)
    tile_size = 128
    cfg = _make_fast_cpu_cfg(config_name, tile_size=tile_size)
    multilabel = str(cfg["model"]["activation"]).lower() == "sigmoid"

    # 1. Load generated WebDataset shards via ChoralOmrDataset + choral_collate_fn
    train_ds = ChoralOmrDataset(
        tar_paths=synthetic_tar_shards,
        tile_size=tile_size,
        rare_crop_prob=0.65,
        multilabel=multilabel,
        augment=True,
        seed=42,
        overlap_weight=float(cfg["data"].get("overlap_pixel_weight", 3.0)),
        text_top_pad_il=float(cfg["model"].get("text_top_pad_il", 0.45)),
    )
    val_ds = ChoralOmrDataset(
        tar_paths=synthetic_tar_shards,
        tile_size=tile_size,
        rare_crop_prob=0.0,
        multilabel=multilabel,
        augment=False,
        seed=99,
        overlap_weight=float(cfg["data"].get("overlap_pixel_weight", 3.0)),
        text_top_pad_il=float(cfg["model"].get("text_top_pad_il", 0.45)),
    )
    assert len(train_ds) == 4
    assert len(val_ds) == 4

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=choral_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=choral_collate_fn)

    # Sanity-check first collated batch contract
    probe_batch = next(iter(train_loader))
    assert probe_batch["image"].shape == (2, 1, tile_size, tile_size)
    if multilabel:
        assert probe_batch["mask"].shape == (2, expected_classes, tile_size, tile_size)
    else:
        assert probe_batch["mask"].shape == (2, tile_size, tile_size)
    assert probe_batch["geom"].shape == (2, len(GEOM_CHANNELS), tile_size, tile_size)

    # 2. Build real DiezaUNetV7 model via build_model_from_config
    model = build_model_from_config(cfg)
    assert model.vision.num_classes == expected_classes
    assert (model.vision.geom_head is not None) is has_geom
    assert (model.text_head is not None) is has_text
    assert model.vision.deep_supervision is True

    run_dir = tmp_path / config_name.replace(".yaml", "")
    trainer = DiezaTrainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=run_dir,
        device="cpu",
    )

    ema_before = {
        k: v.detach().clone()
        for k, v in trainer.ema.module.state_dict().items()
        if v.is_floating_point()
    }

    # 3. Run 2 training steps (1 epoch x 2 batches of size 2 = 2 optimizer steps)
    summary1 = trainer.fit(epochs=1, max_train_steps=2, max_val_steps=1)
    assert trainer.global_step == 2
    assert trainer.ema.num_updates == 2
    assert len(summary1["history"]) == 1
    ep0 = summary1["history"][0]
    assert math.isfinite(ep0["train_loss"]) and ep0["train_loss"] > 0.0
    assert math.isfinite(ep0["val_loss"])
    assert math.isfinite(ep0["score"])
    if has_geom:
        assert math.isfinite(ep0["train_loss_geom"]) and ep0["train_loss_geom"] > 0.0
    if has_text:
        assert math.isfinite(ep0["train_loss_text"]) and ep0["train_loss_text"] > 0.0

    # Verify EMA weights actually updated
    ema_changed = any(
        not torch.equal(ema_before[k], v.detach())
        for k, v in trainer.ema.module.state_dict().items()
        if k in ema_before
    )
    assert ema_changed, "EMA shadow weights did not change after 2 optimizer steps"

    # Verify checkpoints saved
    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"
    assert last_ckpt.exists()
    assert best_ckpt.exists()

    # 4. Verify checkpoint resume into a fresh model & trainer instance
    resumed_model = build_model_from_config(cfg)
    resumed_trainer = DiezaTrainer(
        model=resumed_model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=run_dir,
        device="cpu",
    )
    resumed_trainer.resume_from(last_ckpt)
    assert resumed_trainer.start_epoch == 1
    assert resumed_trainer.global_step == 2
    assert resumed_trainer.ema.num_updates == 2

    # Run 1 more resumed step (epoch 2) to prove optimizer/scheduler/EMA resume cleanly
    summary2 = resumed_trainer.fit(epochs=2, max_train_steps=1, max_val_steps=1)
    assert resumed_trainer.global_step == 3
    assert math.isfinite(summary2["history"][-1]["train_loss"])

    # 5. Export EMA model to ONNX opset 17 with RepConv fusion + Deep Supervision stripped
    ema_model = copy.deepcopy(resumed_trainer.ema.module).cpu().eval()
    assert ema_model.vision.deep_supervision is True

    # Confirm fuse_for_export fuses every RepConvBlock and strips DS (without mutating BN stats on fused_probe)
    fused_probe = copy.deepcopy(ema_model).fuse_for_export().eval()
    _assert_all_repconv_fused(fused_probe.vision)
    assert fused_probe.vision.deep_supervision is False
    assert fused_probe.vision.ds_heads is None
    ds_check_model = copy.deepcopy(fused_probe.vision).train()
    probe_out = ds_check_model(torch.randn(1, 1, 64, 64))
    assert "ds_logits" not in probe_out

    vision_onnx_path = run_dir / "dieza-v7-vision.onnx"
    v_report = export_vision_onnx(
        model=ema_model,
        output_path=vision_onnx_path,
        opset=int(cfg["export"]["opset"]),
        fuse=bool(cfg["export"]["fuse_rep_blocks"]),
        verify_shapes=((1, 1, 64, 64), (1, 1, 128, 160)),
        atol=float(cfg["export"]["ort_parity_tol"]),
    )

    assert vision_onnx_path.exists()
    assert v_report["opset"] == 17
    assert v_report["fused"] is True
    assert v_report["input_names"] == ["input"]
    assert v_report["output_names"] == expected_outputs
    assert v_report["max_abs_diff"] < 1e-4
    print(f"\n[{config_name}] vision ORT max_abs_diff = {v_report['max_abs_diff']:.3e}")

    onnx_graph = onnx.load(str(vision_onnx_path))
    assert any(op.version == 17 for op in onnx_graph.opset_import)
    assert len(onnx_graph.graph.output) == len(expected_outputs)

    # 6. Phase-specific contract verification
    sess = ort.InferenceSession(str(vision_onnx_path), providers=["CPUExecutionProvider"])
    if config_name == "v7_0_base_dropin.yaml":
        # Exact drop-in contract matching production dieza-unet-v6.onnx
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        assert len(inputs) == 1
        assert inputs[0].name == "input"
        assert inputs[0].shape == ["b", 1, "h", "w"]
        assert inputs[0].type == "tensor(float)"

        assert len(outputs) == 1
        assert outputs[0].name == "logits"
        assert outputs[0].shape == ["b", 24, "h", "w"]
        assert outputs[0].type == "tensor(float)"

        # If local v6 reference exists, assert exact 1:1 I/O schema equality
        v6_path = REPO_ROOT / "models" / "dieza-unet-v6.onnx"
        if v6_path.exists():
            v6_sess = ort.InferenceSession(str(v6_path), providers=["CPUExecutionProvider"])
            assert [(i.name, i.shape, i.type) for i in inputs] == [
                (i.name, i.shape, i.type) for i in v6_sess.get_inputs()
            ]
            assert [(o.name, o.shape, o.type) for o in outputs] == [
                (o.name, o.shape, o.type) for o in v6_sess.get_outputs()
            ]

        # Drop-in smoke check through TiledOnnxSegmenter
        seg = TiledOnnxSegmenter(vision_onnx_path, tile_size=64, overlap=16, blend="hann")
        sample_gray = probe_batch["image"][0, 0].numpy()
        seg_res = seg.predict(sample_gray)
        assert seg_res["logits"].shape == (24, tile_size, tile_size)
        assert seg_res["pred_classes"].shape == (tile_size, tile_size)

    if has_text:
        assert ema_model.text_head is not None
        text_onnx_path = run_dir / "dieza-v7-text.onnx"
        t_report = export_text_onnx(
            text_head=ema_model.text_head,
            output_path=text_onnx_path,
            f4_channels=ema_model.vision.f4_channels,
            opset=int(cfg["export"]["opset"]),
            atol=float(cfg["export"]["ort_parity_tol"]),
        )
        assert text_onnx_path.exists()
        assert t_report["opset"] == 17
        assert t_report["mode"] == "roi"
        assert t_report["input_names"] == ["roi", "key_padding_mask"]
        assert t_report["output_names"] == ["char_logits"]
        assert t_report["max_abs_diff"] < 1e-4
        print(f"[{config_name}] text ORT max_abs_diff = {t_report['max_abs_diff']:.3e}")

        # Verify chained Vision -> external NumPy RoIAlign -> Text ORT inference matches PyTorch end-to-end
        text_sess = ort.InferenceSession(str(text_onnx_path), providers=["CPUExecutionProvider"])
        x_np = probe_batch["image"][:1].numpy()
        v_outs = sess.run(expected_outputs, {"input": x_np})
        f4_ort = v_outs[expected_outputs.index("f4")]
        boxes_np = np.array([[0.0, 8.0, 16.0, 112.0, 48.0]], dtype=np.float32)

        buckets = extract_bucketed_rois_numpy(
            f4_ort,
            boxes_np,
            roi_h=ema_model.text_head.roi_h,
            roi_buckets=ema_model.text_head.roi_buckets,
            feature_stride=ema_model.text_head.feature_stride,
        )
        assert len(buckets) == 1
        b0 = buckets[0]
        char_logits_ort = text_sess.run(
            ["char_logits"],
            {"roi": b0["roi"], "key_padding_mask": b0["key_padding_mask"]},
        )[0]
        t_valid = int(b0["input_lengths"][0])
        assert char_logits_ort.shape == (1, int(b0["bucket_w"]) // 4, len(CHORAL_ALPHABET))

        with torch.no_grad():
            pt_chained = fused_probe(torch.from_numpy(x_np), boxes=torch.from_numpy(boxes_np))
            pt_char_logits = pt_chained["char_logits"].numpy()
        chained_diff = float(np.max(np.abs(pt_char_logits[:, :t_valid, :] - char_logits_ort[:, :t_valid, :])))
        print(f"[{config_name}] chained vision->text ORT max_abs_diff = {chained_diff:.3e}")
        assert chained_diff < 1e-4, f"Chained Vision->Text ORT parity failed: {chained_diff:.3e}"


def test_train_script_builds_choral_dataloader_from_tar_shards(
    synthetic_tar_shards: list[pathlib.Path],
) -> None:
    """Verify scripts/train.py wires .tar shards directly into ChoralOmrDataset + choral_collate_fn."""
    from scripts.train import _build_dataloaders

    shard_dir = synthetic_tar_shards[0].parent
    cfg = _make_fast_cpu_cfg("v7_8_multitask_large.yaml", tile_size=128)
    train_loader, val_loader = _build_dataloaders(
        cfg=cfg,
        train_dir=shard_dir,
        val_dir=shard_dir,
        batch_size=2,
        num_workers=0,
        smoke_synthetic=False,
        tile_size_override=128,
    )
    assert isinstance(train_loader.dataset, ChoralOmrDataset)
    assert isinstance(val_loader.dataset, ChoralOmrDataset)
    batch = next(iter(train_loader))
    assert batch["image"].shape == (2, 1, 128, 128)
    assert batch["mask"].shape == (2, len(V7_CLASSES), 128, 128)
    assert batch["geom"].shape == (2, len(GEOM_CHANNELS), 128, 128)
    assert "text_boxes" in batch and "text_targets" in batch and "text_target_lengths" in batch


def test_train_seed_fixes_page_order(synthetic_tar_shards: list[pathlib.Path]) -> None:
    """Stage C1: runs with equal train.seed draw pages in the same order, whatever RNG the model init used."""
    from scripts.train import _build_dataloaders

    shard_dir = synthetic_tar_shards[0].parent

    def order(seed: int | None) -> list[list[int]]:
        cfg = _make_fast_cpu_cfg("v7_0_base_dropin.yaml", tile_size=128)
        cfg.setdefault("train", {})["seed"] = seed
        loader, _ = _build_dataloaders(
            cfg=cfg, train_dir=shard_dir, val_dir=shard_dir, batch_size=2, num_workers=0, smoke_synthetic=False
        )
        torch.rand(3)  # a different topology consumes the global RNG differently
        return [list(loader.sampler) for _ in range(8)]

    assert order(42) == order(42)
    assert order(42) != order(43)

