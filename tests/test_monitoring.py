"""Unit tests for Stage M1 monitoring: raw TP/FP/FN, V6-fold anchors, overlap F1, telemetry sinks, and trainer integration."""

from __future__ import annotations

import copy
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

from dieza_unet_v7.constants import CHORAL_ALPHABET, V6_CLASSES, V7_CLASSES
from dieza_unet_v7.data.masks import encode_multilabel_u32, project_u32_to_v6_u8
from dieza_unet_v7.models import build_model_from_config
from dieza_unet_v7.training import (
    LOG_SCHEMA_VERSION,
    METRIC_SCHEMA_VERSION,
    DiezaTrainer,
    GeometryAccumulator,
    IoUAccumulator,
    JsonlSink,
    MetricsLogger,
    TensorBoardSink,
    compute_cer_wer,
    compute_dataset_fingerprint,
    compute_ema_param_delta,
    compute_grad_norms_by_group,
    compute_metrics_from_raw_counts,
    compute_rare_miou,
    compute_v6_all23_miou,
    compute_v6_core5_miou,
    compute_v7_extra8_miou,
    evaluate_geometry_predictions,
    project_multilabel_to_v6_indices,
)

# ---------------------------------------------------------------------------
# 1. Raw TP/FP/FN, V6-fold projection parity, and overlap_pixel_f1
# ---------------------------------------------------------------------------


def test_project_multilabel_to_v6_matches_u32_bit_for_bit():
    rng = np.random.default_rng(123)
    h, w = 16, 16
    layers: dict[int, np.ndarray] = {}
    for cid in (1, 6, 9, 18, 22, 24, 25, 27, 28, 29, 30, 31):
        layers[cid] = (rng.random((h, w)) < 0.25).astype(np.uint8)
    mask_u32 = encode_multilabel_u32(layers, shape=(h, w))
    expected_v6 = project_u32_to_v6_u8(mask_u32)

    bin_mask = torch.zeros((1, len(V7_CLASSES), h, w), dtype=torch.bool)
    for cid, arr in layers.items():
        bin_mask[0, cid] = torch.from_numpy(arr != 0)

    got_v6 = project_multilabel_to_v6_indices(bin_mask)[0].numpy().astype(np.uint8)
    assert np.array_equal(got_v6, expected_v6)


def test_iou_accumulator_raw_counts_v6_fold_and_overlap_f1():
    c = len(V7_CLASSES)
    target = torch.zeros((1, c, 4, 4), dtype=torch.float32)
    target[0, 0] = 1.0  # BG default
    # Staff (1) across row 0 (4 px), Slur (24) on (0, 0..1), Dynamic (27) on (0, 0..1) => 2 overlap pixels (3 fg classes each!)
    target[0, 1, 0, :] = 1.0
    target[0, 24, 0, 0:2] = 1.0
    target[0, 27, 0, 0:2] = 1.0
    target[0, 0, 0, :] = 0.0
    # Sharp (9) on (1, 0..1) (2 px, non-overlapping)
    target[0, 9, 1, 0:2] = 1.0
    target[0, 0, 1, 0:2] = 0.0

    pred = target.clone()
    # On overlap pixel (0, 1), miss Dynamic (27) -> overlap has tp=5, fn=1, fp=0 => F1 = 10/11
    pred[0, 27, 0, 1] = 0.0
    # On Sharp (9), add 1 FP at (1, 2) -> tp=2, fp=1, fn=0 => IoU = 2/3, Prec = 2/3, Rec = 1.0
    pred[0, 9, 1, 2] = 1.0

    acc = IoUAccumulator(num_classes=c, multilabel=True, track_v6_fold=True, track_overlap=True)
    acc.update(pred, target)

    raw = acc.compute_raw_counts()
    assert len(raw) == len(V7_CLASSES)
    assert raw["Sharp"] == {"tp": 2, "fp": 1, "fn": 0}
    assert raw["Dynamic"] == {"tp": 1, "fp": 0, "fn": 1}

    # Retrospective recomputation from raw TP/FP/FN matches streaming IoU identically
    recomputed = compute_metrics_from_raw_counts(raw)
    ious = acc.compute()
    for cls_name, iou_val in ious.items():
        assert recomputed[cls_name]["iou"] == pytest.approx(iou_val)
    assert recomputed["Sharp"]["precision"] == pytest.approx(2.0 / 3.0)
    assert recomputed["Sharp"]["recall"] == pytest.approx(1.0)

    # Overlap zone raw counts & F1
    ov_raw = acc.compute_overlap_raw_counts()
    assert ov_raw == {"tp": 5, "fp": 0, "fn": 1, "pixels": 2}
    assert acc.compute_overlap_f1() == pytest.approx(10.0 / 11.0)

    # V6-fold anchor projection: Dynamic (27) folds to Text (22), Slur (24) folds to Other (23),
    # and Text beats Staff/Other in V6_PRIORITY_ORDER; Sharp stays Sharp (IoU = 2/3).
    v6_raw = acc.compute_v6_fold_raw_counts()
    assert v6_raw is not None and len(v6_raw) == len(V6_CLASSES)
    v6_ious = acc.compute_v6_fold_ious()
    assert compute_v6_core5_miou(v6_ious) == pytest.approx(2.0 / 3.0)
    assert compute_v6_all23_miou(v6_ious) > 0.0
    # v7_extra8 averages present extra classes: Slur (1.0) and Dynamic (0.5) => 0.75
    assert compute_v7_extra8_miou(ious) == pytest.approx(0.75)

    # Phase 1 24-class mode has v7_extra8 = None and overlap = None
    acc24 = IoUAccumulator(num_classes=len(V6_CLASSES), multilabel=False)
    t24 = torch.zeros((1, 4, 4), dtype=torch.long)
    t24[0, 0, :2] = 9  # Sharp
    acc24.update(t24, t24)
    assert compute_v7_extra8_miou(acc24.compute()) is None
    assert acc24.compute_overlap_f1() is None
    assert compute_v6_core5_miou(acc24.compute_v6_fold_ious()) == pytest.approx(1.0)


def test_geometry_accumulator_and_cer_raw_counts():
    gt = torch.zeros(1, 8, 32, 32)
    gt[0, 0, 10, 10] = 1.0
    gt[0, 2, 10, 10] = 0.5
    gt[0, 6, 5:15, 20] = 1.0

    pred = torch.full((1, 8, 32, 32), -6.0)
    pred[0, 0, 10, 10] = 6.0
    pred[0, 2, 10, 10] = 0.5
    pred[0, 3, 10, 10] = 0.0
    pred[0, 6, 5:15, 20] = 6.0

    acc = GeometryAccumulator()
    acc.update(pred, gt)
    acc.update(pred, gt)
    raw = acc.compute_raw_counts()
    assert raw["num_samples"] == 2
    assert raw["ep_tp"] == 2 and raw["ep_fp"] == 0 and raw["ep_fn"] == 0
    assert raw["pair_tp"] == 2
    assert raw["stem_up_tp"] == 20 and raw["stem_up_fp"] == 0 and raw["stem_up_fn"] == 0

    metrics_single, raw_single = evaluate_geometry_predictions(pred, gt, return_counts=True)
    assert metrics_single["geom_pair_f1"] == pytest.approx(1.0)
    assert raw_single["ep_tp"] == 1

    cer_res = compute_cer_wer(["вера хоръ"], ["вѣра хоръ"], return_counts=True)
    assert cer_res["char_edits"] == 1
    assert cer_res["total_chars"] == 9
    assert cer_res["word_edits"] == 1
    assert cer_res["total_words"] == 2


# ---------------------------------------------------------------------------
# 2. Gradient norms by group, EMA delta, TensorBoardSink, and MetricsLogger
# ---------------------------------------------------------------------------


def test_grad_norms_by_group_on_real_dieza_model_and_ema_delta():
    cfg = {
        "model": {
            "in_channels": 1,
            "num_classes": 32,
            "activation": "sigmoid",
            "encoder_channels": [8, 16, 24, 32],
            "stage_depths": [1, 1, 1],
            "strip_kernel": 5,
            "bottleneck_attention_layers": 1,
            "deep_supervision": True,
            "geom_head": True,
            "geom_channels": 8,
            "text_head": True,
            "text_d_model": 16,
            "text_decoder_layers": 1,
            "text_decoder_heads": 2,
            "text_roi_size": [16, 32],
            "text_roi_buckets": [32, 64],
        }
    }
    model = build_model_from_config(cfg)
    x = torch.randn(1, 1, 32, 32)
    boxes = torch.tensor([[0.0, 2.0, 4.0, 28.0, 20.0]], dtype=torch.float32)
    out = model(x, boxes=boxes)
    loss = (
        out["logits"].pow(2).mean()
        + out["geom"].pow(2).mean()
        + out["char_logits"].pow(2).mean()
        + sum(d.pow(2).mean() for d in out["ds_logits"])
    )
    loss.backward()

    norms, has_nonfinite = compute_grad_norms_by_group(model)
    assert has_nonfinite is False
    for grp in ("total", "encoder", "decoder", "omr", "geom", "ds", "text"):
        assert grp in norms and norms[grp] > 0.0

    # Inject a NaN gradient and verify non-finite detection
    first_param = next(model.parameters())
    assert first_param.grad is not None
    first_param.grad.fill_(float("nan"))
    _, has_nonfinite2 = compute_grad_norms_by_group(model)
    assert has_nonfinite2 is True

    # EMA delta is 0 on identical copy, > 0 after perturbing live weights
    model_copy = build_model_from_config(cfg)
    model_copy.load_state_dict(model.state_dict())
    assert compute_ema_param_delta(model, model_copy) == pytest.approx(0.0, abs=1e-9)
    with torch.no_grad():
        next(model.parameters()).add_(0.5)
    assert compute_ema_param_delta(model, model_copy) > 0.0


def test_tensorboard_sink_with_fake_writer_and_graceful_disable(tmp_path: pathlib.Path):
    scalars: list[tuple[str, float, int]] = []
    texts: list[tuple[str, str, int]] = []
    flushed = [0]
    closed = [0]

    class _FakeSummaryWriter:
        def add_scalar(self, tag: str, val: float, step: int) -> None:
            scalars.append((tag, val, step))

        def add_text(self, tag: str, text: str, global_step: int = 0) -> None:
            texts.append((tag, text, global_step))

        def flush(self) -> None:
            flushed[0] += 1

        def close(self) -> None:
            closed[0] += 1

    tb_sink = TensorBoardSink(tmp_path / "tb", enabled=True, writer=_FakeSummaryWriter())
    assert tb_sink.active is True
    mlog = MetricsLogger([JsonlSink(tmp_path), tb_sink])
    mlog.log_manifest({"run_id": "test_run", "schema_version": LOG_SCHEMA_VERSION})
    mlog.log_step(
        {
            "global_step": 5,
            "loss": 0.42,
            "lr": 3e-4,
            "loss_share": {"omr": 0.7, "geom": 0.3},
            "grad_norm": {"total": 1.2, "encoder": 0.8},
            "grad_clip_rate": 0.25,
            "ema_param_delta": 0.01,
            "data_wait_ratio": 0.1,
            "vram_peak_gb": None,
        }
    )
    mlog.log_epoch(
        {
            "epoch": 0,
            "lr": 3e-4,
            "elapsed_sec": 12.5,
            "gpu_hours_cum": 0.003,
            "train": {"loss": 0.5},
            "val": {"loss": 0.4, "score": 0.75},
            "anchor": {"miou_v6_core5": 0.78, "miou_v6_all23": 0.82},
            "phase_metrics": {"miou_rare": 0.75, "overlap_pixel_f1": 0.66, "geom_pair_f1": 0.7},
            "class_ious": {"Sharp": 0.8},
        }
    )
    mlog.close()

    assert (tmp_path / "run_manifest.json").is_file()
    assert (tmp_path / "steps.jsonl").is_file()
    assert (tmp_path / "epochs.jsonl").is_file()
    assert len(texts) == 1 and texts[0][0] == "run/manifest"
    tags = {t for t, _, _ in scalars}
    assert "step/grad_norm/encoder" in tags
    assert "anchor/miou_v6_core5" in tags
    assert "phase/overlap_pixel_f1" in tags
    assert "geom/pair_f1" in tags
    assert "class_iou/Sharp" in tags
    assert flushed[0] >= 1 and closed[0] == 1

    # Explicitly disabled sink never fails
    disabled = TensorBoardSink(tmp_path / "tb_off", enabled=False)
    assert disabled.active is False
    disabled.log_step({"global_step": 1, "loss": 1.0})
    disabled.close()


# ---------------------------------------------------------------------------
# 3. End-to-end DiezaTrainer M1 telemetry integration & resume lineage
# ---------------------------------------------------------------------------


class _MiniMultiTaskModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU())
        self.decoder = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.omr_head = nn.Conv2d(8, len(V7_CLASSES), 1)
        self.geom_head = nn.Conv2d(8, 8, 1)
        self.text_head = nn.Linear(8, len(CHORAL_ALPHABET))

    def forward(self, x: torch.Tensor, boxes: torch.Tensor | None = None) -> dict[str, Any]:
        h = self.decoder(self.encoder(x))
        out: dict[str, Any] = {"logits": self.omr_head(h), "geom": self.geom_head(h)}
        if boxes is not None and boxes.numel() > 0:
            pooled = h.mean(dim=(2, 3))
            b_idx = boxes[:, 0].long().clamp(0, x.shape[0] - 1)
            out["char_logits"] = self.text_head(pooled[b_idx].unsqueeze(1).expand(-1, 12, -1))
        return out


class _MiniDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, Any]:
        h, w = 16, 16
        mask = torch.zeros(len(V7_CLASSES), h, w)
        mask[0] = 1.0
        mask[1, 2:4, :] = 1.0
        mask[9, 2:4, 2:6] = 1.0   # Sharp overlaps Staff
        mask[24, 2:4, 2:6] = 1.0  # Slur overlaps Staff + Sharp
        mask[0, 2:4, :] = 0.0
        geom = torch.zeros(8, h, w)
        geom[0, 4, 4] = 1.0
        geom[2, 4, 4] = 0.25
        geom[6, 4:10, 8] = 1.0
        geom_mask = torch.zeros(2, h, w)
        geom_mask[0, 4, 4] = 1.0
        return {
            "image": torch.rand(1, h, w),
            "mask": mask,
            "geom": geom,
            "geom_mask": geom_mask,
            "boxes": torch.tensor([[0.0, 2.0, 2.0, 14.0, 12.0]], dtype=torch.float32),
            "text_targets": ["ёлка"],
        }


def _mini_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    boxes, texts = [], []
    for i, it in enumerate(items):
        b = it["boxes"].clone()
        b[:, 0] = float(i)
        boxes.append(b)
        texts.extend(it["text_targets"])
    return {
        "image": torch.stack([it["image"] for it in items]),
        "mask": torch.stack([it["mask"] for it in items]),
        "geom": torch.stack([it["geom"] for it in items]),
        "geom_mask": torch.stack([it["geom_mask"] for it in items]),
        "boxes": torch.cat(boxes, dim=0),
        "text_targets": texts,
    }


def test_trainer_emits_canonical_manifest_steps_and_epochs_with_raw_stats(tmp_path: pathlib.Path):
    torch.manual_seed(7)
    cfg = {
        "experiment": "dieza_unet_v7_8_multitask_large",
        "phase": 3,
        "profile": "large",
        "model": {"num_classes": 32, "activation": "sigmoid", "geom_head": True, "text_head": True},
        "train": {
            "precision": "fp32",
            "epochs": 2,
            "batch_size": 2,
            "grad_accum": 1,
            "lr": 1e-3,
            "ema_decay": 0.9,
            "geom_loss_weight": 0.5,
            "text_loss_weight": 0.8,
        },
    }
    ds = _MiniDataset()
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_mini_collate)
    out_dir = tmp_path / "run_m1"

    trainer = DiezaTrainer(
        model=_MiniMultiTaskModel(),
        cfg=cfg,
        train_loader=loader,
        val_loader=loader,
        out_dir=out_dir,
        device="cpu",
        enable_tensorboard=False,
        step_log_every=1,
        manifest_meta={
            "config_path": "configs/v7_8_multitask_large.yaml",
            "dataset_fingerprint": "smoke_synthetic",
            "val_fingerprint": "smoke_synthetic",
            "change_tag": "m1-telemetry-check",
            "change_category": "architecture",
        },
    )
    summary = trainer.fit(epochs=1, max_train_steps=2, max_val_steps=2)
    trainer.close()

    # 1. run_manifest.json
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == LOG_SCHEMA_VERSION
    assert manifest["metric_schema_version"] == METRIC_SCHEMA_VERSION
    assert manifest["phase"] == "v7.8"
    assert manifest["init_mode"] == "scratch"
    assert manifest["change_tag"] == "m1-telemetry-check"
    assert manifest["config_hash"].startswith("sha256:")

    # 2. steps.jsonl (step_log_every=1 with 2 batches => 2 step records)
    step_lines = [
        json.loads(line)
        for line in (out_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(step_lines) == 2
    s0 = step_lines[0]
    assert s0["global_step"] == 1
    assert set(s0["loss_share"]) == {"omr", "ds", "geom", "text"}
    assert sum(s0["loss_share"].values()) == pytest.approx(1.0, abs=1e-2)
    assert s0["grad_norm"]["encoder"] > 0.0
    assert s0["grad_norm"]["omr"] > 0.0
    assert s0["grad_norm"]["geom"] > 0.0
    assert s0["grad_norm"]["text"] > 0.0
    assert 0.0 <= s0["data_wait_ratio"] <= 1.0
    assert s0["ema_param_delta"] >= 0.0

    # 3. epochs.jsonl canonical record + raw TP/FP/FN retrospective recomputation
    epoch_lines = [
        json.loads(line)
        for line in (out_dir / "epochs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(epoch_lines) == 1
    ep0 = epoch_lines[0]
    assert ep0["schema_version"] == LOG_SCHEMA_VERSION
    assert ep0["metric_schema_version"] == METRIC_SCHEMA_VERSION
    assert "miou_v6_core5" in ep0["anchor"]
    assert "miou_v6_all23" in ep0["anchor"]
    assert ep0["phase_metrics"]["overlap_pixel_f1"] is not None
    assert ep0["phase_metrics"]["miou_v7_extra8"] is not None
    assert ep0["raw_stats"]["per_class"]["Sharp"]["tp"] + ep0["raw_stats"]["per_class"]["Sharp"]["fn"] > 0
    assert len(ep0["raw_stats"]["v6_fold_per_class"]) == len(V6_CLASSES)
    assert ep0["raw_stats"]["overlap"]["pixels"] > 0
    assert ep0["raw_stats"]["geom"]["num_samples"] == 4
    assert ep0["raw_stats"]["ocr"]["total_chars"] == 4 * len("ёлка")

    # Retrospective recomputation from epochs.jsonl raw_stats matches recorded miou_rare exactly
    re_ious = {k: v["iou"] for k, v in compute_metrics_from_raw_counts(ep0["raw_stats"]["per_class"]).items()}
    assert compute_rare_miou(re_ious) == pytest.approx(ep0["phase_metrics"]["miou_rare"])

    # 4. Backward-compatible history.jsonl still written with anchor fields
    hist = json.loads((out_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert hist["miou_v6_core5"] == pytest.approx(ep0["anchor"]["miou_v6_core5"])
    assert summary["manifest_path"].endswith("run_manifest.json")

    # 5. Resume preserves original change_tag and increments resumed_count
    trainer2 = DiezaTrainer(
        model=_MiniMultiTaskModel(),
        cfg=cfg,
        train_loader=loader,
        val_loader=loader,
        out_dir=out_dir,
        device="cpu",
        enable_tensorboard=False,
    )
    trainer2.resume_from(out_dir / "last.pt")
    trainer2.fit(epochs=2, max_train_steps=1, max_val_steps=1)
    trainer2.close()
    manifest2 = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest2["init_mode"] == "resume"
    assert manifest2["resumed_count"] == 1
    assert manifest2["change_tag"] == "m1-telemetry-check"


def test_dataset_fingerprint_and_train_cli_m1_flags(tmp_path: pathlib.Path):
    from scripts.train import parse_args

    (tmp_path / "shard-000000.tar").write_bytes(b"12345")
    (tmp_path / "shard-000001.tar").write_bytes(b"1234567890")
    fp1 = compute_dataset_fingerprint(tmp_path)
    fp2 = compute_dataset_fingerprint(tmp_path)
    assert fp1 == fp2 and fp1.startswith("shards:2:")
    assert compute_dataset_fingerprint(None) == "synthetic"

    args = parse_args(
        [
            "--config",
            "configs/v7_0_base_dropin.yaml",
            "--out-dir",
            str(tmp_path / "out"),
            "--smoke-synthetic",
            "--change-tag",
            "baseline-v70",
            "--change-category",
            "baseline",
            "--notes",
            "first run",
            "--step-log-every",
            "10",
            "--no-tensorboard",
        ]
    )
    assert args.change_tag == "baseline-v70"
    assert args.change_category == "baseline"
    assert args.notes == "first run"
    assert args.step_log_every == 10
    assert args.no_tensorboard is True


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_grad_norms_and_ema_delta_on_mps_match_cpu() -> None:
    """MPS has no float64: monitoring norms must work there and agree with CPU."""
    from dieza_unet_v7.training.monitoring import compute_ema_param_delta, compute_grad_norms_by_group

    torch.manual_seed(0)
    results = []
    base = torch.nn.Conv2d(2, 4, 3)
    x = torch.randn(1, 2, 8, 8)
    for dev in ("cpu", "mps"):
        model = copy.deepcopy(base).to(dev)
        ema = copy.deepcopy(model)
        with torch.no_grad():
            ema.weight.mul_(0.9)
        model(x.to(dev)).pow(2).mean().backward()
        norms, nonfinite = compute_grad_norms_by_group(model)
        assert not nonfinite
        results.append((norms["total"], compute_ema_param_delta(model, ema)))
    assert results[1] == pytest.approx(results[0], rel=1e-4)


def test_registry_keeps_planned_epochs_of_unfinished_run(tmp_path: pathlib.Path) -> None:
    """U-36: a run recorded before its last epoch must not look finished."""
    from dieza_unet_v7.training import record_training_run_to_registry

    cfg = {
        "phase": 3,
        "model": {"num_classes": 32, "activation": "sigmoid", "geom_head": True, "text_head": True},
        "train": {"precision": "fp32", "epochs": 3, "batch_size": 2, "grad_accum": 1, "lr": 1e-3},
    }
    loader = DataLoader(_MiniDataset(), batch_size=2, shuffle=False, collate_fn=_mini_collate)
    out_dir = tmp_path / "unfinished"
    trainer = DiezaTrainer(
        model=_MiniMultiTaskModel(), cfg=cfg, train_loader=loader, val_loader=loader,
        out_dir=out_dir, device="cpu", enable_tensorboard=False,
    )
    trainer.checkpoint_callback = lambda *_args: trainer.request_stop()
    trainer.fit(max_train_steps=1, max_val_steps=1)
    trainer.close()

    _, entry = record_training_run_to_registry(out_dir, tmp_path / "registry")
    assert (entry["epochs_completed"], entry["epochs_planned"]) == (1, 3)
