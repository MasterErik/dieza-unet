#!/usr/bin/env python3
"""Training CLI for dieza-unet-v7+ (local CPU/GPU and Google Colab T4/L4/A100).

Usage:
    python scripts/train.py \
        --config configs/v7_0_base_dropin.yaml \
        --train-dir data/train \
        --val-dir data/val \
        --out-dir runs/v7_0 \
        [--resume runs/v7_0/last.pt] \
        [--epochs 40] \
        [--smoke-steps 2] \
        [--export-onnx]
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Allow running directly without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dieza_unet_v7.constants import GEOM_CHANNELS, V7_CLASSES
from dieza_unet_v7.launch import GCSCheckpointSyncer
from dieza_unet_v7.models import build_model_from_config, load_config
from dieza_unet_v7.training import DiezaTrainer, compute_dataset_fingerprint, ctc_greedy_decode
from dieza_unet_v7.training.self_train import MixedSyntheticRealDataset

logger = logging.getLogger(__name__)

_SYNTH_CHORAL_LYRICS: tuple[str, ...] = (
    "Поётъ хоръ",
    "Вѣра и надежда",
    "Ѳеодоръ",
    "Мѵро святое",
    "Słońce świeci",
    "Più mosso",
    "Аллилуія",
    "Ёлка зелёная",
)


def _collate_omr_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-count text boxes and strings alongside dense image/mask/geom tensors."""
    batch: dict[str, Any] = {
        "image": torch.stack([s["image"] for s in samples], dim=0),
        "mask": torch.stack([s["mask"] for s in samples], dim=0),
    }

    if all("overlap_weight" in s and s["overlap_weight"] is not None for s in samples):
        batch["overlap_weight"] = torch.stack([s["overlap_weight"] for s in samples], dim=0)

    if all("geom" in s and s["geom"] is not None for s in samples):
        batch["geom"] = torch.stack([s["geom"] for s in samples], dim=0)
    if all("geom_mask" in s and s["geom_mask"] is not None for s in samples):
        batch["geom_mask"] = torch.stack([s["geom_mask"] for s in samples], dim=0)
    if any("has_geom_gt" in s for s in samples):
        batch["has_geom_gt"] = torch.tensor(
            [bool(s.get("has_geom_gt", True)) for s in samples], dtype=torch.bool
        )

    boxes_list: list[torch.Tensor] = []
    texts_list: list[str] = []
    for batch_idx, s in enumerate(samples):
        sample_boxes = s.get("boxes")
        sample_texts = s.get("text_targets")
        if sample_boxes is not None and len(sample_boxes) > 0:
            b_t = torch.as_tensor(sample_boxes, dtype=torch.float32)
            if b_t.ndim == 2 and b_t.shape[1] == 4:
                b_idx = torch.full((b_t.shape[0], 1), float(batch_idx), dtype=torch.float32)
                b_t = torch.cat([b_idx, b_t], dim=1)
            elif b_t.ndim == 2 and b_t.shape[1] == 5:
                b_t = b_t.clone()
                b_t[:, 0] = float(batch_idx)
            boxes_list.append(b_t)
            if sample_texts:
                texts_list.extend(list(sample_texts)[: b_t.shape[0]])

    if boxes_list:
        batch["boxes"] = torch.cat(boxes_list, dim=0)
        batch["text_targets"] = texts_list

    if any("stratum" in s for s in samples):
        batch["strata"] = [str(s.get("stratum") or "unknown") for s in samples]

    return batch


class SyntheticOMRDataset(Dataset):
    """Deterministic synthetic dataset for Colab dry-runs and CI smoke testing."""

    def __init__(
        self,
        num_samples: int,
        tile_size: int,
        num_classes: int,
        multilabel: bool,
        with_geom: bool,
        with_text: bool,
        overlap_pixel_weight: float = 3.0,
        seed: int = 42,
    ) -> None:
        self.num_samples = int(num_samples)
        self.tile_size = int(tile_size)
        self.num_classes = int(num_classes)
        self.multilabel = bool(multilabel)
        self.with_geom = bool(with_geom)
        self.with_text = bool(with_text)
        self.overlap_pixel_weight = float(overlap_pixel_weight)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx)
        h = w = self.tile_size

        # Paper background (~0.95) with dark synthetic staff lines and note blobs
        img = np.full((1, h, w), 0.95, dtype=np.float32)
        if self.multilabel:
            mask = np.zeros((self.num_classes, h, w), dtype=np.float32)
            mask[0, :, :] = 1.0
        else:
            mask = np.zeros((h, w), dtype=np.int64)

        # Draw 5 horizontal staff lines (class 1 = Staff)
        staff_top = max(8, h // 4)
        step = max(4, h // 24)
        for line_i in range(5):
            y = min(h - 2, staff_top + line_i * step)
            img[0, y : y + 2, 4 : w - 4] = 0.1
            if self.multilabel:
                mask[1, y : y + 2, 4 : w - 4] = 1.0
                mask[0, y : y + 2, 4 : w - 4] = 0.0
            else:
                mask[y : y + 2, 4 : w - 4] = 1

        # Add rare symbols (Sharp=9, Flat=10, Natural=11, Dot=18, Flag=8, plus Slur=24/Dynamic=27 in v7.5+)
        rare_ids = [8, 9, 10, 11, 18]
        if self.num_classes >= 32:
            rare_ids.extend([24, 25, 27, 28, 31])
        for sym_cls in rare_ids:
            cx = int(rng.integers(max(6, w // 8), max(8, w - w // 8)))
            cy = int(rng.integers(max(6, h // 8), max(8, h - h // 8)))
            r = max(2, min(6, h // 32))
            y0, y1 = max(0, cy - r), min(h, cy + r)
            x0, x1 = max(0, cx - r), min(w, cx + r)
            img[0, y0:y1, x0:x1] = 0.15
            if self.multilabel:
                mask[sym_cls, y0:y1, x0:x1] = 1.0
                mask[0, y0:y1, x0:x1] = 0.0
            else:
                mask[y0:y1, x0:x1] = sym_cls

        sample: dict[str, Any] = {
            "image": torch.from_numpy(img),
            "mask": torch.from_numpy(mask),
        }

        if self.multilabel:
            active = (mask[1:] > 0.5).sum(axis=0)
            ow = np.where(active >= 2, self.overlap_pixel_weight, 1.0).astype(np.float32)
            sample["overlap_weight"] = torch.from_numpy(ow)

        if self.with_geom:
            geom = np.zeros((len(GEOM_CHANNELS), h, w), dtype=np.float32)
            geom_mask = np.zeros((2, h, w), dtype=np.float32)
            sy, sx = h // 3, w // 3
            ey, ex = h // 3, (2 * w) // 3
            geom[0, sy, sx] = 1.0
            geom[1, ey, ex] = 1.0
            geom[2, sy, sx] = 0.25
            geom[3, sy, sx] = -0.15
            geom[4, ey, ex] = -0.25
            geom[5, ey, ex] = 0.15
            geom_mask[0, sy, sx] = 1.0
            geom_mask[1, ey, ex] = 1.0
            geom[6, staff_top : min(h, staff_top + 12), w // 2 : min(w, w // 2 + 2)] = 1.0
            geom[7, staff_top : min(h, staff_top + 12), w // 4 : min(w, w // 4 + 2)] = 1.0
            sample["geom"] = torch.from_numpy(geom)
            sample["geom_mask"] = torch.from_numpy(geom_mask)
            sample["has_geom_gt"] = True

        if self.with_text:
            box_y1 = float(max(4, (3 * h) // 4 - 8))
            box_y2 = float(min(h - 2, box_y1 + max(12, h // 8)))
            box_x1 = float(max(4, w // 8))
            box_x2 = float(min(w - 2, (7 * w) // 8))
            lyric = _SYNTH_CHORAL_LYRICS[idx % len(_SYNTH_CHORAL_LYRICS)]
            sample["boxes"] = torch.tensor([[0.0, box_x1, box_y1, box_x2, box_y2]], dtype=torch.float32)
            sample["text_targets"] = [lyric]

        return sample


def _build_dataloaders(
    cfg: dict[str, Any],
    train_dir: Path | None,
    val_dir: Path | None,
    batch_size: int,
    num_workers: int,
    smoke_synthetic: bool,
    tile_size_override: int | None = None,
    real_train_dir: Path | None = None,
    crops_per_page: int = 1,
) -> tuple[DataLoader, DataLoader]:
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    num_classes = int(model_cfg.get("num_classes", 24))
    multilabel = str(model_cfg.get("activation", "softmax")).lower() == "sigmoid"
    with_geom = bool(model_cfg.get("geom_head", False))
    with_text = bool(model_cfg.get("text_head", False))
    tile_size = int(tile_size_override or data_cfg.get("tile_size", 768))
    overlap_pixel_weight = float(data_cfg.get("overlap_pixel_weight", 3.0))

    if smoke_synthetic:
        train_ds: Dataset = SyntheticOMRDataset(
            num_samples=max(8, batch_size * 2),
            tile_size=tile_size,
            num_classes=num_classes,
            multilabel=multilabel,
            with_geom=with_geom,
            with_text=with_text,
            overlap_pixel_weight=overlap_pixel_weight,
            seed=100,
        )
        val_ds: Dataset = SyntheticOMRDataset(
            num_samples=max(4, batch_size),
            tile_size=tile_size,
            num_classes=num_classes,
            multilabel=multilabel,
            with_geom=with_geom,
            with_text=with_text,
            overlap_pixel_weight=overlap_pixel_weight,
            seed=999,
        )
        pin = torch.cuda.is_available()
        return (
            DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin,
                collate_fn=_collate_omr_batch,
            ),
            DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin,
                collate_fn=_collate_omr_batch,
            ),
        )

    if train_dir is None or val_dir is None:
        raise ValueError("--train-dir and --val-dir are required unless --smoke-synthetic is passed")

    # Fail-fast: TarShardOMRDataset fallback was removed (U-05) because it ignored V6_PRIORITY_ORDER/V7_TO_V6_FOLD
    from dieza_unet_v7.data import ChoralOmrDataset, choral_collate_fn

    train_tars = sorted(Path(train_dir).glob("*.tar"))
    val_tars = sorted(Path(val_dir).glob("*.tar"))
    if not train_tars:
        raise FileNotFoundError(f"No .tar shards found in --train-dir {train_dir}")
    if not val_tars:
        raise FileNotFoundError(f"No .tar shards found in --val-dir {val_dir}")

    rare_crop_prob = float(data_cfg.get("rare_crop_prob", 0.65))
    text_top_pad_il = float(model_cfg.get("text_top_pad_il", 0.45))
    synth_train_ds = ChoralOmrDataset(
        tar_paths=train_tars,
        tile_size=tile_size,
        rare_crop_prob=rare_crop_prob,
        multilabel=multilabel,
        augment=True,
        overlap_weight=overlap_pixel_weight,
        text_top_pad_il=text_top_pad_il,
        crops_per_page=max(1, int(crops_per_page)),
    )
    if real_train_dir is not None:
        real_tars = sorted(Path(real_train_dir).glob("*.tar"))
        if not real_tars:
            raise FileNotFoundError(f"No .tar shards found in --real-train-dir {real_train_dir}")
        real_ds = ChoralOmrDataset(
            tar_paths=real_tars,
            tile_size=tile_size,
            rare_crop_prob=rare_crop_prob,
            multilabel=multilabel,
            augment=True,
            overlap_weight=overlap_pixel_weight,
            text_top_pad_il=text_top_pad_il,
            crops_per_page=max(1, int(crops_per_page)),
        )
        synth_ratio = float(
            cfg.get("self_training", {}).get("synthetic_ratio", data_cfg.get("synthetic_ratio", 0.70))
        )
        train_ds = MixedSyntheticRealDataset(
            synthetic_ds=synth_train_ds,
            real_ds=real_ds,
            synthetic_ratio=synth_ratio,
        )
    else:
        train_ds = synth_train_ds

    val_ds = ChoralOmrDataset(
        tar_paths=val_tars,
        tile_size=tile_size,
        rare_crop_prob=0.0,
        multilabel=multilabel,
        augment=False,
        overlap_weight=overlap_pixel_weight,
        text_top_pad_il=text_top_pad_il,
    )
    pin = torch.cuda.is_available()
    return (
        DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=choral_collate_fn,
        ),
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            collate_fn=choral_collate_fn,
        ),
    )


def _make_holdout_canary_callback(holdout_dir: Path, cfg: dict[str, Any]):
    """Run lightweight real-scan canary segmentation every visual_every epochs (U-25)."""
    multilabel = str(cfg.get("model", {}).get("activation", "softmax")).lower() == "sigmoid"
    tile_size = int(cfg.get("data", {}).get("tile_size", 768))
    img_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    scan_files = [
        p for p in sorted(holdout_dir.rglob("*")) if p.is_file() and p.suffix.lower() in img_exts
    ][:8]

    rng = np.random.default_rng(17)
    palette = rng.integers(40, 235, size=(max(len(V7_CLASSES), 64), 3), dtype=np.uint8)
    palette[0] = np.array([255, 255, 255], dtype=np.uint8)
    prev_fg_masks: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _canary(
        ema_model: nn.Module,
        epoch: int,
        out_dir: Path,
        val_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        if not scan_files:
            return {}
        canary_dir = out_dir / "canary" / f"epoch_{epoch + 1:03d}"
        canary_dir.mkdir(parents=True, exist_ok=True)
        device = next(ema_model.parameters()).device
        ema_model.eval()
        entropies: list[float] = []
        uncertain_fracs: list[float] = []
        stability_ious: list[float] = []
        fg_fracs: list[float] = []

        for fp in scan_files:
            arr = np.asarray(Image.open(fp).convert("L"), dtype=np.float32) / 255.0
            h, w = arr.shape
            y0, x0 = max(0, (h - tile_size) // 2), max(0, (w - tile_size) // 2)
            crop = np.ones((tile_size, tile_size), dtype=np.float32)
            ch, cw = min(h, tile_size), min(w, tile_size)
            crop[:ch, :cw] = arr[y0 : y0 + ch, x0 : x0 + cw]

            inp = torch.from_numpy(crop)[None, None, :, :].to(device)
            raw_out = ema_model(inp)
            raw_logits = raw_out["logits"] if isinstance(raw_out, dict) else raw_out
            logits = raw_logits[0].float().cpu()
            if multilabel:
                probs = torch.sigmoid(logits)
                p = probs.clamp(1e-6, 1.0 - 1e-6)
                ent = float(-(p * p.log() + (1.0 - p) * (1.0 - p).log()).mean().item())
                max_fg, arg_fg = probs[1:].max(dim=0)
                unc = float(((max_fg > 0.2) & (max_fg < 0.8)).float().mean().item())
                cls_map = torch.where(max_fg >= 0.5, arg_fg + 1, torch.zeros_like(arg_fg)).numpy()
            else:
                probs = torch.softmax(logits, dim=0)
                p = probs.clamp(1e-6, 1.0)
                ent = float(-(p * p.log()).sum(dim=0).mean().item())
                p_fg = 1.0 - probs[0]
                unc = float(((p_fg > 0.2) & (p_fg < 0.8)).float().mean().item())
                cls_map = probs.argmax(dim=0).numpy()

            fg = cls_map > 0
            scan_key = fp.relative_to(holdout_dir).as_posix()
            prev_fg = prev_fg_masks.get(scan_key)
            if prev_fg is not None and prev_fg.shape == fg.shape:
                inter = int(np.logical_and(fg, prev_fg).sum())
                union = int(np.logical_or(fg, prev_fg).sum())
                stability_ious.append(float(inter / union) if union > 0 else 1.0)
            prev_fg_masks[scan_key] = fg.copy()

            entropies.append(ent)
            uncertain_fracs.append(unc)
            fg_fracs.append(float(np.mean(fg)))
            gray = (crop.clip(0.0, 1.0) * 255.0).astype(np.uint8)
            rgb = np.stack([gray, gray, gray], axis=-1)
            color_mask = palette[np.clip(cls_map, 0, len(palette) - 1)]
            overlay = rgb.copy()
            overlay[fg] = (0.45 * rgb[fg] + 0.55 * color_mask[fg]).astype(np.uint8)
            Image.fromarray(np.concatenate([rgb, overlay], axis=1)).save(canary_dir / f"{fp.stem}.png")

        epoch_stability_iou = (
            round(float(np.mean(stability_ious)), 5) if stability_ious else None
        )
        return {
            "num_scans": len(scan_files),
            "mean_entropy": round(float(np.mean(entropies)), 5),
            "uncertain_frac": round(float(np.mean(uncertain_fracs)), 5),
            "epoch_stability_iou": epoch_stability_iou,
            "mean_fg_fraction": round(float(np.mean(fg_fracs)), 5),
        }

    return _canary


def _make_visual_callback(val_loader: DataLoader, cfg: dict[str, Any]):
    """Save a quick visual overlay PNG of the first validation sample every N epochs."""
    multilabel = str(cfg.get("model", {}).get("activation", "softmax")).lower() == "sigmoid"

    # Deterministic color palette for up to 32 classes (BG=white/transparent)
    rng = np.random.default_rng(7)
    palette = rng.integers(40, 235, size=(max(len(V7_CLASSES), 64), 3), dtype=np.uint8)
    palette[0] = np.array([255, 255, 255], dtype=np.uint8)

    @torch.no_grad()
    def _callback(ema_model: nn.Module, epoch: int, out_dir: Path, val_metrics: dict[str, Any]) -> None:
        vis_dir = out_dir / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        try:
            batch = next(iter(val_loader))
        except StopIteration:
            return

        device = next(ema_model.parameters()).device
        img = batch["image"][:1].to(device)
        boxes = batch.get("boxes")
        if boxes is None:
            boxes = batch.get("text_boxes")
        if boxes is not None and boxes.numel() > 0:
            boxes = boxes[boxes[:, 0] == 0].to(device)
            if boxes.numel() == 0:
                boxes = None
        else:
            boxes = None

        ema_model.eval()
        out = ema_model(img, boxes=boxes) if boxes is not None else ema_model(img)
        logits = out["logits"][0].float().cpu()

        if multilabel:
            probs = torch.sigmoid(logits)
            fg_probs = probs[1:]
            max_fg, arg_fg = fg_probs.max(dim=0)
            cls_map = torch.where(max_fg >= 0.5, arg_fg + 1, torch.zeros_like(arg_fg)).numpy()
        else:
            cls_map = logits.argmax(dim=0).numpy()

        gray = (img[0, 0].cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)
        color_mask = palette[np.clip(cls_map, 0, len(palette) - 1)]
        fg = cls_map > 0
        overlay = rgb.copy()
        overlay[fg] = (0.45 * rgb[fg] + 0.55 * color_mask[fg]).astype(np.uint8)

        side_by_side = np.concatenate([rgb, overlay], axis=1)
        Image.fromarray(side_by_side).save(vis_dir / f"val_epoch_{epoch + 1:03d}.png")

        if "char_logits" in out and out["char_logits"].numel() > 0:
            decoded = ctc_greedy_decode(out["char_logits"])
            (vis_dir / f"val_epoch_{epoch + 1:03d}_text.json").write_text(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "miou_rare": val_metrics.get("miou_rare"),
                        "cer": val_metrics.get("cer"),
                        "decoded_texts": decoded,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    return _callback


def export_best_checkpoint_to_onnx(
    cfg: dict[str, Any],
    ckpt_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Export EMA weights from checkpoint to ONNX opset 17 and verify ORT parity < 1e-4."""
    export_cfg = cfg.get("export", {})
    opset = int(export_cfg.get("opset", 17))
    tol = float(export_cfg.get("ort_parity_tol", 1e-4))
    fuse = bool(export_cfg.get("fuse_rep_blocks", True))

    model = build_model_from_config(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ema_state = ckpt.get("ema", {})
    state_dict = (
        ema_state.get("module")
        if isinstance(ema_state, dict) and "module" in ema_state
        else ckpt["model"]
    )
    model.load_state_dict(state_dict)
    model.eval()

    vision_onnx = out_dir / "dieza-v7-vision.onnx"
    in_channels = int(cfg.get("model", {}).get("in_channels", 1))

    try:
        from dieza_unet_v7.export import export_text_onnx, export_vision_onnx

        v_res = export_vision_onnx(
            model=model,
            output_path=vision_onnx,
            opset=opset,
            fuse=fuse,
            verify_shapes=((1, in_channels, 64, 64), (1, in_channels, 128, 160)),
            atol=tol,
        )
        result: dict[str, Any] = {
            "vision_onnx": str(vision_onnx),
            "vision_max_abs_diff": float(v_res["max_abs_diff"]),
        }
        if model.text_head is not None:
            text_onnx = out_dir / "dieza-v7-text.onnx"
            t_res = export_text_onnx(
                text_head=model.text_head,
                output_path=text_onnx,
                f4_channels=model.vision.f4_channels,
                opset=opset,
                atol=tol,
            )
            result["text_onnx"] = str(text_onnx)
            result["text_max_abs_diff"] = float(t_res["max_abs_diff"])
        return result
    except ImportError:
        pass

    import onnxruntime as ort

    if fuse:
        model.fuse_for_export()

    vision_wrapper = model.vision.export_wrapper().eval()
    has_geom = model.vision.geom_head is not None
    has_text = model.text_head is not None

    output_names = ["logits"]
    if has_geom:
        output_names.append("geom")
    if has_text:
        output_names.append("f4")

    dynamic_axes: dict[str, dict[int, str]] = {"input": {0: "batch", 2: "height", 3: "width"}}
    for name in output_names:
        if name == "f4":
            dynamic_axes[name] = {0: "batch", 2: "h4", 3: "w4"}
        else:
            dynamic_axes[name] = {0: "batch", 2: "height", 3: "width"}

    dummy_x = torch.randn(1, in_channels, 128, 128, dtype=torch.float32)

    torch.onnx.export(
        vision_wrapper,
        (dummy_x,),
        str(vision_onnx),
        opset_version=opset,
        dynamo=False,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )

    sess = ort.InferenceSession(str(vision_onnx), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = vision_wrapper(dummy_x)
    pt_list = [pt_out] if isinstance(pt_out, torch.Tensor) else list(pt_out)
    ort_list = sess.run(None, {"input": dummy_x.numpy()})

    max_diff_vision = 0.0
    for pt_t, ort_arr in zip(pt_list, ort_list):
        diff = float(np.max(np.abs(pt_t.numpy() - ort_arr)))
        max_diff_vision = max(max_diff_vision, diff)
    if max_diff_vision >= tol:
        raise RuntimeError(
            f"ONNX vision parity check FAILED: max_abs_diff={max_diff_vision:.2e} >= tol={tol:.2e}"
        )

    result = {
        "vision_onnx": str(vision_onnx),
        "vision_max_abs_diff": max_diff_vision,
    }

    if has_text and model.text_head is not None:
        text_onnx = out_dir / "dieza-v7-text.onnx"
        with torch.no_grad():
            f4_sample = pt_list[-1]
        dummy_boxes = torch.tensor([[0.0, 8.0, 16.0, 96.0, 48.0]], dtype=torch.float32)
        torch.onnx.export(
            model.text_head.eval(),
            (f4_sample, dummy_boxes),
            str(text_onnx),
            opset_version=opset,
            dynamo=False,
            input_names=["f4", "boxes"],
            output_names=["char_logits"],
            dynamic_axes={
                "f4": {0: "batch", 2: "h4", 3: "w4"},
                "boxes": {0: "num_boxes"},
                "char_logits": {0: "num_boxes"},
            },
            do_constant_folding=True,
        )
        text_sess = ort.InferenceSession(str(text_onnx), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_text = model.text_head(f4_sample, dummy_boxes).numpy()
        ort_text = text_sess.run(None, {"f4": f4_sample.numpy(), "boxes": dummy_boxes.numpy()})[0]
        max_diff_text = float(np.max(np.abs(pt_text - ort_text)))
        if max_diff_text >= tol:
            raise RuntimeError(
                f"ONNX text parity check FAILED: max_abs_diff={max_diff_text:.2e} >= tol={tol:.2e}"
            )
        result["text_onnx"] = str(text_onnx)
        result["text_max_abs_diff"] = max_diff_text

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dieza-unet-v7+ OMR + Choral Text model")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument("--train-dir", type=Path, default=None, help="Directory with training .tar shards")
    parser.add_argument("--val-dir", type=Path, default=None, help="Directory with validation .tar shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & logs")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path (.pt) to resume from")
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start model weights from a prior phase checkpoint (.pt) without restoring optimizer/epoch (U-18)",
    )
    parser.add_argument(
        "--gcs-sync-dir",
        type=str,
        default=None,
        help="Optional gs://bucket/runs/<name> (or mirror dir) for async checkpoint sync & Spot SIGTERM flush (U-19)",
    )
    parser.add_argument(
        "--holdout-scans-dir",
        type=Path,
        default=None,
        help="Optional directory of real holdout scan PNG/JPGs for periodic canary monitoring (U-25)",
    )
    parser.add_argument(
        "--real-train-dir",
        type=Path,
        default=None,
        help="Optional directory of Phase 4 real pseudo-labeled/CVAT .tar shards (MixedSyntheticRealDataset, U-20)",
    )
    parser.add_argument(
        "--mid-epoch-ckpt-every",
        type=int,
        default=0,
        help="Optional step interval for mid-epoch checkpoint saving on Spot VMs (0 = epoch-end only)",
    )
    parser.add_argument(
        "--crops-per-page",
        type=int,
        default=1,
        help="Random crops drawn per page per epoch (default: 1; use 2-4 with LRU page cache, U-05)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count from config")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from config")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--device", type=str, default=None, help="Target device (e.g., cuda, cpu)")
    parser.add_argument("--visual-every", type=int, default=5, help="Save visual overlays every N epochs")
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=None,
        help="Limit train/val batches per epoch for quick smoke verification",
    )
    parser.add_argument(
        "--smoke-synthetic",
        action="store_true",
        help="Use in-memory synthetic OMR+geom+text data instead of .tar shards",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=None,
        help="Optional spatial tile size override (useful for quick smoke tests)",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export EMA best.pt to ONNX opset 17 with ORT parity check after training",
    )
    parser.add_argument(
        "--change-tag",
        type=str,
        default=None,
        help="Short changepoint tag stored in run_manifest.json (e.g. switch-sigmoid-32)",
    )
    parser.add_argument(
        "--change-category",
        type=str,
        default=None,
        help="Optional change category (baseline|data|architecture|loss|head|hyperparams|metric_formula|postprocess)",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=None,
        help="Optional free-form run notes recorded in run_manifest.json",
    )
    parser.add_argument(
        "--step-log-every",
        type=int,
        default=None,
        help="Emit intra-epoch optimization telemetry to steps.jsonl every N optimizer steps (default: 25)",
    )
    parser.add_argument(
        "--raw-val-every",
        type=int,
        default=None,
        help="Evaluate raw (non-EMA) model every N epochs to measure ema_vs_raw_gap (default: 5; 0 disables)",
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=None,
        help="Path to expected_trajectories.yaml for live online forecasting",
    )
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoardSink even if tensorboard is installed",
    )
    parser.add_argument(
        "--dvclive",
        action="store_true",
        help="Enable optional DVCLiveSink (scalar metrics/params only -> <out-dir>/dvclive/)",
    )
    parser.add_argument(
        "--alert-webhook",
        type=str,
        default=None,
        help="Optional HTTP(S) webhook URL for AlertSink (transmits scalar metrics/metadata only)",
    )
    parser.add_argument(
        "--no-alerts",
        action="store_true",
        help="Disable AlertSink (no alerts.jsonl or webhook notifications)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = int(args.epochs)
    if args.grad_accum is not None:
        cfg.setdefault("train", {})["grad_accum"] = max(1, int(args.grad_accum))
    batch_size = int(args.batch_size or cfg.get("train", {}).get("batch_size", 8))

    train_loader, val_loader = _build_dataloaders(
        cfg=cfg,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        batch_size=batch_size,
        num_workers=args.num_workers,
        smoke_synthetic=args.smoke_synthetic,
        tile_size_override=args.tile_size,
        real_train_dir=args.real_train_dir,
        crops_per_page=args.crops_per_page,
    )

    canary_cb = (
        _make_holdout_canary_callback(args.holdout_scans_dir, cfg)
        if args.holdout_scans_dir is not None and args.holdout_scans_dir.exists()
        else None
    )

    manifest_meta: dict[str, Any] = {
        "config_path": str(args.config),
        "dataset_fingerprint": (
            "smoke_synthetic"
            if args.smoke_synthetic
            else compute_dataset_fingerprint(args.train_dir)
        ),
        "val_fingerprint": (
            "smoke_synthetic"
            if args.smoke_synthetic
            else compute_dataset_fingerprint(args.val_dir)
        ),
        "change_tag": args.change_tag,
        "change_category": args.change_category,
        "notes": args.notes,
    }

    model = build_model_from_config(cfg)
    trainer = DiezaTrainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=args.out_dir,
        device=args.device,
        visual_callback=_make_visual_callback(val_loader, cfg),
        visual_every=args.visual_every,
        checkpoint_callback=None,
        canary_callback=canary_cb,
        mid_epoch_ckpt_every=args.mid_epoch_ckpt_every,
        enable_tensorboard=not args.no_tensorboard,
        enable_dvclive=True if args.dvclive else None,
        enable_alerts=False if args.no_alerts else None,
        alert_webhook_url=args.alert_webhook,
        step_log_every=args.step_log_every,
        raw_val_every=args.raw_val_every,
        trajectories_path=args.trajectories,
        manifest_meta=manifest_meta,
    )

    syncer: GCSCheckpointSyncer | None = None
    if args.gcs_sync_dir:
        syncer = GCSCheckpointSyncer(
            args.gcs_sync_dir,
            on_sync_result=trainer.record_remote_sync,
        )

        def _ckpt_callback(last_path: Path, is_best: bool, epoch: int, record: dict[str, Any]) -> None:
            assert syncer is not None
            out_root = Path(args.out_dir)
            mon_cfg = cfg.get("monitoring", {}) if isinstance(cfg.get("monitoring"), dict) else {}
            extra_dirs: list[tuple[Path, str]] = [(out_root / "tb", "tb")]
            if args.dvclive or bool(mon_cfg.get("dvclive", False)):
                extra_dirs.append((out_root / "dvclive", "dvclive"))
            syncer.sync_checkpoint_async(
                last_path,
                is_best=is_best,
                history_path=out_root / "history.jsonl",
                extra_files=(
                    out_root / "run_manifest.json",
                    out_root / "epochs.jsonl",
                    out_root / "steps.jsonl",
                    out_root / "alerts.jsonl",
                    out_root / "heartbeat.json",
                ),
                extra_dirs=tuple(extra_dirs),
                epoch=epoch,
                global_step=trainer.global_step,
            )

        trainer.checkpoint_callback = _ckpt_callback

    # Register SIGTERM/SIGINT handler for Spot preemption safety (<30s grace period, U-19)
    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        print(f"\n[dieza-v7] Received signal {signum}; requesting clean stop & checkpoint flush...", flush=True)
        trainer.request_stop()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_stop_signal)
            except (ValueError, OSError):
                pass

    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"--resume checkpoint does not exist: {args.resume}")
        print(f"[dieza-v7] Resuming from checkpoint: {args.resume}", flush=True)
        trainer.resume_from(args.resume)
    elif args.init_from is not None:
        if not args.init_from.is_file():
            raise FileNotFoundError(f"--init-from checkpoint does not exist: {args.init_from}")
        transfer = trainer.load_pretrained_weights(args.init_from, prefer_ema=True)
        print(
            f"[dieza-v7] Warm-started from {args.init_from}: "
            f"loaded_keys={transfer['loaded_keys']} expanded={transfer['expanded_keys']} "
            f"transfer={transfer['transfer_ratio'] * 100:.2f}%",
            flush=True,
        )

    print(
        f"[dieza-v7] Starting training | experiment={cfg.get('experiment', 'unnamed')} | "
        f"device={trainer.device} | amp={trainer.use_amp} ({trainer.amp_dtype}) | "
        f"epochs={trainer.epochs} | grad_accum={trainer.grad_accum} | attempt_id={trainer.attempt_id}",
        flush=True,
    )

    try:
        summary = trainer.fit(
            epochs=args.epochs,
            max_train_steps=args.smoke_steps,
            max_val_steps=args.smoke_steps,
        )
    finally:
        if syncer is not None:
            syncer.flush(timeout_sec=25.0)
        trainer.close()
        if syncer is not None:
            out_root = Path(args.out_dir)
            for rel_name in ("heartbeat.json", "alerts.jsonl", "run_manifest.json", "epochs.jsonl"):
                fp = out_root / rel_name
                if fp.is_file():
                    try:
                        syncer.upload_file(fp, rel_name=rel_name)
                    except Exception as exc:  # noqa: BLE001 — final telemetry sync must not mask exit status
                        logger.warning("Final telemetry upload failed for %s: %s", rel_name, type(exc).__name__)
            syncer.close(timeout_sec=25.0)

    print(
        f"[dieza-v7] Finished | best_score={summary['best_score']:.4f} | "
        f"epochs_completed={summary.get('epochs_completed')}/{summary.get('epochs_planned')} | "
        f"best_ckpt={summary['best_checkpoint']} | interrupted={summary.get('interrupted', False)} | "
        f"aborted_nonfinite={summary.get('aborted_nonfinite', False)}",
        flush=True,
    )

    if summary.get("interrupted", False):
        return 143

    if summary.get("aborted_nonfinite", False):
        print(
            "[dieza-v7] Training aborted due to non-finite loss/gradients; "
            "skipping ONNX export and preserving last known good checkpoints.",
            flush=True,
        )
        return 1

    if args.export_onnx:
        best_ckpt = Path(summary["best_checkpoint"])
        if not best_ckpt.exists():
            best_ckpt = Path(summary["last_checkpoint"])
        if not best_ckpt.exists():
            print(
                "[dieza-v7] WARNING: No valid checkpoint found (best.pt/last.pt missing); "
                "skipping ONNX export.",
                flush=True,
            )
            return 1
        print(f"[dieza-v7] Exporting EMA weights from {best_ckpt} to ONNX opset 17...")
        export_info = export_best_checkpoint_to_onnx(cfg, best_ckpt, args.out_dir)
        print(f"[dieza-v7] ONNX export & parity check PASSED: {json.dumps(export_info, indent=2)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
