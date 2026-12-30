"""nnU-Net-grade training engine for dieza-unet-v7+ (local CPU/GPU and Google Colab T4/L4/A100)."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

from dieza_unet_v7.constants import CHORAL_ALPHABET
from dieza_unet_v7.training.ema import ModelEMA
from dieza_unet_v7.training.losses import DiezaMultiTaskLoss, ctc_greedy_decode
from dieza_unet_v7.training.metrics import (
    IoUAccumulator,
    composite_checkpoint_score,
    compute_cer_wer,
    compute_rare_miou,
    evaluate_geometry_predictions,
)

# Priority glyphs derived dynamically from CHORAL_ALPHABET (all non-ASCII letters except base Russian а-я, U-17)
_PRIORITY_GLYPHS: frozenset[str] = frozenset(
    ch
    for ch in CHORAL_ALPHABET[2:]
    if ch in "ёЁйЙ" or (ord(ch) > 127 and ch.isalpha() and not ("а" <= ch.lower() <= "я"))
)
_DYNAMIC_TOKENS = frozenset({"p", "pp", "ppp", "mp", "mf", "f", "ff", "fff", "sf", "sfz", "fp", "rfz"})


def _is_priority_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.lower() in _DYNAMIC_TOKENS:
        return True
    return any(ch in _PRIORITY_GLYPHS for ch in stripped)


def _select_text_rois_with_quota(
    boxes: torch.Tensor,
    texts: list[str] | None,
    max_rois: int,
    *,
    priority_quota: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, list[str] | None, torch.Tensor]:
    """Subsample text RoIs up to ``max_rois`` using a balanced quota (<=50% priority, rest random, U-17)."""
    n = int(boxes.shape[0])
    if max_rois <= 0 or n <= max_rois:
        idx = torch.arange(n, device=boxes.device, dtype=torch.long)
        return boxes, texts, idx

    gen = rng if rng is not None else np.random.default_rng()
    if texts is None or len(texts) != n:
        chosen = np.sort(gen.choice(n, size=max_rois, replace=False))
    else:
        prio_idx = [i for i, t in enumerate(texts) if _is_priority_text(t)]
        norm_idx = [i for i, t in enumerate(texts) if not _is_priority_text(t)]
        max_prio = min(len(prio_idx), max(1, round(max_rois * priority_quota)))
        take_prio = (
            gen.choice(prio_idx, size=max_prio, replace=False).tolist()
            if max_prio > 0 and prio_idx
            else []
        )
        rem = max_rois - len(take_prio)
        take_norm: list[int] = []
        if rem > 0 and norm_idx:
            take_norm = gen.choice(norm_idx, size=min(rem, len(norm_idx)), replace=False).tolist()
        rem2 = max_rois - len(take_prio) - len(take_norm)
        extra_prio: list[int] = []
        if rem2 > 0:
            leftover = [i for i in prio_idx if i not in set(take_prio)]
            if leftover:
                extra_prio = gen.choice(leftover, size=min(rem2, len(leftover)), replace=False).tolist()
        chosen = np.sort(np.asarray(take_prio + take_norm + extra_prio, dtype=np.int64))

    idx_t = torch.from_numpy(chosen).to(device=boxes.device, dtype=torch.long)
    sel_boxes = boxes.index_select(0, idx_t)
    sel_texts = [texts[int(i)] for i in chosen.tolist()] if texts is not None else None
    return sel_boxes, sel_texts, idx_t


def _resolve_precision(device: torch.device, requested: str) -> tuple[torch.dtype, bool, bool]:
    """Resolve AMP dtype, enabled flag, and GradScaler enabled flag from hardware + config.

    Rules:
        - CUDA + bf16 requested + bf16 supported -> (bfloat16, amp=True, scaler=False) [L4/A100/H100]
        - CUDA + fp16 (or bf16 fallback on T4)   -> (float16,  amp=True, scaler=True)  [T4]
        - XPU  + bf16 requested                  -> (bfloat16, amp=True, scaler=False) [Intel Arc/Max, U-31]
        - XPU  + fp16 requested                  -> (float16,  amp=True, scaler=True)
        - fp32 / CPU / MPS                       -> (float32,  amp=False, scaler=False)
    """
    req = str(requested).lower().strip()
    if device.type == "xpu":
        if req == "bf16":
            return torch.bfloat16, True, False
        if req == "fp16":
            return torch.float16, True, True
        return torch.float32, False, False

    if device.type != "cuda":
        return torch.float32, False, False

    if req == "bf16":
        # Only use bf16 on Ampere+ GPUs (compute capability >= 8.0); Turing (T4 cc 7.5) should use native fp16.
        major, _minor = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16, True, False
        return torch.float16, True, True
    if req == "fp16":
        return torch.float16, True, True
    return torch.float32, False, False


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=(device.type == "cuda"))
        else:
            moved[k] = v
    return moved


def _extract_images(batch: dict[str, Any]) -> torch.Tensor:
    for key in ("image", "images", "x"):
        if key in batch:
            return batch[key]
    raise KeyError("Batch must contain 'image', 'images', or 'x'")


def _extract_mask(batch: dict[str, Any]) -> torch.Tensor:
    for key in ("mask", "masks", "target"):
        if key in batch:
            return batch[key]
    raise KeyError("Batch must contain 'mask', 'masks', or 'target'")


def _extract_boxes(batch: dict[str, Any]) -> torch.Tensor | None:
    for key in ("boxes", "text_boxes"):
        if key in batch and batch[key] is not None:
            return batch[key]
    return None


def _extract_texts(batch: dict[str, Any]) -> list[str] | None:
    for key in ("text_strings", "text_targets", "texts"):
        val = batch.get(key)
        if val is not None and not isinstance(val, torch.Tensor):
            return list(val)
    return None


def _model_accepts_boxes(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    if "boxes" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_epochs))
    warmup = max(0, min(int(warmup_epochs), max(0, total - 1)))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return max(0.1, float(epoch + 1) / float(warmup))
        if total <= warmup:
            return 1.0
        progress = float(epoch - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class DiezaTrainer:
    """End-to-end trainer for dieza-unet-v7+ (v7.0 drop-in, v7.5 multi-label+geom, v7.8 multi-task)."""

    def __init__(
        self,
        model: nn.Module,
        cfg: dict[str, Any],
        train_loader: DataLoader | Any,
        val_loader: DataLoader | Any,
        out_dir: str | Path,
        device: torch.device | str | None = None,
        visual_callback: Callable[[nn.Module, int, Path, dict[str, Any]], None] | None = None,
        visual_every: int = 5,
        checkpoint_callback: Callable[[Path, bool, int, dict[str, Any]], None] | None = None,
        canary_callback: Callable[[nn.Module, int, Path, dict[str, Any]], dict[str, Any] | None] | None = None,
        mid_epoch_ckpt_every: int = 0,
    ) -> None:
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.visual_callback = visual_callback
        self.visual_every = max(1, int(visual_every))
        self.checkpoint_callback = checkpoint_callback
        self.canary_callback = canary_callback
        self.mid_epoch_ckpt_every = max(0, int(mid_epoch_ckpt_every))
        self._stop_requested = False

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        model_cfg = cfg.get("model", {})
        train_cfg = cfg.get("train", {})

        self.num_classes = int(model_cfg.get("num_classes", 24))
        self.multilabel = str(model_cfg.get("activation", "softmax")).lower() == "sigmoid"
        self.epochs = int(train_cfg.get("epochs", 40))
        self.grad_accum = max(1, int(train_cfg.get("grad_accum", 1)))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.max_text_rois_per_batch = int(train_cfg.get("max_text_rois_per_batch", 256))
        self._roi_rng = np.random.default_rng(int(train_cfg.get("seed", 42)))

        self.amp_dtype, self.use_amp, self.use_scaler = _resolve_precision(
            self.device,
            str(train_cfg.get("precision", "bf16")),
        )

        self.model = model.to(self.device)
        self._accepts_boxes = _model_accepts_boxes(self.model)

        self.criterion = DiezaMultiTaskLoss(cfg).to(self.device)

        lr = float(train_cfg.get("lr", 3e-4))
        weight_decay = float(train_cfg.get("weight_decay", 1e-2))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        default_warmup = min(3, max(1, self.epochs // 10)) if self.epochs > 2 else 0
        warmup_epochs = int(train_cfg.get("warmup_epochs", default_warmup))
        min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.01))
        self.scheduler = _build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=warmup_epochs,
            min_lr_ratio=min_lr_ratio,
        )

        scaler_dev = self.device.type if self.use_scaler else "cpu"
        self.scaler = torch.amp.GradScaler(scaler_dev, enabled=self.use_scaler)

        ema_decay = float(train_cfg.get("ema_decay", 0.999))
        self.ema = ModelEMA(self.model, decay=ema_decay, device=self.device)

        self.start_epoch = 0
        self.global_step = 0
        self.best_score = float("-inf")
        self.history: list[dict[str, Any]] = []

    def request_stop(self) -> None:
        """Signal the trainer to stop cleanly at the next safe checkpoint boundary (SIGTERM, U-19)."""
        self._stop_requested = True

    def _prepare_train_text_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Apply quota-based max_text_rois_per_batch subsampling during training to prevent OOM (U-17)."""
        boxes = _extract_boxes(batch)
        if boxes is None or boxes.numel() == 0 or self.max_text_rois_per_batch <= 0:
            return batch
        if boxes.shape[0] <= self.max_text_rois_per_batch:
            return batch

        texts = _extract_texts(batch)
        sel_boxes, sel_texts, _ = _select_text_rois_with_quota(
            boxes,
            texts,
            max_rois=self.max_text_rois_per_batch,
            priority_quota=0.5,
            rng=self._roi_rng,
        )
        out_batch = dict(batch)
        for key in ("boxes", "text_boxes"):
            if key in out_batch:
                out_batch[key] = sel_boxes
        if sel_texts is not None:
            for key in ("text_strings", "texts"):
                if key in out_batch:
                    out_batch[key] = sel_texts
            out_batch["text_targets"] = sel_texts
            out_batch.pop("text_target_lengths", None)
        return out_batch

    def _forward_model(self, module: nn.Module, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        images = _extract_images(batch)
        boxes = _extract_boxes(batch)
        if self._accepts_boxes and boxes is not None:
            out = module(images, boxes=boxes)
        elif self._accepts_boxes:
            out = module(images, boxes=None)
        else:
            out = module(images)

        if isinstance(out, dict):
            return out
        return {"logits": out}

    def _optimizer_step(self) -> None:
        if self.use_scaler:
            self.scaler.unscale_(self.optimizer)
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if self.use_scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.update(self.model)
        self.global_step += 1

    def train_epoch(self, epoch: int, max_steps: int | None = None) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        running = {"loss": 0.0, "loss_omr": 0.0, "loss_ds": 0.0, "loss_geom": 0.0, "loss_text": 0.0}
        num_batches = 0
        pending_accum = 0

        try:
            total_steps = len(self.train_loader)
            if max_steps is not None:
                total_steps = min(total_steps, max_steps)
        except TypeError:
            total_steps = max_steps or 0
        log_every = max(1, min(25, total_steps // 4)) if total_steps > 0 else 25
        t_epoch = time.perf_counter()

        for step_idx, raw_batch in enumerate(self.train_loader):
            if self._stop_requested:
                break
            if max_steps is not None and step_idx >= max_steps:
                break

            batch = _move_batch_to_device(raw_batch, self.device)
            batch = self._prepare_train_text_batch(batch)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                outputs = self._forward_model(self.model, batch)
                loss_dict = self.criterion(outputs, batch)
                scaled_loss = loss_dict["loss"] / self.grad_accum

            if self.use_scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            pending_accum += 1
            num_batches += 1
            for k in running:
                running[k] += float(loss_dict[k].detach().item())

            if pending_accum >= self.grad_accum:
                self._optimizer_step()
                pending_accum = 0
                if (
                    self.mid_epoch_ckpt_every > 0
                    and self.global_step % self.mid_epoch_ckpt_every == 0
                ):
                    ckpt_path = self.save_checkpoint(
                        self.out_dir / "last.pt",
                        epoch=epoch - 1,
                        metrics={"mid_epoch": epoch, "global_step": self.global_step},
                    )
                    if self.checkpoint_callback is not None:
                        self.checkpoint_callback(ckpt_path, False, epoch - 1, {"mid_epoch": epoch})

            if num_batches % log_every == 0 or (total_steps > 0 and num_batches == total_steps):
                avg_loss = running["loss"] / num_batches
                step_label = f"{num_batches}/{total_steps}" if total_steps > 0 else str(num_batches)
                print(
                    f"  [epoch {epoch + 1:03d} | step {step_label}] "
                    f"loss={avg_loss:.4f} ({time.perf_counter() - t_epoch:.1f}s)",
                    flush=True,
                )

        if pending_accum > 0:
            self._optimizer_step()

        denom = max(1, num_batches)
        return {f"train_{k}": v / denom for k, v in running.items()}

    @torch.no_grad()
    def validate(self, max_steps: int | None = None) -> dict[str, Any]:
        eval_model = self.ema.module
        eval_model.eval()

        iou_acc = IoUAccumulator(num_classes=self.num_classes, multilabel=self.multilabel)
        val_losses = {"loss": 0.0, "loss_omr": 0.0, "loss_ds": 0.0, "loss_geom": 0.0, "loss_text": 0.0}
        num_batches = 0

        pred_texts: list[str] = []
        gt_texts: list[str] = []
        geom_stats_list: list[dict[str, float]] = []

        for step_idx, raw_batch in enumerate(self.val_loader):
            if max_steps is not None and step_idx >= max_steps:
                break

            batch = _move_batch_to_device(raw_batch, self.device)
            boxes = _extract_boxes(batch)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                # Chunk validation text RoIs when a batch exceeds max_text_rois_per_batch (U-17)
                if (
                    self._accepts_boxes
                    and boxes is not None
                    and self.max_text_rois_per_batch > 0
                    and boxes.shape[0] > self.max_text_rois_per_batch
                    and hasattr(eval_model, "vision")
                    and getattr(eval_model, "text_head", None) is not None
                ):
                    images = _extract_images(batch)
                    outputs = eval_model.vision(images, return_f4=True)
                    f4 = outputs["f4"]
                    text_head = eval_model.text_head
                    chunks_logits: list[torch.Tensor] = []
                    chunks_lengths: list[torch.Tensor] = []
                    step = self.max_text_rois_per_batch
                    for s0 in range(0, boxes.shape[0], step):
                        sub_boxes = boxes[s0 : s0 + step]
                        if hasattr(text_head, "forward_with_lengths"):
                            c_log, c_len, _ = text_head.forward_with_lengths(f4, sub_boxes)
                            chunks_logits.append(c_log)
                            chunks_lengths.append(c_len)
                        else:
                            c_log = text_head(f4, sub_boxes)
                            chunks_logits.append(c_log)
                            chunks_lengths.append(
                                torch.full((c_log.shape[0],), c_log.shape[1], dtype=torch.long, device=c_log.device)
                            )
                    max_t = max(c.shape[1] for c in chunks_logits)
                    padded = [
                        torch.nn.functional.pad(c, (0, 0, 0, max_t - c.shape[1]))
                        if c.shape[1] < max_t
                        else c
                        for c in chunks_logits
                    ]
                    outputs["char_logits"] = torch.cat(padded, dim=0)
                    outputs["text_input_lengths"] = torch.cat(chunks_lengths, dim=0)
                else:
                    outputs = self._forward_model(eval_model, batch)
                loss_dict = self.criterion(outputs, batch)

            for k in val_losses:
                val_losses[k] += float(loss_dict[k].detach().item())
            num_batches += 1

            logits = outputs["logits"]
            masks = _extract_mask(batch)
            preds = torch.sigmoid(logits) if self.multilabel else logits
            iou_acc.update(preds, masks)

            if "geom" in outputs and batch.get("geom") is not None and outputs["geom"].shape[1] == 8:
                gm = evaluate_geometry_predictions(
                    outputs["geom"],
                    batch["geom"],
                    geom_mask=batch.get("geom_mask"),
                    has_geom_gt=batch.get("has_geom_gt"),
                )
                if gm:
                    geom_stats_list.append(gm)

            batch_texts = _extract_texts(batch)
            if (
                "char_logits" in outputs
                and outputs["char_logits"].numel() > 0
                and batch_texts is not None
                and len(batch_texts) > 0
            ):
                decoded = ctc_greedy_decode(
                    outputs["char_logits"],
                    input_lengths=outputs.get("text_input_lengths"),
                )
                n_cmp = min(len(decoded), len(batch_texts))
                pred_texts.extend(decoded[:n_cmp])
                gt_texts.extend(batch_texts[:n_cmp])

        class_ious = iou_acc.compute()
        miou_rare = compute_rare_miou(class_ious)

        cer: float | None = None
        wer: float | None = None
        if gt_texts:
            ocr_metrics = compute_cer_wer(pred_texts, gt_texts)
            cer = ocr_metrics["cer"]
            wer = ocr_metrics["wer"]

        score = composite_checkpoint_score(miou_rare, cer)
        denom = max(1, num_batches)
        geom_summary: dict[str, float] = {}
        if geom_stats_list:
            for key in ("geom_endpoint_f1", "geom_pair_f1", "geom_offset_mae_px", "geom_stem_miou"):
                vals = [d[key] for d in geom_stats_list if key in d]
                if vals:
                    geom_summary[key] = float(sum(vals) / len(vals))
        return {
            "val_loss": val_losses["loss"] / denom,
            "val_loss_omr": val_losses["loss_omr"] / denom,
            "val_loss_ds": val_losses["loss_ds"] / denom,
            "val_loss_geom": val_losses["loss_geom"] / denom,
            "val_loss_text": val_losses["loss_text"] / denom,
            "miou_rare": miou_rare,
            "class_ious": class_ious,
            "cer": cer,
            "wer": wer,
            "score": score,
            **geom_summary,
        }

    def save_checkpoint(self, path: str | Path, epoch: int, metrics: dict[str, Any] | None = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_score": float(self.best_score),
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.cfg,
            "metrics": metrics or {},
        }
        tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    def resume_from(self, ckpt_path: str | Path) -> dict[str, Any]:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        ckpt = torch.load(p, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        if "ema" in ckpt and ckpt["ema"] is not None:
            self.ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt and ckpt["scheduler"] is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and ckpt["scaler"] is not None:
            try:
                self.scaler.load_state_dict(ckpt["scaler"])
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                # Ignore scaler state mismatch when resuming across CPU/T4/L4 precision modes
                logger.warning("Skipping GradScaler state restore due to precision mismatch: %s", exc)

        self.start_epoch = int(ckpt.get("epoch", -1)) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_score = float(ckpt.get("best_score", float("-inf")))
        return ckpt

    def load_pretrained_weights(
        self,
        ckpt_path: str | Path,
        *,
        prefer_ema: bool = True,
        new_class_prior_bias: float = -4.6,
    ) -> dict[str, Any]:
        """Warm-start weights from a previous phase checkpoint (--init-from, U-18).

        Copies every matching parameter/buffer by shape, expands 24->32 classifier & DS heads
        with prior log-odds bias ``-4.6`` on classes 24..31, resets ``ema.num_updates = 0``,
        and leaves optimizer/scheduler/epoch fresh for the new phase.
        """
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {p}")
        ckpt = torch.load(p, map_location=self.device, weights_only=False)

        src_sd: dict[str, torch.Tensor] | None = None
        if isinstance(ckpt, dict):
            if prefer_ema and isinstance(ckpt.get("ema"), dict):
                ema_obj = ckpt["ema"]
                src_sd = ema_obj.get("module") if isinstance(ema_obj.get("module"), dict) else ema_obj
            if src_sd is None and isinstance(ckpt.get("model"), dict):
                src_sd = ckpt["model"]
            if src_sd is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                src_sd = ckpt
        if src_sd is None:
            raise KeyError(f"Could not extract weights from pretrained checkpoint {p}")

        tgt_sd = self.model.state_dict()
        updated_sd = dict(tgt_sd)

        loaded_keys: list[str] = []
        expanded_keys: list[str] = []
        skipped_keys: list[str] = []
        loaded_params = 0
        total_params = sum(int(t.numel()) for t in tgt_sd.values())

        for key, tgt_t in tgt_sd.items():
            if key not in src_sd:
                skipped_keys.append(key)
                continue
            src_t = src_sd[key].to(device=tgt_t.device, dtype=tgt_t.dtype)
            if src_t.shape == tgt_t.shape:
                updated_sd[key] = src_t.clone()
                loaded_keys.append(key)
                loaded_params += int(tgt_t.numel())
            elif (
                src_t.ndim == tgt_t.ndim
                and src_t.ndim in (1, 4)
                and src_t.shape[1:] == tgt_t.shape[1:]
                and src_t.shape[0] < tgt_t.shape[0]
                and (
                    "omr_head.classifier" in key
                    or "ds_heads." in key
                )
            ):
                # 24 -> 32 class head expansion: copy [0:24] and init extra class bias to prior log-odds
                merged = tgt_t.clone()
                c_src = int(src_t.shape[0])
                merged[:c_src].copy_(src_t)
                if key.endswith(".bias"):
                    merged[c_src:].fill_(float(new_class_prior_bias))
                updated_sd[key] = merged
                expanded_keys.append(key)
                loaded_params += int(src_t.numel())
            else:
                skipped_keys.append(key)

        self.model.load_state_dict(updated_sd, strict=True)

        # Ensure newly-added GeometryHead heatmap bias starts at prior log-odds (-4.6)
        geom_head = getattr(getattr(self.model, "vision", None), "geom_head", None)
        if (
            geom_head is not None
            and hasattr(geom_head, "proj")
            and geom_head.proj.bias is not None
            and not any("geom_head.proj.bias" in k for k in loaded_keys)
        ):
            with torch.no_grad():
                geom_head.proj.bias[:2].fill_(float(new_class_prior_bias))

        # Re-sync EMA from the warm-started model with num_updates = 0
        self.ema = ModelEMA(self.model, decay=self.ema.decay, device=self.device)
        self.start_epoch = 0
        self.global_step = 0
        self.best_score = float("-inf")

        transfer_ratio = loaded_params / max(1, total_params)
        if transfer_ratio < 0.10:
            logger.warning(
                "Low pretrained transfer ratio %.2f%% from %s (likely width/depth mismatch, U-18)",
                transfer_ratio * 100.0,
                p,
            )
        return {
            "source_path": str(p),
            "loaded_keys": len(loaded_keys),
            "expanded_keys": expanded_keys,
            "skipped_keys": len(skipped_keys),
            "loaded_params": loaded_params,
            "total_params": total_params,
            "transfer_ratio": float(transfer_ratio),
        }

    def fit(
        self,
        epochs: int | None = None,
        max_train_steps: int | None = None,
        max_val_steps: int | None = None,
    ) -> dict[str, Any]:
        total_epochs = self.epochs if epochs is None else int(epochs)
        history_path = self.out_dir / "history.jsonl"

        for epoch in range(self.start_epoch, total_epochs):
            if self._stop_requested:
                break

            ds = getattr(self.train_loader, "dataset", None)
            if ds is not None and hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

            t0 = time.perf_counter()
            lr_now = float(self.optimizer.param_groups[0]["lr"])

            train_metrics = self.train_epoch(epoch, max_steps=max_train_steps)
            if self._stop_requested:
                # Emergency checkpoint on SIGTERM mid-epoch: save epoch-1 so next resume doesn't skip this epoch
                last_path = self.save_checkpoint(
                    self.out_dir / "last.pt",
                    epoch=epoch - 1,
                    metrics={"interrupted_epoch": epoch, "global_step": self.global_step},
                )
                if self.checkpoint_callback is not None:
                    self.checkpoint_callback(last_path, False, epoch - 1, {"interrupted": True})
                break

            val_metrics = self.validate(max_steps=max_val_steps)
            self.scheduler.step()

            elapsed = time.perf_counter() - t0
            record = {
                "epoch": epoch,
                "lr": lr_now,
                "elapsed_sec": round(elapsed, 3),
                **train_metrics,
                "val_loss": val_metrics["val_loss"],
                "val_loss_omr": val_metrics["val_loss_omr"],
                "val_loss_ds": val_metrics["val_loss_ds"],
                "val_loss_geom": val_metrics["val_loss_geom"],
                "val_loss_text": val_metrics["val_loss_text"],
                "miou_rare": val_metrics["miou_rare"],
                "cer": val_metrics["cer"],
                "wer": val_metrics["wer"],
                "score": val_metrics["score"],
                **{k: val_metrics[k] for k in ("geom_endpoint_f1", "geom_pair_f1", "geom_offset_mae_px", "geom_stem_miou") if k in val_metrics},
            }
            if self.canary_callback is not None and ((epoch + 1) % self.visual_every == 0):
                canary_info = self.canary_callback(self.ema.module, epoch, self.out_dir, val_metrics)
                if canary_info:
                    record["canary"] = canary_info
            self.history.append(record)

            is_best = val_metrics["score"] >= self.best_score
            if is_best:
                self.best_score = float(val_metrics["score"])

            last_path = self.save_checkpoint(self.out_dir / "last.pt", epoch=epoch, metrics=record)
            if is_best:
                best_path = self.out_dir / "best.pt"
                best_tmp = best_path.with_suffix(".pt.tmp")
                shutil.copy2(last_path, best_tmp)
                os.replace(best_tmp, best_path)

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            if self.checkpoint_callback is not None:
                self.checkpoint_callback(last_path, is_best, epoch, record)

            cer_part = f" cer={record['cer']:.4f}" if record["cer"] is not None else ""
            best_mark = " *BEST*" if is_best else ""
            print(
                f"[epoch {epoch + 1:03d}/{total_epochs:03d}] lr={lr_now:.2e} "
                f"train_loss={record['train_loss']:.4f} val_loss={record['val_loss']:.4f} "
                f"miou_rare={record['miou_rare']:.4f}{cer_part} "
                f"score={record['score']:.4f} ({elapsed:.1f}s){best_mark}",
                flush=True,
            )

            if self.visual_callback is not None and ((epoch + 1) % self.visual_every == 0):
                self.visual_callback(self.ema.module, epoch, self.out_dir, val_metrics)

        return {
            "best_score": self.best_score,
            "epochs_completed": total_epochs,
            "global_step": self.global_step,
            "interrupted": self._stop_requested,
            "history": self.history,
            "last_checkpoint": str(self.out_dir / "last.pt"),
            "best_checkpoint": str(self.out_dir / "best.pt"),
        }
