"""nnU-Net-grade training engine for dieza-unet-v7+ (local CPU/GPU and Google Colab T4/L4/A100)."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

from dieza_unet_v7.training.ema import ModelEMA
from dieza_unet_v7.training.losses import DiezaMultiTaskLoss, ctc_greedy_decode
from dieza_unet_v7.training.metrics import (
    IoUAccumulator,
    composite_checkpoint_score,
    compute_cer_wer,
    compute_rare_miou,
)


def _resolve_precision(device: torch.device, requested: str) -> tuple[torch.dtype, bool, bool]:
    """Resolve AMP dtype, enabled flag, and GradScaler enabled flag from hardware + config.

    Rules:
        - CUDA + bf16 requested + bf16 supported -> (bfloat16, amp=True, scaler=False) [L4/A100]
        - CUDA + fp16 (or bf16 fallback on T4)   -> (float16,  amp=True, scaler=True)  [T4]
        - CUDA + fp32 or CPU                     -> (float32,  amp=False, scaler=False)
    """
    req = str(requested).lower().strip()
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
    ) -> None:
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.visual_callback = visual_callback
        self.visual_every = max(1, int(visual_every))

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

        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_scaler)

        ema_decay = float(train_cfg.get("ema_decay", 0.999))
        self.ema = ModelEMA(self.model, decay=ema_decay, device=self.device)

        self.start_epoch = 0
        self.global_step = 0
        self.best_score = float("-inf")
        self.history: list[dict[str, Any]] = []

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
            if max_steps is not None and step_idx >= max_steps:
                break

            batch = _move_batch_to_device(raw_batch, self.device)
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
        val_loss_sum = 0.0
        num_batches = 0

        pred_texts: list[str] = []
        gt_texts: list[str] = []

        for step_idx, raw_batch in enumerate(self.val_loader):
            if max_steps is not None and step_idx >= max_steps:
                break

            batch = _move_batch_to_device(raw_batch, self.device)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                outputs = self._forward_model(eval_model, batch)
                loss_dict = self.criterion(outputs, batch)

            val_loss_sum += float(loss_dict["loss"].detach().item())
            num_batches += 1

            logits = outputs["logits"]
            masks = _extract_mask(batch)
            preds = torch.sigmoid(logits) if self.multilabel else logits
            iou_acc.update(preds, masks)

            batch_texts = _extract_texts(batch)
            if (
                "char_logits" in outputs
                and outputs["char_logits"].numel() > 0
                and batch_texts is not None
                and len(batch_texts) > 0
            ):
                decoded = ctc_greedy_decode(outputs["char_logits"])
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
        return {
            "val_loss": val_loss_sum / max(1, num_batches),
            "miou_rare": miou_rare,
            "class_ious": class_ious,
            "cer": cer,
            "wer": wer,
            "score": score,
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
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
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

    def fit(
        self,
        epochs: int | None = None,
        max_train_steps: int | None = None,
        max_val_steps: int | None = None,
    ) -> dict[str, Any]:
        total_epochs = self.epochs if epochs is None else int(epochs)
        history_path = self.out_dir / "history.jsonl"

        for epoch in range(self.start_epoch, total_epochs):
            t0 = time.perf_counter()
            lr_now = float(self.optimizer.param_groups[0]["lr"])

            train_metrics = self.train_epoch(epoch, max_steps=max_train_steps)
            val_metrics = self.validate(max_steps=max_val_steps)
            self.scheduler.step()

            elapsed = time.perf_counter() - t0
            record = {
                "epoch": epoch,
                "lr": lr_now,
                "elapsed_sec": round(elapsed, 3),
                **train_metrics,
                "val_loss": val_metrics["val_loss"],
                "miou_rare": val_metrics["miou_rare"],
                "cer": val_metrics["cer"],
                "wer": val_metrics["wer"],
                "score": val_metrics["score"],
            }
            self.history.append(record)

            is_best = val_metrics["score"] >= self.best_score
            if is_best:
                self.best_score = float(val_metrics["score"])

            self.save_checkpoint(self.out_dir / "last.pt", epoch=epoch, metrics=record)
            if is_best:
                self.save_checkpoint(self.out_dir / "best.pt", epoch=epoch, metrics=record)

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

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
            "history": self.history,
            "last_checkpoint": str(self.out_dir / "last.pt"),
            "best_checkpoint": str(self.out_dir / "best.pt"),
        }
