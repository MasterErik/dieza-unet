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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

from dieza_unet_v7.constants import CHORAL_ALPHABET, TARGET_INTERLINE, V7_CLASSES
from dieza_unet_v7.training.ema import ModelEMA
from dieza_unet_v7.training.forecast import (
    DEFAULT_TRAJECTORIES_PATH,
    evaluate_run_forecast,
    load_expected_trajectories,
    resolve_phase_config,
)
from dieza_unet_v7.training.losses import DiezaMultiTaskLoss, ctc_greedy_decode
from dieza_unet_v7.training.metrics import (
    GeometryAccumulator,
    IoUAccumulator,
    collect_worst_ocr_examples,
    composite_checkpoint_score,
    compute_cer_wer,
    compute_ctc_blank_ratio,
    compute_ctc_empty_pred_ratio,
    compute_diacritic_accuracy,
    compute_rare_miou,
    compute_v6_all23_miou,
    compute_v6_core5_miou,
    compute_v7_extra8_miou,
    evaluate_predicted_box_ocr_tiles,
)
from dieza_unet_v7.training.monitoring import (
    LOG_SCHEMA_VERSION,
    METRIC_SCHEMA_VERSION,
    HeartbeatTracker,
    MetricsLogger,
    build_run_manifest,
    compute_ema_param_delta,
    compute_grad_norms_by_group,
    get_peak_vram_gb,
    resolve_next_attempt_id,
)

# Priority glyphs derived dynamically from CHORAL_ALPHABET (all non-ASCII letters except base Russian а-я, U-17)
_PRIORITY_GLYPHS: frozenset[str] = frozenset(
    ch
    for ch in CHORAL_ALPHABET[2:]
    if ch in "ёЁйЙ" or (ord(ch) > 127 and ch.isalpha() and not ("а" <= ch.lower() <= "я"))
)
_DYNAMIC_TOKENS = frozenset({"p", "pp", "ppp", "mp", "mf", "f", "ff", "fff", "sf", "sfz", "fp", "rfz"})


TEXT_CLASS_ID = V7_CLASSES.index("Text")
# Validation tiles used for the predicted-box reading check; enough for a stable number, cheap per epoch
PREDICTED_BOX_OCR_TILES = 64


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
        - XPU  + bf16 requested + bf16 supported -> (bfloat16, amp=True, scaler=False) [Intel Arc/Max, U-31]
        - XPU  + fp16 (or bf16 fallback)         -> (float16,  amp=True, scaler=True)
        - fp32 / CPU / MPS                       -> (float32,  amp=False, scaler=False)
    """
    req = str(requested).lower().strip()
    if device.type == "xpu":
        if req == "bf16":
            # The query is missing in older PyTorch, where XPU meant bf16-capable Arc/Max only
            bf16_ok = getattr(torch.xpu, "is_bf16_supported", None)
            if bf16_ok is None or bf16_ok():
                return torch.bfloat16, True, False
            return torch.float16, True, True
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


def _is_class_head_param(key: str) -> bool:
    return key.endswith((".weight", ".bias")) and ("omr_head.classifier" in key or "ds_heads." in key)


def _softmax_heads_to_log_odds(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Re-reference linear softmax class heads so their logits are usable with a sigmoid (U-18).

    Softmax logits only matter relative to each other, so their absolute level is arbitrary for a sigmoid.
    Subtracting the background row turns each class logit into ``log(p_class / p_background)``: positive
    exactly where the class beats background. Background itself becomes background vs. the mean class.
    """
    out = dict(state)
    for key, t in state.items():
        if not _is_class_head_param(key) or t.shape[0] < 2:
            continue
        shifted = t - t[:1]
        shifted[0] = t[0] - t[1:].mean(dim=0)
        out[key] = shifted
    return out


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
        metrics_logger: MetricsLogger | None = None,
        enable_tensorboard: bool | None = None,
        enable_dvclive: bool | None = None,
        alert_webhook_url: str | None = None,
        enable_alerts: bool | None = None,
        step_log_every: int | None = None,
        raw_val_every: int | None = None,
        trajectories_path: str | Path | None = None,
        manifest_meta: dict[str, Any] | None = None,
        attempt_id: int | None = None,
        max_consecutive_nan_steps: int | None = None,
        max_consecutive_nonfinite_epochs: int | None = None,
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
        mon_cfg = cfg.get("monitoring", {}) if isinstance(cfg.get("monitoring"), dict) else {}

        self.num_classes = int(model_cfg.get("num_classes", 24))
        self.multilabel = str(model_cfg.get("activation", "softmax")).lower() == "sigmoid"
        self.epochs = int(train_cfg.get("epochs", 40))
        self.grad_accum = max(1, int(train_cfg.get("grad_accum", 1)))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.max_text_rois_per_batch = int(train_cfg.get("max_text_rois_per_batch", 256))
        self.max_consecutive_nan_steps = max(
            0,
            int(
                max_consecutive_nan_steps
                if max_consecutive_nan_steps is not None
                else train_cfg.get("max_consecutive_nan_steps", 20)
            ),
        )
        self.max_consecutive_nonfinite_epochs = max(
            0,
            int(
                max_consecutive_nonfinite_epochs
                if max_consecutive_nonfinite_epochs is not None
                else train_cfg.get("max_consecutive_nonfinite_epochs", 2)
            ),
        )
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

        self.manifest_meta: dict[str, Any] = dict(manifest_meta) if manifest_meta is not None else {}
        self.run_id: str = str(self.manifest_meta.get("run_id") or self.out_dir.name)
        if attempt_id is not None:
            self.attempt_id: int = max(1, int(attempt_id))
        elif self.manifest_meta.get("attempt_id") is not None:
            self.attempt_id = max(1, int(self.manifest_meta["attempt_id"]))
        else:
            self.attempt_id = resolve_next_attempt_id(self.out_dir)

        tb_enabled = (
            bool(enable_tensorboard)
            if enable_tensorboard is not None
            else bool(mon_cfg.get("tensorboard", True))
        )
        dvclive_enabled = (
            bool(enable_dvclive)
            if enable_dvclive is not None
            else bool(mon_cfg.get("dvclive", False))
        )
        alerts_enabled = (
            bool(enable_alerts)
            if enable_alerts is not None
            else bool(mon_cfg.get("alerts", True))
        )
        resolved_webhook_url = (
            alert_webhook_url
            if alert_webhook_url is not None
            else mon_cfg.get("alert_webhook_url")
        )
        self.metrics_logger = (
            metrics_logger
            if metrics_logger is not None
            else MetricsLogger.create_default(
                self.out_dir,
                enable_tensorboard=tb_enabled,
                enable_dvclive=dvclive_enabled,
                enable_alerts=alerts_enabled,
                alert_webhook_url=str(resolved_webhook_url) if resolved_webhook_url is not None else None,
                run_id=self.run_id,
                attempt_id=self.attempt_id,
            )
        )
        self.step_log_every = max(
            1,
            int(step_log_every if step_log_every is not None else mon_cfg.get("step_log_every", 25)),
        )
        raw_val_cfg = raw_val_every if raw_val_every is not None else mon_cfg.get("raw_val_every", 5)
        self.raw_val_every = max(0, int(raw_val_cfg))
        traj_src = trajectories_path if trajectories_path is not None else mon_cfg.get("trajectories_path")
        self._trajectories: dict[str, Any] | None = None
        traj_candidate = Path(traj_src) if traj_src is not None else DEFAULT_TRAJECTORIES_PATH
        if traj_candidate.is_file():
            try:
                self._trajectories = load_expected_trajectories(traj_candidate)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Failed to load trajectories config %s: %s", traj_candidate, exc)

        heartbeat_interval = float(mon_cfg.get("heartbeat_interval_sec", 5.0))
        self.heartbeat = HeartbeatTracker(
            self.out_dir,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            min_write_interval_sec=heartbeat_interval,
            initial_state="init",
            write_on_init=True,
        )

        self.start_epoch = 0
        self.global_step = 0
        self.microbatch_step = 0
        self.skipped_steps = 0
        self._nonfinite_abort = False
        self._manifest: dict[str, Any] | None = None
        self.best_score = float("-inf")
        self._cum_train_sec = 0.0
        self._init_mode = "scratch"
        self._init_source_path: str | None = None
        self._transfer_ratio: float | None = None
        self.history: list[dict[str, Any]] = []
        self.epoch_records: list[dict[str, Any]] = []

    def request_stop(self) -> None:
        """Signal the trainer to stop cleanly at the next safe checkpoint boundary (SIGTERM, U-19)."""
        self._stop_requested = True

    def record_remote_sync(
        self,
        ok: bool,
        epoch: int | None = None,
        global_step: int | None = None,
        error: str | BaseException | None = None,
    ) -> dict[str, Any]:
        """Record async checkpoint sync outcome in heartbeat and emit AlertSink event on failure (Point #3)."""
        hb = self.heartbeat.record_sync_result(
            ok=bool(ok),
            epoch=epoch,
            global_step=global_step,
            error=error,
        )
        if not ok:
            safe_error = hb.get("last_sync_error") or "sync_failed"
            ep_label = f"epoch {int(epoch) + 1}" if epoch is not None else "unknown epoch"
            step_label = int(global_step) if global_step is not None else int(self.global_step)
            self.metrics_logger.notify_event(
                "sync_failed",
                f"Remote checkpoint sync failed at {ep_label} (step {step_label}): {safe_error}",
                {
                    "epoch": int(epoch) if epoch is not None else None,
                    "global_step": step_label,
                    "attempt_id": int(self.attempt_id),
                    "sync_consecutive_failures": int(hb.get("sync_consecutive_failures", 0)),
                    "sync_ok_count": int(hb.get("sync_ok_count", 0)),
                    "last_synced_ckpt_step": hb.get("last_synced_ckpt_step"),
                    "sync_error": safe_error,
                },
            )
        return hb

    def _update_manifest_counters(self) -> None:
        """Refresh mutable step/sync counters in ``run_manifest.json`` without bumping ``resumed_count``."""
        if self._manifest is None:
            return
        hb_snap = self.heartbeat.snapshot()
        self._manifest["attempt_id"] = int(self.attempt_id)
        self._manifest["global_step"] = int(self.global_step)
        self._manifest["microbatch_step"] = int(self.microbatch_step)
        self._manifest["skipped_steps"] = int(self.skipped_steps)
        self._manifest["last_synced_ckpt_step"] = hb_snap.get("last_synced_ckpt_step")
        self._manifest["updated_at_utc"] = datetime.now(UTC).isoformat()
        jsonl_sink = self.metrics_logger.jsonl_sink
        if jsonl_sink is not None:
            jsonl_sink.log_manifest(self._manifest)

    def close(self) -> None:
        """Flush and close all attached monitoring sinks."""
        self._update_manifest_counters()
        self.metrics_logger.close()

    def _prepare_train_text_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Apply quota-based max_text_rois_per_batch subsampling during training to prevent OOM (U-17)."""
        boxes = _extract_boxes(batch)
        if boxes is None or boxes.numel() == 0 or self.max_text_rois_per_batch <= 0:
            return batch
        if boxes.shape[0] <= self.max_text_rois_per_batch:
            return batch

        texts = _extract_texts(batch)
        sel_boxes, sel_texts, sel_idx = _select_text_rois_with_quota(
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
        elif isinstance(batch.get("text_targets"), torch.Tensor):
            # Tensor-only targets: cut the same rows out of the flat [sum(lengths)] or padded [N, L] layout
            targets = batch["text_targets"]
            lengths = batch.get("text_target_lengths")
            n_boxes = int(boxes.shape[0])
            if not isinstance(lengths, torch.Tensor) or int(lengths.numel()) != n_boxes:
                raise ValueError(
                    f"text_target_lengths must hold one length per text box ({n_boxes}) to subsample RoIs"
                )
            keep = sel_idx.to(targets.device)
            if targets.ndim == 1:
                parts = torch.split(targets, [int(v) for v in lengths.tolist()])
                out_batch["text_targets"] = torch.cat([parts[int(i)] for i in sel_idx.tolist()])
            else:
                out_batch["text_targets"] = targets.index_select(0, keep)
            out_batch["text_target_lengths"] = lengths.index_select(0, sel_idx.to(lengths.device))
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

    def _optimizer_step(
        self,
        *,
        force_skip: bool = False,
        has_scaled_backward: bool = True,
    ) -> dict[str, Any]:
        if self.use_scaler and has_scaled_backward:
            self.scaler.unscale_(self.optimizer)

        grad_norms, has_nonfinite = compute_grad_norms_by_group(self.model)
        is_nonfinite = bool(has_nonfinite or force_skip)
        clipped = bool(
            not is_nonfinite
            and self.max_grad_norm > 0
            and grad_norms.get("total", 0.0) > self.max_grad_norm
        )

        if not is_nonfinite and self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        step_skipped = False
        if is_nonfinite:
            step_skipped = True
            if self.use_scaler and has_scaled_backward:
                self.scaler.update()
        elif self.use_scaler:
            scale_before = float(self.scaler.get_scale())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale_after = float(self.scaler.get_scale())
            step_skipped = scale_after < scale_before
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        if not step_skipped:
            self.ema.update(self.model)
            self.global_step += 1
        else:
            self.skipped_steps += 1
        return {
            "grad_norms": grad_norms,
            "clipped": clipped,
            "nan_skipped": int(step_skipped),
            "step_skipped": bool(step_skipped),
        }

    def _emit_step_telemetry(
        self,
        *,
        epoch: int,
        win_steps: int,
        win_samples: int,
        win_loss_total: float,
        win_weighted: dict[str, float],
        win_grad_sum: dict[str, float],
        win_clipped: int,
        win_nan_skipped: int,
        win_data_wait_sec: float,
        win_compute_sec: float,
    ) -> None:
        if win_steps <= 0:
            return
        w_denom = sum(win_weighted.values())
        if math.isfinite(w_denom) and w_denom > 0.0:
            loss_share = {k: round(v / w_denom, 4) for k, v in win_weighted.items()}
        else:
            loss_share = {k: 0.0 for k in win_weighted}
        grad_avg = {k: round(v / win_steps, 6) for k, v in win_grad_sum.items()}
        total_sec = win_data_wait_sec + win_compute_sec
        data_wait_ratio = round(win_data_wait_sec / total_sec, 4) if total_sec > 0.0 else 0.0
        step_time_ms = round((total_sec / win_steps) * 1000.0, 2)
        avg_loss = win_loss_total / max(1, win_samples)
        hb_snap = self.heartbeat.snapshot()
        step_record = {
            "schema_version": LOG_SCHEMA_VERSION,
            "run_id": self.run_id,
            "attempt_id": int(self.attempt_id),
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "microbatch_step": int(self.microbatch_step),
            "skipped_steps": int(self.skipped_steps),
            "last_synced_ckpt_step": hb_snap.get("last_synced_ckpt_step"),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "loss": round(avg_loss, 6) if math.isfinite(avg_loss) else avg_loss,
            "loss_share": loss_share,
            "grad_norm": grad_avg,
            "grad_clip_rate": round(win_clipped / win_steps, 4),
            "nan_skipped": int(win_nan_skipped),
            "ema_param_delta": round(compute_ema_param_delta(self.model, self.ema.module), 6),
            "step_time_ms": step_time_ms,
            "data_wait_ratio": data_wait_ratio,
            "vram_peak_gb": get_peak_vram_gb(self.device),
        }
        self.metrics_logger.log_step(step_record)

    def train_epoch(self, epoch: int, max_steps: int | None = None) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self._nonfinite_abort = False

        self.heartbeat.update(
            state="train",
            epoch=epoch,
            global_step=self.global_step,
            microbatch_step=self.microbatch_step,
        )

        running = {"loss": 0.0, "loss_omr": 0.0, "loss_ds": 0.0, "loss_geom": 0.0, "loss_text": 0.0}
        num_batches = 0
        total_samples = 0
        finite_samples = 0
        pending_accum = 0
        accum_has_nonfinite = False
        accum_had_scaled_backward = False
        consec_nan_steps = 0

        # Intra-epoch telemetry window (flushed every self.step_log_every optimizer attempts)
        win_steps = 0
        win_samples = 0
        win_finite_samples = 0
        win_loss_total = 0.0
        win_weighted = {"omr": 0.0, "ds": 0.0, "geom": 0.0, "text": 0.0}
        win_grad_sum: dict[str, float] = {}
        win_clipped = 0
        win_nan_skipped = 0
        win_data_wait_sec = 0.0
        win_compute_sec = 0.0

        geom_w = float(getattr(self.criterion, "geom_loss_weight", 0.0))
        text_w = float(getattr(self.criterion, "text_loss_weight", 0.0))

        def _reset_window() -> None:
            nonlocal win_steps, win_samples, win_finite_samples, win_loss_total, win_clipped, win_nan_skipped
            nonlocal win_data_wait_sec, win_compute_sec
            win_steps = 0
            win_samples = 0
            win_finite_samples = 0
            win_loss_total = 0.0
            for key in win_weighted:
                win_weighted[key] = 0.0
            win_grad_sum.clear()
            win_clipped = 0
            win_nan_skipped = 0
            win_data_wait_sec = 0.0
            win_compute_sec = 0.0

        def _record_opt_step(opt_info: dict[str, Any]) -> None:
            nonlocal win_steps, win_clipped, win_nan_skipped
            win_steps += 1
            if opt_info["clipped"]:
                win_clipped += 1
            win_nan_skipped += int(opt_info["nan_skipped"])
            for g_key, g_val in opt_info["grad_norms"].items():
                win_grad_sum[g_key] = win_grad_sum.get(g_key, 0.0) + float(g_val)

        def _trigger_nan_abort() -> None:
            self._nonfinite_abort = True
            if win_steps > 0:
                self._emit_step_telemetry(
                    epoch=epoch,
                    win_steps=win_steps,
                    win_samples=win_finite_samples if win_finite_samples > 0 else win_samples,
                    win_loss_total=win_loss_total,
                    win_weighted=win_weighted,
                    win_grad_sum=win_grad_sum,
                    win_clipped=win_clipped,
                    win_nan_skipped=win_nan_skipped,
                    win_data_wait_sec=win_data_wait_sec,
                    win_compute_sec=win_compute_sec,
                )
                _reset_window()
            self.metrics_logger.notify_event(
                "nonfinite_abort",
                (
                    f"Aborting training at epoch {epoch + 1} after "
                    f"{consec_nan_steps} consecutive skipped NaN/Inf optimizer steps"
                ),
                {
                    "epoch": int(epoch),
                    "global_step": int(self.global_step),
                    "microbatch_step": int(self.microbatch_step),
                    "skipped_steps": int(self.skipped_steps),
                    "consec_nan_steps": int(consec_nan_steps),
                    "max_consecutive_nan_steps": int(self.max_consecutive_nan_steps),
                    "attempt_id": int(self.attempt_id),
                },
            )
            self.heartbeat.update(
                state="aborted",
                epoch=epoch,
                global_step=self.global_step,
                microbatch_step=self.microbatch_step,
                force_write=True,
            )

        try:
            total_steps = len(self.train_loader)
            if max_steps is not None:
                total_steps = min(total_steps, max_steps)
        except TypeError:
            total_steps = max_steps or 0
        log_every = max(1, min(25, total_steps // 4)) if total_steps > 0 else 25
        t_epoch = time.perf_counter()

        train_iter = iter(self.train_loader)
        step_idx = 0
        while True:
            if self._stop_requested:
                break
            if max_steps is not None and step_idx >= max_steps:
                break

            t_wait0 = time.perf_counter()
            try:
                raw_batch = next(train_iter)
            except StopIteration:
                break
            t_comp0 = time.perf_counter()
            win_data_wait_sec += t_comp0 - t_wait0

            batch = _move_batch_to_device(raw_batch, self.device)
            batch = self._prepare_train_text_batch(batch)
            batch_size = max(1, int(_extract_images(batch).shape[0]))
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                outputs = self._forward_model(self.model, batch)
                loss_dict = self.criterion(outputs, batch)
                scaled_loss = loss_dict["loss"] / self.grad_accum

            l_total = float(loss_dict["loss"].detach().item())
            l_omr = float(loss_dict["loss_omr"].detach().item())
            l_ds = float(loss_dict["loss_ds"].detach().item())
            l_geom = float(loss_dict["loss_geom"].detach().item())
            l_text = float(loss_dict["loss_text"].detach().item())

            if math.isfinite(l_total):
                if self.use_scaler:
                    self.scaler.scale(scaled_loss).backward()
                    accum_had_scaled_backward = True
                else:
                    scaled_loss.backward()
            else:
                accum_has_nonfinite = True

            pending_accum += 1
            num_batches += 1
            total_samples += batch_size
            self.microbatch_step += 1
            step_idx += 1

            win_samples += batch_size
            if math.isfinite(l_total):
                finite_samples += batch_size
                running["loss"] += l_total * batch_size
                running["loss_omr"] += (l_omr if math.isfinite(l_omr) else 0.0) * batch_size
                running["loss_ds"] += (l_ds if math.isfinite(l_ds) else 0.0) * batch_size
                running["loss_geom"] += (l_geom if math.isfinite(l_geom) else 0.0) * batch_size
                running["loss_text"] += (l_text if math.isfinite(l_text) else 0.0) * batch_size

                win_finite_samples += batch_size
                win_loss_total += l_total * batch_size
                win_weighted["omr"] += (l_omr if math.isfinite(l_omr) else 0.0) * batch_size
                win_weighted["ds"] += (l_ds if math.isfinite(l_ds) else 0.0) * batch_size
                win_weighted["geom"] += geom_w * (l_geom if math.isfinite(l_geom) else 0.0) * batch_size
                win_weighted["text"] += text_w * (l_text if math.isfinite(l_text) else 0.0) * batch_size

            if pending_accum >= self.grad_accum:
                opt_info = self._optimizer_step(
                    force_skip=accum_has_nonfinite,
                    has_scaled_backward=accum_had_scaled_backward,
                )
                pending_accum = 0
                accum_has_nonfinite = False
                accum_had_scaled_backward = False
                win_compute_sec += time.perf_counter() - t_comp0
                _record_opt_step(opt_info)

                if opt_info["step_skipped"]:
                    consec_nan_steps += 1
                else:
                    consec_nan_steps = 0

                if (
                    (self.global_step + self.skipped_steps) % self.step_log_every == 0
                    and win_steps > 0
                ):
                    self._emit_step_telemetry(
                        epoch=epoch,
                        win_steps=win_steps,
                        win_samples=win_finite_samples if win_finite_samples > 0 else win_samples,
                        win_loss_total=win_loss_total,
                        win_weighted=win_weighted,
                        win_grad_sum=win_grad_sum,
                        win_clipped=win_clipped,
                        win_nan_skipped=win_nan_skipped,
                        win_data_wait_sec=win_data_wait_sec,
                        win_compute_sec=win_compute_sec,
                    )
                    _reset_window()

                if (
                    self.max_consecutive_nan_steps > 0
                    and consec_nan_steps >= self.max_consecutive_nan_steps
                ):
                    _trigger_nan_abort()
                    break

                self.heartbeat.update(
                    state="train",
                    epoch=epoch,
                    global_step=self.global_step,
                    microbatch_step=self.microbatch_step,
                )

                if (
                    not opt_info["step_skipped"]
                    and self.mid_epoch_ckpt_every > 0
                    and self.global_step > 0
                    and self.global_step % self.mid_epoch_ckpt_every == 0
                ):
                    self.metrics_logger.flush()
                    ckpt_path = self.save_checkpoint(
                        self.out_dir / "last.pt",
                        epoch=epoch - 1,
                        metrics={"mid_epoch": epoch, "global_step": self.global_step},
                    )
                    if self.checkpoint_callback is not None:
                        self.heartbeat.update(
                            state="sync_checkpoint",
                            epoch=epoch,
                            global_step=self.global_step,
                            microbatch_step=self.microbatch_step,
                        )
                        self.checkpoint_callback(ckpt_path, False, epoch - 1, {"mid_epoch": epoch})
                        self.heartbeat.update(
                            state="train",
                            epoch=epoch,
                            global_step=self.global_step,
                            microbatch_step=self.microbatch_step,
                        )
            else:
                win_compute_sec += time.perf_counter() - t_comp0
                self.heartbeat.update(
                    state="train",
                    epoch=epoch,
                    global_step=self.global_step,
                    microbatch_step=self.microbatch_step,
                )

            if num_batches % log_every == 0 or (total_steps > 0 and num_batches == total_steps):
                avg_loss = running["loss"] / finite_samples if finite_samples > 0 else float("nan")
                step_label = f"{num_batches}/{total_steps}" if total_steps > 0 else str(num_batches)
                print(
                    f"  [epoch {epoch + 1:03d} | step {step_label}] "
                    f"loss={avg_loss:.4f} ({time.perf_counter() - t_epoch:.1f}s)",
                    flush=True,
                )

        if pending_accum > 0 and not self._nonfinite_abort:
            t_tail = time.perf_counter()
            opt_info = self._optimizer_step(
                force_skip=accum_has_nonfinite,
                has_scaled_backward=accum_had_scaled_backward,
            )
            win_compute_sec += time.perf_counter() - t_tail
            _record_opt_step(opt_info)
            if opt_info["step_skipped"]:
                consec_nan_steps += 1
            else:
                consec_nan_steps = 0
            if (
                self.max_consecutive_nan_steps > 0
                and consec_nan_steps >= self.max_consecutive_nan_steps
            ):
                _trigger_nan_abort()

        if win_steps > 0:
            self._emit_step_telemetry(
                epoch=epoch,
                win_steps=win_steps,
                win_samples=win_finite_samples if win_finite_samples > 0 else win_samples,
                win_loss_total=win_loss_total,
                win_weighted=win_weighted,
                win_grad_sum=win_grad_sum,
                win_clipped=win_clipped,
                win_nan_skipped=win_nan_skipped,
                win_data_wait_sec=win_data_wait_sec,
                win_compute_sec=win_compute_sec,
            )

        if finite_samples > 0:
            return {f"train_{k}": v / finite_samples for k, v in running.items()}
        if num_batches > 0:
            return {f"train_{k}": float("nan") for k in running}
        return {f"train_{k}": 0.0 for k in running}

    @torch.no_grad()
    def validate(
        self,
        max_steps: int | None = None,
        *,
        eval_module: nn.Module | None = None,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        eval_model = eval_module if eval_module is not None else self.ema.module
        was_training = bool(eval_model.training)
        eval_model.eval()

        self.heartbeat.update(
            state="validate",
            epoch=epoch,
            global_step=self.global_step,
            microbatch_step=self.microbatch_step,
        )

        iou_acc = IoUAccumulator(
            num_classes=self.num_classes,
            multilabel=self.multilabel,
            track_v6_fold=True,
            track_overlap=self.multilabel,
        )
        stratum_accs: dict[str, IoUAccumulator] = {}
        stratum_counts: dict[str, int] = {}
        geom_acc = GeometryAccumulator()
        val_losses = {"loss": 0.0, "loss_omr": 0.0, "loss_ds": 0.0, "loss_geom": 0.0, "loss_text": 0.0}
        total_samples = 0

        pred_texts: list[str] = []
        gt_texts: list[str] = []
        page_ocr: list[tuple[list[list[float]], list[str], list[list[float]], list[str]]] = []
        ctc_blank_steps = 0
        ctc_total_steps = 0

        try:
            for step_idx, raw_batch in enumerate(self.val_loader):
                if max_steps is not None and step_idx >= max_steps:
                    break

                batch = _move_batch_to_device(raw_batch, self.device)
                batch_size = max(1, int(_extract_images(batch).shape[0]))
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
                                    torch.full(
                                        (c_log.shape[0],),
                                        c_log.shape[1],
                                        dtype=torch.long,
                                        device=c_log.device,
                                    )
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
                    val_losses[k] += float(loss_dict[k].detach().item()) * batch_size
                total_samples += batch_size

                logits = outputs["logits"]
                masks = _extract_mask(batch)
                preds = torch.sigmoid(logits) if self.multilabel else logits
                iou_acc.update(preds, masks)

                raw_strata = batch.get("strata")
                if (
                    isinstance(raw_strata, (list, tuple))
                    and len(raw_strata) == int(preds.shape[0])
                ):
                    by_st: dict[str, list[int]] = {}
                    for b_i, st_raw in enumerate(raw_strata):
                        st = str(st_raw or "").strip().lower()
                        if not st or st in ("unknown", "none"):
                            continue
                        by_st.setdefault(st, []).append(b_i)
                    for st, idxs in by_st.items():
                        acc_st = stratum_accs.get(st)
                        if acc_st is None:
                            acc_st = IoUAccumulator(
                                num_classes=self.num_classes,
                                multilabel=self.multilabel,
                                track_v6_fold=False,
                                track_overlap=False,
                            )
                            stratum_accs[st] = acc_st
                        idx_t = torch.tensor(idxs, dtype=torch.long, device=preds.device)
                        acc_st.update(preds.index_select(0, idx_t), masks.index_select(0, idx_t))
                        stratum_counts[st] = stratum_counts.get(st, 0) + len(idxs)

                if "geom" in outputs and batch.get("geom") is not None and outputs["geom"].shape[1] == 8:
                    geom_acc.update(
                        outputs["geom"],
                        batch["geom"],
                        geom_mask=batch.get("geom_mask"),
                        has_geom_gt=batch.get("has_geom_gt"),
                    )

                if "char_logits" in outputs and outputs["char_logits"].numel() > 0:
                    ctc_counts = compute_ctc_blank_ratio(
                        outputs["char_logits"],
                        input_lengths=outputs.get("text_input_lengths"),
                        return_counts=True,
                    )
                    assert isinstance(ctc_counts, dict)
                    ctc_blank_steps += int(ctc_counts["blank_steps"])
                    ctc_total_steps += int(ctc_counts["total_steps"])

                    batch_texts = _extract_texts(batch)
                    if batch_texts is not None and len(batch_texts) > 0:
                        decoded = ctc_greedy_decode(
                            outputs["char_logits"],
                            input_lengths=outputs.get("text_input_lengths"),
                        )
                        n_cmp = min(len(decoded), len(batch_texts))
                        pred_texts.extend(decoded[:n_cmp])
                        gt_texts.extend(batch_texts[:n_cmp])

                    if batch_texts is not None and len(page_ocr) < PREDICTED_BOX_OCR_TILES:
                        page_ocr.extend(self._read_predicted_text(eval_model, outputs, boxes, batch_texts))

                self.heartbeat.update(
                    state="validate",
                    epoch=epoch,
                    global_step=self.global_step,
                    microbatch_step=self.microbatch_step,
                )
        finally:
            if was_training:
                eval_model.train()

        class_ious = iou_acc.compute()
        miou_rare = compute_rare_miou(class_ious)
        v6_fold_ious = iou_acc.compute_v6_fold_ious()
        miou_v6_core5 = compute_v6_core5_miou(v6_fold_ious if v6_fold_ious else class_ious)
        miou_v6_all23 = compute_v6_all23_miou(v6_fold_ious if v6_fold_ious else class_ious)
        miou_v7_extra8 = compute_v7_extra8_miou(class_ious)
        overlap_pixel_f1 = iou_acc.compute_overlap_f1()

        per_stratum_miou_rare: dict[str, float] | None = None
        per_stratum_raw: dict[str, dict[str, dict[str, int]]] | None = None
        if stratum_accs:
            per_stratum_miou_rare = {
                st: round(compute_rare_miou(acc.compute()), 6)
                for st, acc in sorted(stratum_accs.items())
            }
            per_stratum_raw = {
                st: acc.compute_raw_counts()
                for st, acc in sorted(stratum_accs.items())
            }

        cer: float | None = None
        wer: float | None = None
        ctc_blank_ratio: float | None = (
            float(ctc_blank_steps / ctc_total_steps) if ctc_total_steps > 0 else None
        )
        ctc_empty_pred_ratio: float | None = None
        ctc_pred_gt_len_ratio: float | None = None
        diacritic_acc: float | None = None
        ocr_errors_top20: list[dict[str, Any]] | None = None
        ocr_raw: dict[str, int] | None = None
        if gt_texts:
            ocr_metrics = compute_cer_wer(pred_texts, gt_texts, return_counts=True)
            cer = float(ocr_metrics["cer"])
            wer = float(ocr_metrics["wer"])
            diacritic_stats = compute_diacritic_accuracy(
                pred_texts,
                gt_texts,
                return_counts=True,
            )
            assert isinstance(diacritic_stats, dict)
            diacritic_acc = (
                float(diacritic_stats["diacritic_acc"])
                if diacritic_stats["diacritic_acc"] is not None
                else None
            )
            empty_stats = compute_ctc_empty_pred_ratio(
                pred_texts,
                gt_texts,
                return_counts=True,
            )
            assert isinstance(empty_stats, dict)
            ctc_empty_pred_ratio = (
                float(empty_stats["empty_pred_ratio"])
                if empty_stats["empty_pred_ratio"] is not None
                else None
            )
            ctc_pred_gt_len_ratio = (
                float(empty_stats["pred_gt_len_ratio"])
                if empty_stats["pred_gt_len_ratio"] is not None
                else None
            )
            ocr_errors_top20 = collect_worst_ocr_examples(pred_texts, gt_texts, top_k=20)
            ocr_raw = {
                "char_edits": int(ocr_metrics["char_edits"]),
                "total_chars": int(ocr_metrics["total_chars"]),
                "word_edits": int(ocr_metrics["word_edits"]),
                "total_words": int(ocr_metrics["total_words"]),
                "num_boxes": len(gt_texts),
                "diacritic_hits": int(diacritic_stats["diacritic_hits"]),
                "diacritic_total": int(diacritic_stats["diacritic_total"]),
                "empty_preds": int(empty_stats["empty_preds"]),
                "nonempty_gt_count": int(empty_stats["nonempty_gt_count"]),
                "pred_char_sum": int(empty_stats["pred_char_sum"]),
                "gt_char_sum": int(empty_stats["gt_char_sum"]),
            }

        pred_box_ocr = evaluate_predicted_box_ocr_tiles(page_ocr) if page_ocr else {}

        if ctc_total_steps > 0:
            if ocr_raw is None:
                ocr_raw = {}
            ocr_raw["blank_steps"] = int(ctc_blank_steps)
            ocr_raw["total_steps"] = int(ctc_total_steps)

        score = composite_checkpoint_score(miou_rare, cer)
        denom = max(1, total_samples)
        geom_summary = geom_acc.compute() if geom_acc.has_samples else {}
        raw_stats = {
            "per_class": iou_acc.compute_raw_counts(),
            "v6_fold_per_class": iou_acc.compute_v6_fold_raw_counts(),
            "overlap": iou_acc.compute_overlap_raw_counts(),
            "per_stratum": per_stratum_raw,
            "geom": geom_acc.compute_raw_counts() if geom_acc.has_samples else None,
            "ocr": ocr_raw,
        }
        return {
            "val_loss": val_losses["loss"] / denom,
            "val_loss_omr": val_losses["loss_omr"] / denom,
            "val_loss_ds": val_losses["loss_ds"] / denom,
            "val_loss_geom": val_losses["loss_geom"] / denom,
            "val_loss_text": val_losses["loss_text"] / denom,
            "miou_rare": miou_rare,
            "miou_v6_core5": miou_v6_core5,
            "miou_v6_all23": miou_v6_all23,
            "miou_v7_extra8": miou_v7_extra8,
            "overlap_pixel_f1": overlap_pixel_f1,
            "per_stratum_miou_rare": per_stratum_miou_rare,
            "per_stratum_counts": dict(sorted(stratum_counts.items())) if stratum_counts else None,
            "class_ious": class_ious,
            "per_class_metrics": iou_acc.compute_per_class_metrics(),
            "raw_stats": raw_stats,
            "cer": cer,
            "wer": wer,
            "ctc_blank_ratio": ctc_blank_ratio,
            "ctc_empty_pred_ratio": ctc_empty_pred_ratio,
            "ctc_pred_gt_len_ratio": ctc_pred_gt_len_ratio,
            "diacritic_acc": diacritic_acc,
            "ocr_errors_top20": ocr_errors_top20,
            "score": score,
            "pred_box_cer": pred_box_ocr.get("pred_box_cer"),
            "pred_box_f1": pred_box_ocr.get("box_f1"),
            **geom_summary,
        }

    @torch.no_grad()
    def _read_predicted_text(
        self,
        eval_model: nn.Module,
        outputs: dict[str, torch.Tensor],
        gt_boxes: torch.Tensor | None,
        gt_texts: list[str],
    ) -> list[tuple[list[list[float]], list[str], list[list[float]], list[str]]]:
        """Read text the way production does: boxes come from the predicted Text mask, not from GT (U-25)."""
        from dieza_unet_v7.training.self_train import extract_candidate_text_boxes

        text_head = getattr(eval_model, "text_head", None)
        f4 = outputs.get("f4")
        if text_head is None or f4 is None or gt_boxes is None or not hasattr(text_head, "forward_with_lengths"):
            return []
        logits = outputs["logits"].detach().float()
        is_text = logits[:, TEXT_CLASS_ID] > 0 if self.multilabel else logits.argmax(dim=1) == TEXT_CLASS_ID
        top_pad = float(self.cfg.get("model", {}).get("text_top_pad_il", 0.45)) * TARGET_INTERLINE
        max_y, max_x = int(logits.shape[2]), int(logits.shape[3])
        gt_rows = gt_boxes.detach().float().cpu().tolist()

        tiles = []
        for b_i, mask in enumerate(is_text.cpu().numpy()):
            found = extract_candidate_text_boxes(
                mask.astype(np.uint8), text_class_id=1, include_diacritics=False, is_bitmask=False,
                max_boxes=self.max_text_rois_per_batch or 250,
            )
            boxes = [[x1, max(0.0, y1 - top_pad), min(x2, max_x), min(y2, max_y)]
                     for x1, y1, x2, y2 in (map(float, item["bbox"]) for item in found)]
            texts: list[str] = []
            if boxes:
                rois = torch.tensor([[float(b_i), *bx] for bx in boxes], dtype=torch.float32, device=f4.device)
                char_logits, lengths, _ = text_head.forward_with_lengths(f4, rois)
                texts = ctc_greedy_decode(char_logits, input_lengths=lengths)
            own = [i for i, row in enumerate(gt_rows) if int(row[0]) == b_i and i < len(gt_texts)]
            tiles.append((boxes, texts, [gt_rows[i][1:5] for i in own], [gt_texts[i] for i in own]))
        return tiles

    def save_checkpoint(self, path: str | Path, epoch: int, metrics: dict[str, Any] | None = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "microbatch_step": int(self.microbatch_step),
            "skipped_steps": int(self.skipped_steps),
            "attempt_id": int(self.attempt_id),
            "best_score": float(self.best_score),
            "cum_train_sec": float(self._cum_train_sec),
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
        self.microbatch_step = int(ckpt.get("microbatch_step", 0))
        self.skipped_steps = int(ckpt.get("skipped_steps", 0))
        self.best_score = float(ckpt.get("best_score", float("-inf")))
        self._cum_train_sec = float(ckpt.get("cum_train_sec", 0.0))
        self._init_mode = "resume"
        self._init_source_path = str(p)

        ckpt_attempt = ckpt.get("attempt_id")
        if ckpt_attempt is not None:
            try:
                ckpt_attempt_int = int(ckpt_attempt)
            except (TypeError, ValueError):
                ckpt_attempt_int = 0
            if ckpt_attempt_int >= self.attempt_id:
                self.attempt_id = ckpt_attempt_int + 1
                self.metrics_logger.attempt_id = self.attempt_id
                self.heartbeat = HeartbeatTracker(
                    self.out_dir,
                    run_id=self.run_id,
                    attempt_id=self.attempt_id,
                    min_write_interval_sec=self.heartbeat.min_write_interval_sec,
                    initial_state="resume",
                    write_on_init=False,
                )
        self.heartbeat.update(
            state="resume",
            epoch=self.start_epoch,
            global_step=self.global_step,
            microbatch_step=self.microbatch_step,
            force_write=True,
        )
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

        src_cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
        src_activation = str(((src_cfg or {}).get("model") or {}).get("activation", "")).lower()
        if self.multilabel and src_activation == "softmax":
            src_sd = _softmax_heads_to_log_odds(src_sd)

        tgt_sd = self.model.state_dict()
        updated_sd = dict(tgt_sd)

        loaded_keys: list[str] = []
        expanded_keys: list[str] = []
        skipped_keys: list[str] = []
        loaded_params = 0
        total_params = sum(int(t.numel()) for t in tgt_sd.values())

        def _weight_transfers(bias_key: str) -> bool:
            """A classifier bias is only meaningful together with its weight rows."""
            weight_key = bias_key[: -len("bias")] + "weight"
            if weight_key not in tgt_sd or weight_key not in src_sd:
                return True
            return src_sd[weight_key].shape[1:] == tgt_sd[weight_key].shape[1:]

        for key, tgt_t in tgt_sd.items():
            if key not in src_sd:
                skipped_keys.append(key)
                continue
            src_t = src_sd[key].to(device=tgt_t.device, dtype=tgt_t.dtype)
            is_head_bias = key.endswith(".bias") and ("omr_head.classifier" in key or "ds_heads." in key)
            if src_t.shape == tgt_t.shape and (not is_head_bias or _weight_transfers(key)):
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
                and (not key.endswith(".bias") or _weight_transfers(key))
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
        self.microbatch_step = 0
        self.skipped_steps = 0
        self.best_score = float("-inf")
        self._cum_train_sec = 0.0

        transfer_ratio = loaded_params / max(1, total_params)
        self._init_mode = "init_from"
        self._init_source_path = str(p)
        self._transfer_ratio = float(transfer_ratio)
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

    def _write_run_manifest(self) -> dict[str, Any]:
        precision_label = str(self.amp_dtype).replace("torch.", "") if self.use_amp else "float32"
        existing = self.metrics_logger.load_existing_manifest()
        extra_meta = dict(self.manifest_meta)
        extra_meta["run_id"] = self.run_id
        extra_meta["attempt_id"] = int(self.attempt_id)
        extra_meta.setdefault(
            "num_params",
            int(sum(p.numel() for p in self.model.parameters())),
        )
        ds = getattr(self.train_loader, "dataset", None)
        if ds is not None and "num_train_samples" not in extra_meta:
            try:
                extra_meta["num_train_samples"] = len(ds)
            except TypeError:
                pass
        manifest = build_run_manifest(
            cfg=self.cfg,
            out_dir=self.out_dir,
            device=self.device,
            precision=precision_label,
            init_mode=self._init_mode,
            init_source_path=self._init_source_path,
            transfer_ratio=self._transfer_ratio,
            extra_meta=extra_meta,
            existing_manifest=existing,
        )
        hb_snap = self.heartbeat.snapshot()
        manifest["attempt_id"] = int(self.attempt_id)
        manifest["global_step"] = int(self.global_step)
        manifest["microbatch_step"] = int(self.microbatch_step)
        manifest["skipped_steps"] = int(self.skipped_steps)
        manifest["last_synced_ckpt_step"] = hb_snap.get("last_synced_ckpt_step")
        self._manifest = manifest
        self.metrics_logger.log_manifest(manifest)
        self.metrics_logger.flush()
        return manifest

    def fit(
        self,
        epochs: int | None = None,
        max_train_steps: int | None = None,
        max_val_steps: int | None = None,
    ) -> dict[str, Any]:
        total_epochs = self.epochs if epochs is None else int(epochs)
        history_path = self.out_dir / "history.jsonl"
        manifest = self._write_run_manifest()
        _resolved_phase, phase_cfg = resolve_phase_config(manifest.get("phase"), self._trajectories)
        thr_cfg = self._trajectories.get("thresholds") if self._trajectories else None

        # On resumed runs, preload prior epochs.jsonl records so online forecasting keeps full history
        epochs_jsonl_path = self.out_dir / "epochs.jsonl"
        if self.start_epoch > 0 and not self.epoch_records and epochs_jsonl_path.is_file():
            try:
                for line in epochs_jsonl_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    rec_obj = json.loads(s)
                    if isinstance(rec_obj, dict) and int(rec_obj.get("epoch", -1)) < self.start_epoch:
                        self.epoch_records.append(rec_obj)
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        stop_notified = False
        self._nonfinite_abort = False
        aborted_nonfinite = False
        consec_nonfinite_epochs = 0
        epochs_completed_this_attempt = 0
        last_epoch = self.start_epoch

        for epoch in range(self.start_epoch, total_epochs):
            last_epoch = epoch
            if self._stop_requested:
                if not stop_notified:
                    self.metrics_logger.notify_event(
                        "sigterm",
                        "Training interrupted by stop signal (SIGTERM/SIGINT)",
                        {
                            "epoch": epoch,
                            "global_step": self.global_step,
                            "attempt_id": int(self.attempt_id),
                        },
                    )
                    stop_notified = True
                break

            ds = getattr(self.train_loader, "dataset", None)
            if ds is not None and hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

            t0 = time.perf_counter()
            lr_now = float(self.optimizer.param_groups[0]["lr"])

            train_metrics = self.train_epoch(epoch, max_steps=max_train_steps)
            if self._nonfinite_abort:
                # Repeated consecutive NaN/Inf steps inside train_epoch: abort cleanly without touching checkpoints
                aborted_nonfinite = True
                elapsed = time.perf_counter() - t0
                self._cum_train_sec += elapsed
                gpu_hours_cum = round(self._cum_train_sec / 3600.0, 6)
                hb_snap = self.heartbeat.snapshot()
                abort_record: dict[str, Any] = {
                    "epoch": epoch,
                    "attempt_id": int(self.attempt_id),
                    "global_step": self.global_step,
                    "microbatch_step": self.microbatch_step,
                    "skipped_steps": self.skipped_steps,
                    "last_synced_ckpt_step": hb_snap.get("last_synced_ckpt_step"),
                    "lr": lr_now,
                    "elapsed_sec": round(elapsed, 3),
                    "gpu_hours_cum": gpu_hours_cum,
                    **train_metrics,
                    "val_loss": None,
                    "score": None,
                    "nonfinite_aborted": True,
                }
                self.history.append(abort_record)
                abort_epoch_record: dict[str, Any] = {
                    "schema_version": LOG_SCHEMA_VERSION,
                    "metric_schema_version": METRIC_SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "attempt_id": int(self.attempt_id),
                    "epoch": int(epoch),
                    "epochs_planned": int(total_epochs),
                    "global_step": int(self.global_step),
                    "microbatch_step": int(self.microbatch_step),
                    "skipped_steps": int(self.skipped_steps),
                    "last_synced_ckpt_step": hb_snap.get("last_synced_ckpt_step"),
                    "lr": lr_now,
                    "elapsed_sec": round(elapsed, 3),
                    "gpu_hours_cum": gpu_hours_cum,
                    "nonfinite_aborted": True,
                    "train": {
                        "loss": train_metrics["train_loss"],
                        "loss_omr": train_metrics["train_loss_omr"],
                        "loss_ds": train_metrics["train_loss_ds"],
                        "loss_geom": train_metrics["train_loss_geom"],
                        "loss_text": train_metrics["train_loss_text"],
                    },
                    "val": {"loss": None, "score": None},
                    "anchor": {},
                    "phase_metrics": {},
                    "class_ious": {},
                    "raw_stats": {},
                    "ocr_errors_top20": None,
                    "canary": None,
                    "forecast": None,
                }
                self.epoch_records.append(abort_epoch_record)
                if phase_cfg is not None:
                    fc_abort = evaluate_run_forecast(
                        self.epoch_records,
                        phase_cfg,
                        thresholds=thr_cfg,
                        total_epochs=total_epochs,
                        is_transfer=(self._init_mode == "init_from"),
                        include_curves=False,
                    )
                    abort_epoch_record["forecast"] = fc_abort
                    if fc_abort is not None:
                        abort_record["forecast_status"] = fc_abort["status"]
                self.metrics_logger.log_epoch(abort_epoch_record)
                self.metrics_logger.flush()
                with history_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(abort_record, ensure_ascii=False) + "\n")
                print(
                    f"[epoch {epoch + 1:03d}/{total_epochs:03d}] ABORTED due to repeated NaN/Inf steps; "
                    f"preserving last known good checkpoints.",
                    flush=True,
                )
                break

            if self._stop_requested:
                if not stop_notified:
                    self.metrics_logger.notify_event(
                        "sigterm",
                        "Training interrupted by stop signal (SIGTERM/SIGINT)",
                        {
                            "epoch": epoch,
                            "global_step": self.global_step,
                            "attempt_id": int(self.attempt_id),
                        },
                    )
                    stop_notified = True
                # Emergency checkpoint on SIGTERM mid-epoch: save epoch-1 so next resume doesn't skip this epoch
                self.metrics_logger.flush()
                if math.isfinite(float(train_metrics["train_loss"])):
                    last_path = self.save_checkpoint(
                        self.out_dir / "last.pt",
                        epoch=epoch - 1,
                        metrics={"interrupted_epoch": epoch, "global_step": self.global_step},
                    )
                    if self.checkpoint_callback is not None:
                        self.heartbeat.update(
                            state="sync_checkpoint",
                            epoch=epoch,
                            global_step=self.global_step,
                            microbatch_step=self.microbatch_step,
                        )
                        self.checkpoint_callback(last_path, False, epoch - 1, {"interrupted": True})
                break

            val_metrics = self.validate(max_steps=max_val_steps, epoch=epoch)
            raw_score: float | None = None
            ema_vs_raw_gap: float | None = None
            if self.raw_val_every > 0 and ((epoch + 1) % self.raw_val_every == 0):
                raw_val = self.validate(max_steps=max_val_steps, eval_module=self.model, epoch=epoch)
                raw_score = float(raw_val["score"])
                ema_vs_raw_gap = round(float(val_metrics["score"]) - raw_score, 6)

            train_loss_val = float(train_metrics["train_loss"])
            val_loss_val = float(val_metrics["val_loss"])
            has_nonfinite_loss = not (math.isfinite(train_loss_val) and math.isfinite(val_loss_val))
            should_abort_epoch = False
            if has_nonfinite_loss:
                consec_nonfinite_epochs += 1
                should_abort_epoch = bool(
                    self.max_consecutive_nonfinite_epochs > 0
                    and consec_nonfinite_epochs >= self.max_consecutive_nonfinite_epochs
                )
            else:
                consec_nonfinite_epochs = 0
                self.scheduler.step()

            elapsed = time.perf_counter() - t0
            self._cum_train_sec += elapsed
            gpu_hours_cum = round(self._cum_train_sec / 3600.0, 6)

            geom_keys = ("geom_endpoint_f1", "geom_pair_f1", "geom_offset_mae_px", "geom_stem_miou")
            geom_present = {k: val_metrics[k] for k in geom_keys if k in val_metrics}

            canary_info: dict[str, Any] | None = None
            if (
                not has_nonfinite_loss
                and self.canary_callback is not None
                and ((epoch + 1) % self.visual_every == 0)
            ):
                self.heartbeat.update(
                    state="canary",
                    epoch=epoch,
                    global_step=self.global_step,
                    microbatch_step=self.microbatch_step,
                )
                canary_info = self.canary_callback(self.ema.module, epoch, self.out_dir, val_metrics)

            hb_snap = self.heartbeat.snapshot()
            last_synced_ckpt_step = hb_snap.get("last_synced_ckpt_step")

            # Backward-compatible flat record for history.jsonl
            record: dict[str, Any] = {
                "epoch": epoch,
                "attempt_id": int(self.attempt_id),
                "global_step": self.global_step,
                "microbatch_step": self.microbatch_step,
                "skipped_steps": self.skipped_steps,
                "last_synced_ckpt_step": last_synced_ckpt_step,
                "lr": lr_now,
                "elapsed_sec": round(elapsed, 3),
                "gpu_hours_cum": gpu_hours_cum,
                **train_metrics,
                "val_loss": val_metrics["val_loss"],
                "val_loss_omr": val_metrics["val_loss_omr"],
                "val_loss_ds": val_metrics["val_loss_ds"],
                "val_loss_geom": val_metrics["val_loss_geom"],
                "val_loss_text": val_metrics["val_loss_text"],
                "miou_rare": val_metrics["miou_rare"],
                "miou_v6_core5": val_metrics["miou_v6_core5"],
                "miou_v6_all23": val_metrics["miou_v6_all23"],
                "miou_v7_extra8": val_metrics["miou_v7_extra8"],
                "overlap_pixel_f1": val_metrics["overlap_pixel_f1"],
                "per_stratum_miou_rare": val_metrics["per_stratum_miou_rare"],
                "cer": val_metrics["cer"],
                "wer": val_metrics["wer"],
                "ctc_blank_ratio": val_metrics["ctc_blank_ratio"],
                "ctc_empty_pred_ratio": val_metrics["ctc_empty_pred_ratio"],
                "ctc_pred_gt_len_ratio": val_metrics["ctc_pred_gt_len_ratio"],
                "diacritic_acc": val_metrics["diacritic_acc"],
                "score": val_metrics["score"],
                "raw_score": raw_score,
                "ema_vs_raw_gap": ema_vs_raw_gap,
                **geom_present,
            }
            if canary_info:
                record["canary"] = canary_info
            if should_abort_epoch:
                record["nonfinite_aborted"] = True
            self.history.append(record)

            # Canonical structured epoch record for epochs.jsonl & TensorBoardSink (docs/MONITORING.md §3.4)
            epoch_record: dict[str, Any] = {
                "schema_version": LOG_SCHEMA_VERSION,
                "metric_schema_version": METRIC_SCHEMA_VERSION,
                "run_id": self.run_id,
                "attempt_id": int(self.attempt_id),
                "epoch": int(epoch),
                "epochs_planned": int(total_epochs),
                "global_step": int(self.global_step),
                "microbatch_step": int(self.microbatch_step),
                "skipped_steps": int(self.skipped_steps),
                "last_synced_ckpt_step": last_synced_ckpt_step,
                "lr": lr_now,
                "elapsed_sec": round(elapsed, 3),
                "gpu_hours_cum": gpu_hours_cum,
                "train": {
                    "loss": train_metrics["train_loss"],
                    "loss_omr": train_metrics["train_loss_omr"],
                    "loss_ds": train_metrics["train_loss_ds"],
                    "loss_geom": train_metrics["train_loss_geom"],
                    "loss_text": train_metrics["train_loss_text"],
                },
                "val": {
                    "loss": val_metrics["val_loss"],
                    "loss_omr": val_metrics["val_loss_omr"],
                    "loss_ds": val_metrics["val_loss_ds"],
                    "loss_geom": val_metrics["val_loss_geom"],
                    "loss_text": val_metrics["val_loss_text"],
                    "score": val_metrics["score"],
                    "raw_score": raw_score,
                    "ema_vs_raw_gap": ema_vs_raw_gap,
                },
                "anchor": {
                    "miou_v6_core5": val_metrics["miou_v6_core5"],
                    "miou_v6_all23": val_metrics["miou_v6_all23"],
                },
                "phase_metrics": {
                    "miou_rare": val_metrics["miou_rare"],
                    "miou_v7_extra8": val_metrics["miou_v7_extra8"],
                    "overlap_pixel_f1": val_metrics["overlap_pixel_f1"],
                    "per_stratum_miou_rare": val_metrics["per_stratum_miou_rare"],
                    "per_stratum_counts": val_metrics["per_stratum_counts"],
                    "oracle_cer": val_metrics["cer"],
                    "pred_box_cer": val_metrics["pred_box_cer"],
                    "pred_box_f1": val_metrics["pred_box_f1"],
                    "oracle_wer": val_metrics["wer"],
                    "diacritic_acc": val_metrics["diacritic_acc"],
                    "ctc_blank_ratio": val_metrics["ctc_blank_ratio"],
                    "ctc_empty_pred_ratio": val_metrics["ctc_empty_pred_ratio"],
                    "ctc_pred_gt_len_ratio": val_metrics["ctc_pred_gt_len_ratio"],
                    **geom_present,
                },
                "class_ious": val_metrics["class_ious"],
                "raw_stats": val_metrics["raw_stats"],
                "ocr_errors_top20": val_metrics["ocr_errors_top20"],
                "canary": canary_info,
            }
            if should_abort_epoch:
                epoch_record["nonfinite_aborted"] = True
            self.epoch_records.append(epoch_record)
            forecast_info: dict[str, Any] | None = None
            if phase_cfg is not None:
                forecast_info = evaluate_run_forecast(
                    self.epoch_records,
                    phase_cfg,
                    thresholds=thr_cfg,
                    total_epochs=total_epochs,
                    is_transfer=(self._init_mode == "init_from"),
                    include_curves=False,
                )
            epoch_record["forecast"] = forecast_info
            if forecast_info is not None:
                record["forecast_status"] = forecast_info["status"]
            self.metrics_logger.log_epoch(epoch_record)
            self.metrics_logger.flush()

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            if has_nonfinite_loss:
                # Never overwrite last.pt or best.pt when train/val loss is non-finite (Point #7)
                if should_abort_epoch:
                    aborted_nonfinite = True
                    self.metrics_logger.notify_event(
                        "nonfinite_abort",
                        (
                            f"Aborting training at epoch {epoch + 1} after "
                            f"{consec_nonfinite_epochs} consecutive non-finite epoch(s) "
                            f"(train_loss={train_loss_val}, val_loss={val_loss_val})"
                        ),
                        {
                            "epoch": int(epoch),
                            "global_step": int(self.global_step),
                            "microbatch_step": int(self.microbatch_step),
                            "skipped_steps": int(self.skipped_steps),
                            "consec_nonfinite_epochs": int(consec_nonfinite_epochs),
                            "max_consecutive_nonfinite_epochs": int(
                                self.max_consecutive_nonfinite_epochs
                            ),
                            "train_loss": train_loss_val,
                            "val_loss": val_loss_val,
                            "attempt_id": int(self.attempt_id),
                        },
                    )
                    self.heartbeat.update(
                        state="aborted",
                        epoch=epoch,
                        global_step=self.global_step,
                        microbatch_step=self.microbatch_step,
                        force_write=True,
                    )
                    print(
                        f"[epoch {epoch + 1:03d}/{total_epochs:03d}] ABORTED due to non-finite loss "
                        f"(train_loss={train_loss_val}, val_loss={val_loss_val}); "
                        f"preserving last known good checkpoints.",
                        flush=True,
                    )
                    break
                print(
                    f"[epoch {epoch + 1:03d}/{total_epochs:03d}] WARNING: non-finite loss "
                    f"(train_loss={train_loss_val}, val_loss={val_loss_val}); "
                    f"skipping checkpoint save to protect last known good weights.",
                    flush=True,
                )
                continue

            is_best = math.isfinite(float(val_metrics["score"])) and (val_metrics["score"] >= self.best_score)
            if is_best:
                self.best_score = float(val_metrics["score"])

            last_path = self.save_checkpoint(self.out_dir / "last.pt", epoch=epoch, metrics=record)
            if is_best:
                best_path = self.out_dir / "best.pt"
                best_tmp = best_path.with_suffix(".pt.tmp")
                shutil.copy2(last_path, best_tmp)
                os.replace(best_tmp, best_path)

            if self.checkpoint_callback is not None:
                self.heartbeat.update(
                    state="sync_checkpoint",
                    epoch=epoch,
                    global_step=self.global_step,
                    microbatch_step=self.microbatch_step,
                )
                self.checkpoint_callback(last_path, is_best, epoch, record)

            epochs_completed_this_attempt += 1

            cer_part = f" cer={record['cer']:.4f}" if record["cer"] is not None else ""
            raw_part = f" ema_gap={ema_vs_raw_gap:+.4f}" if ema_vs_raw_gap is not None else ""
            fc_part = (
                f" [{forecast_info['status']} z={forecast_info['z_score']:+.2f} "
                f"P={forecast_info['gate_reach_prob']:.2f}]"
                if forecast_info is not None
                else ""
            )
            best_mark = " *BEST*" if is_best else ""
            print(
                f"[epoch {epoch + 1:03d}/{total_epochs:03d}] lr={lr_now:.2e} "
                f"train_loss={record['train_loss']:.4f} val_loss={record['val_loss']:.4f} "
                f"miou_rare={record['miou_rare']:.4f} v6_core5={record['miou_v6_core5']:.4f}{cer_part}{raw_part} "
                f"score={record['score']:.4f}{fc_part} ({elapsed:.1f}s){best_mark}",
                flush=True,
            )

            if self.visual_callback is not None and ((epoch + 1) % self.visual_every == 0):
                self.visual_callback(self.ema.module, epoch, self.out_dir, val_metrics)

        if self._stop_requested and not stop_notified and not aborted_nonfinite:
            self.metrics_logger.notify_event(
                "sigterm",
                "Training interrupted by stop signal (SIGTERM/SIGINT)",
                {
                    "epoch": last_epoch,
                    "global_step": self.global_step,
                    "attempt_id": int(self.attempt_id),
                },
            )

        terminal_state = (
            "aborted"
            if aborted_nonfinite
            else ("interrupted" if self._stop_requested else "finished")
        )
        self.heartbeat.update(
            state=terminal_state,
            epoch=last_epoch,
            global_step=self.global_step,
            microbatch_step=self.microbatch_step,
            force_write=True,
        )
        self._update_manifest_counters()
        self.metrics_logger.flush()

        total_completed_epochs = self.start_epoch + epochs_completed_this_attempt
        return {
            "best_score": self.best_score,
            "epochs_planned": total_epochs,
            "epochs_completed": total_completed_epochs,
            "epochs_completed_this_attempt": epochs_completed_this_attempt,
            "attempt_id": int(self.attempt_id),
            "global_step": self.global_step,
            "microbatch_step": self.microbatch_step,
            "skipped_steps": self.skipped_steps,
            "interrupted": self._stop_requested,
            "aborted_nonfinite": aborted_nonfinite,
            "history": self.history,
            "last_checkpoint": str(self.out_dir / "last.pt"),
            "best_checkpoint": str(self.out_dir / "best.pt"),
            "manifest_path": str(self.out_dir / "run_manifest.json"),
            "heartbeat_path": str(self.heartbeat.heartbeat_path),
            "steps_log": str(self.out_dir / "steps.jsonl"),
            "epochs_log": str(self.out_dir / "epochs.jsonl"),
        }
