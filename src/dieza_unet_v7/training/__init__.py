"""Training engine, multi-task losses, metrics, and EMA for dieza-unet-v7+."""

from dieza_unet_v7.training.ema import ModelEMA
from dieza_unet_v7.training.losses import (
    ChoralCTCLoss,
    DiezaMultiTaskLoss,
    FocalTverskyLoss,
    GeometryHeadLoss,
    ctc_greedy_decode,
    encode_text_targets,
)
from dieza_unet_v7.training.metrics import (
    IoUAccumulator,
    composite_checkpoint_score,
    compute_cer_wer,
    compute_class_iou,
    compute_rare_miou,
    edit_distance,
)
from dieza_unet_v7.training.trainer import DiezaTrainer

__all__ = [
    "ChoralCTCLoss",
    "DiezaMultiTaskLoss",
    "DiezaTrainer",
    "FocalTverskyLoss",
    "GeometryHeadLoss",
    "IoUAccumulator",
    "ModelEMA",
    "composite_checkpoint_score",
    "compute_cer_wer",
    "compute_class_iou",
    "compute_rare_miou",
    "ctc_greedy_decode",
    "edit_distance",
    "encode_text_targets",
]
