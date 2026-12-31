"""Exponential Moving Average (EMA) shadow weights for dieza-unet-v7+."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn


class ModelEMA:
    """Maintains an eval-mode EMA shadow copy of a PyTorch model.

    Updates parameters via:
        d = min(decay, (1 + n) / (10 + n)), n = number of updates
        shadow = d * shadow + (1 - d) * model_param
    and copies non-trainable buffers (e.g., BatchNorm running statistics) directly.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: torch.device | str | None = None,
    ) -> None:
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"EMA decay must be in [0.0, 1.0], got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model)
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        if device is not None:
            self.module.to(device)

    @property
    def shadow(self) -> nn.Module:
        """Alias for the eval-mode shadow module."""
        return self.module

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA shadow weights and buffers from the live training model."""
        self.num_updates += 1
        # Ramp up: a constant 0.999 would keep the random initial weights visible for thousands of updates
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

        model_params = dict(model.named_parameters())
        for name, ema_param in self.module.named_parameters():
            if name not in model_params:
                continue
            src = model_params[name].detach().to(device=ema_param.device, dtype=ema_param.dtype)
            if ema_param.is_floating_point():
                ema_param.mul_(d).add_(src, alpha=1.0 - d)
            else:
                ema_param.copy_(src)

        model_buffers = dict(model.named_buffers())
        for name, ema_buf in self.module.named_buffers():
            if name not in model_buffers:
                continue
            src_buf = model_buffers[name].detach().to(device=ema_buf.device, dtype=ema_buf.dtype)
            ema_buf.copy_(src_buf)

        self.module.eval()

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "module": self.module.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if "module" in state_dict:
            self.decay = float(state_dict.get("decay", self.decay))
            self.num_updates = int(state_dict.get("num_updates", 0))
            self.module.load_state_dict(state_dict["module"])
        else:
            self.module.load_state_dict(state_dict)
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)
