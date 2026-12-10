from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


class ExponentialMovingAverage:
    """EMA of the trainable parameters.

    With `warmup=True` the effective decay at update n is min(decay, (1 + n) / (10 + n)), the schedule
    MDLM's EMA uses. Without it a 0.9999 EMA is still 83% initialisation after 1,908 updates
    (0.9999**1908 = 0.826), so every early validation would score a near-random model.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999, warmup: bool = True):
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0
        self.shadow = {
            name: parameter.detach().float().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    def effective_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = self.effective_decay()
        self.num_updates += 1
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(parameter.detach().float(), 1.0 - decay)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state["decay"])
        self.warmup = bool(state.get("warmup", False))
        self.num_updates = int(state.get("num_updates", 0))
        # checkpoints are loaded with map_location="cpu"; the shadows must live where the parameters live,
        # or the first lerp_ after a resume mixes CPU and CUDA tensors and the successor job dies
        self.shadow = {
            name: tensor.to(self.shadow[name].device) if name in self.shadow else tensor
            for name, tensor in state["shadow"].items()
        }

    @contextmanager
    def average_parameters(self, model: nn.Module):
        backup = {}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in self.shadow:
                    backup[name] = parameter.detach().clone()
                    parameter.copy_(self.shadow[name].to(parameter.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in backup:
                        parameter.copy_(backup[name])
