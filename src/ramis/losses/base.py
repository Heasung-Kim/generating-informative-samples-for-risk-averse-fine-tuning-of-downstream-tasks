# src/ramis/pipeline.py
from __future__ import annotations
import torch


# =========================
# Loss Functions
# =========================
class MSELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (input - target) ** 2


class ISMSELoss(torch.nn.Module):
    """Weight function"""
    def __init__(self, task_model: torch.nn.Module, scale_factor: float = 1.0, bias = 0.001, pow=1.0):
        super().__init__()
        self.task_model = task_model
        self.scale_factor = scale_factor
        self.bias = bias
        self.pow = pow

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.task_model(x)
        loss = ((self.scale_factor * (out["sample"] - x)) ** 2).mean(dim=list(range(1, x.ndim))) ** self.pow + self.bias
        return loss
    