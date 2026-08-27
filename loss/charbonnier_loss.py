"""Robust pixel reconstruction loss for super-resolution."""

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    """Charbonnier reconstruction loss: ``mean(sqrt((pred - target)^2 + eps^2))``.

    Compared with L1, the derivative is smooth around zero while remaining more
    robust to large residuals than MSE. Inputs must have the same shape, e.g.
    ``[B, 3, H, W]`` for RGB/BGR super-resolution images.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target must have identical shapes, got {pred.shape} and {target.shape}"
            )
        diff = pred - target
        return torch.sqrt(diff.square() + self.eps**2).mean()
