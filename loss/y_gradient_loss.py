"""Luminance Sobel-gradient loss for super-resolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class YGradientLoss(nn.Module):
    """Compare horizontal and vertical Sobel gradients on the luminance channel.

    The project's CV2 super-resolution dataset supplies tensors in **BGR**
    channel order, therefore ``channel_order`` defaults to ``"BGR"``. Use
    ``channel_order="RGB"`` when applying the loss to true RGB tensors.
    """

    def __init__(self, eps: float = 1e-3, channel_order: str = "BGR") -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if channel_order.upper() not in {"RGB", "BGR"}:
            raise ValueError("channel_order must be 'RGB' or 'BGR'")

        self.eps = float(eps)
        self.channel_order = channel_order.upper()
        self.register_buffer(
            "sobel_x",
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
            .view(1, 1, 3, 3)
            / 8.0,
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
            .view(1, 1, 3, 3)
            / 8.0,
        )

    def rgb_to_y(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected [B, 3, H, W], got {tuple(x.shape)}")
        if self.channel_order == "RGB":
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        else:
            b, g, r = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return 0.299 * r + 0.587 * g + 0.114 * b

    def charbonnier(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(x.square() + self.eps**2)

    def get_gradient(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-2] < 2 or x.shape[-1] < 2:
            raise ValueError("reflect-padded Sobel loss requires H and W to be at least 2")
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.sobel_x), F.conv2d(x, self.sobel_y)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target must have identical shapes, got {pred.shape} and {target.shape}"
            )
        pred_gx, pred_gy = self.get_gradient(self.rgb_to_y(pred))
        target_gx, target_gy = self.get_gradient(self.rgb_to_y(target))
        return self.charbonnier(pred_gx - target_gx).mean() + self.charbonnier(pred_gy - target_gy).mean()
