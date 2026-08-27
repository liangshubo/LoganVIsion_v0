"""Luminance Haar-wavelet high-frequency loss for super-resolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class YWaveletHighFrequencyLoss(nn.Module):
    """Compare LH, HL and HH Haar bands on luminance, excluding the LL band.

    ``channel_order`` defaults to ``"BGR"`` because the active CV2 SR loader
    emits BGR tensors. Pass ``"RGB"`` for a standard RGB tensor pipeline.
    """

    def __init__(self, eps: float = 1e-3, channel_order: str = "BGR") -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if channel_order.upper() not in {"RGB", "BGR"}:
            raise ValueError("channel_order must be 'RGB' or 'BGR'")

        self.eps = float(eps)
        self.channel_order = channel_order.upper()
        filters = {
            "ll": [[1.0, 1.0], [1.0, 1.0]],
            "lh": [[-1.0, -1.0], [1.0, 1.0]],
            "hl": [[-1.0, 1.0], [-1.0, 1.0]],
            "hh": [[1.0, -1.0], [-1.0, 1.0]],
        }
        for name, values in filters.items():
            self.register_buffer(name, torch.tensor(values).view(1, 1, 2, 2) / 2.0)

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

    @staticmethod
    def make_even(x: torch.Tensor) -> torch.Tensor:
        pad_h, pad_w = x.shape[-2] % 2, x.shape[-1] % 2
        if pad_h or pad_w:
            if x.shape[-2] < 2 or x.shape[-1] < 2:
                raise ValueError("reflect padding requires H and W to be at least 2")
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x

    def wavelet_transform(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.make_even(x)
        return (
            F.conv2d(x, self.ll, stride=2),
            F.conv2d(x, self.lh, stride=2),
            F.conv2d(x, self.hl, stride=2),
            F.conv2d(x, self.hh, stride=2),
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target must have identical shapes, got {pred.shape} and {target.shape}"
            )
        _, pred_lh, pred_hl, pred_hh = self.wavelet_transform(self.rgb_to_y(pred))
        _, target_lh, target_hl, target_hh = self.wavelet_transform(self.rgb_to_y(target))
        return (
            self.charbonnier(pred_lh - target_lh).mean()
            + self.charbonnier(pred_hl - target_hl).mean()
            + self.charbonnier(pred_hh - target_hh).mean()
        ) / 3.0
