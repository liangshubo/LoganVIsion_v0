import torch.nn.functional as F

import torch.nn as nn
import torch


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha: float = alpha
        self.gamma: float = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss: torch.Tensor = F.cross_entropy(pred, target, reduction='none')
        pt: torch.Tensor = torch.exp(-ce_loss)  # 模型预测正确的概率
        focal_loss: torch.Tensor = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()