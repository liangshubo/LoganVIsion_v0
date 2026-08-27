import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def SoftIoULossf(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Old One
    pred = torch.sigmoid(pred)  # 经过一个sigmoid层
    smooth: int = 1

    # print("pred.shape: ", pred.shape)
    # print("target.shape: ", target.shape)

    intersection: torch.Tensor = pred * target  # 这是什么意思，主要是分割中的软iou损失  ，
    # 确实可以这是一个与运算，只有不等于的0的才可以为1，也就是，不管预测的是什么，当且仅当pred预测不是0，而且标签的位置也不是0才会不是0
    # 因此可以直接相乘，得到两者的交集

    # 交集不应该是 pred*(pre == target).float ? ??
    loss: torch.Tensor = (intersection.sum() + smooth) / (pred.sum() + target.sum() - intersection.sum() + smooth)
    # 这就是计算iou

    # loss = (intersection.sum(axis=(1, 2, 3)) + smooth) / \
    #        (pred.sum(axis=(1, 2, 3)) + target.sum(axis=(1, 2, 3))
    #         - intersection.sum(axis=(1, 2, 3)) + smooth)

    loss = 1 - loss.mean()
    # loss = (1 - loss).mean()
    # 想要iou足够大 ，那么就将1-iou足够小就可以
    return loss


class SoftIoULoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        loss: torch.Tensor = self.SoftIoULoss(pred, label)
        return loss

    def SoftIoULoss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Old One
        pred = torch.sigmoid(pred)  # 经过一个sigmoid层
        smooth: int = 1

        # print("pred.shape: ", pred.shape)
        # print("target.shape: ", target.shape)

        intersection: torch.Tensor = pred * target  # 这是什么意思，主要是分割中的软iou损失  ，
        # 确实可以这是一个与运算，只有不等于的0的才可以为1，也就是，不管预测的是什么，当且仅当pred预测不是0，而且标签的位置也不是0才会不是0
        # 因此可以直接相乘，得到两者的交集

        # 交集不应该是 pred*(pre == target).float ? ??
        loss: torch.Tensor = (intersection.sum() + smooth) / (pred.sum() + target.sum() - intersection.sum() + smooth)
        # 这就是计算iou

        # loss = (intersection.sum(axis=(1, 2, 3)) + smooth) / \
        #        (pred.sum(axis=(1, 2, 3)) + target.sum(axis=(1, 2, 3))
        #         - intersection.sum(axis=(1, 2, 3)) + smooth)

        loss = 1 - loss.mean()
        # loss = (1 - loss).mean()
        # 想要iou足够大 ，那么就将1-iou足够小就可以
        return loss


class IoULoss(nn.Module):
    # 适用于多类别的语义分割框架 ，其中标签为P模式的B，H，W 类型为long 其中数值0-numclass ,预测为B，C，H，W ，类型为float,C=num_class ;
    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth: float = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes: int = pred.shape[1]
        target_onehot: torch.Tensor = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        pred_softmax: torch.Tensor = F.softmax(pred, dim=1)

        intersection: torch.Tensor = torch.sum(pred_softmax * target_onehot, dim=(2, 3))
        total: torch.Tensor = torch.sum(pred_softmax, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))
        union: torch.Tensor = total - intersection
        iou: torch.Tensor = (intersection + self.smooth) / (union + self.smooth)
        return 1 - iou.mean()