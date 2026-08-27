import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def make_one_hot(input, num_classes):
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """
    shape = np.array(input.shape)
    shape[1] = num_classes
    shape = tuple(shape)
    result = torch.zeros(shape)
    result = result.scatter_(1, input.cpu(), 1)

    return result


class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        num = torch.sum(torch.mul(predict, target), dim=1) + self.smooth
        den = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

        loss = 1 - num / den

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Any


def make_one_hot(input: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """
    shape: np.ndarray = np.array(input.shape)
    shape[1] = num_classes
    shape_tuple: tuple[int, ...] = tuple(shape)
    result: torch.Tensor = torch.zeros(shape_tuple)
    result = result.scatter_(1, input.cpu(), 1)

    return result


class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth: float = 1, p: int = 2, reduction: str = 'mean') -> None:
        super(BinaryDiceLoss, self).__init__()
        self.smooth: float = smooth
        self.p: int = p
        self.reduction: str = reduction

    def forward(self, predict: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        num: torch.Tensor = torch.sum(torch.mul(predict, target), dim=1) + self.smooth
        den: torch.Tensor = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

        loss: torch.Tensor = 1 - num / den

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))


class DiceLoss(nn.Module):
    # 适用于多类别的语义分割框架 ，其中标签为P模式的B，H，W 类型为long 其中数值0-numclass ,预测为B，C，H，W ，类型为float,C=num_class ;
    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth: float = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes: int = pred.shape[1]
        target_onehot: torch.Tensor = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        pred_softmax: torch.Tensor = F.softmax(pred, dim=1)

        intersection: torch.Tensor = torch.sum(pred_softmax * target_onehot, dim=(2, 3))
        union: torch.Tensor = torch.sum(pred_softmax, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))
        dice: torch.Tensor = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

class DiceLoss(nn.Module):
    # 适用于多类别的语义分割框架 ，其中标签为P模式的B，H，W 类型为long 其中数值0-numclass ,预测为B，C，H，W ，类型为float,C=num_class ;
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        num_classes = pred.shape[1]
        target_onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        pred_softmax = F.softmax(pred, dim=1)

        intersection = torch.sum(pred_softmax * target_onehot, dim=(2, 3))
        union = torch.sum(pred_softmax, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()