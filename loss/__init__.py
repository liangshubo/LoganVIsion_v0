# -*- coding: UTF-8 -*-
"""
Create on 2023-10-17
@Author: LiangShubo
@email: liangshubo@neusoftmedical.com

"""
import os
from importlib import import_module
import matplotlib
from PIL.Image import module

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_loss import BaseLoss
from typing import Any


def _load_sr_extra_loss(loss_type: str) -> nn.Module | None:
    """Load super-resolution losses shared by Loss, Loss2 and Loss3."""
    if loss_type.find("Charbonnier") >= 0:
        module: Any = import_module('loss.charbonnier_loss')
        return getattr(module, 'CharbonnierLoss')()
    if loss_type.find("YGradient") >= 0:
        module = import_module('loss.y_gradient_loss')
        return getattr(module, 'YGradientLoss')()
    if loss_type.find("YWaveletHighFrequency") >= 0:
        module = import_module('loss.y_wavelet_high_frequency_loss')
        return getattr(module, 'YWaveletHighFrequencyLoss')()
    return None


# if you want to add some noise ,you can inherit the class and add
# in self.load_extraloss and must change self.loss_list and self.__lossset_name


class Loss(BaseLoss):
    def __init__(self, args: Any, ckp: Any) -> None:
        super(Loss, self).__init__(args, ckp)
        self.loss_list: Any = args.loss
        self.load_loss()

    def set_loss_savename(self) -> str:
        loss_savename: str = "loss"
        return loss_savename

    def load_extraloss(self, loss_type: str) -> nn.Module:
        # print(loss_type)
        sr_loss = _load_sr_extra_loss(loss_type)
        if sr_loss is not None:
            loss_function = sr_loss
        elif loss_type.find('Percept') >= 0:
            module: Any = import_module('loss.perceptualloss')
            loss_function: nn.Module = getattr(module, 'PerceptualLoss')()
        elif loss_type.find('Generate') >= 0:
            module = import_module('loss.GenerateLoss')
            loss_function = getattr(module, 'GenerateLoss')()
        elif loss_type.find("Dice") >= 0:
            module = import_module('loss.DiceLoss')
            loss_function = getattr(module, "DiceLoss")()

        elif loss_type.find("BCEDice") >= 0:
            module = import_module('loss.BCEDice_loss')
            loss_function = getattr(module, "BinaryDiceLoss")()

        elif loss_type.find("Softmiou") >= 0:
            # print("will load softmiou")
            module = import_module('loss.softiouLoss')  # 损失文件
            loss_function = getattr(module, "IoULoss")()  # 文件内的损失类
        elif loss_type.find("Edge_loss") >= 0:
            module = import_module('loss.Edge_loss')
            loss_function = getattr(module, "edge_loss")()

        elif loss_type.find("CrossEntropy") >= 0:
            # weights = torch.tensor([0.5, 1.0, 1.0])
            loss_function = nn.CrossEntropyLoss()
        elif loss_type.find("FocalLoss") >= 0:
            module = import_module('loss.FocalLoss')
            loss_function = getattr(module, "FocalLoss")()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        return loss_function


class Loss2(BaseLoss):
    def __init__(self, args: Any, ckp: Any) -> None:
        super(Loss2, self).__init__(args, ckp)
        self.loss_list: Any = args.loss2
        self.load_loss()

    def set_loss_savename(self) -> str:
        loss_savename: str = "loss2"
        return loss_savename

    def load_extraloss(self, loss_type: str) -> nn.Module:
        # print(loss_type)
        sr_loss = _load_sr_extra_loss(loss_type)
        if sr_loss is not None:
            loss_function = sr_loss
        elif loss_type.find('Percept') >= 0:
            module: Any = import_module('loss.perceptualloss')
            loss_function: nn.Module = getattr(module, 'PerceptualLoss')()
        elif loss_type.find('Generate') >= 0:
            module = import_module('loss.GenerateLoss')
            loss_function = getattr(module, 'GenerateLoss')()

        elif loss_type.find("BCEDice") >= 0:

            module = import_module('loss.BCEDice_loss')
            loss_function = getattr(module, "BinaryDiceLoss")()

        elif loss_type.find("Dice") >= 0:
            module = import_module('loss.DiceLoss')
            loss_function = getattr(module, "DiceLoss")()

        elif loss_type.find("Softmiou") >= 0:
            # print("will load softmiou")
            module = import_module('loss.softiouLoss')  # 损失文件
            loss_function = getattr(module, "IoULoss")()  # 文件内的损失类
        elif loss_type.find("Edge_loss") >= 0:
            module = import_module('loss.Edge_loss')
            loss_function = getattr(module, "edge_loss")()

        elif loss_type.find("CrossEntropy") >= 0:
            # weights = torch.tensor([0.5, 1.0, 1.0])
            loss_function = nn.CrossEntropyLoss()
        elif loss_type.find("FocalLoss") >= 0:
            module = import_module('loss.FocalLoss')
            loss_function = getattr(module, "FocalLoss")()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        return loss_function


class Loss3(BaseLoss):
    def __init__(self, args: Any, ckp: Any) -> None:
        super(Loss3, self).__init__(args, ckp)
        self.loss_list: Any = args.loss3
        self.load_loss()

    def set_loss_savename(self) -> str:
        loss_savename: str = "loss3"
        return loss_savename

    def load_extraloss(self, loss_type: str) -> nn.Module:
        sr_loss = _load_sr_extra_loss(loss_type)
        if sr_loss is not None:
            loss_function = sr_loss
        elif loss_type.find('Percept') >= 0:
            module: Any = import_module('loss.perceptualloss')
            loss_function: nn.Module = getattr(module, 'PerceptualLoss')()
        elif loss_type.find('Generate') >= 0:
            module = import_module('loss.GenerateLoss')
            loss_function = getattr(module, 'GenerateLoss')()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        return loss_function
