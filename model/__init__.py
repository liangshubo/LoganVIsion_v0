import os
from importlib import import_module
from typing import Any

import torch
import torch.nn as nn
from torch.autograd import Variable
# from timm.models.layers import DropPath, to_2tuple, trunc_normal_

#  新的timm 版本
from timm.layers import DropPath, to_2tuple, trunc_normal_
import warnings

warnings.filterwarnings("ignore")

global test_only

from .base_model import BaseModel2


class Model(BaseModel2):
    def __init__(self, args: Any, ckp: Any) -> None:
        super(Model, self).__init__(args, ckp)
        self.model_define: str = args.model
        print('\033[1;32m[ =======> Making {:} {:}<======= ]\033[0m '.format(self.model_savename, self.model_define))
        self.load_model()

    def set_model_savename(self) -> str:
        model_save_name: str = "model"
        return model_save_name


class Model2(BaseModel2):
    def __init__(self, args: Any, ckp: Any) -> None:
        super(Model2, self).__init__(args, ckp)
        self.model_define: str = args.model2
        self.load_model()
        print('\033[1;32m[ =======> Making {:} {:}<======= ]\033[0m '.format(self.model_savename, self.model_define))

    def set_model_savename(self) -> str:
        model_save_name: str = "model2"
        return model_save_name

    def load_model(self) -> None:
        """Let GAN generator and discriminator use separate pretraining runs."""
        original_pre_train = self.args.pre_train
        original_resume = self.args.resume
        self.args.pre_train = self.args.pre_train2
        # A supervised G checkpoint normally has no model2 weights.  For a
        # new GAN stage, make that an explicit random-D initialization rather
        # than treating the intentionally empty pre_train2 as an error.
        if self.args.pre_train2 == '.' and self.args.resume == 0:
            self.args.resume = -2
        try:
            super().load_model()
        finally:
            self.args.pre_train = original_pre_train
            self.args.resume = original_resume


class Model_control(BaseModel2):
    def __init__(self, args: Any, ckp: Any) -> None:
        super(Model_control, self).__init__(args, ckp)
        self.model_define: str = args.model
        print('\033[1;32m[ =======> Making {:} {:}<======= ]\033[0m '.format(self.model_savename, self.model_define))
        self.load_model()

    def set_model_savename(self) -> str:
        model_save_name: str = "model"
        return model_save_name

    def forward(self, x: torch.Tensor, idx: Any) -> torch.Tensor:
        return self.model(x, idx)
