from typing import Any

import torch
import ckpoint as ckp
import data
import loss
import model
from option import args
from train.semantic_segment.trainer_semantic_segment_multitask_multiframe import Trainer

import warnings
warnings.filterwarnings("ignore")

torch.manual_seed(args.seed)

checkpoint: Any = ckp.checkpoint_1model_2loss(args)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


# \033[1;34m 字体颜色：蓝色\033[0m
def main() -> None:
    global model

    if checkpoint.ok:
        loader: Any = data.Data(args)

        _model: Any = model.Model(args, checkpoint)

        print(
            '\033[1;34m[ =======> Total params: %.2fM <======= ]\033[0m'
            % (sum(p.numel() for p in _model.parameters()) / 1000000.0)
        )

        _loss: Any | None = loss.Loss(args, checkpoint) if not args.test_only else None
        _loss2: Any | None = loss.Loss2(args, checkpoint) if not args.test_only else None

        model_list: list[Any] = [_model]
        loss_list: list[Any | None] = [_loss, _loss2]

        t: Trainer = Trainer(args, loader, model_list, loss_list, checkpoint)

        while not t.terminate():
            t.train()
            torch.cuda.empty_cache()
            t.test()

        checkpoint.done()


if __name__ == '__main__':
    main()