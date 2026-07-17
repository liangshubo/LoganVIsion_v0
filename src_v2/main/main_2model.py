from typing import Any

import torch
import ckpoint as ckp
import data
import loss
from option import args
from train.denoise.trainer_denoise_2model import Trainer_2model

import warnings
warnings.filterwarnings("ignore")

torch.manual_seed(args.seed)

checkpoint: Any = ckp.checkpoint_2model_2loss(args)


# \033[1;34m 字体颜色：蓝色\033[0m
def main() -> None:
    global model

    if checkpoint.ok:
        loader: Any = data.Data(args)

        _model: Any = model.Model(args, checkpoint)
        _model2: Any = model.Model2(args, checkpoint)

        total_params: float = (
            (sum(p.numel() for p in _model.parameters()) / 1000000.0)
            + (sum(p.numel() for p in _model2.parameters()) / 1000000.0)
        )

        print(
            '\033[1;34m[ =======> Total params: %.2fM <======= ]\033[0m'
            % total_params
        )

        _loss: Any | None = loss.Loss(args, checkpoint) if not args.test_only else None
        _loss2: Any | None = loss.Loss2(args, checkpoint) if not args.test_only else None

        model_list: list[Any] = [_model, _model2]
        loss_list: list[Any | None] = [_loss, _loss2]

        t: Trainer_2model = Trainer_2model(args, loader, model_list, loss_list, checkpoint)

        while not t.terminate():
            t.train()
            t.test()

        checkpoint.done()


if __name__ == '__main__':
    main()