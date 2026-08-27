"""Entry point for RGB super-resolution GAN training."""

from typing import Any
import torch
import ckpoint as ckp
import data
import loss
import model
from main.option import args
from train.super_resolution.trainer_sr_rgb_gan import TrainerSRRGBGAN


def main() -> None:
    torch.manual_seed(args.seed)
    checkpoint: Any = ckp.checkpoint_2model_2loss(args)
    if not checkpoint.ok:
        return
    loader: Any = data.Data(args)
    generator, discriminator = model.Model(args, checkpoint), model.Model2(args, checkpoint)
    total_generator = sum(p.numel() for p in generator.parameters())
    total_discriminator = sum(p.numel() for p in discriminator.parameters())
    print('\033[1;34m[ =======>Generator Total params: %.2fM <======= ]\033[0m' % (total_generator / 1e6))
    print('\033[1;34m[ =======>Discriminator Total params: %.2fM <======= ]\033[0m' % (total_discriminator / 1e6))
    loss_g = loss.Loss(args, checkpoint) if not args.test_only else None
    loss_d = loss.Loss2(args, checkpoint) if not args.test_only else None
    trainer = TrainerSRRGBGAN(args, loader, [generator, discriminator], [loss_g, loss_d], checkpoint)
    while not trainer.terminate():
        trainer.train()
        if not args.cpu:
            torch.cuda.empty_cache()
        trainer.test()
    checkpoint.done()


if __name__ == '__main__':
    main()
