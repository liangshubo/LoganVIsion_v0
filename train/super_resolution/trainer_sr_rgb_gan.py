"""Adversarial trainer for three-channel super-resolution."""

import os
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.utils as utils
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..base_trainer_gan import Trainer_gan
from ..utility import utility


class TrainerSRRGBGAN(Trainer_gan):
    """Train an SR generator with reconstruction and adversarial losses."""

    def __init__(self, args: Any, loader: Any, model_list: list[Any], loss_list: list[Any], ckp: Any) -> None:
        super().__init__(args, loader, model_list, loss_list, ckp)
        self.adversarial_loss = nn.BCELoss()
        self.gan_weight: float = args.gan_weight
        _, name = self.ckp.dir.split("/experiment/", maxsplit=1)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        self.writer = SummaryWriter(os.path.join(root, "tensorboard", name))
        self.perceptual_metric = utility.PerceptualMetric()

    def _add_scalar(self, name: str, value: torch.Tensor, batch: int) -> None:
        self.writer.add_scalar(name, value.detach().item(), batch + len(self.loader_train) * self.get_epoch())

    def model_forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)

    def modelg_forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model_forward(image)

    def modeld_forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model2(image)

    def cala_loss(self, output: torch.Tensor, ground_truth: torch.Tensor) -> torch.Tensor:
        return self.loss(output, ground_truth)

    def _adv_loss(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        return self.adversarial_loss(prediction, torch.ones_like(prediction) if is_real else torch.zeros_like(prediction))

    def _set_discriminator_grad(self, enabled: bool) -> None:
        for parameter in self.model2.parameters():
            parameter.requires_grad_(enabled)

    def model_backward(self, batch: int, image: torch.Tensor, ground_truth: torch.Tensor) -> None:
        # Update G while D weights are frozen; gradients still flow through D to G.
        self._set_discriminator_grad(False)
        self.optimizer_zero_grad()
        fake = self.modelg_forward(image)
        reconstruction = self.cala_loss(fake, ground_truth)
        adversarial = self._adv_loss(self.modeld_forward(fake), is_real=True)
        generator_loss = reconstruction + self.gan_weight * adversarial
        generator_loss.backward()
        if self.args.gclip > 0:
            utils.clip_grad_value_(self.model.parameters(), self.args.gclip)
        self.optimizer_step()

        # Update D on detached fake HR patches and real HR patches.
        self._set_discriminator_grad(True)
        self.optimizer2_zero_grad()
        real_prediction = self.modeld_forward(ground_truth)
        fake_prediction = self.modeld_forward(fake.detach())
        real_loss = self.loss2(real_prediction, torch.ones_like(real_prediction))
        fake_loss = self.loss2(fake_prediction, torch.zeros_like(fake_prediction))
        discriminator_loss = (real_loss + fake_loss) * 0.5
        discriminator_loss.backward()
        if self.args.gclip > 0:
            utils.clip_grad_value_(self.model2.parameters(), self.args.gclip)
        self.optimizer2_step()

        self._add_scalar("loss/generator_total", generator_loss, batch)
        self._add_scalar("loss/generator_reconstruction", reconstruction, batch)
        self._add_scalar("loss/generator_adversarial", adversarial, batch)
        self._add_scalar("loss/discriminator", discriminator_loss, batch)
        self.writer.flush()

    def train(self) -> None:
        self.loss_step()
        self.loss2_step()
        self.trainepoch_ckp_loss_logstart()
        self.model_train_control()
        timer_data, timer_model = utility.timer(), utility.timer()
        for batch, (image, ground_truth) in enumerate(self.loader_train):
            image, ground_truth = self.prepare(image, ground_truth)
            timer_data.hold()
            timer_model.tic()
            self.model_backward(batch, image, ground_truth)
            timer_model.hold()
            self.train_ckp_logwrite(batch, timer_model, timer_data)
            timer_data.tic()
        self.train_loss_logend()
        self.train_loss2_logend()
        self.optimizer_schedule()
        self.optimizer2_schedule()

    def output_process(self, output: torch.Tensor) -> torch.Tensor:
        return output

    def output_quality_test(self, idx_data: int, output: torch.Tensor, ground_truth: torch.Tensor) -> None:
        self.ckp.log[-1, idx_data] += utility.calc_bgr_psnr(output, ground_truth, self.args.rgb_range)

    def output_quality_eval(self, idx_data: int, output: torch.Tensor, ground_truth: torch.Tensor) -> tuple[float, float, float]:
        self.output_quality_test(idx_data, output, ground_truth)
        return (
            utility.calc_skit_mse(output, ground_truth),
            utility.calc_bgr_ssim(output, ground_truth, self.args.rgb_range),
            self.perceptual_metric(output, ground_truth, self.args.rgb_range),
        )

    def test(self) -> None:
        torch.set_grad_enabled(False)
        self.testepoch_ckp_logstart()
        self.model_eval_control()
        timer_test, total_time, count = utility.timer(), 0.0, 0
        for idx_data, dataloader in enumerate(self.loader_test):
            count += len(dataloader.dataset)
            elapsed, lpips_sum = 0.0, 0.0
            for image, ground_truth, _ in tqdm(dataloader, ncols=80):
                image, ground_truth = self.prepare(image, ground_truth)
                start = time.time()
                output = self.generator_inference_forward(image)
                if not self.args.cpu:
                    torch.cuda.synchronize()
                elapsed += time.time() - start
                self.output_quality_test(idx_data, output, ground_truth)
                lpips_sum += self.perceptual_metric(output, ground_truth, self.args.rgb_range) * output.shape[0]
            total_time += elapsed
            self.ckp.log[-1, idx_data] /= len(dataloader)
            best = self.ckp.log.max(0)
            lpips = lpips_sum / len(dataloader.dataset)
            self.test_ckp_logwrite(dataloader, idx_data, best, lpips)
            self.writer.add_scalar(f"PSNR/Test_{idx_data}", self.ckp.log[-1, idx_data], self.get_epoch())
            self.writer.add_scalar(f"LPIPS/Test_{idx_data}", lpips, self.get_epoch())
        self.writer.flush()
        self.ckp.write_log('\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(total_time, count / total_time if total_time else 0))
        self.ckp.write_log('Saving...')
        self.test_epoch_save(best)
        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)

    def eval(self) -> None:
        torch.set_grad_enabled(False)
        self.evlaepoch_ckp_logstart()
        self.model_eval_control()
        timer_test, total_time, count = utility.timer(), 0.0, 0
        for idx_data, dataloader in enumerate(self.loader_test):
            save_path, elapsed, mse_sum, ssim_sum, lpips_sum = self.makdir_path(idx_data), 0.0, 0.0, 0.0, 0.0
            count += len(dataloader.dataset)
            for image, ground_truth, nameext in tqdm(dataloader, ncols=80):
                image, ground_truth = self.prepare(image, ground_truth)
                start = time.time()
                output = self.generator_inference_forward(image)
                if not self.args.cpu:
                    torch.cuda.synchronize()
                elapsed += time.time() - start
                mse, ssim, lpips = self.output_quality_eval(idx_data, output, ground_truth)
                mse_sum += mse
                ssim_sum += ssim
                lpips_sum += lpips * output.shape[0]
                self.save_png_output(save_path, nameext[0], utility.tensor_to_bgr_array(output, self.args.rgb_range))
            total_time += elapsed
            self.ckp.log[-1, idx_data] /= len(dataloader)
            self.evla_ckp_logwrite(
                dataloader, idx_data, mse_sum / len(dataloader), ssim_sum / len(dataloader),
                lpips_sum / len(dataloader.dataset)
            )
        self.ckp.write_log('\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(total_time, count / total_time if total_time else 0))
        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)

    def train_ckp_logwrite(self, batch: int, timer_model: Any, timer_data: Any) -> None:
        if (batch + 1) % self.args.print_every == 0:
            self.ckp.write_log('[{}/{}]\t{} {} {:.1f}+{:.1f}s'.format((batch + 1) * self.args.batch_size, len(self.loader_train.dataset), self.loss.display_loss(batch), self.loss2.display_loss(batch), timer_model.release(), timer_data.release()))

    def test_ckp_logwrite(self, dataloader: Any, idx_data: int, best: Any, lpips: float) -> None:
        self.ckp.write_log('[{}]\t PSNR: {:.3f} LPIPS: {:.4f} (Best: {:.3f} @epoch {})'.format(dataloader.dataset.test_dataset_name, self.ckp.log[-1, idx_data], lpips, best[0][idx_data], best[1][idx_data] + 1))

    def evla_ckp_logwrite(self, dataloader: Any, idx_data: int, mse: float, ssim: float, lpips: float) -> None:
        best = self.ckp.log.max(0)
        self.ckp.write_log('[{}]  PSNR: {:.4f} MSE-e3:{:.4f} SSIM:{:.4f} LPIPS:{:.4f} (BestPSNR: {:.4f} @epoch {})'.format(dataloader.dataset.test_dataset_name, self.ckp.log[-1, idx_data], mse * 1000, ssim, lpips, best[0][idx_data], best[1][idx_data] + 1))
