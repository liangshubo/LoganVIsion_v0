import os
import time
from decimal import Decimal
from typing import Any

import torch
import numpy as np
import torch.nn.utils as utils
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from train.utility import utility
from train.evaluation_utils import *
from train.utility.make_optimizer import *
from train.base_trainer_1model_2loss import Trainer_1model_2loss


class Trainer_2loss(Trainer_1model_2loss):
    def __init__(
            self,
            args: Any,
            loader: Any,
            model_list: list[Any],
            loss_list: list[Any],
            ckp: Any
    ) -> None:
        super(Trainer_2loss, self).__init__(args, loader, model_list, loss_list, ckp)
        self.summarywrite()

    def summarywrite(self) -> None:
        _: str
        name: str
        _, name = self.ckp.dir.split("/experiment/")

        summary_save_path: str = "/ultrasound/tensorboard_log/liangshubo/"  # you need set the path
        write_path: str = os.path.join(summary_save_path, name)

        if not os.path.exists(write_path):
            os.makedirs(write_path)

        self.writer: SummaryWriter = SummaryWriter(write_path)

    # tensorboard add
    def tensorboard_add_scalar(
            self,
            name: str,
            iqa: torch.Tensor | np.ndarray | float,
            batch: int | None = None,
            epoch: int | None = None
    ) -> None:

        if isinstance(iqa, (torch.Tensor, np.ndarray)):
            iqa = iqa.item()

        if batch is not None:
            epochs: int = self.get_epoch()
            step: int = batch + len(self.loader_train) * epochs
            self.writer.add_scalar(name, scalar_value=iqa, global_step=step)

        elif epoch is not None:
            self.writer.add_scalar(name, scalar_value=iqa, global_step=epoch)

    def cala_loss(
            self,
            output: Any,
            mask: torch.Tensor,
            gt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss1: torch.Tensor = self.loss(output[0], mask)
        loss2: torch.Tensor = self.loss2(output[1], gt)
        loss: torch.Tensor = loss1 + loss2
        return loss, loss1, loss2

    def output_process(self, output: Any) -> torch.Tensor:
        return output[1]

    def model_forward(self, image: torch.Tensor) -> Any:
        output: Any = self.model(image)
        return output

    def model_backward(
            self,
            batch: int,
            image: torch.Tensor,
            ground_truth: torch.Tensor,
            mask: torch.Tensor
    ) -> None:
        self.optimizer_zero_grad()

        output: Any = self.model_forward(image)

        # output = self.output_process(output)
        loss: torch.Tensor
        loss1: torch.Tensor
        loss2: torch.Tensor
        loss, loss1, loss2 = self.cala_loss(output, ground_truth, mask)

        loss.backward()

        self.tensorboard_add_scalar("Loss1/Train", loss1, batch=batch)
        self.tensorboard_add_scalar("Loss2/Train", loss2, batch=batch)

        if self.args.gclip > 0:
            utils.clip_grad_value_(self.model.parameters(), self.args.gclip)

        self.optimizer_step()

        self.writer.flush()

    def output_quality_test(
            self,
            idx_data: int,
            output: torch.Tensor,
            ground_truth: torch.Tensor
    ) -> None:
        self.ckp.log[-1, idx_data] += utility.calc_skit_psnr(
            output,
            ground_truth,
            rgb_range=self.args.rgb_range
        )

    def output_quality_eval(
            self,
            idx_data: int,
            output: torch.Tensor,
            ground_truth: torch.Tensor
    ) -> tuple[float, float]:
        self.ckp.log[-1, idx_data] += utility.calc_skit_psnr(
            output,
            ground_truth,
            rgb_range=self.args.rgb_range
        )

        mse: float = utility.calc_skit_mse(output, ground_truth)
        ssim: float = utility.calc_skit_ssim(output, ground_truth, rgb_range=self.args.rgb_range)
        return mse, ssim

    def train(self) -> None:
        self.loss_step()
        self.trainepoch_ckp_loss_logstart()
        self.model_train_control()

        timer_data: Any
        timer_model: Any
        timer_data, timer_model = utility.timer(), utility.timer()

        for batch, (image, ground_truth, mask) in enumerate(self.loader_train):
            batch: int
            image: torch.Tensor
            ground_truth: torch.Tensor
            mask: torch.Tensor

            # - - - - - - - - - - - data_process - - - - - - - - - -
            image, ground_truth, mask = self.prepare(image, ground_truth, mask)
            image, ground_truth, mask = self.down_sample(image, ground_truth, mask)
            mask = mask[0]

            # - - - - - - - - - - - start time - - - - - - - - - - -
            timer_data.hold()
            timer_model.tic()

            # - - - - - - - - - - -model forward and loss_optimizer backward
            self.model_backward(batch, image, ground_truth, mask)

            timer_model.hold()
            self.train_ckp_logwrite(batch, timer_model, timer_data)
            timer_data.tic()

        self.train_loss_logend()
        self.optimizer_schedule()

    def test(self) -> None:
        # 测试阶段只影响的是模型的前向传播过程 ， 以及随输出结果的处理过程，然后就是对评价指标的测量过程
        # 以及要更改对应日志文件输出
        torch.set_grad_enabled(False)
        self.testepoch_ckp_logstart()
        self.model_eval_control()

        timer_test: Any = utility.timer()
        test_dataset_num: int = 0
        total_forward_time: float = 0

        for idx_data, d in enumerate(self.loader_test):
            idx_data: int
            d: Any

            test_dataset_num += len(d.dataset)
            single_forward_time: float = 0

            for image, ground_truth, mask, nameext in tqdm(d, ncols=80):
                image: torch.Tensor
                ground_truth: torch.Tensor
                mask: torch.Tensor
                nameext: Any

                start: float = time.time()

                image, ground_truth, mask = self.prepare(image, ground_truth, mask)

                output: Any = self.model_forward(image)
                output = self.output_process(output)

                torch.cuda.synchronize()

                end: float = time.time()
                single_forward_time += end - start

                self.output_quality_test(idx_data, output, ground_truth)

            total_forward_time += single_forward_time
            self.ckp.log[-1, idx_data] /= len(d)

            best: Any = self.ckp.log.max(0)
            self.test_ckp_logwrite(d, idx_data, best)

            self.tensorboard_add_scalar("PSNR/Test", self.ckp.log[-1, idx_data], epoch=self.get_epoch())

        self.ckp.write_log(
            '\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(
                total_forward_time,
                test_dataset_num / total_forward_time
            )
        )
        self.ckp.write_log('Saving...')
        self.test_epoch_save(best)
        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)

    def eval(self) -> None:
        torch.set_grad_enabled(False)
        self.evlaepoch_ckp_logstart()
        self.model_eval_control()

        timer_test: Any = utility.timer()
        test_dataset_num: int = 0
        total_evaluation_time: float = 0

        for idx_data, d in enumerate(self.loader_test):
            idx_data: int
            d: Any

            save_path: str = self.makdir_path(idx_data)
            test_dataset_num += len(d.dataset)
            evaluation_time: float = 0  # single dataset evaluation time

            AVGIQA1: float = 0
            AVGIQA2: float = 0
            count: int = 0
            dataset_sum_iqa1: float = 0
            dataset_sum_iqa2: float = 0

            for image, ground_true, mask, nameext in tqdm(d, ncols=80):
                image: torch.Tensor
                ground_true: torch.Tensor
                mask: torch.Tensor
                nameext: Any

                image, ground_true, mask = self.prepare(image, ground_true, mask)
                image_d: torch.Tensor
                image_d, ground_true, mask = self.down_sample(image, ground_true, mask)

                t_start: float = time.time()

                output: Any = self.model_forward(image_d)
                output = self.output_process(output)

                torch.cuda.synchronize()

                t_end: float = time.time()
                evaluation_time += t_end - t_start

                iqa1: float
                iqa2: float
                iqa1, iqa2 = self.output_quality_eval(idx_data, output, ground_true)

                dataset_sum_iqa1 += iqa1
                dataset_sum_iqa2 += iqa2
                count += 1

                result_array: np.ndarray = tensor2array(output, self.args.rgb_range)
                self.save_png_output(save_path, nameext[0], result_array)

            total_evaluation_time += evaluation_time
            self.ckp.log[-1, idx_data] /= len(d)

            AVGIQA1 = dataset_sum_iqa1 / count
            AVGIQA2 = dataset_sum_iqa2 / count

            self.evla_ckp_logwrite(d, idx_data, AVGIQA1, AVGIQA2)

        self.ckp.write_log(
            '\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(
                total_evaluation_time,
                test_dataset_num / total_evaluation_time
            )
        )
        self.ckp.write_log('Saving...')
        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)

    def train_ckp_logwrite(self, batch: int, timer_model: Any, timer_data: Any) -> None:
        """
        train_loss_log each step will print
        Returns:
        """
        if (batch + 1) % self.args.print_every == 0:
            self.ckp.write_log(
                '[{}/{}]\t{} {} {:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    self.loss2.display_loss(batch),
                    timer_model.release(),
                    timer_data.release()
                )
            )

    def test_ckp_logwrite(self, d: Any, idx_data: int, best: Any) -> None:
        self.ckp.write_log(
            '[{}]\t PSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                d.dataset.test_dataset_name,
                self.ckp.log[-1, idx_data],
                best[0][idx_data],
                best[1][idx_data] + 1
            )
        )

    def evla_ckp_logwrite(self, d: Any, idx_data: int, MSE: float, SSIM: float) -> None:
        best: Any = self.ckp.log.max(0)
        self.ckp.write_log(
            '[{}]  PSNR: {:.4f} MSE-e3:{:.4f} SSIM:{:.4f}(BestPSNR: {:.4f} @epoch {})'.format(
                d.dataset.test_dataset_name,
                self.ckp.log[-1, idx_data],
                MSE * 1000,
                SSIM,
                best[0][idx_data],
                best[1][idx_data] + 1
            )
        )