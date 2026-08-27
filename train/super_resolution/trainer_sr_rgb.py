import os
import time
from typing import Any

from ..utility import utility
# import utility.utility as utility
import torch.nn.utils as utils
from tqdm import tqdm
import numpy as np
from ..evaluation_utils import *
from skimage.metrics import structural_similarity

from ..utility.make_optimizer import *
from ..base_trainer_1model_1loss import Trainer_1model_1loss
from torch.utils.tensorboard import SummaryWriter

# 放在最顶部
import warnings

warnings.filterwarnings("ignore")

# 下面再写你的正常代码
import torch


class Trainer(Trainer_1model_1loss):
    def __init__(
            self,
            args: Any,
            loader: Any,
            model_list: list[Any],
            loss_list: list[Any],
            ckp: Any
    ) -> None:
        super(Trainer, self).__init__(args, loader, model_list, loss_list, ckp)
        self.summarywrite()

    # tensorboard init
    def summarywrite(self) -> None:

        _: str
        name: str
        _, name = self.ckp.dir.split("/experiment/")

        current_file_dir: str = os.path.dirname(os.path.abspath(__file__))
        project_root: str = os.path.abspath(os.path.join(current_file_dir, "../../.."))
        summary_save_path: str = os.path.join(project_root, "tensorboard")
        write_path: str = os.path.join(summary_save_path, name)

        os.makedirs(write_path, exist_ok=True)

        self.writer: SummaryWriter = SummaryWriter(write_path)

    # tensorboard add
    def tensorboard_add_scalar(
            self,
            name: str,
            iqa: torch.Tensor | np.ndarray | float,
            batch: int
    ) -> None:
        epoch: int = self.get_epoch()

        if isinstance(iqa, (torch.Tensor, np.ndarray)):
            iqa = iqa.item()

        self.writer.add_scalar(
            name,
            scalar_value=iqa,
            global_step=batch + len(self.loader_train) * epoch
        )

    def cala_loss(self, output: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:

        # print(output.max())
        loss: torch.Tensor = self.loss(output, mask)
        return loss

    def output_process(self, output: torch.Tensor) -> torch.Tensor:
        return output

    def model_forward(self, image: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.model(image)
        return output

    def model_backward(self, batch: int, image: torch.Tensor, ground_truth: torch.Tensor) -> None:
        self.optimizer_zero_grad()

        output: torch.Tensor = self.model_forward(image)
        output = self.output_process(output)

        loss: torch.Tensor = self.cala_loss(output, ground_truth)
        loss.backward()

        self.tensorboard_add_scalar("loss/train", loss, batch)
        self.writer.flush()

        if self.args.gclip > 0:
            utils.clip_grad_value_(self.model.parameters(), self.args.gclip)

        self.optimizer_step()

    def train(self) -> None:
        self.loss_step()
        self.trainepoch_ckp_loss_logstart()
        self.model_train_control()

        timer_data: Any
        timer_model: Any
        timer_data, timer_model = utility.timer(), utility.timer()

        for batch, (image, ground_truth) in enumerate(self.loader_train):
            batch: int
            image: torch.Tensor
            ground_truth: torch.Tensor

            # print(image.shape,ground_truth.shape)
            # - - - - - - - - - - - data_process - - - - - - - - - -
            image, ground_truth = self.prepare(image, ground_truth)
            image, ground_truth = self.down_sample(image, ground_truth)

            # - - - - - - - - - - - start time - - - - - - - - - - -
            timer_data.hold()
            timer_model.tic()

            # - - - - - - - - - - -model forward and loss_optimizer backward
            self.model_backward(batch, image, ground_truth)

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

            for image, ground_truth, nameext in tqdm(d, ncols=80):
                image: torch.Tensor
                ground_truth: torch.Tensor
                nameext: Any

                start: float = time.time()

                image, ground_truth = self.prepare(image, ground_truth)

                output: torch.Tensor = self.model_forward(image)
                output = self.output_process(output)

                if not self.args.cpu:
                    torch.cuda.synchronize()

                end: float = time.time()
                single_forward_time += end - start

                self.output_quality_test(idx_data, output, ground_truth)

            total_forward_time += single_forward_time
            self.ckp.log[-1, idx_data] /= len(d)

            best: Any = self.ckp.log.max(0)
            self.test_ckp_logwrite(d, idx_data, best)

            # tensorboard
            self.tensorboard_add_scalar(
                "PSNR/Test_{}".format(idx_data),
                self.ckp.log[-1, idx_data],
                self.get_epoch()
            )
            self.writer.flush()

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

            for image, ground_true, nameext in tqdm(d, ncols=80):
                image: torch.Tensor
                ground_true: torch.Tensor
                nameext: Any

                image, ground_true = self.prepare(image, ground_true)

                # image_d ,ground_true = self.down_sample(image,ground_true)
                t_start: float = time.time()

                output: torch.Tensor = self.model_forward(image)
                output = self.output_process(output)

                if not self.args.cpu:
                    torch.cuda.synchronize()

                t_end: float = time.time()
                evaluation_time += t_end - t_start

                iqa1: float
                iqa2: float
                iqa1, iqa2 = self.output_quality_eval(idx_data, output, ground_true)

                dataset_sum_iqa1 += iqa1
                dataset_sum_iqa2 += iqa2
                count += 1

                result_array: np.ndarray = self.tensor_to_bgr_array(
                    output,
                    self.args.rgb_range
                )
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

    def output_quality_test(
            self,
            idx_data: int,
            output: torch.Tensor,
            ground_truth: torch.Tensor
    ) -> None:
        self.ckp.log[-1, idx_data] += self.calc_bgr_psnr(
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
        self.ckp.log[-1, idx_data] += self.calc_bgr_psnr(
            output,
            ground_truth,
            rgb_range=self.args.rgb_range
        )

        mse: float = utility.calc_skit_mse(output, ground_truth)
        ssim: float = self.calc_bgr_ssim(
            output,
            ground_truth,
            rgb_range=self.args.rgb_range
        )

        return mse, ssim

    @staticmethod
    def _to_bgr_numpy(tensor: torch.Tensor) -> np.ndarray:
        """Convert a BGR NCHW tensor to an NHWC NumPy array."""
        array: np.ndarray = tensor.detach().cpu().float().numpy()

        if array.ndim == 3:
            array = array[np.newaxis, ...]

        if array.ndim != 4 or array.shape[1] != 3:
            raise ValueError(
                "BGR tensor must have shape [N, 3, H, W], "
                f"but got {tuple(array.shape)}"
            )

        return np.transpose(array, (0, 2, 3, 1))

    @classmethod
    def calc_bgr_psnr(
            cls,
            output: torch.Tensor,
            ground_truth: torch.Tensor,
            rgb_range: float
    ) -> float:
        """Calculate mean PSNR per BGR image in an NCHW batch."""
        if output.shape != ground_truth.shape:
            raise ValueError(
                "Output and ground-truth shapes must match for PSNR: "
                f"{tuple(output.shape)} != {tuple(ground_truth.shape)}"
            )
        if output.ndim != 4 or output.shape[1] != 3:
            raise ValueError(
                "BGR tensors must have shape [N, 3, H, W], "
                f"but got {tuple(output.shape)}"
            )

        mse = (output.detach().float() - ground_truth.detach().float()).pow(2)
        mse = mse.flatten(start_dim=1).mean(dim=1)
        psnr = 10 * torch.log10(torch.as_tensor(rgb_range ** 2, device=mse.device) / mse)
        return float(psnr.mean().item())

    @classmethod
    def calc_bgr_ssim(
            cls,
            output: torch.Tensor,
            ground_truth: torch.Tensor,
            rgb_range: float
    ) -> float:
        """Calculate the mean SSIM over BGR images in an NCHW batch."""
        output_array: np.ndarray = cls._to_bgr_numpy(output)
        ground_truth_array: np.ndarray = cls._to_bgr_numpy(ground_truth)

        if output_array.shape != ground_truth_array.shape:
            raise ValueError(
                "Output and ground-truth shapes must match for SSIM: "
                f"{output_array.shape} != {ground_truth_array.shape}"
            )

        scores: list[float] = []
        for output_image, ground_truth_image in zip(
                output_array,
                ground_truth_array
        ):
            scores.append(float(structural_similarity(
                output_image,
                ground_truth_image,
                channel_axis=-1,
                data_range=rgb_range
            )))

        return float(np.mean(scores))

    @classmethod
    def tensor_to_bgr_array(
            cls,
            tensor: torch.Tensor,
            rgb_range: float
    ) -> np.ndarray:
        """Convert the first BGR image in an NCHW tensor to uint8 BGR."""
        array: np.ndarray = cls._to_bgr_numpy(tensor)[0]
        return np.clip(array * (255 / rgb_range), 0, 255).astype(np.uint8)

    def train_ckp_logwrite(self, batch: int, timer_model: Any, timer_data: Any) -> None:
        '''
        类内隐保存当前损失数值
        Args:
            batch:
            timer_model:
            timer_data:
        Returns:
        '''
        if (batch + 1) % self.args.print_every == 0:
            self.ckp.write_log(
                '[{}/{}]\t{} {:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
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
