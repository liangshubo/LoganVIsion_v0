import os
from decimal import Decimal
from typing import Any

import cv2
import torch
from tqdm import tqdm
from .utility import utility
import torch.nn.functional as F

import time
from abc import abstractmethod


# mutil model and loss ,so the model and loss will define name by the number
class BaseTrainer():
    def __init__(
            self,
            args: Any,
            loader: Any,
            model_list: list[Any],
            loss_list: list[Any],
            ckp: Any
    ) -> None:
        self.args: Any = args
        self.epoch: int = args.epochs
        self.ckp: Any = ckp
        self.loader_train: Any = loader.loader_train
        self.loader_test: Any = loader.loader_test
        self.error_last: float = 1e8
        self.down_scale: int = args.down_scale

        '''
        self.get_model()
        self.get_loss()
        self.get_optimizer()
        self.load_optimizer()
        '''

    @abstractmethod
    def get_model(self) -> None:
        """
        one model :self.model = model_list[0]
        two model :self.model1 = model_list[0]
                   self.model2 = model_list[1]
        """
        raise NotImplementedError

    @abstractmethod
    def get_loss(self) -> None:
        """
        one loss :self.loss1 = loss_list[0]
        two loss :self.loss1 = loss_list[0]
                  self.loss2 = loss_list[1]
        """
        raise NotImplementedError

    @abstractmethod
    def get_optimizer(self) -> None:
        """
        one optimizer  :ckpoint.make_optimizer(args, self.model)
        two optimizer  :ckpoint.make_optimizer(args, self.model)

        """
        raise NotImplementedError

    @abstractmethod
    def load_optimizer(self) -> None:
        """
        one optimizer  :ckpoint.make_optimizer(args, self.model)
        two optimizer  :ckpoint.make_optimizer(args, self.model)
        if self.args.resload_path != '':
            print("\033[1;32m[ =======> Optimizer Will load The Save Param   <====== ] \033[0m")
            self.optimizer.load(ckp.dir, epoch=len(ckp.log))
        """
        raise NotImplementedError

    @abstractmethod
    def optimizer_schedule(self) -> None:
        """
            self.optimizerg.schedule()
            self.optimizerd.schedule()
        """
        raise NotImplementedError

    @abstractmethod
    def cala_loss(self) -> Any:
        raise NotImplementedError

    @abstractmethod
    def output_process(self, output: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def model_forward(self, image: torch.Tensor) -> Any:
        raise NotImplementedError

    @abstractmethod
    def model_backward(self, image: torch.Tensor, ground_truth: torch.Tensor) -> Any:
        '''
        self.optimizer.zero_grad()
        output = self.model_forward(image)
        loss = self.cala(output)
        loss.backward()

        if self.args.gclip > 0:
                utils.clip_grad_value_(self.model.parameters(),self.args.gclip)
        self.optimizer.step()
        '''
        raise NotImplementedError

    @abstractmethod
    def output_quality_test(self) -> Any:
        '''
        self.ckp.log[-1, idx_data] += ckpoint.calc_skit_psnr(output,ground_truth,rgb_range=self.args.rgb_range)
        '''
        raise NotImplementedError

    def output_quality_eval(self) -> Any:
        '''
        self.ckp.log[-1, idx_data] += ckpoint.calc_skit_psnr(output,ground_truth,rgb_range=self.args.rgb_range)
        '''
        raise NotImplementedError

    def train(self) -> None:
        self.loss_step()
        epoch: int = self.get_epoch()
        lr: float = self.get_lr()

        self.ckp.write_log('[Epoch {}/{}]\tLearning rate: {:.2e}'.format(epoch, self.epoch, Decimal(lr)))
        self.loss_start_log()
        self.model_train_control()

        timer_data: Any = utility.timer()
        timer_model: Any = utility.timer()

        for batch, (image, ground_truth) in enumerate(self.loader_train):
            batch: int
            image: torch.Tensor
            ground_truth: torch.Tensor

            # - - - - - - - - - - - data_process - - - - - - - - - -
            image, ground_truth = self.prepare(image, ground_truth)
            image, ground_truth = self.down_sample(image, ground_truth)

            # - - - - - - - - - - - start time - - - - - - - - - - -
            timer_data.hold()
            timer_model.tic()

            self.model_backward(image)

            timer_model.hold()
            self.train_ckp_logwrite()
            timer_data.tic()

        self.train_loss_logend()
        self.optimizer_schedule()

    def test(self) -> None:
        torch.set_grad_enabled(False)

        epoch: int = self.get_epoch() - 1
        self.test_ckp_logstrat(epoch)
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

                self.model_forward(image)
                self.output_process()
                torch.cuda.synchronize()

                end: float = time.time()
                single_forward_time += end - start

                self.output_quality_test()

            total_forward_time += single_forward_time
            self.ckp.log[-1, idx_data] /= len(d)

            best: Any = self.ckp.log.max(0)
            self.test_ckp_logwrite()

        self.ckp.write_log(
            '\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(
                total_forward_time,
                test_dataset_num / total_forward_time
            )
        )
        self.ckp.write_log('Saving...')

        if not self.args.test_only:
            self.ckp.save(self, epoch, is_best=(best[1][0,] + 1 == epoch))

        self.test_end_log(timer_test.toc())
        torch.set_grad_enabled(True)

    def eval(self) -> None:
        torch.set_grad_enabled(False)

        epoch: int = self.get_epoch() - 1
        self.evla_ckp_log(epoch)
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

            for image, ground_true, nameext in tqdm(d, ncols=80):
                image: torch.Tensor
                ground_true: torch.Tensor
                nameext: Any

                image, ground_true = self.prepare(image, ground_true)
                image_d, ground_true = self.down_sample(image, ground_true)

                t_start: float = time.time()

                self.model_forward()
                self.output_process()
                torch.cuda.synchronize()

                t_end: float = time.time()
                evaluation_time += t_end - t_start

                self.output_quality_eval()

                self.save_png_output()

            total_evaluation_time += evaluation_time
            self.ckp.log[-1, idx_data] /= len(d)
            self.evla_ckp_logwrite()

        self.ckp.write_log(
            '\033[1;35m[ =======> Forward: {:.2f}s, FPS: {:.1f} <======= ] '.format(
                total_evaluation_time,
                test_dataset_num / total_evaluation_time
            )
        )
        self.ckp.write_log('Saving...')

        self.test_ckp_logend(timer_test.toc())
        torch.set_grad_enabled(True)

    @abstractmethod
    def loss_step(self) -> None:
        '''
        self.loss.step()
        '''
        raise NotImplementedError

    @abstractmethod
    def get_epoch(self) -> int:
        '''
        epoch = self.optimizer.get_last_epoch() + 1

        '''
        raise NotImplementedError

    @abstractmethod
    def get_lr(self) -> float:
        '''
        lr = self.optimizer.get_lr()
        '''
        raise NotImplementedError

    @abstractmethod
    def loss_start_log(self) -> None:
        '''
        self.loss.start_log()
        '''
        raise NotImplementedError

    @abstractmethod
    def train_loss_logend(self) -> None:
        '''
        self.loss.end_log(len(self.loader_train))
        self.loss2.end_log(len(self.loader_train))
        # ADD TWO LOSS
        self.error_last = self.loss.log[-1, -1]
        self.error_last = self.loss2.log[-1, -1]
        '''
        raise NotImplementedError

    @abstractmethod
    def model_train_control(self) -> None:
        '''
        self.model.train()
        '''
        raise NotImplementedError

    @abstractmethod
    def model_eval_control(self) -> None:
        '''
        self.model.eval()
        '''
        raise NotImplementedError

    def prepare(self, *args: torch.Tensor) -> list[torch.Tensor]:
        device: torch.device = torch.device('cpu' if self.args.cpu else 'cuda')

        def _prepare(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device, non_blocking=not self.args.cpu)

        return [_prepare(a) for a in args]

    def down_sample(self, *args: torch.Tensor) -> list[torch.Tensor] | tuple[torch.Tensor, ...]:
        '''
        if args.down_scale != 1 the inout will be down sample
        else return raw image and mask
        '''
        if self.down_scale != 1:
            b: int
            c: int
            h: int
            w: int
            b, c, h, w = args[0].shape

            # image = F.interpolate(image, (h // self.down_scale, w // self.down_scale))
            # mask = F.interpolate(mask, (h // self.down_scale, w // self.down_scale))
            args: list[torch.Tensor] = [
                F.interpolate(a, (h // self.down_scale, w // self.down_scale))
                for a in args
            ]

        return args

    @abstractmethod
    def train_ckp_logwrite(self) -> None:
        '''
        if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log(
                    '[{}/{}]\t{}  {} {:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    # ADD TWO LOSS
                    self.loss.display_loss(batch),
                    self.loss2.display_loss(batch),
                    # ADD TWO LOSS
                    timer_model.release(),
                    timer_data.release()))
        '''
        raise NotImplementedError

    @abstractmethod
    def test_ckp_logwrite(self) -> None:
        '''
        self.ckp.write_log(
                '[{}]\t PSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                    d.dataset.test_dataset_name,
                    self.ckp.log[-1, idx_data],
                    best[0][idx_data],
                    best[1][idx_data] + 1
                )
            )
        '''
        raise NotImplementedError

    @abstractmethod
    def evla_ckp_logwrite(self) -> None:
        """
        best = self.ckp.log.max(0)
            self.ckp.write_log(
                '[{}]  PSNR: {:.4f} MSE-e3:{:.4f} SSIM:{:.4f}(BestPSNR: {:.4f} @epoch {})'.format(
                    d.dataset.test_dataset_name,
                    self.ckp.log[-1, idx_data],MSE*1000,SSIM,
                    best[0][idx_data],
                    best[1][idx_data] + 1
                )
            )
        """
        raise NotImplementedError

    def test_ckp_logstart(self, epoch: int) -> None:
        self.ckp.write_log('\033[1;32m[=========================================]\033[0m')
        self.ckp.write_log('\033[1;34mTest on Epoch {:}'.format(epoch))
        self.ckp.add_log(
            torch.zeros(1, len(self.loader_test))
        )

    def evla_ckp_logstart(self, epoch: int) -> None:
        self.ckp.write_log('\033[1;32m[=========================================]\033[0m')
        self.ckp.write_log('\033[1;34mEvluation on Epoch {:}'.format(epoch))
        self.ckp.add_log(
            torch.zeros(1, len(self.loader_test))
        )

    def makdir_path(self, idx_data: int) -> str:
        save_path: str = os.path.join(
            self.ckp.dir,
            'results-{}/Output/'.format(self.args.data_test[idx_data])
        )

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        return save_path

    def save_png_output(self, save_path: str, name: str, result_array: Any) -> None:
        png_save_path: str = os.path.join(save_path, "Png_Output")

        if not os.path.exists(png_save_path):
            os.makedirs(png_save_path)

        if name.find(".png") < 0:
            cv2.imwrite(
                png_save_path + '/' + name + '.png',
                result_array,
                [cv2.IMWRITE_PNG_COMPRESSION, 0]
            )

        if name.find(".png") > 0:
            cv2.imwrite(
                png_save_path + '/' + name,
                result_array,
                [cv2.IMWRITE_PNG_COMPRESSION, 0]
            )

    def test_ckp_logend(self, time: float) -> None:
        self.ckp.write_log(
            'Total: {:.2f}s\n'.format(time), refresh=True
        )
        self.ckp.write_log('\033[1;32m[=========================================]\033[0m')

    @abstractmethod
    def terminate(self) -> None:
        raise NotImplementedError
