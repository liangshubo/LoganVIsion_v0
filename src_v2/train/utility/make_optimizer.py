import os
from typing import Any

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lrs


def make_optimizer(args: Any, target: torch.nn.Module) -> Any:
    '''
        make optimizer and scheduler together
        在指定的优化器类型之后将会得到后将会继续进行附加的其他成员函数 从而增加其他的相关功能
        该成自定义的初始化的形式
    '''
    # optimizer
    trainable: filter = filter(lambda x: x.requires_grad, target.parameters())
    kwargs_optimizer: dict[str, Any] = {'lr': args.lr, 'weight_decay': args.weight_decay}

    optimizer_class: Any
    if args.optimizer == 'SGD':
        optimizer_class = optim.SGD
        kwargs_optimizer['momentum'] = args.momentum
    elif args.optimizer == 'ADAM':
        optimizer_class = optim.Adam
        kwargs_optimizer['betas'] = args.betas
        kwargs_optimizer['eps'] = args.epsilon
    elif args.optimizer == 'RMSprop':
        optimizer_class = optim.RMSprop
        kwargs_optimizer['eps'] = args.epsilon

    # scheduler
    milestones: list[int] = list(map(lambda x: int(x), args.decay.split('-')))
    # kwargs_scheduler = {'milestones': milestones, 'gamma': args.gamma}
    kwargs_scheduler: dict[str, Any] = {'T_max': args.epochs}
    scheduler_class: Any = lrs.CosineAnnealingLR  # 由于这里是MutilStepLR因此要输入多个epoch 才可以

    class CustomOptimizer(optimizer_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super(CustomOptimizer, self).__init__(*args, **kwargs)

        def _register_scheduler(self, scheduler_class: Any, **kwargs: Any) -> None:
            self.scheduler: Any = scheduler_class(self, **kwargs)

        def save(self, save_dir: str) -> None:
            torch.save(self.state_dict(), self.get_dir(save_dir))

        def load(self, load_dir: str, epoch: int = 1) -> None:
            self.load_state_dict(torch.load(self.get_dir(load_dir)))
            if epoch > 1:
                for _ in range(epoch):
                    self.scheduler.step()

        def get_dir(self, dir_path: str) -> str:
            return os.path.join(dir_path, 'optimizer.pt')

        def schedule(self) -> None:
            self.scheduler.step()

        def get_lr(self) -> float:
            return self.scheduler.get_last_lr()[0]

        def get_last_epoch(self) -> int:
            return self.scheduler.last_epoch

    optimizer: Any = CustomOptimizer(trainable, **kwargs_optimizer)
    optimizer._register_scheduler(scheduler_class, **kwargs_scheduler)
    return optimizer


def make_optimizer2(args: Any, target: torch.nn.Module) -> Any:
    '''
        make optimizer and scheduler together
        在指定的优化器类型之后将会得到后将会继续进行附加的其他成员函数 从而增加其他的相关功能
        该成自定义的初始化的形式
    '''
    # optimizer
    trainable: filter = filter(lambda x: x.requires_grad, target.parameters())
    kwargs_optimizer: dict[str, Any] = {'lr': args.lr2, 'weight_decay': args.weight_decay}

    optimizer_class: Any
    if args.optimizer == 'SGD':
        optimizer_class = optim.SGD
        kwargs_optimizer['momentum'] = args.momentum
    elif args.optimizer == 'ADAM':
        optimizer_class = optim.Adam
        kwargs_optimizer['betas'] = args.betas
        kwargs_optimizer['eps'] = args.epsilon
    elif args.optimizer == 'RMSprop':
        optimizer_class = optim.RMSprop
        kwargs_optimizer['eps'] = args.epsilon

    # scheduler
    milestones: list[int] = list(map(lambda x: int(x), args.decay.split('-')))
    kwargs_scheduler: dict[str, Any] = {'milestones': milestones, 'gamma': args.gamma}
    scheduler_class: Any = lrs.MultiStepLR  # 由于这里是MutilStepLR因此要输入多个epoch 才可以

    class CustomOptimizer(optimizer_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super(CustomOptimizer, self).__init__(*args, **kwargs)

        def _register_scheduler(self, scheduler_class: Any, **kwargs: Any) -> None:
            self.scheduler: Any = scheduler_class(self, **kwargs)

        def save(self, save_dir: str) -> None:
            torch.save(self.state_dict(), self.get_dir(save_dir))

        def load(self, load_dir: str, epoch: int = 1) -> None:
            self.load_state_dict(torch.load(self.get_dir(load_dir)))
            if epoch > 1:
                for _ in range(epoch):
                    self.scheduler.step()

        def get_dir(self, dir_path: str) -> str:
            return os.path.join(dir_path, 'optimizer2.pt')

        def schedule(self) -> None:
            self.scheduler.step()

        def get_lr(self) -> float:
            return self.scheduler.get_last_lr()[0]

        def get_last_epoch(self) -> int:
            return self.scheduler.last_epoch

    optimizer: Any = CustomOptimizer(trainable, **kwargs_optimizer)
    optimizer._register_scheduler(scheduler_class, **kwargs_scheduler)
    return optimizer