import os
import torch
import time
import datetime
from abc import abstractmethod
from multiprocessing import Process
from multiprocessing import Queue
import numpy as np
import imageio
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Any


def training_dataset_alias(dataset_names: list[str]) -> str:
    """Return the compact dataset label used only in experiment directory names.

    A single dataset keeps its full name.  For a mixed training set, each
    underscore-separated name is represented by the first character of up to
    five components.  Names without underscores use their first five
    characters.  Any repeated base alias is suffixed with the final two
    characters of its original dataset name.
    """
    if not dataset_names:
        raise ValueError("data_train 不能为空。")
    if len(dataset_names) == 1:
        return dataset_names[0]

    base_aliases: list[str] = []
    for name in dataset_names:
        if "_" in name:
            components = [component for component in name.split("_") if component]
            alias = "".join(component[0] for component in components[:5])
        else:
            alias = name[:5]
        base_aliases.append(alias)

    alias_counts: dict[str, int] = {}
    for alias in base_aliases:
        alias_counts[alias] = alias_counts.get(alias, 0) + 1

    aliases = [
        alias if alias_counts[alias] == 1 else alias + name[-2:]
        for name, alias in zip(dataset_names, base_aliases)
    ]

    return "+".join(aliases)


class Basecheckpoint():
    def __init__(self, args: Any) -> None:
        self.args: Any = args
        self.ok: bool = True
        self.log: torch.Tensor = torch.Tensor()
        now: str = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M')
        self.get_save_dir(args, now)

        if args.reset:
            print('\033[1;31m[ =======> Will reset the respath! <======= ]\033[0m ')
            os.system('rm -rf ' + self.dir)
            args.load = ''

        self.make_ckpdir(args)

        open_type: str = 'a' if os.path.exists(self.get_path('log.txt')) else 'w'
        self.log_file: Any = open(self.get_path('log.txt'), open_type)

        with open(self.get_path('config.txt'), open_type) as f:
            f.write(now + '\n\n')
            for arg in vars(args):
                f.write('{}: {}\n'.format(arg, getattr(args, arg)))
            f.write('\n')

        self.n_processes: int = 8

    def get_save_dir(self, args: Any, now: str) -> None:
        data_label = training_dataset_alias(args.data_train)
        if args.resume == -2:
            if args.ressave_path != '':
                save_dir: str = "[" + args.ressave_path + "]-[" + data_label + "]" + "-[" + now + "]"
                self.dir: str = os.path.join(args.project_path, 'experiment', save_dir)
            else:
                save_dir: str = "[" + args.model + "]-[" + data_label + "]" + "-[" + now + "]"
                self.dir: str = os.path.join(args.project_path, 'experiment', save_dir)

        elif args.resume == -1:
            if not args.test_only:
                if args.resload_path != '':
                    self.dir: str = os.path.join(args.project_path, 'experiment', args.resload_path)

                    if os.path.exists(self.dir):
                        self.log = torch.load(self.get_path('train-test-log.pt'))
                        print(
                            "\033[1;32m[ =======> CheckPoint Result Will Continue Save in {:} <======= ]\033[0m".format(
                                self.dir))
                        print('\033[1;32m[ =======> Continue from epoch {}... <======= ]\033[0m '.format(len(self.log)))
                    else:
                        args.load = ''
                        print('\033[1;32m[ =======> Resload_path is wrong No file <======= ]\033[0m ')
                else:
                    args.load = ''
                    print('\033[1;32m[ =======> Resload_path is wrong No file <======= ]\033[0m ')
            else:
                self.dir: str = os.path.join(args.project_path, 'experiment', args.resload_path, 'Evluation')

        elif args.resume == 0 or args.resume == -3:
            if args.test_only:
                self.dir: str = os.path.join('..', 'experiment', args.pre_train, 'Evluation')
            else:
                if args.ressave_path != '':
                    save_dir: str = "[" + args.ressave_path + "]-[" + data_label + "]-[" + now + "]"
                else:
                    save_dir: str = "[" + args.model + "]-[" + data_label + "]-[" + now + "]"
                self.dir: str = os.path.join('..', 'experiment', save_dir)

        else:
            if args.test_only:
                self.dir: str = os.path.join('..', 'experiment', args.pre_train, 'Evluation')

    def make_ckpdir(self, args: Any) -> None:
        os.makedirs(self.dir, exist_ok=True)

        if not args.test_only:
            os.makedirs(self.get_path('model'), exist_ok=True)

        if args.test_only:
            for d in args.data_test:
                os.makedirs(self.get_path('results-{}'.format(d)), exist_ok=True)

    def get_path(self, *subdir: str) -> str:
        return os.path.join(self.dir, *subdir)

    @abstractmethod
    def save(self) -> None:
        raise NotImplementedError

    def add_log(self, log: torch.Tensor) -> None:
        self.log = torch.cat([self.log, log])

    def write_log(self, log: str, refresh: bool = False) -> None:
        print(log)
        self.log_file.write(log + '\n')

        if refresh:
            self.log_file.close()
            self.log_file = open(self.get_path('log.txt'), 'a')

    def done(self) -> None:
        self.log_file.close()

    def plot_metric(self, epoch: int) -> None:
        axis: np.ndarray = np.linspace(1, epoch, epoch)

        for idx_data, d in enumerate(self.args.data_test):
            label: str = 'PSNR on {}'.format(d)
            fig: Any = plt.figure()
            plt.title(label)

            plt.plot(
                axis,
                self.log[:, idx_data].numpy(),
                label='Test PSNR'
            )

            plt.legend()
            plt.xlabel('Epochs')
            plt.ylabel('Test PSNR')
            plt.grid(True)
            plt.savefig(self.get_path('test_{}.png'.format(d)))
            plt.close(fig)

    def begin_background(self) -> None:
        self.queue: Any = Queue()

        def bg_target(queue: Any) -> None:
            while True:
                if not queue.empty():
                    filename, tensor = queue.get()
                    if filename is None:
                        break
                    imageio.imwrite(filename, tensor.numpy())

        self.process: list[Process] = [
            Process(target=bg_target, args=(self.queue,))
            for _ in range(self.n_processes)
        ]

        for p in self.process:
            p.start()

    def end_background(self) -> None:
        for _ in range(self.n_processes):
            self.queue.put((None, None))

        while not self.queue.empty():
            time.sleep(1)

        for p in self.process:
            p.join()
