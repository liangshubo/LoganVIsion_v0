import cv2
import numpy as np
import imageio
import torch
import torch.utils.data as data

# import SimpleITK as sitk
from abc import abstractmethod
from .base_dataset import BaseDataset
import os
import random
from typing import Any


class Controldata(BaseDataset):
    def __init__(self, args: Any, train_dataset_name: str | None = None) -> None:
        super(Controldata, self).__init__(args, train_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            train_dataset_name,
            train_dataset_name + ".txt"
        )

        self.cv1_path_list: list[str] = []
        self.cv3_path_list: list[str] = []
        self.cv5_path_list: list[str] = []
        self.get_path_from_txt()

    def get_path_from_txt(self) -> None:
        """
        the image and gt filepoath will read from self.dataset_image_pathfile
        and save in self.image_path_list\self.gt_path_list
        """
        # self.mask_path_list=[]
        with open(self.dataset_image_pathfile, 'r') as f:
            lines: list[str] = f.readlines()
            # print(len(lines))
            for i in range(0, len(lines), 4):
                self.image_path_list.append(lines[i].rstrip())
                # print(f"image{i}")
                self.cv1_path_list.append(lines[i + 1].rstrip())
                # print(f"gt{i+1}")
                self.cv3_path_list.append(lines[i + 2].rstrip())
                # print(f"mask{i+2}")
                self.cv5_path_list.append(lines[i + 3].rstrip())

    def crop_image(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape

        h1, h2, w1, w2 = 180, 756, 424, 1192

        if h2 > h:
            h2 = h
        if w2 > w:
            w2 = w

        img = img[h1:h2, w1:w2]
        return img

    def read_file(
            self,
            image: str,
            cv1: str,
            cv3: str,
            cv5: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        '''
        this define the image is one channel , if you want set rgb channel the imread(path) neednot (path,0)
        '''
        image_array: np.ndarray = cv2.imread(image, 0)
        cv1_array: np.ndarray = cv2.imread(cv1, 0)
        cv3_array: np.ndarray = cv2.imread(cv3, 0)
        cv5_array: np.ndarray = cv2.imread(cv5, 0)

        return image_array, cv1_array, cv3_array, cv5_array

    def augment_patch(
            self,
            image: np.ndarray,
            cv1: np.ndarray,
            cv3: np.ndarray,
            cv5: np.ndarray,
            hflip: bool = True,
            rot: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        # if the patch_size = None the augment will be error because the image has filp and image 2 no flip the batch will be wrong
        hflip: bool = hflip and random.random() < 0.5
        vflip: bool = rot and random.random() < 0.5
        rot90: bool = rot and random.random() < 0.5

        def _augment(img: np.ndarray) -> np.ndarray:
            if hflip:
                img = img[:, ::-1]
            if vflip:
                img = img[::-1, :]
            if rot90:
                img = img.transpose(1, 0)
            return img

        return _augment(image), _augment(cv1), _augment(cv3), _augment(cv5)

    def load_file(
            self,
            image: str,
            cv1: str,
            cv3: str,
            cv5: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image_array: np.ndarray
        cv1_array: np.ndarray
        cv3_array: np.ndarray
        cv5_array: np.ndarray
        image_array, cv1_array, cv3_array, cv5_array = self.read_file(image, cv1, cv3, cv5)

        # 返回一个numpy数组，0-255 uint8 类型
        if self.crop_traindata:
            image_array, cv1_array, cv3_array, cv5_array = (
                self.crop_image(image_array),
                self.crop_image(cv1_array),
                self.crop_image(cv3_array),
                self.crop_image(cv5_array)
            )

        if self.patch_size is not None:
            image_array, cv1_array, cv3_array, cv5_array = self.get_patch(
                image_array,
                cv1_array,
                cv3_array,
                cv5_array
            )

        if self.argument_scale != 1:
            image_array, cv1_array, cv3_array, cv5_array = self.augment_patch(
                image_array,
                cv1_array,
                cv3_array,
                cv5_array
            )

        image_tensor: torch.Tensor = self.np2tensor(image_array)
        cv1_tensor: torch.Tensor = self.np2tensor(cv1_array)
        cv3_tensor: torch.Tensor = self.np2tensor(cv3_array)
        cv5_tensor: torch.Tensor = self.np2tensor(cv5_array)

        return image_tensor, cv1_tensor, cv3_tensor, cv5_tensor

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = idx % len(self.image_path_list)
        # print(idx)
        # print(f"len image_path_list{len(self.image_path_list)} , len mask_path_list{len(self.mask_path_list)}")
        image: str = self.image_path_list[idx]
        cv1: str = self.cv1_path_list[idx]
        cv3: str = self.cv3_path_list[idx]
        cv5: str = self.cv5_path_list[idx]

        tensor_image: torch.Tensor
        tensor_cv1: torch.Tensor
        tensor_cv3: torch.Tensor
        tensor_cv5: torch.Tensor
        tensor_image, tensor_cv1, tensor_cv3, tensor_cv5 = self.load_file(image, cv1, cv3, cv5)

        return tensor_image, tensor_cv1, tensor_cv3, tensor_cv5