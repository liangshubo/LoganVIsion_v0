import cv2
import numpy as np
import imageio
import torch
import torch.utils.data as data

import SimpleITK as sitk
from abc import abstractmethod
from .base_dataset import BaseDataset
import os
import random
from typing import Any


class SitkDenoiseDataset(BaseDataset):
    def __init__(self, args: Any, train_dataset_name: str | None = None) -> None:
        super(SitkDenoiseDataset, self).__init__(args, train_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            train_dataset_name,
            train_dataset_name + ".txt"
        )
        self.get_path_from_txt()

    def get_path_from_txt(self) -> None:
        """
        the image and gt filepoath will read from self.dataset_image_pathfile
        and save in self.image_path_list\self.gt_path_list
        """
        with open(self.dataset_image_pathfile, 'r') as f:
            lines: list[str] = f.readlines()
            for i in range(0, len(lines), 2):
                self.image_path_list.append(lines[i].rstrip())
                self.gt_path_list.append(lines[i + 1].rstrip())

    def crop_image(self, img: np.ndarray) -> np.ndarray:
        h1: int
        h2: int
        w1: int
        w2: int
        h1, h2, w1, w2 = 174, 766, 449, 1169

        img = img[h1:h2, w1:w2]
        return img

    def read_file(self, image: str, gt: str) -> tuple[np.ndarray, np.ndarray]:
        dicom_file: sitk.Image = sitk.ReadImage(image)
        image_array: np.ndarray = sitk.GetArrayFromImage(dicom_file).squeeze()[:, :, 0]

        dicom_file = sitk.ReadImage(gt)
        gt_array: np.ndarray = sitk.GetArrayFromImage(dicom_file).squeeze()[:, :, 0]

        return image_array, gt_array

    def load_file(self, image: str, gt: str) -> tuple[torch.Tensor, torch.Tensor]:
        image_array: np.ndarray
        gt_array: np.ndarray
        image_array, gt_array = self.read_file(image, gt)

        # 返回一个numpy数组，0-255 uint8 类型
        if self.crop_traindata:
            image_array, gt_array = self.crop_image(image_array), self.crop_image(gt_array)

        if self.patch_size is not None:
            image_array, gt_array = self.get_patch(image_array, gt_array)

        if self.argument_scale != 1:
            image_array, gt_array = self.augment_patch(image_array, gt_array)

        image_tensor: torch.Tensor = self.np2tensor(image_array)
        gt_tensor: torch.Tensor = self.np2tensor(gt_array)

        return image_tensor, gt_tensor