import cv2
import numpy as np
import imageio
import torch
import torch.utils.data as data

import SimpleITK as sitk
from abc import abstractmethod

import os
import random
from typing import Any

from .base_dataset import BaseDataset


class DnBenchmark(BaseDataset):
    def __init__(self, args: Any, test_dataset_name: str = None) -> None:
        super(DnBenchmark, self).__init__(args, test_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            'benchmark',
            test_dataset_name,
            test_dataset_name + ".txt"
        )
        self.test_dataset_name: str = test_dataset_name

        # print(self.dataset_image_pathfile,"self.dataset_image_pathfile")
        self.get_path_from_txt()

    def get_path_from_txt(self) -> None:
        with open(self.dataset_image_pathfile, 'r') as f:
            lines: list[str] = f.readlines()
            for i in range(0, len(lines), 2):
                self.image_path_list.append(lines[i].rstrip())
                self.gt_path_list.append(lines[i + 1].rstrip())

    def __len__(self) -> int:
        return len(self.image_path_list)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        idx = idx % len(self.image_path_list)
        image: str = self.image_path_list[idx]
        gt: str = self.gt_path_list[idx]

        tensor_image: torch.Tensor
        tensor_gt: torch.Tensor
        namext: str
        tensor_image, tensor_gt, namext = self.load_file(image, gt)
        return tensor_image, tensor_gt, namext

    def crop_image(self, img: np.ndarray) -> np.ndarray:
        if self.test_dataset_name.find('N20ABDO') >= 0 or self.test_dataset_name.find('N20RENA') >= 0 or self.test_dataset_name.find("urban") >= 0:
            # 指定数据集来选择不同的裁剪范围与尺寸
            h1, h2, w1, w2 = 180, 756, 424, 1192
            h, w = img.shape

            if h2 > h:
                h2 = h
            if w2 > w:
                w2 = w

            img = img[h1:h2, w1:w2]
        else:
            img = img
        return img

    def read_file(self, image: str, gt: str) -> tuple[np.ndarray, np.ndarray]:
        if self.test_dataset_name.find('N20ABDO') >= 0 or self.test_dataset_name.find('N20RENA') >= 0:
            dicom_file: sitk.Image = sitk.ReadImage(image)
            image_array: np.ndarray = sitk.GetArrayFromImage(dicom_file).squeeze()[:, :, 0]

            dicom_file = sitk.ReadImage(gt)
            gt_array: np.ndarray = sitk.GetArrayFromImage(dicom_file).squeeze()[:, :, 0]

        elif self.test_dataset_name.find("npy") >= 0:
            image_array = np.load(image)
            gt_array = np.load(gt)

        else:
            image_array = cv2.imread(image, 0)
            gt_array = cv2.imread(gt, 0)

        # print("iamge ",image.shape)
        return image_array, gt_array

    def load_file(self, image: str, gt: str) -> tuple[torch.Tensor, torch.Tensor, str]:
        path: str
        nameext: str
        path, nameext = os.path.split(image)

        image_array: np.ndarray
        gt_array: np.ndarray
        image_array, gt_array = self.read_file(image, gt)

        # 返回一个numpy数组，0-255 uint8 类型
        if self.crop_testdata:
            image_array, gt_array = self.crop_image(image_array), self.crop_image(gt_array)

        # print("iamge ", self.crop_testdata ,image.shape)
        tensor_image: torch.Tensor = self.np2tensor(image_array)
        tensor_gt: torch.Tensor = self.np2tensor(gt_array)

        return tensor_image, tensor_gt, nameext