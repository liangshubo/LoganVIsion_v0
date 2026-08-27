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


class Cv2DenoiseDataset(BaseDataset):
    def __init__(self, args: Any, train_dataset_name: str | None = None) -> None:
        super(Cv2DenoiseDataset, self).__init__(args, train_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            train_dataset_name,
            train_dataset_name + ".txt"
        )
        self.get_path_from_txt()
        self.resize_traindata: int | None = args.resize_traindata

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

        h, w = img.shape
        h1, h2, w1, w2 = 174, 766, 449, 1169

        if h2 > h:
            h2 = h
        if w2 > w:
            w2 = w

        img = img[h1:h2, w1:w2]
        return img

    def read_file(self, image: str, gt: str) -> tuple[np.ndarray, np.ndarray]:
        '''
        this define the image is one channel , if you want set rgb channel the imread(path) neednot (path,0)
        '''
        image_array: np.ndarray = cv2.imread(image, 0)
        gt_array: np.ndarray = cv2.imread(gt, 0)
        return image_array, gt_array

    def resize_image(self, *args: np.ndarray) -> list[np.ndarray]:
        def _resize(s: np.ndarray) -> np.ndarray:
            return cv2.resize(s, (self.resize_traindata, self.resize_traindata))

        ret: list[np.ndarray] = [_resize(a) for a in args]
        return ret

    def padding(self, image: np.ndarray, label: np.ndarray) -> list[np.ndarray]:
        ih: int
        iw: int
        ih, iw = image.shape[:2]

        hp: int = self.patch_size
        wp: int = self.patch_size

        def _padding(s: np.ndarray) -> np.ndarray:
            return cv2.copyMakeBorder(
                s,
                max(0, int(hp - ih)),
                max(0, int(hp - ih)),
                max(0, int(wp - iw)),
                max(0, int(wp - iw)),
                cv2.BORDER_CONSTANT,
                (0, 0, 0)
            )

        if ih < hp or iw < wp:
            ret: list[np.ndarray] = [_padding(image), _padding(label)]
        else:
            ret = [image, label]

        return ret

    def load_file(self, image: str, gt: str) -> tuple[torch.Tensor, torch.Tensor]:
        # print(image,gt,end='')
        image_array: np.ndarray
        gt_array: np.ndarray
        image_array, gt_array = self.read_file(image, gt)

        # print(image.shape,gt.shape)
        # 返回一个numpy数组，0-255 uint8 类型
        if self.crop_traindata:
            image_array, gt_array = self.crop_image(image_array), self.crop_image(gt_array)

        if self.patch_size is not None:
            image_array, gt_array = self.padding(image_array, gt_array)
            image_array, gt_array = self.get_patch(image_array, gt_array)
            if self.argument_scale != 1:
                image_array, gt_array = self.augment_patch(image_array, gt_array)

        if self.resize_traindata is not None:
            image_array, gt_array = self.resize_image(image_array, gt_array)
            if self.argument_scale != 1:
                image_array, gt_array = self.augment_patch(image_array, gt_array)

        # print(image.shape,gt.shape)
        image_tensor: torch.Tensor = self.np2tensor(image_array)
        gt_tensor: torch.Tensor = self.np2tensor(gt_array)
        return image_tensor, gt_tensor

    # def np2tensor(self,img):
    #     img = np.ascontiguousarray(img)
    #     img = img.astype(float)
    #     tensor = torch.from_numpy(img)
    #     tensor = tensor.mul_(self.rgb_range/255).unsqueeze(0) # 若rgb_range = 1 则会乘上1/255 归一化到0-1 ，若是255则会乘上1，则不会归一化到255 范围
    #     return tensor