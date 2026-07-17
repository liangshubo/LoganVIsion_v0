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


class NPYDenoiseDataset(BaseDataset):
    def __init__(self, args: Any, train_dataset_name: str | None = None) -> None:
        super(NPYDenoiseDataset, self).__init__(args, train_dataset_name)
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
        image_array: np.ndarray = np.load(image)
        gt_array: np.ndarray = np.load(gt)
        return image_array, gt_array

    def resize_image(self, *args: np.ndarray) -> list[np.ndarray]:
        def _resize(s: np.ndarray) -> np.ndarray:
            return cv2.resize(s, (self.resize_traindata, self.resize_traindata))

        ret: list[np.ndarray] = [_resize(a) for a in args]
        return ret

    def augment_patch(
            self,
            image: np.ndarray,
            mask: np.ndarray,
            hflip: bool = True,
            rot: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:

        # if the patch_size = None the augment will be error because the image has filp and image 2 no flip the batch will be wrong
        hflip: bool = hflip and random.random() < 0.5
        vflip: bool = rot and random.random() < 0.5
        rot90: bool = rot and random.random() < 0.5

        if self.light_change == 1 and random.random() < 0.5:
            light_gain: list[int] = [45, 65, 85]
            light: int = random.choice(light_gain)
        else:
            light = 0

        def _augment(img: np.ndarray) -> np.ndarray:
            if hflip:
                img = img[:, ::-1]
            if vflip:
                img = img[::-1, :]
            if rot90:
                img = img.transpose(1, 0)
            if light != 0:
                imgf: np.ndarray = img.astype(float)
                imgf_gain: np.ndarray = imgf + light

                imgf_gain_high: np.ndarray = (imgf_gain > 254)

                imgf_gain[imgf_gain_high] = 255
                img = imgf_gain.astype(int)
            return img

        return _augment(image), _augment(mask)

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