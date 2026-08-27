from pickletools import uint8

import cv2
import numpy as np
import imageio
import torch
import torch.utils.data as data
import math

# import SimpleITK as sitk
from abc import abstractmethod

from data.base_dataset import BaseDataset
import os
import random
from typing import Any


class Cv2NPYSegmentBenchmark(BaseDataset):
    def __init__(self, args: Any, test_dataset_name: str | None = None) -> None:
        super(Cv2NPYSegmentBenchmark, self).__init__(args, test_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            'benchmark',
            test_dataset_name,
            test_dataset_name + ".txt"
        )
        self.get_path_from_txt()
        self.resize_traindata: int | None = args.resize_traindata

        self.num_class: int = args.num_class
        self.test_dataset_name: str | None = test_dataset_name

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

    def __len__(self) -> int:
        return len(self.image_path_list)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        idx = idx % len(self.image_path_list)
        image: str = self.image_path_list[idx]
        gt: str = self.gt_path_list[idx]

        tensor_image: torch.Tensor
        tensor_gt: torch.Tensor
        nameext: str
        tensor_image, tensor_gt, nameext = self.load_file(image, gt)
        return tensor_image, tensor_gt, nameext

    def read_file(self, image: str, gt: str) -> tuple[np.ndarray, np.ndarray]:
        '''
        this define the image is one channel , if you want set rgb channel the imread(path) neednot (path,0)
        '''
        image_array: np.ndarray = cv2.imread(image, 0)
        gt_array: np.ndarray = np.load(gt)
        return image_array, gt_array

    def resize_image(self, image: np.ndarray, mode: str | None = None) -> np.ndarray:
        def _resize(s: np.ndarray) -> np.ndarray:
            if mode == "near":
                return cv2.resize(
                    s,
                    (self.resize_traindata, self.resize_traindata),
                    interpolation=cv2.INTER_NEAREST
                )
            return cv2.resize(s, (self.resize_traindata, self.resize_traindata))

        ret: np.ndarray = _resize(image)
        return ret

    def augment_patch(
            self,
            image: np.ndarray,
            gt: np.ndarray,
            hflip: bool = True,
            rot: bool = True
    ) -> np.ndarray:

        # if the patch_size = None the augment will be error because the image has filp and image 2 no flip the batch will be wrong
        hflip: bool = hflip and random.random() < 0.5
        vflip: bool = rot and random.random() < 0.5
        rot90: bool = rot and random.random() < 0.5

        if self.light_change == 1 and random.random() < 0.5:
            light_gain: list[int] = [-55, -45, -20, -10, 10, 20, 45, 55]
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
                imgf: np.ndarray = img.astype(float)  # numpy  20   np.float -> float
                imgf_gain: np.ndarray = imgf + light

                imgf_gain_high: np.ndarray = (imgf_gain > 254)

                imgf_gain[imgf_gain_high] = 255
                img = imgf_gain.astype(int)  # numpy  20   np.int -> int
            return img

        return _augment(image)

    def single_channel_to_onehot(self, label: np.ndarray) -> torch.Tensor:
        """
           将单通道类别标签转换为多通道one-hot编码
           参数:
               label_img: 单通道标签图像，像素值1-10代表不同类别
               num_classes: 类别总数（默认10）
           返回:
               onehot: one-hot编码的多通道矩阵(num_classes,H,W)，dtype=uint8
           """
        # 验证输入图像是否为单通道
        if len(label.shape) != 2:
            raise ValueError("输入图像必须是单通道")

        # 获取图像尺寸
        h: int
        w: int
        h, w = label.shape

        # 初始化one-hot矩阵（全0）
        onehot: np.ndarray = np.zeros((self.num_class, h, w,), dtype=np.uint8)

        # 为每个类别创建通道
        for class_id in range(1, self.num_class + 1):  # 类别从1开始
            # 创建当前类别的掩码
            mask: np.ndarray = (label == class_id)
            # 在对应通道上标记
            onehot[class_id - 1, :, :] = mask.astype(np.uint8)  # 通道索引从0开始

        onehot = np.ascontiguousarray(onehot)
        onehot_tensor: torch.Tensor = torch.from_numpy(onehot).float()
        return onehot_tensor

    def load_file(self, image: str, gt: str) -> tuple[torch.Tensor, torch.Tensor, str]:
        path: str
        nameext: str
        path, nameext = os.path.split(image)

        image_array: np.ndarray
        gt_array: np.ndarray
        image_array, gt_array = self.read_file(image, gt)

        # 返回一个numpy数组，0-255 uint8 类型
        if self.crop_traindata:
            image_array, gt_array = self.crop_image(image_array), self.crop_image(gt_array)

        if self.resize_traindata is not None:
            image_array = self.resize_image(image_array)
            gt_array = self.resize_image(gt_array, "near")

        image_tensor: torch.Tensor = self.np2tensor(image_array)
        gt_tensor: torch.Tensor = torch.from_numpy(gt_array).long()
        # gt_tensor = self.single_channel_to_onehot(gt)

        return image_tensor, gt_tensor, nameext


if __name__ == '__main__':
    from src.option import args

    args.dataset_path = "/home/ubuntu4090/4T_disk/liangshubo/MSKAI/PreExp/dataset"
    dataset: Any = Cv2NPYSegmentBenchmark(args, test_dataset_name="n6000_shoulder_segment")
    image: torch.Tensor
    label: torch.Tensor
    nameext: str
    image, label, nameext = dataset.__getitem__(104)

    print(" Dataset Raw Image shape : [", image.shape, "] Max : ", image.max())
    print(" Dataset Raw Label(onehot) shape :  [", label.shape, "] Max :", label.max())

    def one_hot_to_single(label: torch.Tensor) -> torch.Tensor:

        c, h, w = label.shape

        single_label: torch.Tensor = torch.zeros([h, w])

        for i in range(1, c + 1):
            single_label += label[i - 1, :, :] * i

        return single_label

    labels: torch.Tensor = one_hot_to_single(label)
    print(" SingleLabel shape : [", labels.shape, " Max : ", labels.max())

    def visualize_segmentation(
            original_img: np.ndarray,
            label_img: np.ndarray,
            alpha: float = 0.5
    ) -> np.ndarray:
        """
        将语义分割结果与原始图像叠加显示

        参数:
            original_img: 原始图像（可以是灰度或彩色）
            label_img: 标签图像（单通道，像素值1-10代表不同类别）
            alpha: 标签透明度（0-1）

        返回:
            合成后的图像
        """
        # 确保原始图像是3通道
        if len(original_img.shape) == 2:
            original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)

        # 定义类别颜色映射（BGR格式）
        color_map: dict[int, list[int]] = {
            1: [0, 0, 255],  # 红色
            2: [0, 255, 0],  # 绿色
            3: [255, 0, 0],  # 蓝色
            4: [0, 255, 255],  # 黄色
            5: [255, 255, 0],  # 青色
            6: [255, 0, 255],  # 品红
            7: [0, 0, 125],  # 深红
            8: [128, 128, 128],  # 灰色（示例，未指定）
            9: [255, 165, 0],  # 橙色（示例，未指定）
            10: [75, 0, 130]  # 靛蓝（示例，未指定）
        }

        # 创建彩色标签图像
        h: int
        w: int
        h, w = label_img.shape
        colored_label: np.ndarray = np.zeros((h, w, 3), dtype=np.uint8)

        # 根据类别填充颜色
        for class_id, color in color_map.items():
            mask: np.ndarray = (label_img == class_id)
            colored_label[mask] = color

        # 叠加图像（带透明度）
        overlay: np.ndarray = cv2.addWeighted(original_img, 1 - alpha, colored_label, alpha, 0)

        return overlay

    image_array: np.ndarray = np.array(image.squeeze(0) * 255, dtype=np.uint8)
    label_array: np.ndarray = np.array(labels, dtype=np.uint8)

    print(" Np-array image shape :  [", image_array.shape, " ] type :", image_array.dtype)
    print(" Np-array label shape :  [", label_array.shape, " ] type :", label_array.dtype)

    overlay: np.ndarray = visualize_segmentation(image_array, label_array, alpha=0.3)
    cv2.imshow("show", overlay)
    cv2.waitKey()