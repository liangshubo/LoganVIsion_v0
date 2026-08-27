import cv2
import numpy as np

import torch

# from .base_dataset import BaseDataset
from .segmentbenchmark import SegmentBenchmark
import os
import random
from typing import Any


# 250901  脊骨切面识别与分割 这里是输出的上一帧的图像以及上一帧的标签。以及这一帧的图像和这一帧的标签

class SegmentBenchmark_lastframe(SegmentBenchmark):
    def __init__(self, args: Any, test_dataset_name: str | None = None) -> None:
        super(SegmentBenchmark_lastframe, self).__init__(args, test_dataset_name)

    def get_path_from_txt(self) -> None:
        """
        the image and gt filepoath will read from self.dataset_image_pathfile
        and save in self.image_path_list\self.gt_path_list
        """
        self.label_list: list[str] = []
        with open(self.dataset_image_pathfile, 'r') as f:
            lines: list[str] = f.readlines()
            for i in range(0, len(lines), 2):
                self.image_path_list.append(lines[i].split(" ")[0].rstrip())
                self.label_list.append(lines[i].split(" ")[1].rstrip())
                self.gt_path_list.append(lines[i + 1].rstrip())

    # chANGE
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        idx = idx % len(self.image_path_list)
        image_t: str = self.image_path_list[idx]
        gt_t: str = self.gt_path_list[idx]

        if idx == 0:
            image_t_1: str = image_t
            gt_t_1: str = gt_t
        else:
            image_t_1 = self.image_path_list[idx - 1]
            gt_t_1 = self.gt_path_list[idx - 1]

        tensor_image_t: torch.Tensor
        tensor_gt_t: torch.Tensor
        tensor_image_t_1: torch.Tensor
        tensor_gt_t_1: torch.Tensor
        nameext: str

        tensor_image_t, tensor_gt_t, tensor_image_t_1, tensor_gt_t_1, nameext = self.load_file(
            image_t,
            gt_t,
            image_t_1,
            gt_t_1
        )
        return tensor_image_t, tensor_gt_t, tensor_image_t_1, tensor_gt_t_1, nameext

    # CHANGE
    # change
    def read_file(
            self,
            image_t: str,
            gt_t: str,
            image_t_1: str,
            gt_t_1: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        '''
        this define the image is one channel , if you want set rgb channel the imread(path) neednot (path,0)
        '''
        image_t_array: np.ndarray = cv2.imread(image_t, 0)
        gt_t_array: np.ndarray = np.load(gt_t)
        image_t_1_array: np.ndarray = cv2.imread(image_t_1, 0)
        gt_t_1_array: np.ndarray = np.load(gt_t_1)

        return image_t_array, gt_t_array, image_t_1_array, gt_t_1_array

    # LOAD
    def load_file(
            self,
            image_t: str,
            gt_t: str,
            image_t_1: str,
            gt_t_1: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        path: str
        nameext: str
        path, nameext = os.path.split(image_t)

        image_t_array: np.ndarray
        gt_t_array: np.ndarray
        image_t_1_array: np.ndarray
        gt_t_1_array: np.ndarray
        image_t_array, gt_t_array, image_t_1_array, gt_t_1_array = self.read_file(
            image_t,
            gt_t,
            image_t_1,
            gt_t_1
        )

        # 返回一个numpy数组，0-255 uint8 类型

        image_t_array = np.ascontiguousarray(image_t_array)
        gt_t_array = np.ascontiguousarray(gt_t_array)

        image_t_1_array = np.ascontiguousarray(image_t_1_array)
        gt_t_1_array = np.ascontiguousarray(gt_t_1_array)

        image_t_tensor: torch.Tensor = self.np2tensor(image_t_array)
        gt_t_tensor: torch.Tensor = torch.from_numpy(gt_t_array).long()

        image_t_1_tensor: torch.Tensor = self.np2tensor(image_t_1_array)
        gt_t_1_tensor: torch.Tensor = torch.from_numpy(gt_t_1_array).long()

        return image_t_tensor, gt_t_tensor, image_t_1_tensor, gt_t_1_tensor, nameext


if __name__ == '__main__':
    from src.option import args

    args.dataset_path = "/home/ubuntu4090/4T_disk/liangshubo/MSKAI/PreExp/dataset"
    dataset: SegmentBenchmark = SegmentBenchmark(args, test_dataset_name="n6000_shoulder_segment")

    image: torch.Tensor
    label: torch.Tensor
    nameext: str
    image, label, nameext = dataset.__getitem__(104)

    print(" Dataset Raw Image shape : [", image.shape, "] Max : ", image.max())
    print(" Dataset Raw Label(onehot) shape :  [", label.shape, "] Max :", label.max())

    def one_hot_to_single(label: torch.Tensor) -> torch.Tensor:
        c: int
        h: int
        w: int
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