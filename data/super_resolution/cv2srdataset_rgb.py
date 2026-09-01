import cv2
import numpy as np
import imageio
import torch
import torch.utils.data as data

# import SimpleITK as sitk
from abc import abstractmethod
from data.base_dataset import BaseDataset
# from base_dataset import BaseDataset
import os
import random
from typing import Any


# 用于 超分辨率的 数据集加载  读取函数

# .png：OpenCV
# 使用
# cv2.IMREAD_COLOR，无论原来是灰度还是彩色，都会读取成三通道
# BGR。
# •
# .npy：
# ◦
# 原本是[H, W, 3]：不改变。
# ◦
# 原本是[H, W]
# 或[H, W, 1]：会转为[H, W, 3]


##


class Cv2SRDataset(BaseDataset):
    def __init__(self, args: Any, train_dataset_name: str | None = None) -> None:
        super(Cv2SRDataset, self).__init__(args, train_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            train_dataset_name,
            train_dataset_name + ".txt"
        )
        self.get_path_from_txt()
        self.resize_traindata: int | None = args.resize_traindata
        self.scale: int = args.scale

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

        h, w = img.shape[:2]

        h1, h2, w1, w2 = 174, 766, 449, 1169

        if h2 > h:
            h2 = h
        if w2 > w:
            w2 = w

        img = img[h1:h2, w1:w2]
        return img

    def read_file(self, image: str, gt: str) -> tuple[np.ndarray, np.ndarray]:
        """Read image/NPY pairs as BGR arrays with shape ``[H, W, 3]``."""
        image_array = self._read_bgr_array(image)
        gt_array = self._read_bgr_array(gt)
        return image_array, gt_array

    @staticmethod

    def _read_bgr_array(path: str) -> np.ndarray:


        """Read an image or ``.npy`` file and return a BGR HWC array.

        The paired-patch generator saves NPY arrays in HWC (or HW for gray)
        layout. Gray arrays are expanded to BGR so this RGB dataset keeps one
        consistent representation for crop/augmentation/tensor conversion.
        """
        if os.path.splitext(path)[1].lower() == ".npy":
            array = np.load(path, allow_pickle=False)
        else:
            array = cv2.imread(path, cv2.IMREAD_COLOR)
            if array is None:
                raise FileNotFoundError(f"Unable to read image: {path}")

        if array.ndim == 2:
            array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        elif array.ndim == 3 and array.shape[2] == 1:
            array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        elif array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(
                f"Expected {path} to have shape [H, W], [H, W, 1], or "
                f"[H, W, 3], but got {array.shape}."
            )

        return np.ascontiguousarray(array)

    def np2tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert a BGR HWC image to a normalized CHW tensor."""
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(
                "Expected a 3-channel image with shape [H, W, 3], "
                f"but got {img.shape}"
            )

        img = np.ascontiguousarray(img.transpose(2, 0, 1))
        tensor: torch.Tensor = torch.from_numpy(img).float()
        return tensor.mul(self.rgb_range / 255)

    def resize_image(self, *args: np.ndarray) -> list[np.ndarray]:
        def _resize(s: np.ndarray) -> np.ndarray:
            return cv2.resize(s, (self.resize_traindata, self.resize_traindata))

        ret: list[np.ndarray] = [_resize(a) for a in args]
        return ret

    def padding(self, image: np.ndarray, label: np.ndarray) -> list[np.ndarray]:
        # image: LR低分辨率图像
        # label: HR高分辨率图像

        ih, iw = image.shape[:2]  # LR尺寸
        lh, lw = label.shape[:2]  # HR尺寸

        patch_size: int = self.patch_size
        scale: int = self.scale

        # -------------------------- 计算LR(image)的padding --------------------------
        # LR目标尺寸：不小于patch_size
        target_h_lr: int = max(ih, patch_size)
        target_w_lr: int = max(iw, patch_size)
        pad_h_lr: int = target_h_lr - ih
        pad_w_lr: int = target_w_lr - iw

        # 填充策略1：上下均分、左右均分（推荐，内容居中，训练效果更好）
        pad_top_lr: int = pad_h_lr // 2
        pad_bottom_lr: int = pad_h_lr - pad_top_lr
        pad_left_lr: int = pad_w_lr // 2
        pad_right_lr: int = pad_w_lr - pad_left_lr

        # -------------------------- 计算HR(label)的padding --------------------------
        # HR目标尺寸：始终是LR目标尺寸的scale倍
        target_h_hr: int = target_h_lr * scale
        target_w_hr: int = target_w_lr * scale
        pad_h_hr: int = max(0, target_h_hr - lh)
        pad_w_hr: int = max(0, target_w_hr - lw)

        # HR填充策略与LR保持完全一致，按比例放大填充量，确保内容精确对齐
        pad_top_hr: int = pad_top_lr * scale
        pad_bottom_hr: int = pad_bottom_lr * scale
        pad_left_hr: int = pad_left_lr * scale
        pad_right_hr: int = pad_right_lr * scale

        # -------------------------- 执行padding --------------------------
        if pad_h_lr > 0 or pad_w_lr > 0:
            # 填充LR图像（通常是3通道）
            image_padded: np.ndarray = cv2.copyMakeBorder(
                image,
                pad_top_lr, pad_bottom_lr,
                pad_left_lr, pad_right_lr,
                cv2.BORDER_CONSTANT,
                (0, 0, 0)  # 填充黑色
            )

            # 填充HR图像（单通道label填0，多通道请改为(0, 0, 0)）
            label_padded: np.ndarray = cv2.copyMakeBorder(
                label,
                pad_top_hr, pad_bottom_hr,
                pad_left_hr, pad_right_hr,
                cv2.BORDER_CONSTANT,
                0
            )

            return [image_padded, label_padded]
        else:
            return [image, label]

    #  需要重新写基于patch 的   裁剪    这里 需要考虑label 和 image 的尺寸不一致
    def get_patch(self, img_in: np.ndarray, img_tar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ih: int
        iw: int
        ih, iw = img_in.shape[:2]

        hp: int = self.patch_size
        wp: int = self.patch_size

        ix: int = random.randrange(0, iw - wp + 1)
        iy: int = random.randrange(0, ih - hp + 1)

        tx: int
        ty: int
        tx, ty = self.scale * ix, self.scale * iy

        img_in = img_in[iy:iy + hp, ix:ix + wp]
        img_tar = img_tar[ty:ty + hp * self.scale, tx:tx + wp * self.scale]

        return img_in, img_tar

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

        def _augment(img: np.ndarray) -> np.ndarray:
            if hflip:
                img = img[:, ::-1]
            if vflip:
                img = img[::-1, :]
            if rot90:
                if img.ndim == 3:
                    img = img.transpose(1, 0, 2)
                else:
                    img = img.transpose(1, 0)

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
            image_array, gt_array = self.padding(image_array, gt_array)  # 因为是 一般做超分的patch 192 一般不会小于192 所以不需要做padding
            image_array, gt_array = self.get_patch(image_array, gt_array)
            if self.argument_scale != 1:
                image_array, gt_array = self.augment_patch(image_array, gt_array)

        image_tensor: torch.Tensor = self.np2tensor(image_array)
        gt_tensor: torch.Tensor = self.np2tensor(gt_array)
        return image_tensor, gt_tensor

    # def np2tensor(self,img):
    #     img = np.ascontiguousarray(img)
    #     img = img.astype(float)
    #     tensor = torch.from_numpy(img)
    #     tensor = tensor.mul_(self.rgb_range/255).unsqueeze(0) # 若rgb_range = 1 则会乘上1/255 归一化到0-1 ，若是255则会乘上1，则不会归一化到255 范围
    #     return tensor


if __name__ == '__main__':
    from main.option import args

    args.dataset_path = "/media/liangshubo/data/liangshubo/project/VRSR/dataset"

    args.argument_scale = 4
    args.scale = 4
    args.patch_size = 128

    MAX_DISPLAY_HEIGHT: int = 800  # 窗口最大高度（自动缩放适配）

    dataset: Cv2SRDataset = Cv2SRDataset(args, train_dataset_name="LIDC_VR_Data")

    image: torch.Tensor
    label: torch.Tensor
    image, label = dataset.__getitem__(285)

    print(" Dataset Raw Image shape : [", image.shape, "] Max : ", image.max(), "ImageName",
          dataset.image_path_list[15])
    print(" Dataset Raw Label(onehot) shape :  [", label.shape, "] Max :", label.max())
    print(image.shape, label.shape)

    print(image.max(), label.max())

    def tensor_to_bgr(tensor: torch.Tensor) -> np.ndarray:
        # Tensor is [3, H, W] in the same BGR order used by OpenCV.
        array: np.ndarray = tensor.detach().cpu().numpy()
        array = np.transpose(array, (1, 2, 0))
        array = np.clip(array * (255 / args.rgb_range), 0, 255)
        return array.astype(np.uint8)

    lr_np: np.ndarray = tensor_to_bgr(image)
    hr_np: np.ndarray = tensor_to_bgr(label)

    cv2.imshow("lr_np", lr_np)
    cv2.imshow("hr_np", hr_np)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
