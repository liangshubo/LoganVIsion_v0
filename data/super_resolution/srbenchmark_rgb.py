import os
import random
from typing import Any

import cv2
import numpy as np
import torch

from data.base_dataset import BaseDataset


class SRBenchmark(BaseDataset):
    """BGR benchmark dataset for super-resolution evaluation."""

    def __init__(self, args: Any, test_dataset_name: str | None = None) -> None:
        super(SRBenchmark, self).__init__(args, test_dataset_name)
        self.dataset_image_pathfile: str = os.path.join(
            args.dataset_path,
            "benchmark",
            test_dataset_name,
            test_dataset_name + ".txt"
        )
        self.get_path_from_txt()
        self.resize_traindata: int | None = args.resize_traindata
        self.scale: int = args.scale
        self.test_dataset_name: str | None = test_dataset_name

    def get_path_from_txt(self) -> None:
        with open(self.dataset_image_pathfile, "r") as f:
            lines: list[str] = f.readlines()
            for i in range(0, len(lines), 2):
                self.image_path_list.append(lines[i].rstrip())
                self.gt_path_list.append(lines[i + 1].rstrip())

    def crop_image(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        h1, h2, w1, w2 = 174, min(766, h), 449, min(1169, w)
        return img[h1:h2, w1:w2]

    def __len__(self) -> int:
        return len(self.image_path_list)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        idx = idx % len(self.image_path_list)
        image = self.image_path_list[idx]
        gt = self.gt_path_list[idx]
        tensor_image, tensor_gt, nameext = self.load_file(image, gt)
        return tensor_image, tensor_gt, nameext

    def read_file(self, image: str, gt: str) -> tuple[np.ndarray, np.ndarray]:
        """Read images as BGR arrays with shape [H, W, 3]."""
        image_array: np.ndarray | None = cv2.imread(image, cv2.IMREAD_COLOR)
        gt_array: np.ndarray | None = cv2.imread(gt, cv2.IMREAD_COLOR)

        if image_array is None:
            raise FileNotFoundError(f"Unable to read input image: {image}")
        if gt_array is None:
            raise FileNotFoundError(f"Unable to read ground-truth image: {gt}")

        # Keep OpenCV's native BGR order throughout the dataset.
        return image_array, gt_array

    def np2tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert a BGR HWC image to a normalized CHW tensor."""
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(
                "Expected a 3-channel image with shape [H, W, 3], "
                f"but got {img.shape}"
            )

        img_chw = np.ascontiguousarray(img.transpose(2, 0, 1))
        tensor = torch.from_numpy(img_chw).float()
        return tensor.mul(self.rgb_range / 255)

    def resize_image(self, image: np.ndarray, mode: str | None = None) -> np.ndarray:
        interpolation = cv2.INTER_NEAREST if mode == "near" else cv2.INTER_LINEAR
        return cv2.resize(
            image,
            (self.resize_traindata, self.resize_traindata),
            interpolation=interpolation
        )

    def get_patch(
            self,
            img_in: np.ndarray,
            img_tar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ih, iw = img_in.shape[:2]
        hp = self.patch_size
        wp = self.patch_size
        ix = random.randrange(0, iw - wp + 1)
        iy = random.randrange(0, ih - hp + 1)
        tx, ty = self.scale * ix, self.scale * iy

        return (
            img_in[iy:iy + hp, ix:ix + wp],
            img_tar[ty:ty + hp * self.scale, tx:tx + wp * self.scale]
        )

    def augment_patch(
            self,
            image: np.ndarray,
            gt: np.ndarray,
            hflip: bool = True,
            rot: bool = True
    ) -> np.ndarray:
        hflip = hflip and random.random() < 0.5
        vflip = rot and random.random() < 0.5
        rot90 = rot and random.random() < 0.5

        if self.light_change == 1 and random.random() < 0.5:
            light = random.choice([-55, -45, -20, -10, 10, 20, 45, 55])
        else:
            light = 0

        def _augment(img: np.ndarray) -> np.ndarray:
            if hflip:
                img = img[:, ::-1]
            if vflip:
                img = img[::-1, :]
            if rot90:
                img = img.transpose(1, 0, 2)
            if light != 0:
                img = np.clip(img.astype(np.float32) + light, 0, 255).astype(np.uint8)
            return img

        return _augment(image)

    def load_file(
            self,
            image: str,
            gt: str
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        _, nameext = os.path.split(image)
        image_array, gt_array = self.read_file(image, gt)

        if self.crop_traindata:
            image_array = self.crop_image(image_array)
            gt_array = self.crop_image(gt_array)

        if self.resize_traindata is not None:
            image_array = self.resize_image(image_array)
            gt_array = self.resize_image(gt_array, "near")

        image_tensor = self.np2tensor(image_array)
        gt_tensor = self.np2tensor(gt_array)
        return image_tensor, gt_tensor, nameext
