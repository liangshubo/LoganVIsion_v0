import os
import cv2

import numpy as np


def trans(folder: str, save_path: str) -> None:
    name_ext: list[str] = os.listdir(folder)

    for i in range(len(name_ext)):
        i: int
        image_path: str = os.path.join(folder, name_ext[i])
        name: str
        ext: str
        name, ext = os.path.splitext(name_ext[i])

        image_array: np.ndarray = cv2.imread(image_path, 0)

        np.save(os.path.join(save_path, name), image_array)
        print(f"finish {i}/{len(name_ext)}")


folder: str = r"/ultrasound/LiangShubo/DenoiseCode/Self-developed-SRI/dataset/rawdata/HeChengDataset401/noise2"
save_path: str = r"/ultrasound/LiangShubo/DenoiseCode/Self-developed-SRI/dataset/rawdata/HeChengDataset403/noise2"

if not os.path.exists(save_path):
    os.makedirs(save_path)

trans(folder, save_path)