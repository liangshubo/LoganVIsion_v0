import cv2
import os
import numpy as np


def cat_image(path: str, save_path: str, name: str | None = None) -> None:
    class_name: list[str] = ["cv1", "cv2", "cv3", "cv4", "cv5"]

    for i in range(len(class_name)):
        i: int
        dengname: str = class_name[i]

        clearview_path: str = os.path.join(path, name + "_" + dengname + ".BMP")
        sri_path: str = os.path.join(path, name + "_" + dengname + "_sri21.BMP")

        clearview_array: np.ndarray = cv2.imread(clearview_path)
        sri_array: np.ndarray = cv2.imread(sri_path)

        cat_image: np.ndarray = np.concatenate([clearview_array, sri_array], axis=1)

        save_array_path: str = os.path.join(save_path, name + "_" + dengname + ".png")
        cv2.imwrite(save_array_path, cat_image)

        print("finish cat ", name, " - ", dengname)


if __name__ == '__main__':
    path: str = r"G:\Work\project_sri_21_evluation\evpevis_13"
    save_path: str = r"G:\Work\project_sri_21_evluation\cat\evpevis_13"
    name: str = r"image_evpelvis"

    os.makedirs(save_path, exist_ok=True)
    cat_image(path, save_path, name)