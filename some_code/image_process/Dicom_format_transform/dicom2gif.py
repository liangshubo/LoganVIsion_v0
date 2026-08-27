"""
Data:2024/2/21
Name:liangshubo
Object:

"""
import cv2
import SimpleITK as sitk
import os
import glob
from PIL import Image
import imageio

import numpy as np


def resize_and_save(path: str, save_path: str) -> None:
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    name_list: list[str] = os.listdir(path)

    for imgname in name_list:
        imgname: str
        img: str = os.path.join(path, imgname)

        dicom: sitk.Image = sitk.ReadImage(img)
        image: np.ndarray = sitk.GetArrayFromImage(dicom).squeeze()[:, :, 0]
        image = image[180:756, 424:1192]   # (180,756,424,1192)

        # image.tofile(os.path.join(save_path,imgname+".raw"))
        cv2.imwrite(
            os.path.join(save_path, imgname + ".png"),
            image,
            [cv2.IMWRITE_PNG_COMPRESSION, 0]
        )
        print(" finish imwrite ")


def dicomloop2png(path: str, save_path: str) -> None:
    filepath: str
    name: str
    filepath, name = os.path.split(path)

    print(name)

    dicom: sitk.Image = sitk.ReadImage(path)
    # print(dicom.shape)

    image: np.ndarray = sitk.GetArrayFromImage(dicom)  # .squeeze()[:, :, 0]
    # print(image.shape)

    for i in range(image.shape[0]):
        i: int
        single_image: np.ndarray = image[i, :, :, 0]
        # print(single_image.shape)
        # image = image[180:756, 424:1192]
        # print(image.shape)

        cv2.imwrite(
            os.path.join(save_path, name + "_" + str(i) + ".png"),
            single_image,
            [cv2.IMWRITE_PNG_COMPRESSION, 0]
        )


def dicomloop2gif(path: str, save_path: str) -> None:
    filepath: str
    name: str
    filepath, name = os.path.split(path)

    print(name)

    dicom: sitk.Image = sitk.ReadImage(path)
    # print(dicom.shape)

    image: np.ndarray = sitk.GetArrayFromImage(dicom)  # .squeeze()[:, :, 0]
    # print(image.shape)

    image_list: list[np.ndarray] = []

    for i in range(image.shape[0]):
        i: int
        single_image: np.ndarray = image[i, :, :, 0]
        # print(single_image.shape)
        # image = image[180:756, 424:1192]
        # print(image.shape)

        image_list.append(single_image)
        # cv2.imwrite(os.path.join(save_path, name + "_"+str(i)+".png"), single_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])

    gif_path: str = os.path.join(save_path, name + ".gif")
    imageio.mimsave(gif_path, image_list, duration=0.08)


def mutil_process(folder: str, save_path: str) -> None:
    image_list: list[str] = os.listdir(folder)
    print(folder)

    for i in range(len(image_list)):
        i: int
        image_path: str = os.path.join(folder, image_list[i])
        save_path2: str = os.path.join(save_path, image_list[i])

        if not os.path.exists(save_path2):
            os.makedirs(save_path2)

        print(image_path, "imagepath")

        # dicomloop2png(image_path,save_path2)
        dicomloop2gif(image_path, save_path2)

        print("finish process ")


if __name__ == '__main__':

    path: str = r"F:\AutoDenoise\Lumen\LumenEnhance\20240221\20240221\dicom\221A00"
    save: str = r"F:\AutoDenoise\Lumen\LumenEnhance\20240221\20240221\gif\221A00"

    if not os.path.exists(save):
        os.makedirs(save)

    mutil_process(path, save)