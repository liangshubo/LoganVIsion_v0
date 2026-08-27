import os

import cv2

import shutil


def move_some_file(path: str, save_path: str) -> None:
    name_ext: list[str] = os.listdir(path)

    for i in range(len(name_ext)):
        i: int
        file_path: str = os.path.join(path, name_ext[i])
        savefile_path: str = os.path.join(save_path, name_ext[i])
        shutil.move(file_path, savefile_path)
        print(f"finish copy file {name_ext[i]}")


if __name__ == "__main__":
    # 将文件夹内的所有的图像都转移到外层
    # ---/train/S0-S1-S2-S3/Patient1-
    path: str = r"/home/ubuntu4090/4T_disk/liangshubo/MSKAI/PreExp/dataset/rawdata/segment/png/test/image"

    # 输入的是S切面文件外的路径 ，对于分隔来说，可以输入的是train/image 和 train/label 文件夹 以及测试的test/image 和 test/label 文件夹

    folder_list: list[str] = os.listdir(path)

    for i in range(len(folder_list)):
        i: int
        foldername: str = folder_list[i]
        Sfolder_path: str = os.path.join(path, foldername)
        namefolder: list[str] = os.listdir(Sfolder_path)

        for j in namefolder:
            j: str
            raw_path: str = os.path.join(Sfolder_path, j)
            move_some_file(raw_path, Sfolder_path)

        # move_some_file(path,save_path)