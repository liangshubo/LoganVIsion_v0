import cv2
import os
import shutil


folder: str = r"F:\Work\EVPevisPlus\Dataset\n20\png\human\class_crop\preset"
save_path: str = r"F:\Work\EVPevisPlus\Dataset\n20\png\human\class_crop\compare"

nameext: list[str] = os.listdir(folder)

for i in range(len(nameext)):
    i: int
    subclass: str = nameext[i]
    sub_folder: str = os.path.join(folder, subclass)

    for cv_index in range(1, 6):
        cv_index: int
        sub_folder_index: str = sub_folder + "\cv" + str(cv_index)
        image_name_ext: list[str] = os.listdir(sub_folder_index)
        extra_name: str = subclass[8:]

        os.makedirs(os.path.join(save_path, "cv" + str(cv_index)), exist_ok=True)

        for a in image_name_ext:
            a: str
            shutil.copy(
                os.path.join(sub_folder_index, a),
                os.path.join(save_path, "cv" + str(cv_index), a[:-4] + extra_name + ".png")
            )

    print(f" {subclass} - {str(cv_index)}")