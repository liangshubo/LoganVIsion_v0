# -*- coding: UTF-8 -*-

import json
import os
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any, Iterator, Optional, Type

import torch
from torch.utils.data import ConcatDataset
from torch.utils.data import dataloader


class MyConcatDataset(ConcatDataset):
    def __init__(self, datasets: list[Any]) -> None:
        super().__init__(datasets)
        self.train: list[Any] = datasets


# ======
# 1\ 在现有的datalis增加 只需要 运行create_dataset ，在各个文件不用有任何改变
# 2\ 在改变了输如输出形式之后 ，需要更改对应数据集读取函数 下 ， 然后 增加   line 67 cv2srdataset_list = dataset_dict["cv2srdataset_list"]
# 3\ 获取列表 、然后 在
#   register_dataset(
#      TRAIN_DATASET_REGISTRY,     # 空的  字典
#      sitkdenoisedataset_list,   # 数据集组合列表
#      "data.denoise.sitkdenoisedataset",#  # 要加载 的文件
#      "SitkDenoiseDataset",   #  数据集的类
#    )

# ============================================================
# 数据集模块信息
# ============================================================

@dataclass(frozen=True)  # dataclass and not mody
class DatasetSpec:
    """
    module_path:
        Python 模块完整路径，例如：
        data.super_resolution.cv2srdataset

    class_name:
        模块内部类名，例如：
        Cv2SRDataset
    """
    module_path: str
    class_name: str


# ============================================================
# 读取 dataset.json
# ============================================================

data_folder_path: str = os.path.dirname(os.path.abspath(__file__))
dataset_json_path: str = os.path.join(data_folder_path, "dataset.json")

with open(dataset_json_path, "r", encoding="utf-8") as dataset_json:
    dataset_dict: dict[str, list[str]] = json.load(dataset_json)


cv2denoisedataset_list = dataset_dict["cv2denoisedataset_list"]
threeinputdenoisedataset_list = dataset_dict["threeinputdenoisedataset_list"]
croltroldataset_list = dataset_dict["croltroldataset_list"]
sitkdenoisedataset_list = dataset_dict["sitkdenoisedataset_list"]
npydenoisedataset_list = dataset_dict["npydenoisedataset_list"]
cv2classdataset_list = dataset_dict["cv2classdataset_list"]
cv2segmentdataset_list = dataset_dict["cv2segmentdataset_list"]
cv2segmentdataset_edge_list = dataset_dict["cv2segmentdataset_edge_list"]
cv2segment_cop_class_dataset_list = dataset_dict[ "cv2segment_cop_class_dataset_list"]
cv2segmentdataset_lastframe_list = dataset_dict["cv2segmentdataset_lastframe_list"]
cv2segmentdataset_multitask_list = dataset_dict[ "cv2segmentdataset_multitask_list"]
cv2segmentdataset_multitask_multiframe_list = dataset_dict["cv2segmentdataset_multitask_multiframe_list"]
cv2npysegmentdataset_list = dataset_dict["cv2npysegmentdataset_list"]
cv2srdataset_list = dataset_dict["cv2srdataset_list"]
cv2srdataset_rgb_list = dataset_dict["cv2srdataset_rgb_list"]


# ============================================================
# 注册表构建函数
# ============================================================

def register_dataset(
    registry: dict[str, DatasetSpec],
    dataset_names: list[str],# one list
    module_path: str,
    class_name: str,
) -> None:
    """
    将 dataset.json 中的一组数据集名称注册到指定模块和类。

    例如：
        EliteData
        VitalData
    set a datasetname   to {  modulpath and class name    } dictionary     都可以指向：
        data.super_resolution.cv2srdataset.Cv2SRDataset
    """

    spec = DatasetSpec(
        module_path=module_path,
        class_name=class_name,
    )

    for dataset_name in dataset_names:
        if dataset_name in registry:
            old_spec = registry[dataset_name]

            raise ValueError(
                f"数据集重复注册：{dataset_name}\n"
                f"原注册：{old_spec.module_path}.{old_spec.class_name}\n"
                f"新注册：{module_path}.{class_name}"
            )

        registry[dataset_name] = spec


# ============================================================
# 训练数据集注册表
# ============================================================

TRAIN_DATASET_REGISTRY: dict[str, DatasetSpec] = {}


# ----------------------------
# 去噪数据集
# ----------------------------

register_dataset(
    TRAIN_DATASET_REGISTRY,
    sitkdenoisedataset_list,
    "data.denoise.sitkdenoisedataset",
    "SitkDenoiseDataset",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2denoisedataset_list,
    "data.denoise.cv2denoisedataset",
    "Cv2DenoiseDataset",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    threeinputdenoisedataset_list,
    "data.denoise.threeinputdataset",
    "ThreeinputDataset",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    croltroldataset_list,
    "data.denoise.controldata",
    "Controldata",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    npydenoisedataset_list,
    "data.denoise.npydenoisedataset",
    "NPYDenoiseDataset",
)


# ----------------------------
# 分类数据集
# ----------------------------

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2classdataset_list,
    "data.classtion.cv2classdataset",
    "Cv2ClassDataset",
)


# ----------------------------
# 语义分割数据集
# ----------------------------

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2segmentdataset_list,
    "data.semantic_segment.cv2segmentdataset",
    "Cv2SegmentDataset",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2npysegmentdataset_list,
    "data.semantic_segment.cv2npysegmentdataset",
    "Cv2NPYSegmentDataset",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2segment_cop_class_dataset_list,
    "data.semantic_segment.cv2segmentdataset_cop_class",
    "Cv2SegmentDataset_Cop_Class",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2segmentdataset_lastframe_list,
    "data.semantic_segment.cv2segmentdataset_lastframe",
    "Cv2SegmentDataset_lastframe",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2segmentdataset_multitask_list,
    "data.semantic_segment.cv2segmentdataset_multitask",
    "Cv2SegmentDataset_multitask",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2segmentdataset_multitask_multiframe_list,
    "data.semantic_segment.cv2segmentdataset_multitask_multiframe",
    "Cv2SegmentDataset_multitask_multiframe",
)


# 你原来的代码虽然读取了 cv2segmentdataset_edge_list，
# 但是没有真正处理它。
#
# 如果你的文件和类名如下：
#
# data/semantic_segment/cv2segmentdataset_edge.py
# class Cv2SegmentDataset_edge
#
# 就保留下面这段；如果实际名称不同，需要对应修改。

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2segmentdataset_edge_list,
    "data.semantic_segment.cv2segmentdataset_edge",
    "Cv2SegmentDataset_edge",
)


# ----------------------------
# 超分辨率数据集
# ----------------------------

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2srdataset_list,
    "data.super_resolution.cv2srdataset",
    "Cv2SRDataset",
)

register_dataset(
    TRAIN_DATASET_REGISTRY,
    cv2srdataset_rgb_list,
    "data.super_resolution.cv2srdataset_rgb",
    "Cv2SRDataset",
)


# ============================================================
# 测试数据集注册表
# ============================================================

TEST_DATASET_REGISTRY: dict[str, DatasetSpec] = {}


register_dataset(
    TEST_DATASET_REGISTRY,
    cv2classdataset_list,
    "data.classtion.classbenchmark",
    "ClassBenchmark",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2segmentdataset_list,
    "data.semantic_segment.segmentbenchmark",
    "SegmentBenchmark",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2npysegmentdataset_list,
    "data.semantic_segment.cv2npysegmentbenchmark",
    "Cv2NPYSegmentBenchmark",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2segment_cop_class_dataset_list,
    "data.semantic_segment.segmentbenchmark_cop_class",
    "SegmentBenchmark_Cop_Class",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2segmentdataset_lastframe_list,
    "data.semantic_segment.segmentbenchmark_lastframe",
    "SegmentBenchmark_lastframe",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2segmentdataset_multitask_list,
    "data.semantic_segment.segmentbenchmark_multitask",
    "SegmentBenchmark_multitask",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2segmentdataset_multitask_multiframe_list,
    "data.semantic_segment.segmentbenchmark_multitask_multiframe",
    "SegmentBenchmark_multitask_multiframe",
)

register_dataset(
    TEST_DATASET_REGISTRY,
    cv2srdataset_list,
    "data.super_resolution.srbenchmark",
    "SRBenchmark",
)


# 默认去噪测试集
DEFAULT_DENOISE_TEST_SPEC = DatasetSpec(
    module_path="data.denoise.benchmark",
    class_name="DnBenchmark",
)

# 三输入测试集
THREE_INPUT_TEST_SPEC = DatasetSpec(
    module_path="data.denoise.threeinputbenchmark",
    class_name="ThreeinputBenchmark",
)


register_dataset(
    TEST_DATASET_REGISTRY,
    cv2srdataset_rgb_list,
    "data.super_resolution.srbenchmark_rgb",
    "SRBenchmark",
)
# ============================================================
# 动态导入工具函数
# ============================================================

def load_class(spec: DatasetSpec) -> Type[Any]:
    """
    根据模块路径和类名动态加载类。
    """

    try:
        module: ModuleType = import_module(spec.module_path)
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"无法导入模块：{spec.module_path}\n"
            f"请检查文件是否存在，以及每层目录是否包含 __init__.py"
        ) from error

    try:
        dataset_class: Type[Any] = getattr(
            module,
            spec.class_name,
        )
    except AttributeError as error:
        raise ImportError(
            f"模块中没有找到指定类：\n"
            f"模块：{spec.module_path}\n"
            f"类名：{spec.class_name}"
        ) from error

    return dataset_class


def create_train_dataset(
    dataset_name: str,
    args: Any,
) -> Any:
    """
    根据训练数据集名称创建对应的数据集对象。
    """

    spec = TRAIN_DATASET_REGISTRY.get(dataset_name)

    if spec is None:
        supported_names = "\n".join(
            f"  - {name}"
            for name in sorted(TRAIN_DATASET_REGISTRY.keys())
        )

        raise ValueError(
            f"没有注册训练数据集：{dataset_name}\n"
            f"当前支持的数据集：\n"
            f"{supported_names}"
        )

    dataset_class = load_class(spec)

    return dataset_class(
        args,
        train_dataset_name=dataset_name,
    )


def get_test_dataset_spec(dataset_name: str) -> DatasetSpec:
    """
    获取测试数据集对应的模块和类。

    优先级：
    1. 三输入数据集
    2. 注册表中的分类、分割、超分数据集
    3. 默认去噪测试集
    """

    if (
        "ISTD" in dataset_name
        or dataset_name in threeinputdenoisedataset_list
    ):
        return THREE_INPUT_TEST_SPEC

    return TEST_DATASET_REGISTRY.get(
        dataset_name,
        DEFAULT_DENOISE_TEST_SPEC,
    )


def create_test_dataset(
    dataset_name: str,
    args: Any,
) -> Any:
    """
    创建测试数据集对象。
    """

    spec = get_test_dataset_spec(dataset_name)
    dataset_class = load_class(spec)

    return dataset_class(
        args,
        test_dataset_name=dataset_name,
    )


# ============================================================
# 普通 DataLoader
# ============================================================

class Data:
    def __init__(self, args: Any) -> None:
        self.loader_train: Optional[dataloader.DataLoader[Any]] = None

        if not args.test_only:
            datasets: list[Any] = []

            for dataset_name in args.data_train:
                dataset = create_train_dataset(
                    dataset_name=dataset_name,
                    args=args,
                )

                datasets.append(dataset)

            loader_kwargs: dict[str, Any] = {
                "dataset": MyConcatDataset(datasets),
                "batch_size": args.batch_size,
                "shuffle": True,
                "pin_memory": True,
                "num_workers": args.n_threads,
            }

            # num_workers=0 时，PyTorch 不允许设置 prefetch_factor 或 persistent_workers。
            if args.n_threads > 0:
                loader_kwargs["prefetch_factor"] = args.prefetch_factor
                loader_kwargs["persistent_workers"] = True

            self.loader_train = dataloader.DataLoader(
                **loader_kwargs
            )

        self.loader_test: list[dataloader.DataLoader[Any]] = []

        for dataset_name in args.data_test:
            testset = create_test_dataset(
                dataset_name=dataset_name,
                args=args,
            )

            test_loader = dataloader.DataLoader(
                testset,
                batch_size=1,
                shuffle=False,
                pin_memory=False,
                num_workers=args.n_threads,
            )

            self.loader_test.append(test_loader)


# ============================================================
# MultiEpochs DataLoader
# ============================================================

class DataM:
    def __init__(self, args: Any) -> None:
        self.loader_train: Optional[MultiEpochsDataLoader] = None

        if not args.test_only:
            datasets: list[Any] = []

            for dataset_name in args.data_train:
                dataset = create_train_dataset(
                    dataset_name=dataset_name,
                    args=args,
                )

                datasets.append(dataset)

            self.loader_train = MultiEpochsDataLoader(
                MyConcatDataset(datasets),
                batch_size=args.batch_size,
                shuffle=True,
                pin_memory=True,
                num_workers=args.n_threads,
            )

        self.loader_test: list[dataloader.DataLoader[Any]] = []

        for dataset_name in args.data_test:
            testset = create_test_dataset(
                dataset_name=dataset_name,
                args=args,
            )

            test_loader = dataloader.DataLoader(
                testset,
                batch_size=1,
                shuffle=False,
                pin_memory=False,
                num_workers=args.n_threads,
            )

            self.loader_test.append(test_loader)


# ============================================================
# MultiEpochsDataLoader
# ============================================================

class MultiEpochsDataLoader(torch.utils.data.DataLoader):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        self._DataLoader__initialized = False

        self.batch_sampler = _RepeatSampler(
            self.batch_sampler
        )

        self._DataLoader__initialized = True
        self.iterator: Iterator[Any] = super().__iter__()

    def __len__(self) -> int:
        return len(self.batch_sampler.sampler)

    def __iter__(self) -> Iterator[Any]:
        for _ in range(len(self)):
            yield next(self.iterator)


class _RepeatSampler:
    def __init__(self, sampler: Any) -> None:
        self.sampler: Any = sampler

    def __iter__(self) -> Iterator[Any]:
        while True:
            yield from iter(self.sampler)
