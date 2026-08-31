

import argparse
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import cv2
import psutil
import torch.nn as nn
import warnings


# Resolve from this script rather than the caller's working directory.
# model_to_onnx.py -> inference -> some_code -> src -> <project root>
project_path: str = str(Path(__file__).resolve().parents[3])
if project_path not in sys.path:
    sys.path.insert(0, project_path)
print(f"项目根路径: {project_path}")
import torch
import onnx
import json
import platform
from datetime import datetime


def remove_module_prefix(state_dict):
    """
    处理 DataParallel 保存的权重:
    module.xxx -> xxx
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def get_onnx_io_info(onnx_path: str):
    """
    读取 ONNX 的输入输出信息，用于写入日志
    """
    model = onnx.load(onnx_path)

    def parse_value_info(value_info):
        name = value_info.name
        tensor_type = value_info.type.tensor_type

        elem_type = tensor_type.elem_type
        shape = []

        for dim in tensor_type.shape.dim:
            if dim.dim_value > 0:
                shape.append(dim.dim_value)
            elif dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append("?")

        return {
            "name": name,
            "elem_type": elem_type,
            "shape": shape,
        }

    input_info = [parse_value_info(x) for x in model.graph.input]
    output_info = [parse_value_info(x) for x in model.graph.output]

    return input_info, output_info


def write_export_log(
    log_path: Path,
    model,
    #weight_path: Path,
    onnx_path: Path,
    input_channels: int,
    input_h: int,
    input_w: int,
    device: str,
    dynamic: bool,
    dynamic_axes,
    opset_version: int,
    do_constant_folding: bool,
    export_params: bool,
    dynamo: bool,
):
    """
    保存 ONNX 导出参数到日志文件
    """
    input_info, output_info = get_onnx_io_info(str(onnx_path))

    log_info = {
        "export_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "model_info": {
            "model_class": model.__class__.__name__,
            #"weight_path": str(weight_path),
            "onnx_path": str(onnx_path),
        },

        "input_setting": {
            "batch_size": 1,
            "channel": input_channels,
            "input_h": input_h,
            "input_w": input_w,
            "dummy_input_shape": [1, input_channels, input_h, input_w],
        },

        "onnx_export_setting": {
            "input_names": ["input"],
            "output_names": ["output"],
            "opset_version": opset_version,
            "do_constant_folding": do_constant_folding,
            "export_params": export_params,
            "dynamic": dynamic,
            "dynamic_axes": dynamic_axes,
            "dynamo": dynamo,
        },

        "onnx_model_info": {
            "inputs": input_info,
            "outputs": output_info,
        },

        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        },
    }

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(log_info, indent=4, ensure_ascii=False))

    print(f"ONNX export log saved to: {log_path}")


def export_sr_model_to_onnx(
    model,
    onnx_path: str,
    input_channels: int = 3,
    input_h: int = 512,
    input_w: int = 512,
    device: str = "cuda",
    dynamic: bool = True,
):
    #weight_path = Path(weight_path)  # dont need
    onnx_path = Path(onnx_path+".onnx")  #this  path will with .onnx

    # 确保 ONNX 保存目录存在
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # 日志路径：和 ONNX 同名，只是后缀改成 .log
    log_path = onnx_path.with_suffix(".log")

    #checkpoint = torch.load(weight_path, map_location=device)

    # 根据你的保存格式修改这里
    # if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    #     state_dict = checkpoint["state_dict"]
    # elif isinstance(checkpoint, dict) and "model" in checkpoint:
    #     state_dict = checkpoint["model"]
    # else:
    #     state_dict = checkpoint
    #
    # state_dict = remove_module_prefix(state_dict)
    #
    # model.load_state_dict(state_dict, strict=True)
    # model.to(device)
    # model.eval()

    if input_channels <= 0:
        raise ValueError(f"input_channels must be positive, got {input_channels}")

    # ONNX/TensorRT image tensors use NCHW: [batch, channels, height, width].
    dummy_input = torch.randn(1, input_channels, input_h, input_w, device=device)

    input_names = ["input"]
    output_names = ["output"]

    if dynamic:
        dynamic_axes = {
            "input": {
                2: "height",
                3: "width",
            },
            "output": {
                2: "out_height",
                3: "out_width",
            },
        }
    else:
        dynamic_axes = None

    opset_version = 17    #  算子版本标准
    do_constant_folding = True  # 常量折叠优化
    export_params = True    # QUAN
    dynamo = False#

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset_version,
            do_constant_folding=do_constant_folding,
            dynamic_axes=dynamic_axes,
            export_params=export_params

        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    write_export_log(
        log_path=log_path,
        model=model,
        #weight_path=weight_path,
        onnx_path=onnx_path,
        input_channels=input_channels,
        input_h=input_h,
        input_w=input_w,
        device=device,
        dynamic=dynamic,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=do_constant_folding,
        export_params=export_params,
        dynamo=dynamo,
    )

    print(f"ONNX export success: {onnx_path}")


# 示例：
# from your_model_file import RCAN
# model = RCAN(...)
# export_sr_model_to_onnx(
#     model=model,
#     weight_path="model_best.pt",
#     onnx_path="output/sr_model.onnx",
#     input_h=512,
#     input_w=512,
#     dynamic=True,
# )
def control_pretrain(resume: int) -> str:
    """控制预训练模型加载类型"""
    if resume == 0:
        return "best"
    elif resume == -1:
        return "latest"
    else:
        return str(resume)

def init_model(
        args,
        info: str,
        model_sr: Optional[nn.Module] = None
) -> Tuple[Optional[nn.Module]]:
    """
    批量推理SR模型并测量完整性能指标

    Args:
        args: 配置参数
        info: 日志前缀
        model_sr: 预加载的模型(可选，用于多次调用)

    Returns:
        Tuple[模型实例, 推理性能指标]
    """
    # ============================ 加载SR模型 =============================
    if model_sr is None:
        module = import_module(f"src.model.{args.model_sr.lower()}")
        model_sr = module.make_model(args)

        # 加载预训练参数
        if args.pre_train_sr_model:
            pre_train_model_path: str = os.path.join(
                args.project_path, "experiment", args.pre_train_sr_model, "model"
            )
            model_path: str = os.path.join(
                pre_train_model_path, f"model_{control_pretrain(args.resume)}.pt"
            )
            print(f"加载预训练模型: {model_path}")

            checkpoint: Dict[str, Any] = torch.load(model_path, map_location="cpu")
            model_sr.load_state_dict(checkpoint, strict=False)

        if not args.cpu and torch.cuda.is_available():
            model_sr = model_sr.cuda()

        model_sr.eval()
        print(f"[----> SR模型运行在: {next(model_sr.parameters()).device} <----]")
    return model_sr, info



def get_args() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description='从NIfTI CT数据中提取轴向、矢状面、冠状面切片并 进行推理 然后 拼接 '
    )
    parser.add_argument("--cpu", action="store_true", help="use cpu only")
    parser.add_argument("--model_sr", default="Unet", help="model name")
    parser.add_argument("--pre_train_sr_model", type=str, default=None, help="pre-trained model directory")
    parser.add_argument("--iterates", type=int, default=30, help="iterates number")
    parser.add_argument("--project_path", type=str, default=project_path, help="project root path")
    parser.add_argument("--onnx_path", type=str, default= project_path, help="onnx path")
    parser.add_argument("--resume", type=int, default=0, help="0: best, -1: latest, other: epoch number")
    parser.add_argument("--input_size", type=int, default=532, help="legacy square input size")
    parser.add_argument("--scale", type=int, default=4, help="SR scale factor")
    parser.add_argument('--input',  default=r'E:\project\Dataset\TEST_VIW_UPSAMPLE\NII_istrop', help='输入NIfTI文件路径或目录')
    parser.add_argument('--output',default=r'E:\project\Dataset\TEST_VIW_UPSAMPLE\TEST_IMAGE_istrop\shi\allwin',  help='输出目录')
    parser.add_argument('--planes', nargs='+', default=['guan'],   #  'zhou' , 'guan', 'shi'
                        help='要提取的平面，可选值：zhou(轴向), guan(冠状面), shi(矢状面)')
    parser.add_argument('--windows', nargs='+', default=['xiongwin', 'zonggewin', 'guwin'],
                        help='要应用的窗位，可选值：nonewin(不加窗), xiongwin(胸窗), zonggewin(纵隔窗), guwin(骨窗)')
    parser.add_argument('--start', default=0,type=int, help='起始切片索引')
    parser.add_argument('--end',default=None, type=int, help='结束切片索引')
    parser.add_argument('--batch',default=1, type=int,help='批量处理目录下的所有NIfTI文件')
    parser.add_argument("--chop", type=int, default=0, help="SR inference mode with/ot chop patch for big image")

    args: argparse.Namespace = parser.parse_args()
    return args

if __name__ == '__main__':
    args = get_args()
    args.model_sr = "span_rgb"
    args.resume = -1
    args.cpu = False
    args.pre_train_sr_model = "[SPAN-EX3-Finetune]-[LIDC_VR_Data_ALL]-[2026-08-21-17-23]"

    # ===== ONNX / TensorRT input shape configuration (LR input, NCHW) =====
    # TensorRT optimization profiles must include this H/W if dynamic shapes
    # are enabled. Output is [1, 3, input_h * scale, input_w * scale].
    input_channels = 3
    input_h = 532
    input_w = 532

    getModelName =  lambda ModelName:ModelName.split("]")[0][1:]
    torch.backends.cudnn.benchmark = False
    args.onnx_path = os.path.join(
          args.project_path, "experiment", args.pre_train_sr_model, "OnnxModel",getModelName(args.pre_train_sr_model) 
      )

    model_sr, info  =   init_model(args,"Inference")

    export_sr_model_to_onnx(
        model_sr,
        args.onnx_path,
        input_channels=input_channels,
        input_h=input_h,
        input_w=input_w,
        dynamic=True,
    )
