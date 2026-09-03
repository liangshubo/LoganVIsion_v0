"""逐平面 NIfTI 超分：比较「先超分」和「先窗化再超分」。

输入为单个 CT NIfTI。脚本沿一个指定解剖平面逐张做 2D SR，并生成两个
仍为 NIfTI 的结果：

* ``*_sr_then_window.nii.gz``：每张原始 HU 切片按其自身 min/max 归一化，
  SR 后按同一 min/max 还原 HU。需要观察某一窗时，在阅片软件中再加窗。
* ``*_window_then_sr_<window>.nii.gz``：先按指定窗宽/窗位截断、归一化，SR
  后按该窗的上下限还原 HU。窗外信息在输入阶段已被截断。

SimpleITK 的数组顺序为 (z, y, x)。无论选择 axial/coronal/sagittal，输出
都会变换回这一顺序，以便和原图保持相同的物理坐标系。
"""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import SimpleITK as sitk
import torch
from tqdm import tqdm


# 文件在 <repo>/some_code/inference 下；把 <repo> 加入模块搜索路径。
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WINDOW_PRESETS: Dict[str, Tuple[float, float]] = {
    "lung": (1600.0, -600.0),
    "mediastinal": (350.0, 40.0),
    "bone": (1500.0, 300.0),
}
PLANE_ALIASES = {
    "axial": "axial", "zhou": "axial", "轴位": "axial", "轴向": "axial",
    "coronal": "coronal", "guan": "coronal", "冠状": "coronal", "冠状面": "coronal",
    "sagittal": "sagittal", "shi": "sagittal", "矢状": "sagittal", "矢状面": "sagittal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-nii", required=True, help="输入的 .nii 或 .nii.gz 文件")
    parser.add_argument("--output-dir", required=True, help="结果 NIfTI 保存目录")
    parser.add_argument("--plane", default="axial", choices=sorted(PLANE_ALIASES),
                        help="切片平面：axial/zhou，coronal/guan，sagittal/shi")
    parser.add_argument("--window", default="bone", choices=sorted(WINDOW_PRESETS),
                        help="先窗化路径使用的预设窗")
    parser.add_argument("--window-width", type=float, default=None, help="自定义窗宽；须与 --window-level 同时给出")
    parser.add_argument("--window-level", type=float, default=None, help="自定义窗位；须与 --window-width 同时给出")
    parser.add_argument("--model-sr", default="rcan", help="model 目录内的模型名，如 rcan / hat_simple")
    parser.add_argument("--pre-train-sr-model", required=True,
                        help="experiment 下的模型实验目录名")
    parser.add_argument("--project-path", type=Path, default=REPO_ROOT.parent,
                        help="包含 experiment 目录的路径，默认是 src 的父目录")
    parser.add_argument("--resume", type=int, default=0, help="0=best，-1=latest，其它为 epoch")
    parser.add_argument("--scale", type=int, default=4, help="模型 SR 倍率")
    parser.add_argument("--input-size", type=int, default=256, help="chop 模式的 core patch 尺寸")
    parser.add_argument("--chop", action="store_true", help="大图时启用带上下文的分块推理")
    parser.add_argument("--shave", type=int, default=16, help="chop patch 的四周上下文像素")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--no-clamp-output", action="store_true",
                        help="不将模型归一化输出裁剪到 [0, 1]；默认裁剪以避免超窗 HU")
    return parser.parse_args()


def checkpoint_tag(resume: int) -> str:
    return "best" if resume == 0 else "latest" if resume == -1 else str(resume)


def load_model(args: argparse.Namespace) -> torch.nn.Module:
    module = import_module(f"model.{args.model_sr.lower()}")
    model = module.make_model(args)
    checkpoint_path = (args.project_path / "experiment" / args.pre_train_sr_model /
                       "model" / f"model_{checkpoint_tag(args.resume)}.pt")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"未找到模型权重：{checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint, strict=False)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model.to(device).eval()
    print(f"模型：{checkpoint_path}\n设备：{device}")
    return model


@torch.no_grad()
def forward_chop(model: torch.nn.Module, image: torch.Tensor, core: int, scale: int,
                 shave: int) -> torch.Tensor:
    """带上下文扩展、中心裁剪的分块推理，避免块边界伪影。"""
    _, _, height, width = image.shape
    output = image.new_empty((1, 1, height * scale, width * scale))
    for top in range(0, height, core):
        for left in range(0, width, core):
            bottom, right = min(top + core, height), min(left + core, width)
            et, el = max(0, top - shave), max(0, left - shave)
            eb, er = min(height, bottom + shave), min(width, right + shave)
            patch = model(image[:, :, et:eb, el:er])
            ct, cl = (top - et) * scale, (left - el) * scale
            cb, cr = ct + (bottom - top) * scale, cl + (right - left) * scale
            output[:, :, top * scale:bottom * scale, left * scale:right * scale] = patch[:, :, ct:cb, cl:cr]
    return output


def slices(volume: np.ndarray, plane: str) -> Iterator[np.ndarray]:
    """按选定解剖面、自然索引顺序返回 2D 切片。volume 顺序为 (z,y,x)。"""
    if plane == "axial":
        yield from volume
    elif plane == "coronal":
        for index in range(volume.shape[1]):
            yield volume[:, index, :]
    else:  # sagittal
        for index in range(volume.shape[2]):
            yield volume[:, :, index]


def restore_volume(stack: np.ndarray, plane: str) -> np.ndarray:
    """把 (slice,H,W) 堆叠结果恢复成 SimpleITK 数组顺序 (z,y,x)。"""
    if plane == "axial":
        return stack
    if plane == "coronal":
        return np.transpose(stack, (1, 0, 2))
    return np.transpose(stack, (1, 2, 0))


def output_spacing(spacing: Tuple[float, float, float], plane: str, scale: int) -> Tuple[float, float, float]:
    x, y, z = spacing
    if plane == "axial":
        return x / scale, y / scale, z
    if plane == "coronal":
        return x / scale, y, z / scale
    return x, y / scale, z / scale


def normalize(image: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    return ((np.clip(image, low, high) - low) / (high - low)).astype(np.float32)


@torch.no_grad()
def run_path(model: torch.nn.Module, volume: np.ndarray, plane: str, args: argparse.Namespace,
             window: Tuple[float, float] | None) -> np.ndarray:
    """window=None 为逐片原始 min/max；否则为固定窗宽/窗位路径。"""
    device = next(model.parameters()).device
    result = []
    total = volume.shape[{"axial": 0, "coronal": 1, "sagittal": 2}[plane]]
    label = "SR then window" if window is None else "window then SR"
    for image in tqdm(slices(volume, plane), total=total, desc=label):
        if window is None:
            low, high = float(image.min()), float(image.max())
        else:
            width, level = window
            low, high = level - width / 2.0, level + width / 2.0
        tensor = torch.from_numpy(normalize(image, low, high))[None, None].to(device)
        prediction = forward_chop(model, tensor, args.input_size, args.scale, args.shave) if args.chop else model(tensor)
        prediction = prediction[0, 0].float().cpu().numpy()
        if not args.no_clamp_output:
            prediction = np.clip(prediction, 0.0, 1.0)
        result.append((prediction * (high - low) + low).astype(np.float32))
    return restore_volume(np.stack(result), plane)


def write_nii(array: np.ndarray, reference: sitk.Image, spacing: Tuple[float, float, float], output: Path) -> None:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(reference.GetOrigin())
    image.SetDirection(reference.GetDirection())
    output.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(output), useCompression=True)
    print(f"已保存：{output}")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_nii)
    if not input_path.is_file() or not (str(input_path).endswith(".nii") or str(input_path).endswith(".nii.gz")):
        raise FileNotFoundError(f"--input-nii 必须是存在的 .nii/.nii.gz 文件：{input_path}")
    if (args.window_width is None) != (args.window_level is None) or (args.window_width is not None and args.window_width <= 0):
        raise ValueError("--window-width 和 --window-level 必须同时提供，且窗宽大于 0")
    plane = PLANE_ALIASES[args.plane]
    window = ((args.window_width, args.window_level) if args.window_width is not None
              else WINDOW_PRESETS[args.window])
    reference = sitk.ReadImage(str(input_path))
    volume = sitk.GetArrayFromImage(reference).astype(np.float32)
    if volume.ndim != 3:
        raise ValueError(f"只支持 3D NIfTI，当前数组形状为 {volume.shape}")
    print(f"输入：{input_path}\n数组 (z,y,x)：{volume.shape}\n平面：{plane}\n先窗化：WW={window[0]}, WL={window[1]}")
    model = load_model(args)
    spacing = output_spacing(reference.GetSpacing(), plane, args.scale)
    stem = input_path.name.removesuffix(".nii.gz").removesuffix(".nii")
    output_dir = Path(args.output_dir)
    raw_sr = run_path(model, volume, plane, args, window=None)
    write_nii(raw_sr, reference, spacing, output_dir / f"{stem}_{plane}_sr_then_window.nii.gz")
    window_sr = run_path(model, volume, plane, args, window=window)
    window_name = f"ww{window[0]:g}_wl{window[1]:g}".replace("-", "neg")
    write_nii(window_sr, reference, spacing, output_dir / f"{stem}_{plane}_window_then_sr_{window_name}.nii.gz")


if __name__ == "__main__":
    main()
