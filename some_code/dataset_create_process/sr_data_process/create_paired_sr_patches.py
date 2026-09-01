#!/usr/bin/env python3
"""Create registered LR/HR super-resolution patches from paired image folders.

Files are paired by filename stem, so ``case_001.ppm`` and ``case_001.png``
are a pair. For every pair this script verifies that the actual spatial ratio
is exactly ``--scale``. It then scans from the top-left with a configurable
LR overlap. Patches crossing the right or bottom edge are padded with zeros;
LR and HR coordinates always remain registered.

Example (4x SR, LR 128x128 patches, PNG output)::

    python create_paired_sr_patches.py \
      --lr-dir /data/train/LR --hr-dir /data/train/HR \
      --out-lr-dir /data/patches/LR --out-hr-dir /data/patches/HR \
      --lr-patch-size 128 --scale 4 --output-suffix .png

For NPY output use ``--output-suffix .npy``. The script supports image and
NPY inputs, while output is controlled solely by ``--output-suffix``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


SUPPORTED_INPUT_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".ppm", ".pgm", ".npy",
}
SUPPORTED_OUTPUT_SUFFIXES = SUPPORTED_INPUT_SUFFIXES - {".npy"} | {".npy"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr-dir", type=Path, required=True, help="Directory containing LR files")
    parser.add_argument("--hr-dir", type=Path, required=True, help="Directory containing HR files")
    parser.add_argument("--out-lr-dir", type=Path, required=True, help="Directory for LR patches")
    parser.add_argument("--out-hr-dir", type=Path, required=True, help="Directory for HR patches")
    parser.add_argument(
        "--lr-patch-size", type=int, required=True,
        help="Square LR patch size, e.g. 128",
    )
    parser.add_argument(
        "--overlap-size", type=int, default=None,
        help="LR overlap in pixels. Default: lr_patch_size / 2",
    )
    parser.add_argument("--scale", type=int, required=True, help="Integer HR/LR scale, e.g. 4")
    parser.add_argument(
        "--output-suffix", default=".png",
        help="Output suffix: .png, .jpg, .ppm, .npy, etc. (default: .png)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing an already existing output patch",
    )
    return parser.parse_args(argv)


def normalize_suffix(value: str) -> str:
    suffix = value.lower()
    if not suffix.startswith("."):
        suffix = f".{suffix}"
    if suffix not in SUPPORTED_OUTPUT_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_OUTPUT_SUFFIXES))
        raise ValueError(f"Unsupported output suffix {suffix!r}; choose one of: {supported}")
    return suffix


def files_by_stem(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {folder}")

    result: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
            continue
        if path.stem in result:
            raise ValueError(
                f"Duplicate filename stem in {folder}: {path.stem!r} "
                f"({result[path.stem].name}, {path.name})"
            )
        result[path.stem] = path
    return result


def read_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if array is None:
            raise RuntimeError(f"OpenCV could not read image: {path}")

    if array.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array in {path}, got shape {array.shape}")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"Empty image dimensions in {path}: {array.shape}")
    return array


def validate_pair_scale(lr: np.ndarray, hr: np.ndarray, scale: int, stem: str) -> None:
    lr_h, lr_w = lr.shape[:2]
    hr_h, hr_w = hr.shape[:2]
    height_ratio = hr_h / lr_h
    width_ratio = hr_w / lr_w

    if hr_h != lr_h * scale or hr_w != lr_w * scale:
        raise ValueError(
            f"Scale mismatch for {stem}: LR={lr_w}x{lr_h}, HR={hr_w}x{hr_h}, "
            f"actual_ratio={width_ratio:g}x{height_ratio:g}, required={scale}x{scale}"
        )


def positions(length: int, stride: int) -> Iterator[int]:
    """Top-left starts; the final start may require zero padding."""
    yield from range(0, length, stride)


def crop_with_zero_padding(
    image: np.ndarray,
    top: int,
    left: int,
    patch_height: int,
    patch_width: int,
) -> np.ndarray:
    """Return a fixed-size patch, copying available pixels and zero-padding edges."""
    if image.ndim == 2:
        patch = np.zeros((patch_height, patch_width), dtype=image.dtype)
    else:
        patch = np.zeros((patch_height, patch_width, image.shape[2]), dtype=image.dtype)

    source = image[top:top + patch_height, left:left + patch_width]
    copy_h, copy_w = source.shape[:2]
    patch[:copy_h, :copy_w] = source
    return patch


def write_array(path: Path, array: np.ndarray, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {path}")

    if path.suffix.lower() == ".npy":
        np.save(path, array, allow_pickle=False)
        return

    # OpenCV's PPM encoder requires BGR, while PNG/TIFF inputs may be gray.
    array_to_write = array
    if path.suffix.lower() == ".ppm" and array.ndim == 2:
        array_to_write = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)

    if not cv2.imwrite(str(path), array_to_write):
        raise RuntimeError(f"OpenCV failed to write: {path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.lr_patch_size <= 0 or args.lr_patch_size % 2 != 0:
        raise ValueError("--lr-patch-size must be a positive even integer")
    if args.scale <= 0:
        raise ValueError("--scale must be a positive integer")

    output_suffix = normalize_suffix(args.output_suffix)
    lr_files = files_by_stem(args.lr_dir)
    hr_files = files_by_stem(args.hr_dir)
    common_stems = sorted(lr_files.keys() & hr_files.keys())
    lr_only = sorted(lr_files.keys() - hr_files.keys())
    hr_only = sorted(hr_files.keys() - lr_files.keys())

    if not common_stems:
        raise ValueError("No paired LR/HR files with matching filename stems were found")
    if lr_only or hr_only:
        details = []
        if lr_only:
            details.append(f"LR-only={len(lr_only)} (first: {lr_only[0]})")
        if hr_only:
            details.append(f"HR-only={len(hr_only)} (first: {hr_only[0]})")
        raise ValueError("Unpaired input files found: " + "; ".join(details))

    args.out_lr_dir.mkdir(parents=True, exist_ok=True)
    args.out_hr_dir.mkdir(parents=True, exist_ok=True)

    lr_patch = args.lr_patch_size
    hr_patch = lr_patch * args.scale
    overlap = lr_patch // 2 if args.overlap_size is None else args.overlap_size
    if not 0 <= overlap < lr_patch:
        raise ValueError(
            f"--overlap-size must be in [0, {lr_patch - 1}], got {overlap}"
        )
    stride = lr_patch - overlap
    total_patches = 0

    print(
        f"Paired files={len(common_stems)}, LR patch={lr_patch}x{lr_patch}, "
        f"HR patch={hr_patch}x{hr_patch}, overlap={overlap}, "
        f"stride={stride}, output={output_suffix}"
    )

    for number, stem in enumerate(common_stems, start=1):
        lr = read_array(lr_files[stem])
        hr = read_array(hr_files[stem])
        validate_pair_scale(lr, hr, args.scale, stem)

        pair_patches = 0
        for lr_top in positions(lr.shape[0], stride):
            for lr_left in positions(lr.shape[1], stride):
                hr_top = lr_top * args.scale
                hr_left = lr_left * args.scale
                lr_crop = crop_with_zero_padding(lr, lr_top, lr_left, lr_patch, lr_patch)
                hr_crop = crop_with_zero_padding(hr, hr_top, hr_left, hr_patch, hr_patch)

                patch_stem = f"{stem}_y{lr_top:05d}_x{lr_left:05d}"
                write_array(args.out_lr_dir / f"{patch_stem}{output_suffix}", lr_crop, args.overwrite)
                write_array(args.out_hr_dir / f"{patch_stem}{output_suffix}", hr_crop, args.overwrite)
                pair_patches += 1

        total_patches += pair_patches
        print(f"[{number}/{len(common_stems)}] {stem}: {pair_patches} paired patches")

    print(f"Done: {total_patches} registered LR/HR patch pairs written.")
    return 0


if __name__ == "__main__":
    # ================================================================
    # Direct-run configuration. Edit these paths/settings when running
    # this file directly without command-line arguments.
    # ================================================================

    lr_patch_size = 256
    # LR patch overlap in pixels. 64 means 128 - 64 = 64-pixel stride.
    overlap_size = 16
    scale = 4
    output_suffix = ".npy"
    overwrite = False

    project_root = Path(__file__).resolve().parents[4]
    lr_dir = project_root / "dataset/rawdata/LIDC_VR_Data/train/LR"
    hr_dir = project_root / "dataset/rawdata/LIDC_VR_Data/train/HR"
    out_lr_dir = project_root / f"dataset/rawdata/LIDC_VR_Data/train_patch_x4_p{lr_patch_size}/LR"
    out_hr_dir = project_root / f"dataset/rawdata/LIDC_VR_Data/train_patch_x4_p{lr_patch_size}/HR"

    direct_run_args = [
        "--lr-dir", str(lr_dir),
        "--hr-dir", str(hr_dir),
        "--out-lr-dir", str(out_lr_dir),
        "--out-hr-dir", str(out_hr_dir),
        "--lr-patch-size", str(lr_patch_size),
        "--overlap-size", str(overlap_size),
        "--scale", str(scale),
        "--output-suffix", output_suffix,
    ]
    if overwrite:
        direct_run_args.append("--overwrite")

    # Explicit command-line parameters override the configuration above.
    raise SystemExit(main(sys.argv[1:] or direct_run_args))
