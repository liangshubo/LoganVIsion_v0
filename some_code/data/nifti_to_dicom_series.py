#!/usr/bin/env python3
"""Convert per-case NIfTI CT volumes to derived DICOM CT series.

Expected input layout::

    ROOT/<case_id>/ct.nii.gz

Output is written atomically to ``ROOT/<case_id>/dicom``. The generated
instances preserve the NIfTI voxel values and physical geometry, but cannot
restore patient, scanner, or acquisition metadata that is absent from NIfTI.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

# Some TotalSegmentator NIfTI files have an sform whose direction cosines are
# very slightly non-orthogonal. ITK can safely correct this header precision
# issue when this compatibility mode is enabled; DICOM requires orthonormal
# image orientation vectors.
os.environ.setdefault("ITK_NIFTI_SFORM_PERMISSIVE", "1")

import SimpleITK as sitk


CT_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.2"
UID_NAMESPACE = uuid.UUID("7af395c9-3daa-49aa-a403-2371982735de")


def dicom_uid(value: str) -> str:
    """Return a stable DICOM UID using the UUID-derived 2.25 OID root."""
    return f"2.25.{uuid.uuid5(UID_NAMESPACE, value).int}"


def decimal_string(value: float) -> str:
    """Format a value within DICOM's 16-character DS value limit."""
    return f"{value:.12g}"


def backslash_join(values: tuple[float, ...] | list[float]) -> str:
    return "\\".join(decimal_string(float(value)) for value in values)


def image_hash(image: sitk.Image) -> str:
    return sitk.Hash(image, sitk.HashImageFilter.SHA1)


def validate_geometry(expected: sitk.Image, actual: sitk.Image) -> None:
    if expected.GetSize() != actual.GetSize():
        raise RuntimeError(
            f"size mismatch: expected {expected.GetSize()}, got {actual.GetSize()}"
        )

    fields = (
        ("spacing", expected.GetSpacing(), actual.GetSpacing(), 1e-6),
        ("origin", expected.GetOrigin(), actual.GetOrigin(), 1e-6),
        # DICOM orientation vectors are required to be orthonormal. When ITK
        # permissively reads a NIfTI with a tiny sform shear, the DICOM
        # roundtrip necessarily removes that shear; 1e-3 bounds this loss.
        ("direction", expected.GetDirection(), actual.GetDirection(), 1e-3),
    )
    for name, expected_values, actual_values, tolerance in fields:
        if len(expected_values) != len(actual_values) or any(
            abs(a - b) > tolerance
            for a, b in zip(expected_values, actual_values, strict=True)
        ):
            raise RuntimeError(
                f"{name} mismatch (tolerance {tolerance}): "
                f"expected {expected_values}, got {actual_values}"
            )


def read_dicom_series(output_dir: Path, expected_series_uid: str) -> tuple[sitk.Image, int]:
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(output_dir))
    if not series_ids:
        raise RuntimeError(f"no readable DICOM series found in {output_dir}")
    if expected_series_uid not in series_ids:
        raise RuntimeError(
            f"expected SeriesInstanceUID {expected_series_uid}, found {series_ids}"
        )

    file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        str(output_dir), expected_series_uid
    )
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(file_names)
    return reader.Execute(), len(file_names)


def convert_case(input_path: Path, output_name: str) -> dict[str, object]:
    case_id = input_path.parent.name
    output_dir = input_path.parent / output_name
    if output_dir.exists():
        raise FileExistsError(
            f"output already exists for {case_id}: {output_dir}"
        )

    temp_dir = input_path.parent / f".{output_name}.tmp-{os.getpid()}"
    if temp_dir.exists():
        raise FileExistsError(f"temporary output already exists: {temp_dir}")
    temp_dir.mkdir()

    started = time.monotonic()
    try:
        image = sitk.ReadImage(str(input_path), sitk.sitkInt16)
        if image.GetDimension() != 3:
            raise ValueError(
                f"{input_path} is {image.GetDimension()}D; expected a 3D CT volume"
            )

        size = image.GetSize()
        spacing = image.GetSpacing()
        direction = image.GetDirection()
        orientation = (
            direction[0], direction[3], direction[6],
            direction[1], direction[4], direction[7],
        )
        source_hash = image_hash(image)

        uid_base = f"vrsr:totalsegmenter:{case_id}:ct.nii.gz"
        study_uid = dicom_uid(f"{uid_base}:study")
        series_uid = dicom_uid(f"{uid_base}:series")
        frame_uid = dicom_uid(f"{uid_base}:frame")

        now = datetime.now().astimezone()
        date = now.strftime("%Y%m%d")
        clock = now.strftime("%H%M%S.%f")
        timezone_offset = now.strftime("%z")

        shared_tags = (
            ("0008|0008", "DERIVED\\SECONDARY"),
            ("0008|0016", CT_IMAGE_STORAGE_UID),
            ("0008|0020", date),
            ("0008|0021", date),
            ("0008|0030", clock),
            ("0008|0031", clock),
            ("0008|0050", ""),
            ("0008|0060", "CT"),
            ("0008|0070", "SimpleITK"),
            ("0008|0090", ""),
            ("0008|1030", "TotalSegmentator CT"),
            ("0008|103e", "Derived from TotalSegmentator NIfTI CT"),
            ("0010|0010", f"TotalSegmentator^{case_id}"),
            ("0010|0020", case_id),
            ("0010|0030", ""),
            ("0010|0040", ""),
            ("0018|0050", decimal_string(spacing[2])),
            ("0018|0088", decimal_string(spacing[2])),
            ("0020|000d", study_uid),
            ("0020|000e", series_uid),
            ("0020|0010", case_id),
            ("0020|0011", "1"),
            ("0020|0052", frame_uid),
            ("0020|0037", backslash_join(orientation)),
            # PixelSpacing is row spacing followed by column spacing.
            ("0028|0030", backslash_join((spacing[1], spacing[0]))),
            ("0028|0100", "16"),
            ("0028|0101", "16"),
            ("0028|0102", "15"),
            ("0028|0103", "1"),
            ("0028|1052", "0"),
            ("0028|1053", "1"),
            ("0028|1054", "HU"),
            ("2050|0020", "IDENTITY"),
        )

        writer = sitk.ImageFileWriter()
        writer.SetImageIO("GDCMImageIO")
        writer.SetUseCompression(False)
        writer.KeepOriginalImageUIDOn()

        for index in range(size[2]):
            instance_number = index + 1
            image_slice = image[:, :, index]
            for tag, value in shared_tags:
                image_slice.SetMetaData(tag, value)

            position = image.TransformIndexToPhysicalPoint((0, 0, index))
            sop_instance_uid = dicom_uid(f"{uid_base}:instance:{instance_number}")
            image_slice.SetMetaData("0008|0012", date)
            image_slice.SetMetaData("0008|0013", clock)
            image_slice.SetMetaData("0008|0018", sop_instance_uid)
            image_slice.SetMetaData("0008|0023", date)
            image_slice.SetMetaData("0008|0033", clock)
            image_slice.SetMetaData("0008|0201", timezone_offset)
            image_slice.SetMetaData("0020|0013", str(instance_number))
            image_slice.SetMetaData("0020|0032", backslash_join(position))

            writer.SetFileName(str(temp_dir / f"IM{instance_number:06d}.dcm"))
            writer.Execute(image_slice)

            if instance_number % 100 == 0 or instance_number == size[2]:
                print(
                    f"  {case_id}: wrote {instance_number}/{size[2]} slices",
                    flush=True,
                )

        roundtrip, file_count = read_dicom_series(temp_dir, series_uid)
        if file_count != size[2]:
            raise RuntimeError(
                f"slice count mismatch: expected {size[2]}, found {file_count}"
            )
        validate_geometry(image, roundtrip)
        roundtrip_hash = image_hash(roundtrip)
        if source_hash != roundtrip_hash:
            raise RuntimeError(
                f"pixel hash mismatch: source={source_hash}, DICOM={roundtrip_hash}"
            )

        stats = sitk.MinimumMaximumImageFilter()
        stats.Execute(image)
        manifest: dict[str, object] = {
            "case_id": case_id,
            "source": str(input_path),
            "output": str(output_dir),
            "conversion_kind": "derived secondary CT DICOM series",
            "converted_at": now.isoformat(),
            "slice_count": size[2],
            "size_xyz": list(size),
            "spacing_xyz_mm": list(spacing),
            "origin_xyz_mm_lps": list(image.GetOrigin()),
            "direction_lps": list(direction),
            "pixel_type": image.GetPixelIDTypeAsString(),
            "minimum_hu": int(stats.GetMinimum()),
            "maximum_hu": int(stats.GetMaximum()),
            "study_instance_uid": study_uid,
            "series_instance_uid": series_uid,
            "frame_of_reference_uid": frame_uid,
            "source_sha1_voxels": source_hash,
            "dicom_sha1_voxels": roundtrip_hash,
            "validation": {
                "slice_count": "passed",
                "size": "passed",
                "spacing": "passed",
                "origin": "passed",
                "direction": "passed",
                "pixel_hash": "passed",
            },
            "warning": (
                "Derived from NIfTI. Original patient, scanner, protocol, and "
                "acquisition metadata cannot be recovered."
            ),
        }
        (temp_dir / "conversion_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temp_dir.rename(output_dir)
        manifest["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return manifest
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Root containing <case>/ct.nii.gz")
    parser.add_argument(
        "--output-name",
        default="dicom",
        help="Per-case output directory name (default: dicom)",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        help="Only convert this case ID; may be supplied more than once",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        print(f"error: input root does not exist: {root}", file=sys.stderr)
        return 2

    inputs = sorted(root.glob("*/ct.nii.gz"), key=lambda path: path.parent.name)
    if args.cases:
        wanted = set(args.cases)
        inputs = [path for path in inputs if path.parent.name in wanted]
        missing = wanted - {path.parent.name for path in inputs}
        if missing:
            print(f"error: cases not found: {', '.join(sorted(missing))}", file=sys.stderr)
            return 2
    if not inputs:
        print(f"error: no <case>/ct.nii.gz files found under {root}", file=sys.stderr)
        return 2

    print(f"Found {len(inputs)} NIfTI CT volume(s) under {root}", flush=True)
    converted = 0
    skipped = 0
    for number, input_path in enumerate(inputs, 1):
        output_dir = input_path.parent / args.output_name
        if output_dir.exists():
            print(
                f"[{number}/{len(inputs)}] {input_path.parent.name}: "
                f"skipped (output exists: {output_dir})",
                flush=True,
            )
            skipped += 1
            continue

        print(f"[{number}/{len(inputs)}] {input_path.parent.name}: converting", flush=True)
        result = convert_case(input_path, args.output_name)
        print(
            f"[{number}/{len(inputs)}] {input_path.parent.name}: complete and verified "
            f"({result['slice_count']} slices, {result['elapsed_seconds']} s)",
            flush=True,
        )
        converted += 1

    print(f"Done: converted={converted}, skipped={skipped}, failed=0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
