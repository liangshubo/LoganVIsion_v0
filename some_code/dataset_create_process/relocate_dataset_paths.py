"""Relocate and validate absolute paths in an SR dataset's file lists.

Example (run from any directory)::

    python relocate_dataset_paths.py CT0_AREA_X4

For each file list, the part before ``/dataset/rawdata/`` is replaced with the
root of this checkout.  Both the training list and benchmark list are handled.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


RAW_DATA_MARKER = "/dataset/rawdata/"
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# PyCharm 直接运行时，修改这里的数据集名称即可。
# 命令行传入的数据集名称会优先覆盖此配置。
DATASET_NAME = "CT0_AREA_X4"


@dataclass
class CheckResult:
    file_list: Path
    total_paths: int = 0
    changed_paths: int = 0
    missing_paths: list[tuple[int, str, str]] | None = None

    def __post_init__(self) -> None:
        if self.missing_paths is None:
            self.missing_paths = []


def relocate_path(path_text: str, project_root: Path) -> str | None:
    """Replace the prefix before /dataset/rawdata/ with ``project_root``.

    ``None`` means that the line is not a raw-data path and is intentionally
    left untouched so it can be reported to the user.
    """
    normalized = path_text.replace("\\", "/")
    marker_index = normalized.find(RAW_DATA_MARKER)
    if marker_index < 0:
        return None
    return project_root.as_posix() + normalized[marker_index:]


def write_report(result: CheckResult) -> Path:
    report_path = result.file_list.with_suffix(".path_check_report.txt")
    lines = [
        "file_list: {}".format(result.file_list),
        "project_root: {}".format(PROJECT_ROOT),
        "total_paths: {}".format(result.total_paths),
        "changed_paths: {}".format(result.changed_paths),
        "missing_or_unrecognized_paths: {}".format(len(result.missing_paths)),
        "",
    ]
    for line_number, reason, path in result.missing_paths:
        lines.append("line {} [{}]: {}".format(line_number, reason, path))
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def process_file_list(file_list: Path, project_root: Path, dry_run: bool) -> CheckResult:
    if not file_list.is_file():
        raise FileNotFoundError("Dataset file list does not exist: {}".format(file_list))

    original_lines = file_list.read_text(encoding="utf-8").splitlines(keepends=True)
    updated_lines: list[str] = []
    result = CheckResult(file_list=file_list)

    for line_number, original_line in enumerate(original_lines, start=1):
        path_text = original_line.rstrip("\r\n")
        newline = original_line[len(path_text):]
        if not path_text.strip():
            updated_lines.append(original_line)
            continue

        result.total_paths += 1
        relocated = relocate_path(path_text, project_root)
        if relocated is None:
            result.missing_paths.append((line_number, "marker_not_found", path_text))
            updated_lines.append(original_line)
            continue

        if relocated != path_text:
            result.changed_paths += 1
        if not Path(relocated).is_file():
            result.missing_paths.append((line_number, "file_not_found", relocated))
        updated_lines.append(relocated + newline)

    if not dry_run and updated_lines != original_lines:
        file_list.write_text("".join(updated_lines), encoding="utf-8")
    return result


def dataset_file_lists(dataset_name: str, project_root: Path) -> Iterable[Path]:
    dataset_root = project_root / "dataset"
    yield dataset_root / dataset_name / "{}.txt".format(dataset_name)
    yield dataset_root / "benchmark" / dataset_name / "{}.txt".format(dataset_name)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Relocate /dataset/rawdata/ paths and check all referenced files."
    )
    parser.add_argument(
        "dataset_name",
        nargs="?",
        default=DATASET_NAME,
        help="Dataset directory and txt filename; defaults to DATASET_NAME in this script.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check paths without modifying either .txt list (reports are still written).",
    )
    args = parser.parse_args()

    total_missing = 0
    for file_list in dataset_file_lists(args.dataset_name, PROJECT_ROOT):
        result = process_file_list(file_list, PROJECT_ROOT, args.dry_run)
        report_path = write_report(result)
        total_missing += len(result.missing_paths)
        print(
            "{}: paths={}, changed={}, missing={}, report={}".format(
                file_list,
                result.total_paths,
                result.changed_paths,
                len(result.missing_paths),
                report_path,
            )
        )

    if args.dry_run:
        print("Dry run: no dataset list was modified.")
    return 1 if total_missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
