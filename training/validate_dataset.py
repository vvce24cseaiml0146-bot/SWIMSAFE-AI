from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_YAML = "dataset/swimming_drowning.roboflow.yaml"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    class_mapping_issues,
    expected_label_path,
    get_class_names,
    load_dataset_config,
    resolve_split_images,
)


def _validate_label_file(path: Path, names: dict[int, str]) -> tuple[int, Counter[int], list[str]]:
    errors: list[str] = []
    class_counts: Counter[int] = Counter()
    valid_rows = 0
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        return 0, class_counts, [f"Cannot read annotation: {error}"]
    if not lines or all(not line.strip() for line in lines):
        return 0, class_counts, []
    for line_number, line in enumerate(lines, 1):
        fields = line.split()
        if len(fields) != 5:
            errors.append(f"Line {line_number}: expected 5 YOLO fields, found {len(fields)}.")
            continue
        try:
            class_number = int(fields[0])
            box = [float(value) for value in fields[1:]]
        except ValueError:
            errors.append(f"Line {line_number}: class ID and box coordinates must be numeric.")
            continue
        if class_number not in names:
            errors.append(f"Line {line_number}: class ID {class_number} is not defined in data.yaml.")
            continue
        if not all(math.isfinite(value) for value in box):
            errors.append(f"Line {line_number}: box coordinates must be finite numbers.")
            continue
        x_center, y_center, width, height = box
        if (
            not 0.0 <= x_center <= 1.0
            or not 0.0 <= y_center <= 1.0
            or not 0.0 < width <= 1.0
            or not 0.0 < height <= 1.0
            or x_center - width / 2 < 0.0
            or x_center + width / 2 > 1.0
            or y_center - height / 2 < 0.0
            or y_center + height / 2 > 1.0
        ):
            errors.append(f"Line {line_number}: bounding box is outside normalized image bounds.")
            continue
        class_counts[class_number] += 1
        valid_rows += 1
    return valid_rows, class_counts, errors


def inspect_dataset(data_yaml: str | Path) -> dict[str, Any]:
    config_path = Path(data_yaml).expanduser().resolve()
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_yaml": str(config_path),
        "dataset_root": None,
        "class_names": {},
        "class_mapping_issues": [],
        "splits": {},
        "errors": [],
        "warnings": [],
        "valid": False,
    }
    try:
        dataset_root, config = load_dataset_config(config_path)
        names = get_class_names(config)
    except (OSError, ValueError) as error:
        report["errors"].append(str(error))
        return report

    report["dataset_root"] = str(dataset_root)
    report["class_names"] = {str(class_id): name for class_id, name in sorted(names.items())}
    report["class_mapping_issues"] = class_mapping_issues(names)
    for issue in report["class_mapping_issues"]:
        report["errors"].append(f"Class mapping: {issue}")

    for split_name in ("train", "val", "test"):
        split_report: dict[str, Any] = {
            "images": 0,
            "label_files": 0,
            "labels_found": 0,
            "missing_labels": 0,
            "empty_labels": 0,
            "corrupt_images": 0,
            "annotations": 0,
            "class_distribution": {str(class_id): 0 for class_id in sorted(names)},
            "errors": [],
        }
        try:
            image_paths, image_root = resolve_split_images(config.get(split_name), dataset_root)
        except (OSError, ValueError) as error:
            split_report["errors"].append(f"{split_name}: {error}")
            report["errors"].extend(split_report["errors"])
            report["splits"][split_name] = split_report
            continue

        split_report["images"] = len(image_paths)
        if not image_paths:
            split_report["errors"].append(f"{split_name}: no images were found.")
        seen_labels: set[Path] = set()
        label_roots: set[Path] = set()
        for image_path in image_paths:
            image_exists = image_path.is_file()
            if not image_exists:
                split_report["errors"].append(f"Image listed by the {split_name} split does not exist: {image_path}")
            elif image_exists:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except (OSError, UnidentifiedImageError, ValueError) as error:
                    split_report["corrupt_images"] += 1
                    split_report["errors"].append(f"Invalid image {image_path}: {error}")
            label_path = expected_label_path(image_path, dataset_root, split_name, image_root)
            label_roots.add(label_path.parent)
            if not label_path.is_file():
                split_report["missing_labels"] += 1
                split_report["errors"].append(f"Missing annotation for image: {image_path} (expected {label_path})")
                continue
            seen_labels.add(label_path.resolve())
            split_report["labels_found"] += 1
            try:
                label_contents = label_path.read_text(encoding="utf-8-sig")
                line_count, counts, label_errors = _validate_label_file(label_path, names)
            except (OSError, UnicodeError) as error:
                label_errors = [f"Cannot inspect annotation {label_path}: {error}"]
                line_count, counts = 0, Counter()
                label_contents = "invalid"
            if not label_contents.strip():
                split_report["empty_labels"] += 1
                report["warnings"].append(f"Empty annotation file: {label_path}")
            split_report["annotations"] += line_count
            for class_id, count in counts.items():
                split_report["class_distribution"][str(class_id)] += count
            split_report["errors"].extend(f"{label_path}: {issue}" for issue in label_errors)

        label_root = next(iter(label_roots), dataset_root / "labels" / split_name)
        if label_root.is_dir():
            orphan_labels = sorted(
                path.resolve()
                for path in label_root.rglob("*.txt")
                if path.is_file() and path.resolve() not in seen_labels
            )
            for label_path in orphan_labels:
                split_report["errors"].append(f"Annotation has no matching image: {label_path}")
            split_report["label_files"] = sum(1 for path in label_root.rglob("*.txt") if path.is_file())
        else:
            split_report["errors"].append(f"Missing labels directory: {label_root}")
        report["errors"].extend(split_report["errors"])
        report["splits"][split_name] = split_report

    report["valid"] = not report["errors"]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect YOLO dataset paths, images, labels, and class mapping.")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Path to the dataset data.yaml.")
    parser.add_argument(
        "--report",
        default="outputs/reports/dataset_inspection.json",
        help="Path for the JSON inspection report.",
    )
    args = parser.parse_args()
    report = inspect_dataset(args.data)
    report_path = Path(args.report).expanduser()
    if not report_path.is_absolute():
        report_path = (Path.cwd() / report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for split, details in report["splits"].items():
        print(
            f"{split}: {details['images']} images, {details['label_files']} label files, "
            f"{details['annotations']} valid annotations"
        )
    print(f"Dataset report: {report_path}")
    if report["errors"]:
        print(f"Validation failed with {len(report['errors'])} error(s):")
        for issue in report["errors"]:
            print(f"  - {issue}")
        return 1
    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    print("Dataset validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
