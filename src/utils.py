from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
EXPECTED_CLASSES = ("person out of water", "swimming", "drowning")
_CLASS_ALIASES = (
    {"person out of water", "out of water", "out-of-water", "outside water"},
    {"swimming", "swimmer", "person swimming"},
    {"drowning", "drowned", "person drowning", "possible drowning"},
)


def load_dataset_config(data_yaml: str | Path) -> tuple[Path, dict[str, Any]]:
    config_path = Path(data_yaml).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset configuration was not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Dataset configuration must contain a YAML mapping: {config_path}")
    root_value = config.get("path", config_path.parent)
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()
    return root, config


def get_class_names(config: dict[str, Any]) -> dict[int, str]:
    names = config.get("names")
    if isinstance(names, list):
        return {index: str(name) for index, name in enumerate(names)}
    if isinstance(names, dict):
        try:
            return {int(index): str(name) for index, name in names.items()}
        except (TypeError, ValueError) as error:
            raise ValueError("Dataset class names must use integer class IDs.") from error
    raise ValueError("Dataset configuration must define class names as a list or integer-keyed mapping.")


def class_mapping_issues(names: dict[int, str]) -> list[str]:
    issues: list[str] = []
    if sorted(names) != list(range(len(names))):
        issues.append("Class IDs must be contiguous and start at 0.")
        return issues
    if len(names) != len(EXPECTED_CLASSES):
        issues.append(f"Expected exactly 3 classes; found {len(names)}.")
        return issues
    assigned_categories: set[str] = set()
    for class_id, class_name in names.items():
        actual = " ".join(class_name.lower().replace("_", " ").replace("-", " ").split())
        matches = {
            EXPECTED_CLASSES[index]
            for index, aliases in enumerate(_CLASS_ALIASES)
            if actual in {" ".join(alias.replace("-", " ").split()) for alias in aliases}
        }
        if not matches:
            issues.append(f"Class {class_id} is {class_name!r}; it is not a supported swimming/drowning category.")
        elif len(matches) > 1:
            issues.append(f"Class {class_id} is {class_name!r}; it maps to multiple expected categories.")
        else:
            assigned_categories.update(matches)
    if len(assigned_categories) != len(EXPECTED_CLASSES):
        issues.append("Class names must contain each expected category exactly once; class order may vary.")
    return issues


def validate_confidence(confidence: float) -> None:
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence threshold must be a finite value between 0 and 1.")


def resolve_split_images(split_value: Any, dataset_root: Path) -> tuple[list[Path], Path]:
    if split_value is None:
        raise ValueError("Required split is not defined in dataset YAML.")

    def resolve_entry(entry: Any) -> Path:
        path = Path(str(entry)).expanduser()
        if not path.is_absolute():
            path = (dataset_root / path).resolve()
        return path

    entries = split_value if isinstance(split_value, list) else [split_value]
    images: list[Path] = []
    roots: list[Path] = []
    for entry in entries:
        source = resolve_entry(entry)
        if source.is_dir():
            roots.append(source)
            images.extend(
                path.resolve()
                for path in source.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        elif source.is_file() and source.suffix.lower() == ".txt":
            roots.append(source.parent)
            for line_number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
                item = line.strip()
                if not item:
                    continue
                image_path = Path(item).expanduser()
                if not image_path.is_absolute():
                    image_path = (source.parent / image_path).resolve()
                if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(image_path)
                else:
                    raise ValueError(f"Non-image entry at {source}:{line_number}: {item}")
        elif source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
            roots.append(source.parent)
            images.append(source.resolve())
        else:
            raise FileNotFoundError(f"Dataset split path does not exist or is unsupported: {source}")
    unique_images = sorted(set(images))
    if not roots:
        roots = [dataset_root / "images"]
    return unique_images, roots[0]


def expected_label_path(image_path: Path, dataset_root: Path, split_name: str, image_root: Path) -> Path:
    # Roboflow exports commonly use <split>/images and <split>/labels, while
    # other YOLO datasets use images/<split> and labels/<split>.
    for ancestor in image_path.parents:
        if ancestor.name == "images":
            try:
                relative_image = image_path.relative_to(ancestor)
                if ancestor.parent.name == split_name:
                    return ancestor.parent / "labels" / relative_image.with_suffix(".txt")
                return ancestor.parent / "labels" / relative_image.with_suffix(".txt")
            except ValueError:
                break
    for images_dir in (image_root, *image_root.parents):
        if images_dir.name == "images":
            split_dir = images_dir / split_name
            try:
                relative_image = image_path.relative_to(split_dir)
                return images_dir.parent / "labels" / split_name / relative_image.with_suffix(".txt")
            except ValueError:
                pass
    try:
        relative_image = image_path.relative_to(image_root)
    except ValueError:
        relative_image = Path(image_path.name)
    return dataset_root / "labels" / split_name / relative_image.with_suffix(".txt")
