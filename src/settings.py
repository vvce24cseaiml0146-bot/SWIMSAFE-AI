"""Validated local application settings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils import PROJECT_ROOT, validate_confidence

SETTINGS_PATH = PROJECT_ROOT / "outputs" / "settings.json"
DEFAULT_SETTINGS: dict[str, Any] = {
    "confidence": 0.35, "alert_confidence": 0.60, "alert_frames": 3,
    "image_size": 416, "frame_skip": 2, "resize_width": 960, "camera_index": 0,
}


def validate_settings(values: dict[str, Any]) -> dict[str, Any]:
    result = {**DEFAULT_SETTINGS, **values}
    validate_confidence(float(result["confidence"]))
    validate_confidence(float(result["alert_confidence"]))
    if int(result["alert_frames"]) < 1 or int(result["frame_skip"]) < 1:
        raise ValueError("Alert persistence frames and frame skip must be at least 1.")
    if int(result["image_size"]) not in {320, 416, 512, 640}:
        raise ValueError("Image size must be 320, 416, 512, or 640.")
    if int(result["resize_width"]) < 320 or int(result["camera_index"]) < 0:
        raise ValueError("Video width must be at least 320 and camera index cannot be negative.")
    return {key: int(value) if key in {"alert_frames", "image_size", "frame_skip", "resize_width", "camera_index"} else float(value) for key, value in result.items()}


def load_settings(path: str | Path = SETTINGS_PATH) -> dict[str, Any]:
    destination = Path(path)
    if not destination.is_file():
        return DEFAULT_SETTINGS.copy()
    data = json.loads(destination.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Settings file must contain a JSON object.")
    return validate_settings(data)


def save_settings(values: dict[str, Any], path: str | Path = SETTINGS_PATH) -> dict[str, Any]:
    validated = validate_settings(values)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(validated, indent=2), encoding="utf-8")
    return validated
