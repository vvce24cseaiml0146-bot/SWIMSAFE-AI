from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.utils import class_mapping_issues, validate_confidence


class Detector:
    """CPU-backed YOLO detector that returns portable Python detection records."""

    def __init__(self, weights_path: str | Path, device: str = "cpu") -> None:
        weights = Path(weights_path).expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError(
                f"Model weights were not found: {weights}. Train a model first or select an existing .pt file."
            )
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError("Ultralytics is required. Install project dependencies with pip install -r requirements.txt.") from error
        self.weights_path = weights
        self.device = device
        self.model = YOLO(str(weights))
        names = self.model.names
        self.names = {int(class_id): str(name) for class_id, name in names.items()} if isinstance(names, dict) else {
            index: str(name) for index, name in enumerate(names)
        }
        issues = class_mapping_issues(self.names)
        if issues:
            raise ValueError(f"Selected weights do not contain the expected swimming/drowning classes: {'; '.join(issues)}")

    def detect_image(
        self,
        image: str | Path | np.ndarray | Image.Image,
        confidence: float = 0.25,
        image_size: int = 416,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        validate_confidence(confidence)
        if image_size <= 0:
            raise ValueError("Image size must be a positive integer.")
        source: str | np.ndarray
        if isinstance(image, (str, Path)):
            image_path = Path(image).expanduser()
            if not image_path.is_file():
                raise FileNotFoundError(f"Image was not found: {image_path}")
            decoded = cv2.imread(str(image_path))
            if decoded is None:
                raise ValueError(f"OpenCV could not decode the image: {image_path}")
            source = decoded
        elif isinstance(image, Image.Image):
            source = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
                raise ValueError("Image arrays must be non-empty 3-channel color images.")
            source = image
        else:
            raise TypeError("Image input must be a file path, NumPy array, or PIL image.")

        results = self.model.predict(
            source=source,
            conf=confidence,
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )
        if not results:
            return source.copy(), []
        result = results[0]
        detections: list[dict[str, Any]] = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            for box, score, class_id in zip(boxes, confidences, class_ids):
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": self.names.get(int(class_id), f"class_{class_id}"),
                        "confidence": float(score),
                        "bbox": [float(value) for value in box.tolist()],
                    }
                )
        return result.plot(), detections
