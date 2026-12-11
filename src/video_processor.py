from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2

from src.alert_system import AlertSystem
from src.detector import Detector
from src.utils import validate_confidence


@dataclass
class VideoProcessingResult:
    output_path: str
    source_fps: float
    output_fps: float
    frames_read: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    frames_with_detections: int = 0
    detection_counts: dict[str, int] = field(default_factory=dict)
    detection_history: list[dict[str, Any]] = field(default_factory=list)
    history_truncated: bool = False
    alerts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    detector: Detector,
    confidence: float = 0.25,
    image_size: int = 416,
    frame_skip: int = 1,
    resize_width: int | None = 960,
    alert_system: AlertSystem | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> VideoProcessingResult:
    validate_confidence(confidence)
    if frame_skip < 1 or image_size <= 0 or (resize_width is not None and resize_width <= 0):
        raise ValueError("Frame skip, inference size, and optional output width must be positive.")
    source_path = Path(input_path).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError(f"Video was not found: {source_path}")
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not open the video: {source_path}")
    writer: cv2.VideoWriter | None = None
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if source_fps <= 0:
            raise ValueError("Video reports an invalid frame rate.")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        original_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if original_width <= 0 or original_height <= 0:
            raise ValueError("Video reports invalid frame dimensions.")
        output_width = min(original_width, resize_width) if resize_width else original_width
        output_height = max(1, round(original_height * output_width / original_width))
        output_fps = source_fps / frame_skip
        writer = cv2.VideoWriter(
            str(destination),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (output_width, output_height),
        )
        if not writer.isOpened():
            raise OSError(f"OpenCV could not create the annotated output: {destination}")

        counts: Counter[str] = Counter()
        result = VideoProcessingResult(
            output_path=str(destination),
            source_fps=source_fps,
            output_fps=output_fps,
        )
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_index = result.frames_read
            result.frames_read += 1
            if frame_index % frame_skip:
                result.frames_skipped += 1
                continue
            if output_width != original_width:
                frame = cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
            annotated, detections = detector.detect_image(frame, confidence=confidence, image_size=image_size)
            writer.write(annotated)
            result.frames_processed += 1
            if detections:
                result.frames_with_detections += 1
            for detection in detections:
                counts[detection["class_name"]] += 1
                if len(result.detection_history) < 2000:
                    result.detection_history.append(
                        {
                            **detection,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "frame_index": frame_index,
                        }
                    )
                else:
                    result.history_truncated = True
            if alert_system is not None:
                alert_system.update(
                    detections,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    frame_index=frame_index,
                )
            if total_frames > 0 and progress_callback:
                progress_callback(min(result.frames_read / total_frames, 1.0))
        if result.frames_processed == 0:
            raise ValueError(f"No decodable video frames were found: {source_path}")
        if progress_callback:
            progress_callback(1.0)
        result.detection_counts = dict(counts)
        result.alerts = list(alert_system.alerts) if alert_system is not None else []
        return result
    finally:
        capture.release()
        if writer is not None:
            writer.release()
