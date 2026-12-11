from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils import validate_confidence


ALERT_MESSAGE = "POSSIBLE DROWNING DETECTED — HUMAN VERIFICATION REQUIRED"


def _is_drowning(detection: dict[str, Any]) -> bool:
    name = " ".join(str(detection.get("class_name", "")).lower().replace("_", " ").replace("-", " ").split())
    return name in {"drowning", "drowned", "person drowning", "possible drowning"}


def _intersection_over_union(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


class AlertSystem:
    """Raises deduplicated possible-drowning alerts after consecutive frame matches."""

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        consecutive_frames: int = 3,
        max_missing_frames: int = 2,
        iou_threshold: float = 0.15,
        log_path: str | Path | None = None,
    ) -> None:
        validate_confidence(confidence_threshold)
        if consecutive_frames < 1 or max_missing_frames < 0:
            raise ValueError("Consecutive frames must be positive and missing-frame tolerance cannot be negative.")
        validate_confidence(iou_threshold)
        self.confidence_threshold = confidence_threshold
        self.consecutive_frames = consecutive_frames
        self.max_missing_frames = max_missing_frames
        self.iou_threshold = iou_threshold
        self.log_path = Path(log_path).expanduser().resolve() if log_path else None
        self._tracks: dict[int, dict[str, Any]] = {}
        self._next_track_id = 1
        self.alerts: list[dict[str, Any]] = []

    def update(
        self,
        detections: list[dict[str, Any]],
        timestamp: str | None = None,
        frame_index: int | None = None,
    ) -> list[dict[str, Any]]:
        event_time = timestamp or datetime.now(timezone.utc).isoformat()
        candidates = [
            item
            for item in detections
            if _is_drowning(item)
            and float(item.get("confidence", 0.0)) >= self.confidence_threshold
            and isinstance(item.get("bbox"), list)
            and len(item["bbox"]) == 4
        ]
        unmatched_tracks = set(self._tracks)
        unmatched_candidates = set(range(len(candidates)))
        pairs = sorted(
            (
                (_intersection_over_union(self._tracks[track_id]["bbox"], candidates[index]["bbox"]), track_id, index)
                for track_id in unmatched_tracks
                for index in unmatched_candidates
            ),
            reverse=True,
        )
        for overlap, track_id, index in pairs:
            if overlap < self.iou_threshold:
                break
            if track_id not in unmatched_tracks or index not in unmatched_candidates:
                continue
            track = self._tracks[track_id]
            detection = candidates[index]
            track["bbox"] = detection["bbox"]
            track["confidence"] = float(detection["confidence"])
            track["class_id"] = int(detection.get("class_id", -1))
            track["class_name"] = str(detection.get("class_name", "Drowning"))
            track["last_seen"] = event_time
            track["missed_frames"] = 0
            track["consecutive_frames"] += 1
            if frame_index is not None:
                track["frame_index"] = frame_index
            unmatched_tracks.remove(track_id)
            unmatched_candidates.remove(index)

        for track_id in unmatched_tracks:
            self._tracks[track_id]["missed_frames"] += 1
            if self._tracks[track_id]["missed_frames"] > self.max_missing_frames:
                del self._tracks[track_id]

        for index in sorted(unmatched_candidates):
            detection = candidates[index]
            track_id = self._next_track_id
            self._next_track_id += 1
            track = {
                "bbox": detection["bbox"],
                "confidence": float(detection["confidence"]),
                "class_id": int(detection.get("class_id", -1)),
                "class_name": str(detection.get("class_name", "Drowning")),
                "first_seen": event_time,
                "last_seen": event_time,
                "missed_frames": 0,
                "consecutive_frames": 1,
                "frame_index": frame_index,
                "alerted": False,
            }
            self._tracks[track_id] = track

        new_alerts: list[dict[str, Any]] = []
        for track_id, track in self._tracks.items():
            if track["consecutive_frames"] < self.consecutive_frames or track["alerted"]:
                continue
            track["alerted"] = True
            alert = {
                "id": str(uuid.uuid4()),
                "timestamp": event_time,
                "first_seen": track["first_seen"],
                "status": ALERT_MESSAGE,
                "confidence": track["confidence"],
                "class_id": track["class_id"],
                "class_name": track["class_name"],
                "bbox": track["bbox"],
                "track_id": track_id,
                "frame_index": frame_index,
                "acknowledged": False,
            }
            self.alerts.append(alert)
            new_alerts.append(alert)
        if new_alerts:
            self._persist()
        return new_alerts

    def acknowledge(self, alert_id: str) -> dict[str, Any]:
        for alert in self.alerts:
            if alert["id"] == alert_id:
                alert["acknowledged"] = True
                self._persist()
                return alert
        raise KeyError(f"Alert does not exist in this session: {alert_id}")

    def _persist(self) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, Any]] = []
        if self.log_path.is_file():
            content = json.loads(self.log_path.read_text(encoding="utf-8"))
            if not isinstance(content, list):
                raise ValueError(f"Alert log must contain a JSON list: {self.log_path}")
            existing = content
        by_id = {str(item.get("id")): item for item in existing if isinstance(item, dict)}
        by_id.update({item["id"]: item for item in self.alerts})
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f"{self.log_path.stem}_", suffix=".tmp", dir=self.log_path.parent
        )
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
                json.dump(list(by_id.values()), file, indent=2)
            os.replace(temporary_name, self.log_path)
        except Exception:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
            raise
