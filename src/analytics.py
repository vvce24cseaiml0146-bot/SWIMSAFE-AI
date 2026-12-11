from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def summarize_detections(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for record in records:
        class_name = str(record.get("class_name", "Unknown"))
        counts[class_name] += 1
    return {"total": len(records), "class_counts": dict(counts)}


def load_evaluation_report(report_path: str | Path) -> dict[str, Any] | None:
    path = Path(report_path)
    if not path.is_file():
        return None
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Evaluation report must contain a JSON object: {path}")
    return content


def detection_history_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    columns = ["timestamp", "source", "class_name", "confidence", "bbox"]
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records)
    for column in columns:
        if column not in frame:
            frame[column] = None
    return frame[columns]
