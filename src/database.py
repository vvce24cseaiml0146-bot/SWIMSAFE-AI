"""SQLite persistence for detections and alerts; source media is never stored."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils import PROJECT_ROOT

DEFAULT_DATABASE_PATH = PROJECT_ROOT / "outputs" / "swimsafe.db"


class DetectionDatabase:
    def __init__(self, path: str | Path = DEFAULT_DATABASE_PATH) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _session(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox TEXT NOT NULL,
                    alert_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp);
                CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(class_name);
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox TEXT NOT NULL,
                    status TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    def record_detections(self, records: list[dict[str, Any]], source: str) -> None:
        if not records:
            return
        timestamp = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                str(item.get("timestamp", timestamp)), source,
                int(item.get("class_id", -1)), str(item.get("class_name", "Unknown")),
                float(item.get("confidence", 0.0)), json.dumps(item.get("bbox", [])), item.get("alert_id"),
            )
            for item in records
        ]
        with self._session() as connection:
            connection.executemany(
                "INSERT INTO detections(timestamp, source, class_id, class_name, confidence, bbox, alert_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def record_alerts(self, alerts: list[dict[str, Any]]) -> None:
        if not alerts:
            return
        rows = [
            (
                str(item["id"]), str(item["timestamp"]), int(item.get("class_id", -1)),
                str(item.get("class_name", "Drowning")), float(item.get("confidence", 0.0)),
                json.dumps(item.get("bbox", [])), str(item.get("status", "")), int(bool(item.get("acknowledged", False))),
            )
            for item in alerts
        ]
        with self._session() as connection:
            connection.executemany(
                "INSERT INTO alerts(id, timestamp, class_id, class_name, confidence, bbox, status, acknowledged) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET acknowledged=excluded.acknowledged, confidence=excluded.confidence, bbox=excluded.bbox",
                rows,
            )

    def acknowledge_alert(self, alert_id: str) -> bool:
        with self._session() as connection:
            cursor = connection.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))
            updated = cursor.rowcount == 1
            cursor.close()
        return updated

    def detections(self, search: str = "", class_name: str = "All", limit: int = 1000) -> list[dict[str, Any]]:
        query = "SELECT * FROM detections WHERE 1=1"
        values: list[Any] = []
        if search.strip():
            query += " AND (source LIKE ? OR class_name LIKE ?)"
            values.extend([f"%{search.strip()}%", f"%{search.strip()}%"])
        if class_name != "All":
            query += " AND class_name=?"
            values.append(class_name)
        query += " ORDER BY timestamp DESC LIMIT ?"
        values.append(max(1, min(limit, 10000)))
        with self._session() as connection:
            return [dict(row) for row in connection.execute(query, values).fetchall()]

    def alerts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._session() as connection:
            return [dict(row) for row in connection.execute("SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()]

    def summary(self) -> dict[str, Any]:
        with self._session() as connection:
            total_detections = connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            class_counts = {
                row["class_name"]: row["count"]
                for row in connection.execute(
                    "SELECT class_name, COUNT(*) AS count FROM detections GROUP BY class_name"
                ).fetchall()
            }
            total_alerts = connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        return {
            "total_detections": total_detections,
            "class_counts": class_counts,
            "total_alerts": total_alerts,
        }

    def clear_detections(self) -> None:
        with self._session() as connection:
            connection.execute("DELETE FROM detections")

    def export_csv(self) -> str:
        rows = self.detections(limit=10000)
        output = io.StringIO()
        fields = ["id", "timestamp", "source", "class_id", "class_name", "confidence", "bbox", "alert_id"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue()
