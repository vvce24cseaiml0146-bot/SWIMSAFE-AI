from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.database import DetectionDatabase
from src.settings import load_settings, save_settings


class PersistenceTests(unittest.TestCase):
    def test_detection_database_persists_and_exports_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = DetectionDatabase(Path(temporary) / "records.db")
            database.record_detections(
                [{"class_id": 0, "class_name": "Drowning", "confidence": 0.9, "bbox": [1, 2, 3, 4]}],
                "image:pool.jpg",
            )
            rows = database.detections("pool")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["class_name"], "Drowning")
            self.assertEqual(list(csv.DictReader(database.export_csv().splitlines()))[0]["source"], "image:pool.jpg")
            self.assertEqual(
                database.summary(),
                {"total_detections": 1, "class_counts": {"Drowning": 1}, "total_alerts": 0},
            )
            database.record_alerts([{"id": "a1", "timestamp": "2026-01-01T00:00:00Z", "class_id": 0, "class_name": "Drowning", "confidence": 0.9, "bbox": [1, 2, 3, 4], "status": "possible", "acknowledged": False}])
            self.assertTrue(database.acknowledge_alert("a1"))
            self.assertEqual(database.alerts()[0]["acknowledged"], 1)
            self.assertEqual(database.summary()["total_alerts"], 1)

    def test_settings_are_validated_and_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings.json"
            saved = save_settings({"confidence": 0.4, "camera_index": 1}, path)
            self.assertEqual(saved["camera_index"], 1)
            self.assertEqual(load_settings(path)["confidence"], 0.4)


if __name__ == "__main__":
    unittest.main()
