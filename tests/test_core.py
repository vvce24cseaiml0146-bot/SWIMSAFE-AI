from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import yaml

from src.alert_system import ALERT_MESSAGE, AlertSystem
import src.model_artifacts as model_artifacts
from training.validate_dataset import inspect_dataset


class DatasetValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        for split, class_id in (("train", 0), ("val", 1), ("test", 2)):
            image_directory = self.root / "images" / split
            label_directory = self.root / "labels" / split
            image_directory.mkdir(parents=True)
            label_directory.mkdir(parents=True)
            Image.new("RGB", (32, 24), color="blue").save(image_directory / "sample.png")
            (label_directory / "sample.txt").write_text(
                f"{class_id} 0.5 0.5 0.5 0.5\n",
                encoding="utf-8",
            )
        self.data_yaml = self.root / "data.yaml"
        self._write_config()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_config(self, names: list[str] | None = None) -> None:
        config = {
            "path": str(self.root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": names or ["Person out of water", "Swimming", "Drowning"],
        }
        self.data_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")

    def test_valid_dataset_reports_class_counts_for_every_split(self) -> None:
        report = inspect_dataset(self.data_yaml)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["splits"]["train"]["class_distribution"]["0"], 1)
        self.assertEqual(report["splits"]["val"]["class_distribution"]["1"], 1)
        self.assertEqual(report["splits"]["test"]["class_distribution"]["2"], 1)

    def test_invalid_box_fails_validation_but_supported_class_order_is_allowed(self) -> None:
        (self.root / "labels" / "train" / "sample.txt").write_text(
            "0 0.5 0.5 1.5 0.5\n",
            encoding="utf-8",
        )
        self._write_config(["Drowning", "Swimming", "Person out of water"])
        report = inspect_dataset(self.data_yaml)
        self.assertFalse(report["valid"])
        self.assertTrue(any("outside normalized image bounds" in item for item in report["errors"]))
        self.assertFalse(any("Class mapping" in item for item in report["errors"]))


class AlertSystemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detection = {
            "class_id": 2,
            "class_name": "Drowning",
            "confidence": 0.9,
            "bbox": [10.0, 10.0, 30.0, 30.0],
        }

    def test_alert_waits_for_consecutive_frames_and_deduplicates(self) -> None:
        alerts = AlertSystem(consecutive_frames=3)
        self.assertEqual(alerts.update([self.detection]), [])
        self.assertEqual(alerts.update([self.detection]), [])
        event = alerts.update([self.detection])
        self.assertEqual(len(event), 1)
        self.assertEqual(event[0]["status"], ALERT_MESSAGE)
        self.assertEqual(alerts.update([self.detection]), [])

    def test_alert_records_persist_and_can_be_acknowledged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "alerts.json"
            alerts = AlertSystem(consecutive_frames=1, log_path=log_path)
            event = alerts.update([self.detection])[0]
            alerts.acknowledge(event["id"])
            persisted = json.loads(log_path.read_text(encoding="utf-8"))
            self.assertTrue(persisted[0]["acknowledged"])


class ModelArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temporary_directory.name)
        self.models = self.project_root / "models"
        self.runs = self.models / "runs"
        self.patch_project_root = patch.object(model_artifacts, "PROJECT_ROOT", self.project_root)
        self.patch_project_root.start()
        self.addCleanup(self.patch_project_root.stop)
        self.addCleanup(self.temporary_directory.cleanup)

    def _checkpoint(self, run_name: str, checkpoint_name: str = "best.pt") -> Path:
        checkpoint = self.runs / run_name / "weights" / checkpoint_name
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")
        return checkpoint

    def test_published_full_checkpoint_precedes_smoke_and_run_weights(self) -> None:
        published = self.models / "best.pt"
        published.parent.mkdir(parents=True)
        published.write_bytes(b"published")
        self._checkpoint("active_full_run", "last.pt")
        self._checkpoint("swimming_smoke_test")

        artifact = model_artifacts.discover_model_artifact(include_smoke_test=True)

        self.assertEqual(artifact.path, published)
        self.assertFalse(artifact.is_smoke_test)

    def test_full_training_best_precedes_last_and_explicit_smoke_fallback(self) -> None:
        full_run_best = self._checkpoint("active_full_run")
        last_checkpoint = self._checkpoint("active_full_run", "last.pt")
        os.utime(
            last_checkpoint,
            (full_run_best.stat().st_atime, full_run_best.stat().st_mtime + 5),
        )
        self._checkpoint("swimming_smoke_test")

        artifact = model_artifacts.discover_model_artifact(include_smoke_test=True)

        self.assertEqual(artifact.path, full_run_best)
        self.assertGreater(last_checkpoint.stat().st_mtime, full_run_best.stat().st_mtime)
        self.assertTrue(artifact.is_training_checkpoint)
        self.assertFalse(artifact.is_smoke_test)

    def test_smoke_checkpoint_requires_explicit_opt_in(self) -> None:
        smoke_checkpoint = self._checkpoint("swimming_smoke_test")

        self.assertIsNone(model_artifacts.discover_model_artifact().path)
        artifact = model_artifacts.discover_model_artifact(include_smoke_test=True)
        self.assertEqual(artifact.path, smoke_checkpoint)
        self.assertTrue(artifact.is_smoke_test)

    def test_explicit_smoke_selection_preserves_active_training_status(self) -> None:
        smoke_checkpoint = self._checkpoint("swimming_smoke_test")
        (self.runs / "active_full_run").mkdir(parents=True)

        artifact = model_artifacts.discover_model_artifact(include_smoke_test=True)

        self.assertEqual(artifact.path, smoke_checkpoint)
        self.assertEqual(artifact.training_status, "Training in progress / checkpoint pending")


if __name__ == "__main__":
    unittest.main()
