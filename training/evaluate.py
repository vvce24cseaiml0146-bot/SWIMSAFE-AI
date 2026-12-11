from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.validate_dataset import inspect_dataset

DEFAULT_DATA_YAML = "dataset/swimming_drowning.roboflow.yaml"


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def _class_metrics(metrics: Any, names: dict[int, str]) -> list[dict[str, Any]]:
    box_metrics = metrics.box
    precision = list(getattr(box_metrics, "p", []))
    recall = list(getattr(box_metrics, "r", []))
    ap50 = list(getattr(box_metrics, "ap50", []))
    ap = list(getattr(box_metrics, "ap", []))
    rows = []
    for class_id, class_name in names.items():
        rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "precision": float(precision[class_id]) if class_id < len(precision) else None,
                "recall": float(recall[class_id]) if class_id < len(recall) else None,
                "map50": float(ap50[class_id]) if class_id < len(ap50) else None,
                "map50_95": float(ap[class_id]) if class_id < len(ap) else None,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate custom YOLO weights on the held-out test split.")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML)
    parser.add_argument("--weights", default="models/runs/swimming_drowning/weights/best.pt")
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--project", default="outputs/reports")
    parser.add_argument("--name", default="test_evaluation")
    args = parser.parse_args()
    data_path = _resolve(args.data)
    validation = inspect_dataset(data_path)
    if not validation["valid"]:
        print("Evaluation stopped: dataset validation failed.")
        for issue in validation["errors"]:
            print(f"  - {issue}")
        return 2
    weights_path = _resolve(args.weights)
    if not weights_path.is_file():
        parser.error(f"Model weights do not exist: {weights_path}")
    if args.image_size <= 0:
        parser.error("image-size must be positive.")

    try:
        from ultralytics import YOLO

        model = YOLO(str(weights_path))
        metrics = model.val(
            data=str(data_path),
            split="test",
            imgsz=args.image_size,
            device="cpu",
            workers=0,
            plots=True,
            project=str(_resolve(args.project)),
            name=args.name,
            exist_ok=False,
            verbose=True,
        )
        save_dir = Path(metrics.save_dir).resolve()
        names = {int(class_id): str(name) for class_id, name in model.names.items()} if isinstance(
            model.names, dict
        ) else {index: str(name) for index, name in enumerate(model.names)}
        classes = _class_metrics(metrics, names)
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "weights": str(weights_path),
            "data_yaml": str(data_path),
            "split": "test",
            "device": "cpu",
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "per_class": classes,
            "artifacts_directory": str(save_dir),
            "plots": {
                filename: str(save_dir / filename)
                for filename in ("confusion_matrix.png", "PR_curve.png", "results.png")
                if (save_dir / filename).is_file()
            },
        }
        report_path = save_dir / "evaluation_report.json"
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        csv_path = save_dir / "per_class_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=classes[0].keys() if classes else [])
            if classes:
                writer.writeheader()
                writer.writerows(classes)
        print(f"Test evaluation report: {report_path}")
        print(json.dumps({key: summary[key] for key in ("precision", "recall", "map50", "map50_95")}, indent=2))
        print("Plots and confusion matrix are saved in the evaluation run directory when produced by Ultralytics.")
    except Exception:
        print("Evaluation failed; see the exception below.", file=sys.stderr)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
