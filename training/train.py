from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import datetime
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


def _configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )


def _train(model: Any, args: argparse.Namespace, data_path: Path, **overrides: Any) -> Any:
    settings = {
        "data": str(data_path),
        "imgsz": args.image_size,
        "batch": args.batch_size,
        "device": args.device,
        "workers": 0,
        "cache": False,
        "patience": args.patience,
        "project": str(_resolve(args.project)),
    }
    settings.update(overrides)
    return model.train(**settings)


def _publish_checkpoints(project: Path, name: str) -> None:
    """Expose verified custom checkpoints at the documented stable paths."""
    run_weights = project / name / "weights"
    published = PROJECT_ROOT / "models"
    for filename in ("best.pt", "last.pt"):
        source = run_weights / filename
        if not source.is_file():
            raise FileNotFoundError(f"Training completed but expected checkpoint was not found: {source}")
        published.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, published / filename)
        logging.info("Published verified checkpoint: %s", published / filename)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and train a CPU-first YOLOv8 swimming/drowning detector.")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Path to the inspected dataset data.yaml.")
    parser.add_argument("--weights", default="yolov8n.pt", help="Pretrained YOLOv8 nano checkpoint.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cpu", help="Inference/training device (defaults to CPU; e.g. Colab GPU: 0).")
    parser.add_argument("--project", default="models/runs")
    parser.add_argument("--name", default="swimming_drowning")
    parser.add_argument("--resume", action="store_true", help="Resume from the last checkpoint in the selected run.")
    parser.add_argument("--skip-smoke-test", action="store_true", help="Skip the isolated, short training smoke test.")
    parser.add_argument("--smoke-test-only", action="store_true", help="Run validation and the one-epoch smoke test, then exit.")
    parser.add_argument("--smoke-fraction", type=float, default=0.02)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.image_size) <= 0 or args.patience < 0:
        parser.error("epochs, batch-size, and image-size must be positive; patience cannot be negative.")
    if not 0.0 < args.smoke_fraction <= 1.0:
        parser.error("smoke-fraction must be greater than 0 and at most 1.")

    data_path = _resolve(args.data)
    report = inspect_dataset(data_path)
    if not report["valid"]:
        print("Training stopped: dataset validation failed.")
        for issue in report["errors"]:
            print(f"  - {issue}")
        return 2

    log_path = _resolve(args.project) / "logs" / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    _configure_logging(log_path)
    try:
        from ultralytics import YOLO

        if args.resume:
            last_checkpoint = _resolve(args.project) / args.name / "weights" / "last.pt"
            if not last_checkpoint.is_file():
                raise FileNotFoundError(f"Cannot resume; last checkpoint was not found: {last_checkpoint}")
            model = YOLO(str(last_checkpoint))
            logging.info("Resuming training from %s", last_checkpoint)
            model.train(resume=True, device=args.device, workers=0, cache=False)
            _publish_checkpoints(_resolve(args.project), args.name)
            logging.info("Resumed training completed and checkpoints were published.")
            return 0

        if not args.skip_smoke_test:
            smoke_name = f"{args.name}_smoke_test"
            logging.info("Running one-epoch training smoke test on %.1f%% of the training data.", args.smoke_fraction * 100)
            smoke_model = YOLO(args.weights)
            _train(
                smoke_model,
                args,
                data_path,
                epochs=1,
                fraction=args.smoke_fraction,
                batch=args.batch_size,
                name=smoke_name,
                exist_ok=False,
                plots=False,
                save=True,
                verbose=True,
            )
            logging.info("Training smoke test completed.")
        if args.smoke_test_only:
            logging.info("Smoke-test-only mode completed; full training was not started.")
            return 0

        model = YOLO(args.weights)
        logging.info(
            "Starting training: device=%s epochs=%d batch=%d imgsz=%d workers=0 cache=False",
            args.device,
            args.epochs,
            args.batch_size,
            args.image_size,
        )
        results = _train(
            model,
            args,
            data_path,
            epochs=args.epochs,
            name=args.name,
            exist_ok=False,
            plots=True,
            save=True,
            verbose=True,
        )
        _publish_checkpoints(_resolve(args.project), args.name)
        logging.info("Training completed. Run results: %s", getattr(results, "save_dir", "see Ultralytics logs"))
        logging.info("Ultralytics saves best.pt, last.pt, results.csv, and results.png in the run directory.")
    except Exception:
        logging.exception("Training failed.")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
