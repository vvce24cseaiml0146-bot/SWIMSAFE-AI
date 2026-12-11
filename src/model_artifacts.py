
"""Truthful discovery and validation of local model-training artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.utils import PROJECT_ROOT


@dataclass(frozen=True)
class ModelArtifact:
    path: Path | None
    status: str
    is_smoke_test: bool = False
    run_directory: Path | None = None
    is_training_checkpoint: bool = False
    training_status: str | None = None


def get_training_status(run_directory: Path) -> str:
    """Determine training status from actual YOLO training artifacts."""

    weights_dir = run_directory / "weights"
    has_checkpoint = any(
        (weights_dir / name).is_file()
        for name in ("best.pt", "last.pt")
    )

    results_file = run_directory / "results.csv"
    args_file = run_directory / "args.yaml"

    # Check whether the configured number of epochs was completed.
    if results_file.is_file() and args_file.is_file() and has_checkpoint:
        try:
            with args_file.open("r", encoding="utf-8") as file:
                training_args = yaml.safe_load(file) or {}

            total_epochs = int(training_args.get("epochs", 0))

            with results_file.open("r", encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))

            if rows and total_epochs > 0:
                completed_epoch = int(float(rows[-1]["epoch"])) + 1

                if completed_epoch >= total_epochs:
                    return "Training completed"

                return (
                    f"Training in progress ({completed_epoch}/{total_epochs} epochs)"
                )

        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            pass

    if has_checkpoint:
        return "Checkpoint available — training completion not verified"

    if run_directory.exists():
        return "Training interrupted / checkpoint unavailable"

    return "Not trained"


def discover_model_artifact(
    include_smoke_test: bool = False,
) -> ModelArtifact:
    """Prefer published or full-training weights; expose smoke weights only on request."""

    models = PROJECT_ROOT / "models"
    runs = models / "runs"

    full_runs = (
        [
            path
            for path in runs.iterdir()
            if path.is_dir() and "smoke" not in path.name.lower()
        ]
        if runs.is_dir()
        else []
    )

    newest_run = (
        max(full_runs, key=lambda path: path.stat().st_mtime)
        if full_runs
        else None
    )

    training_status = (
        get_training_status(newest_run)
        if newest_run is not None
        else "Not trained"
    )

    published = models / "best.pt"

    if published.is_file():
        return ModelArtifact(
            path=published,
            status="Training completed",
            run_directory=models,
            training_status=(
                "Training completed"
                if training_status == "Not trained"
                else training_status
            ),
        )

    candidates: list[tuple[float, bool, float, Path]] = []

    if runs.is_dir():
        for checkpoint in runs.glob("*/weights/*.pt"):
            if checkpoint.name not in {"best.pt", "last.pt"}:
                continue

            run_directory = checkpoint.parent.parent

            if "smoke" not in run_directory.name.lower():
                candidates.append(
                    (
                        run_directory.stat().st_mtime,
                        checkpoint.name == "best.pt",
                        checkpoint.stat().st_mtime,
                        checkpoint,
                    )
                )

    if candidates:
        _, _, _, checkpoint = max(
            candidates,
            key=lambda item: item[:3],
        )

        run_directory = checkpoint.parent.parent
        status = get_training_status(run_directory)

        return ModelArtifact(
            path=checkpoint,
            status=status,
            run_directory=run_directory,
            is_training_checkpoint=status != "Training completed",
            training_status=status,
        )

    if include_smoke_test and runs.is_dir():
        smoke_checkpoints = [
            checkpoint
            for checkpoint in runs.glob("*/weights/best.pt")
            if "smoke" in checkpoint.parent.parent.name.lower()
        ]

        if smoke_checkpoints:
            checkpoint = max(
                smoke_checkpoints,
                key=lambda path: path.stat().st_mtime,
            )

            return ModelArtifact(
                path=checkpoint,
                status="Smoke-test model available",
                is_smoke_test=True,
                run_directory=checkpoint.parent.parent,
                training_status=training_status,
            )

    if newest_run is not None:
        return ModelArtifact(
            path=None,
            status=training_status,
            run_directory=newest_run,
            training_status=training_status,
        )

    return ModelArtifact(
        path=None,
        status="Not trained",
        run_directory=runs if runs.is_dir() else None,
        training_status="Not trained",
    )


def checkpoint_label(artifact: ModelArtifact) -> str:
    if artifact.path is None:
        return artifact.status

    prefix = (
        "Smoke test only — "
        if artifact.is_smoke_test
        else "Full-training checkpoint — "
    )

    return f"{prefix}{artifact.path.relative_to(PROJECT_ROOT)}"
