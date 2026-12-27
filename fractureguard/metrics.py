"""Image-level metrics, and the evaluation report shown in the app.

Precision, recall and F1 describe a model over a labelled dataset. They cannot be
computed for a single unlabelled upload, so the app only ever displays figures that
``scripts/evaluate.py`` measured and saved with these functions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from fractureguard.config import AppConfig


@dataclass(frozen=True)
class ImageMetrics:
    """How well "does this image contain a fracture?" was answered."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    images: int
    fracture_images: int


@dataclass(frozen=True)
class EvaluationReport:
    """Measured metrics, plus the settings they are valid for."""

    dataset: str
    split: str
    weights_sha256: str
    confidence: float
    iou: float
    image_size: int
    image_level: ImageMetrics
    box_level: dict[str, float]

    def matches(self, config: AppConfig) -> bool:
        """Return True if the report was made with the configured weights and settings."""
        return (
            (self.confidence, self.iou, self.image_size)
            == (config.confidence, config.iou, config.image_size)
            and config.weights.is_file()
            and self.weights_sha256 == file_sha256(config.weights)
        )

    def save(self, path: Path) -> None:
        """Write the report as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


def compute_image_metrics(ground_truth: Sequence[int], predictions: Sequence[int]) -> ImageMetrics:
    """Compare binary labels, where 1 means the image contains a fracture."""
    if not ground_truth or len(ground_truth) != len(predictions):
        raise ValueError("ground_truth and predictions must be non-empty and of equal length.")
    return ImageMetrics(
        accuracy=float(accuracy_score(ground_truth, predictions)),
        precision=float(precision_score(ground_truth, predictions, zero_division=0)),
        recall=float(recall_score(ground_truth, predictions, zero_division=0)),
        f1=float(f1_score(ground_truth, predictions, zero_division=0)),
        images=len(ground_truth),
        fracture_images=sum(ground_truth),
    )


def load_report(path: Path) -> EvaluationReport | None:
    """Read a saved report, or return None if it is missing or unreadable."""
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
        values["image_level"] = ImageMetrics(**values["image_level"])
        return EvaluationReport(**values)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest that identifies a weights file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
