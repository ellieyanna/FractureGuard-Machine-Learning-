"""Measure the trained model on labelled data and save the report the app displays.

Usage: python -m scripts.evaluate --data data/prepared/dataset.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from fractureguard.config import PROJECT_ROOT, AppConfig, ConfigError, load_config
from fractureguard.dataset import SPLITS, DatasetError, has_label, load_dataset
from fractureguard.detector import FractureDetector, ModelError
from fractureguard.metrics import EvaluationReport, compute_image_metrics, file_sha256
from fractureguard.preprocessing import ImageError, load_image


def evaluate(data_yaml: Path, split: str, dataset_name: str, config: AppConfig) -> EvaluationReport:
    """Evaluate the configured weights on one split of a prepared dataset."""
    dataset = load_dataset(data_yaml)
    images = dataset.images(split)
    class_ids = [i for i, name in dataset.names.items() if name in config.fracture_classes]
    if not class_ids:
        raise DatasetError(f"The dataset has no class named {list(config.fracture_classes)}.")

    detector = FractureDetector.from_config(config)

    # Image level: did the model flag the images that contain a fracture?
    ground_truth = [int(has_label(path, class_ids)) for path in images]
    if not any(ground_truth):
        raise DatasetError(f"Split '{split}' has no fracture labels to evaluate against.")
    predictions = [int(bool(detector.detect(load_image(path)))) for path in images]

    # Box level: did the boxes land in the right place? Covers every dataset class.
    boxes = detector.model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=config.image_size,
        project=str(PROJECT_ROOT / "runs"),
        name="evaluate",
    ).box

    return EvaluationReport(
        dataset=dataset_name,
        split=split,
        weights_sha256=file_sha256(config.weights),
        confidence=config.confidence,
        iou=config.iou,
        image_size=config.image_size,
        image_level=compute_image_metrics(ground_truth, predictions),
        box_level={
            "precision": float(boxes.mp),
            "recall": float(boxes.mr),
            "map50": float(boxes.map50),
            "map50_95": float(boxes.map),
        },
    )


def main() -> None:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="prepared dataset YAML")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--name", default="custom dataset", help="dataset name for the report")
    parser.add_argument("--config", type=Path, help="settings file (default: configs/default.yaml)")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        report = evaluate(args.data, args.split, args.name, config)
    except (ConfigError, DatasetError, ImageError, ModelError) as error:
        sys.exit(f"Error: {error}")
    report.save(config.metrics_report)
    print(json.dumps(asdict(report), indent=2))
    print(f"Report saved to {config.metrics_report}")


if __name__ == "__main__":
    main()
