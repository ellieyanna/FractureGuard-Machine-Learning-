"""Fine-tune YOLOv8 on a prepared dataset and install the best weights for the app.

Usage: python -m scripts.train --data data/prepared/dataset.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from fractureguard.config import PROJECT_ROOT, AppConfig, ConfigError, load_config
from fractureguard.dataset import DatasetError, load_dataset


def train(data_yaml: Path, config: AppConfig) -> Path:
    """Train with the configured hyperparameters and return the installed weights path."""
    dataset = load_dataset(data_yaml)
    missing = {"train", "val"} - set(dataset.splits)
    if missing:
        raise DatasetError(f"{data_yaml} must define these splits: {sorted(missing)}")
    if not set(config.fracture_classes) & set(dataset.names.values()):
        raise DatasetError(
            f"fracture_classes {list(config.fracture_classes)} matches none of the dataset's "
            f"classes {list(dataset.names.values())}. Update the config first."
        )

    from ultralytics import YOLO

    model = YOLO(config.train.base_weights)
    model.train(
        data=str(data_yaml.resolve()),
        epochs=config.train.epochs,
        batch=config.train.batch,
        seed=config.train.seed,
        imgsz=config.image_size,
        project=str(PROJECT_ROOT / "runs"),
        name="train",
    )
    config.weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model.trainer.best, config.weights)
    return config.weights


def main() -> None:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="prepared dataset YAML")
    parser.add_argument("--config", type=Path, help="settings file (default: configs/default.yaml)")
    args = parser.parse_args()
    try:
        weights = train(args.data, load_config(args.config))
    except (ConfigError, DatasetError) as error:
        sys.exit(f"Error: {error}")
    print(f"Best weights saved to {weights}")


if __name__ == "__main__":
    main()
