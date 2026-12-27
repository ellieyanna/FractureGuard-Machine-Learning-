"""Typed configuration, loaded from YAML with optional environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters used by ``scripts/train.py``."""

    base_weights: str = "yolov8m.pt"
    epochs: int = 50
    batch: int = 16
    seed: int = 42


@dataclass(frozen=True)
class AppConfig:
    """Settings shared by the UI and the scripts.

    Relative paths are resolved against the project root, so commands behave the
    same whatever directory they are run from.
    """

    weights: Path = PROJECT_ROOT / "models" / "fractureguard.pt"
    metrics_report: Path = PROJECT_ROOT / "reports" / "metrics.json"
    output_dir: Path = PROJECT_ROOT / "outputs"
    fracture_classes: tuple[str, ...] = ("fracture",)
    image_size: int = 640
    confidence: float = 0.3
    iou: float = 0.5
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        if not self.fracture_classes:
            raise ConfigError("fracture_classes must list at least one class name.")
        if self.image_size <= 0 or self.image_size % 32:
            raise ConfigError("image_size must be a positive multiple of 32 (YOLO stride).")
        for name in ("confidence", "iou"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ConfigError(f"{name} must be between 0 and 1.")


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load settings from YAML.

    The file is ``path``, else ``$FRACTUREGUARD_CONFIG``, else ``configs/default.yaml``.
    ``$FRACTUREGUARD_WEIGHTS`` overrides the weights path from the file.
    """
    config_path = _from_root(path or os.getenv("FRACTUREGUARD_CONFIG") or DEFAULT_CONFIG_PATH)
    try:
        values: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as error:
        raise ConfigError(f"Config file not found: {config_path}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Config file is not valid YAML: {config_path}\n{error}") from error

    if weights := os.getenv("FRACTUREGUARD_WEIGHTS"):
        values["weights"] = weights

    try:
        for key in ("weights", "metrics_report", "output_dir"):
            if key in values:
                values[key] = _from_root(values[key])
        if "fracture_classes" in values:
            values["fracture_classes"] = tuple(values["fracture_classes"])
        if "train" in values:
            values["train"] = TrainConfig(**values["train"])
        return AppConfig(**values)
    except TypeError as error:  # Unknown key or wrong value type.
        raise ConfigError(f"Invalid setting in {config_path}: {error}") from error


def _from_root(path: str | Path) -> Path:
    """Resolve ``path`` against the project root unless it is already absolute."""
    return PROJECT_ROOT / Path(path).expanduser()
