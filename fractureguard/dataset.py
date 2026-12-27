"""Helpers for datasets in the Ultralytics YOLO detection layout.

Each image under an ``images`` folder has a matching ``.txt`` file under a sibling
``labels`` folder, holding one ``class x_center y_center width height`` line per box.
An image with no label file is background: it contains no fracture.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


class DatasetError(ValueError):
    """Raised when a dataset is missing files or is not laid out as expected."""


@dataclass(frozen=True)
class Dataset:
    """Class names, and the image folder of each available split."""

    names: dict[int, str]
    splits: dict[str, Path]

    def images(self, split: str) -> list[Path]:
        """Return the sorted image paths of one split."""
        if split not in self.splits:
            raise DatasetError(f"Split '{split}' is not defined. Available: {list(self.splits)}")
        folder = self.splits[split]
        images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise DatasetError(f"No images found for split '{split}' in {folder}")
        return images


def load_dataset(yaml_path: str | Path) -> Dataset:
    """Read an Ultralytics dataset YAML file."""
    yaml_path = Path(yaml_path).resolve()
    try:
        content = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names = content["names"]
    except FileNotFoundError as error:
        raise DatasetError(f"Dataset file not found: {yaml_path}") from error
    except (yaml.YAMLError, KeyError, TypeError) as error:
        raise DatasetError(f"{yaml_path} is not a valid dataset file: {error!r}") from error

    root = yaml_path.parent / (content.get("path") or "")
    splits: dict[str, Path] = {}
    for split in SPLITS:
        value = content.get(split)
        if not value:
            continue
        if not isinstance(value, str) or not (root / value).is_dir():
            raise DatasetError(f"'{split}' must be a folder, but {root / str(value)} is not one.")
        splits[split] = (root / value).resolve()

    pairs = names.items() if isinstance(names, dict) else enumerate(names)
    return Dataset(names={int(key): str(name) for key, name in pairs}, splits=splits)


def label_path(image_path: Path) -> Path:
    """Return the label file for an image: ``.../images/a.png`` -> ``.../labels/a.txt``."""
    parts = list(image_path.parts)
    if "images" not in parts:
        raise DatasetError(f"Image is not inside an 'images' folder: {image_path}")
    last = len(parts) - 1 - parts[::-1].index("images")
    parts[last] = "labels"
    return Path(*parts).with_suffix(".txt")


def has_label(image_path: Path, class_ids: Iterable[int]) -> bool:
    """Return True if the image has at least one box belonging to ``class_ids``."""
    path = label_path(image_path)
    if not path.is_file():
        return False
    wanted = set(class_ids)
    lines = path.read_text(encoding="utf-8").splitlines()
    return any(int(float(line.split()[0])) in wanted for line in lines if line.strip())
