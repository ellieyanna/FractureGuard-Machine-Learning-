"""Preprocess a YOLO detection dataset the same way the app preprocesses uploads.

Usage: python -m scripts.prepare_dataset --data path/to/dataset.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

from fractureguard.config import PROJECT_ROOT, ConfigError, load_config
from fractureguard.dataset import DatasetError, label_path, load_dataset
from fractureguard.preprocessing import ImageError, load_image, preprocess, save_image


def prepare_dataset(source_yaml: Path, output_dir: Path, image_size: int) -> Path:
    """Write preprocessed images and copied labels; return the new dataset YAML path."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DatasetError(f"Output folder is not empty: {output_dir}")

    dataset = load_dataset(source_yaml)
    for split, source_dir in dataset.splits.items():
        images = dataset.images(split)
        labelled = 0
        for image_path in images:
            # Keep the old suffix in the name so a.jpg and a.png do not collide.
            relative = image_path.relative_to(source_dir)
            name = f"{relative.stem}_{relative.suffix[1:].lower()}"
            target = output_dir / "images" / split / relative.parent / f"{name}.png"
            save_image(target, preprocess(load_image(image_path), image_size))

            source_label = label_path(image_path)
            if source_label.is_file():
                target_label = output_dir / "labels" / split / relative.parent / f"{name}.txt"
                target_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_label, target_label)
                labelled += 1
        if not labelled:
            raise DatasetError(f"No label files found for split '{split}'. Boxes are required.")
        print(f"{split}: {len(images)} images, {labelled} with a label file")

    output_yaml = output_dir / "dataset.yaml"
    content = {split: f"images/{split}" for split in dataset.splits} | {"names": dataset.names}
    output_yaml.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return output_yaml


def main() -> None:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="source dataset YAML")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "prepared")
    parser.add_argument("--config", type=Path, help="settings file (default: configs/default.yaml)")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        output_yaml = prepare_dataset(args.data, args.output, config.image_size)
    except (ConfigError, DatasetError, ImageError) as error:
        sys.exit(f"Error: {error}")
    print(f"Prepared dataset: {output_yaml}")


if __name__ == "__main__":
    main()
