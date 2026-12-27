"""Run detection on image files and save annotated copies.

Usage: python -m scripts.predict xray1.png xray2.jpg --output outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fractureguard.config import ConfigError, load_config
from fractureguard.detector import FractureDetector, ModelError, draw_detections
from fractureguard.preprocessing import ImageError, load_image, preprocess, save_image


def main() -> None:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, help="folder for results (default: outputs)")
    parser.add_argument("--config", type=Path, help="settings file (default: configs/default.yaml)")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        detector = FractureDetector.from_config(config)
        for path in args.images:
            image = preprocess(load_image(path), config.image_size)
            detections = detector.detect(image)
            target = (args.output or config.output_dir) / f"{path.stem}_detected.png"
            save_image(target, draw_detections(image, detections))
            print(f"{path.name}: {len(detections)} possible fracture(s) -> {target}")
    except (ConfigError, ImageError, ModelError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
