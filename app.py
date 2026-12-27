"""Start the FractureGuard web app (YOLOv8 and Gradio).

Usage: python app.py [--config configs/sample.yaml]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from fractureguard.config import ConfigError, load_config
from fractureguard.detector import FractureDetector, ModelError
from fractureguard.ui import build_ui


def main() -> None:
    """Load the settings and model, then serve the interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help="settings file (default: configs/default.yaml)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()
    try:
        config = load_config(args.config)
        detector = FractureDetector.from_config(config)
    except (ConfigError, ModelError) as error:
        sys.exit(f"Error: {error}")

    build_ui(detector, config).launch(
        server_name=os.getenv("FRACTUREGUARD_HOST", "127.0.0.1"),
        server_port=int(os.getenv("FRACTUREGUARD_PORT", "7860")),
    )


if __name__ == "__main__":
    main()
