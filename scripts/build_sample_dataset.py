"""Pick a small, balanced sample from the FracAtlas archive.

The sample in ``sample_data`` was made with this script. You only need to run it to
change the sample. Download FracAtlas.zip from https://doi.org/10.6084/m9.figshare.22363012

Usage: python -m scripts.build_sample_dataset --archive FracAtlas.zip --output data/sample
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import yaml

from fractureguard.config import PROJECT_ROOT
from fractureguard.dataset import DatasetError

# Images of each kind (with and without a fracture) per split.
SAMPLE_SIZES = {"train": 30, "val": 10, "test": 10}
SPLIT_FILES = {"train": "train.csv", "val": "valid.csv", "test": "test.csv"}


def pick_evenly(items: list[str], count: int) -> list[str]:
    """Return ``count`` items spread evenly over the list.

    Neighbouring FracAtlas images are often views of the same patient, so spreading
    the picks gives a more varied sample than taking the first few.
    """
    if len(items) < count:
        raise DatasetError(f"Needed {count} images but found only {len(items)}.")
    return [items[index * len(items) // count] for index in range(count)]


def build_sample(archive_path: Path, output_dir: Path) -> None:
    """Copy the chosen images and labels, and write the dataset YAML file."""
    if (output_dir / "images").exists():
        raise DatasetError(f"Output folder already contains images: {output_dir}")

    with ZipFile(archive_path) as archive:
        members = {PurePosixPath(name).name: name for name in archive.namelist()}

        def read_ids(csv_name: str) -> list[str]:
            text = archive.read(members[csv_name]).decode("utf-8-sig")
            return sorted(row["image_id"] for row in csv.DictReader(io.StringIO(text)))

        def drop_damaged(names: list[str]) -> list[str]:
            # A complete JPEG ends with this marker. A few FracAtlas files are cut short.
            return [name for name in names if archive.read(members[name]).endswith(b"\xff\xd9")]

        normal = sorted(
            PurePosixPath(name).name
            for name in archive.namelist()
            if "/Non_fractured/" in name and name.endswith(".jpg")
        )
        for split, count in SAMPLE_SIZES.items():
            # FracAtlas only splits its fracture images, using separate ID ranges. Taking
            # normal images from the same ranges keeps the splits apart.
            fractured = read_ids(SPLIT_FILES[split])
            in_range = [name for name in normal if fractured[0] <= name <= fractured[-1]]
            fractured, in_range = drop_damaged(fractured), drop_damaged(in_range)
            for name in pick_evenly(fractured, count) + pick_evenly(in_range, count):
                label = f"{Path(name).stem}.txt"
                _write(output_dir / "images" / split / name, archive.read(members[name]))
                _write(output_dir / "labels" / split / label, archive.read(members[label]))
            print(f"{split}: {count} with a fracture, {count} without")

    content = {split: f"images/{split}" for split in SAMPLE_SIZES} | {"names": {0: "fracture"}}
    _write(output_dir / "dataset.yaml", yaml.safe_dump(content, sort_keys=False).encode())


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main() -> None:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, required=True, help="path to FracAtlas.zip")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "sample_data")
    args = parser.parse_args()
    try:
        build_sample(args.archive, args.output)
    except (OSError, BadZipFile, KeyError, DatasetError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
