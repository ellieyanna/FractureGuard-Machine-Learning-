"""Image loading and preprocessing.

The same functions prepare the training data and serve the app, so the model sees
identically processed images in both. Images are RGB ``uint8`` arrays throughout;
the BGR layout used by OpenCV never leaves this module's load and save helpers.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class ImageError(ValueError):
    """Raised when an image cannot be read, processed or written."""


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as an RGB ``uint8`` array of shape (height, width, 3)."""
    try:
        # imdecode rather than imread: imread fails on non-ASCII paths on Windows.
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise ImageError(f"Could not read image file: {path}") from error

    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ImageError(f"Not a supported image file: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Write an RGB image, creating parent folders. The suffix sets the format."""
    path = Path(path)
    try:
        encoded, buffer = cv2.imencode(path.suffix, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    except cv2.error as error:
        raise ImageError(f"Unsupported output format: {path.name}") from error
    if not encoded:
        raise ImageError(f"Could not encode image: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(path)


def resize(image: np.ndarray, size: int) -> np.ndarray:
    """Stretch an image to ``size`` x ``size``.

    Aspect ratio is not preserved. Normalised YOLO labels remain valid, because
    boxes stretch together with the image.
    """
    return cv2.resize(image, (size, size))


def equalize_luminance(image: np.ndarray) -> np.ndarray:
    """Boost contrast by equalising the histogram of the Y (luminance) channel."""
    yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)


def preprocess(image: np.ndarray, size: int = 640) -> np.ndarray:
    """Run the full pipeline on an RGB image: resize, then equalise contrast."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ImageError(
            f"Expected an RGB uint8 image, got shape {image.shape} and type {image.dtype}."
        )
    return equalize_luminance(resize(image, size))
