"""A thin wrapper around an Ultralytics YOLOv8 model trained to find fractures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fractureguard.config import AppConfig

BOX_COLOR = (255, 64, 64)
TEXT_COLOR = (255, 255, 255)


class ModelError(RuntimeError):
    """Raised when the weights are missing, unreadable or not a fracture model."""


@dataclass(frozen=True)
class Detection:
    """One detected fracture. ``box`` is (x1, y1, x2, y2) in pixels."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]


class FractureDetector:
    """Finds fractures in images that have already been preprocessed."""

    def __init__(self, model: Any, config: AppConfig) -> None:
        """Wrap a loaded YOLO model, checking that it knows the fracture classes.

        Without this check, a general-purpose COCO model would load happily and any
        object it recognised in an X-ray would be reported as a fracture.
        """
        self.model = model
        self._config = config
        self._class_ids = [
            class_id for class_id, name in model.names.items() if name in config.fracture_classes
        ]
        if not self._class_ids:
            raise ModelError(
                f"These weights have no class named {list(config.fracture_classes)}. "
                "Use weights trained on fracture labels, or update fracture_classes in the config."
            )

    @classmethod
    def from_config(cls, config: AppConfig) -> FractureDetector:
        """Load the weights named in the config."""
        # Checked first because YOLO() tries to download some missing files by name.
        if not Path(config.weights).is_file():
            raise ModelError(
                f"Model weights not found: {config.weights}. Create them with scripts/train.py."
            )

        from ultralytics import YOLO  # Imported here because it is slow to load.

        try:
            model = YOLO(str(config.weights))
            return cls(model, config)
        except ModelError:
            raise
        except Exception as error:  # Corrupt files raise many different types.
            raise ModelError(f"Could not load weights {config.weights}: {error}") from error

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the fractures found in a preprocessed RGB image, best first."""
        result = self.model.predict(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),  # Ultralytics expects BGR arrays.
            imgsz=self._config.image_size,
            conf=self._config.confidence,
            iou=self._config.iou,
            classes=self._class_ids,
            verbose=False,
        )[0]
        detections = [
            Detection(
                label=self.model.names[int(class_id)],
                confidence=float(confidence),
                box=tuple(round(value) for value in box),
            )
            for box, confidence, class_id in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.cls.tolist(),
                strict=True,
            )
        ]
        return sorted(detections, key=lambda detection: detection.confidence, reverse=True)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of ``image`` with labelled bounding boxes drawn on it."""
    canvas = image.copy()
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        text = f"{detection.label} {detection.confidence:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
        # Keep the caption inside the image when the box touches its top edge.
        text_y = max(y1 - 4, text_height + 4)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.rectangle(
            canvas, (x1, text_y - text_height - 4), (x1 + text_width, text_y + 4), BOX_COLOR, -1
        )
        cv2.putText(canvas, text, (x1, text_y), font, scale, TEXT_COLOR, thickness, cv2.LINE_AA)
    return canvas
