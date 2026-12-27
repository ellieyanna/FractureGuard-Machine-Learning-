from types import SimpleNamespace

import cv2
import numpy as np
import pytest


class FakeBoxes:
    def __init__(self, rows):
        rows = np.array(rows, dtype=float).reshape(-1, 6)
        self.xyxy, self.conf, self.cls = rows[:, :4], rows[:, 4], rows[:, 5]


class FakeYolo:
    """Stands in for ultralytics.YOLO. Rows are (x1, y1, x2, y2, confidence, class_id)."""

    def __init__(self, names, rows=()):
        self.names = names
        self.rows = rows
        self.calls = []

    def predict(self, image, **options):
        self.calls.append((image, options))
        return [SimpleNamespace(boxes=FakeBoxes(self.rows))]


@pytest.fixture
def fake_yolo():
    return FakeYolo


@pytest.fixture
def xray():
    """A synthetic low-contrast image. It is not a real X-ray."""
    image = np.full((120, 80, 3), 60, dtype=np.uint8)
    cv2.rectangle(image, (30, 10), (50, 110), (90, 90, 90), -1)
    return image
