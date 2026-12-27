import numpy as np
import pytest

from fractureguard.config import AppConfig
from fractureguard.detector import FractureDetector, ModelError, draw_detections


def test_rejects_models_without_a_fracture_class(fake_yolo):
    coco_like = fake_yolo({0: "person", 79: "toothbrush"})
    with pytest.raises(ModelError, match="no class named"):
        FractureDetector(coco_like, AppConfig())


def test_missing_weights_give_a_clear_error(tmp_path):
    with pytest.raises(ModelError, match="not found"):
        FractureDetector.from_config(AppConfig(weights=tmp_path / "missing.pt"))


def test_detect_sorts_results_and_passes_settings(fake_yolo):
    rows = [(1, 2, 30, 40, 0.4, 1), (5, 6, 50, 60, 0.9, 1)]
    model = fake_yolo({0: "normal", 1: "fracture"}, rows)
    red = np.zeros((64, 64, 3), dtype=np.uint8)
    red[..., 0] = 255

    detections = FractureDetector(model, AppConfig()).detect(red)

    assert [d.confidence for d in detections] == [0.9, 0.4]
    assert detections[0].label == "fracture"
    assert detections[0].box == (5, 6, 50, 60)
    image, options = model.calls[0]
    assert options["classes"] == [1]
    assert (options["conf"], options["iou"], options["imgsz"]) == (0.3, 0.5, 640)
    assert image[0, 0].tolist() == [0, 0, 255]  # Passed to YOLO as BGR.


def test_draw_detections_returns_a_changed_copy(fake_yolo):
    model = fake_yolo({0: "fracture"}, [(5, 0, 50, 60, 0.9, 0)])
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    drawn = draw_detections(image, FractureDetector(model, AppConfig()).detect(image))
    assert drawn.any()
    assert not image.any()
