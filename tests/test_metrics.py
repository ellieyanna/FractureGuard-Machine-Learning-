from dataclasses import replace

import pytest

from fractureguard.config import AppConfig
from fractureguard.detector import Detection
from fractureguard.metrics import (
    EvaluationReport,
    compute_image_metrics,
    file_sha256,
    load_report,
)
from fractureguard.ui import format_metrics, format_result


@pytest.fixture
def config(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")
    return AppConfig(weights=weights, metrics_report=tmp_path / "reports" / "metrics.json")


@pytest.fixture
def report(config):
    return EvaluationReport(
        dataset="test data",
        split="test",
        weights_sha256=file_sha256(config.weights),
        confidence=config.confidence,
        iou=config.iou,
        image_size=config.image_size,
        image_level=compute_image_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0]),
        box_level={"map50": 0.5},
    )


def test_image_metrics_match_a_hand_count(report):
    # 2 true positives, 1 false positive, 1 false negative, 1 true negative.
    metrics = report.image_level
    assert metrics.accuracy == pytest.approx(3 / 5)
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert (metrics.images, metrics.fracture_images) == (5, 3)


@pytest.mark.parametrize(("truth", "predicted"), [([], []), ([1], [1, 0])])
def test_image_metrics_reject_bad_input(truth, predicted):
    with pytest.raises(ValueError):
        compute_image_metrics(truth, predicted)


def test_report_survives_a_round_trip(report, config):
    report.save(config.metrics_report)
    assert load_report(config.metrics_report) == report


def test_ui_shows_only_metrics_that_match_the_model(report, config):
    assert "not evaluated yet" in format_metrics(config)
    report.save(config.metrics_report)
    assert "Precision: 0.67, Recall: 0.67, F1: 0.67" in format_metrics(config)
    assert "different weights or settings" in format_metrics(replace(config, confidence=0.6))
    config.weights.write_bytes(b"other weights")
    assert "different weights or settings" in format_metrics(config)


def test_result_text_uses_the_presentation_wording():
    found = Detection(label="fracture", confidence=0.66, box=(0, 0, 1, 1))
    assert format_result([found]) == "Fracture Detected\nConfidence: 0.66"
    assert format_result([]) == "No Fracture\nNo detection."
