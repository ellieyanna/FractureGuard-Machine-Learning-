"""The Gradio interface."""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr
import numpy as np

from fractureguard.config import AppConfig
from fractureguard.detector import Detection, FractureDetector, draw_detections
from fractureguard.metrics import load_report
from fractureguard.preprocessing import ImageError, load_image, preprocess, save_image

logger = logging.getLogger(__name__)

INTRO = """# 🦴 Bone Fracture Detection
Upload an image to detect bone fractures and view the detection results.

**Educational prototype only. Not a medical device, and not for diagnosis.**"""


def build_ui(detector: FractureDetector, config: AppConfig) -> gr.Blocks:
    """Build the interface around a loaded detector."""
    metrics = format_metrics(config)

    def detect_fracture(image_path: str | None) -> tuple[np.ndarray | None, str]:
        if image_path is None:
            return None, "Please upload an image first."
        try:
            image = preprocess(load_image(image_path), config.image_size)
            detections = detector.detect(image)
            output = draw_detections(image, detections)
            save_image(config.output_dir / f"{Path(image_path).stem}_detected.png", output)
        except ImageError:
            return None, "This file could not be read as an image. Try a PNG or JPEG."
        except Exception:
            logger.exception("Detection failed")
            return None, "Detection failed. See the server log for details."
        return output, f"{format_result(detections)}\n{metrics}"

    def clear() -> tuple[None, None, str]:
        return None, None, "Image cleared. Upload a new one."

    with gr.Blocks(title="FractureGuard") as demo:
        gr.Markdown(INTRO)
        # A file path with image_mode=None hands over the original file, so uploads go
        # through the same load_image() as the training data.
        image_input = gr.Image(type="filepath", image_mode=None, label="📤 Upload Image")
        image_output = gr.Image(label="🖼️ Detection Output", interactive=False)
        result_text = gr.Textbox(label="📊 Detection Result", lines=5, interactive=False)
        detect_button = gr.Button("🔍 Detect Fracture")
        clear_button = gr.Button("🗑️ Clear Image")

        detect_button.click(
            detect_fracture, inputs=image_input, outputs=[image_output, result_text]
        )
        clear_button.click(clear, outputs=[image_input, image_output, result_text])
    return demo


def format_result(detections: list[Detection]) -> str:
    """Describe the detections in one image."""
    if not detections:
        return "No Fracture\nNo detection."
    scores = ", ".join(f"{detection.confidence:.2f}" for detection in detections)
    return f"Fracture Detected\nConfidence: {scores}"


def format_metrics(config: AppConfig) -> str:
    """Describe the model's measured performance, or say that there is none."""
    report = load_report(config.metrics_report)
    if report is None:
        return "Precision, Recall, F1: not evaluated yet. Run scripts/evaluate.py."
    if not report.matches(config):
        return (
            "Precision, Recall, F1: the saved report is for different weights or settings. "
            "Run scripts/evaluate.py again."
        )
    metrics = report.image_level
    return (
        f"Model scores on {metrics.images} labelled test images:\n"
        f"Accuracy: {metrics.accuracy:.2f}\n"
        f"Precision: {metrics.precision:.2f}, Recall: {metrics.recall:.2f}, F1: {metrics.f1:.2f}"
    )
