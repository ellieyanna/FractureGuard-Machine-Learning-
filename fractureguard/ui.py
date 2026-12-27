"""The Gradio interface."""

from __future__ import annotations

import logging

import gradio as gr
import numpy as np

from fractureguard.config import AppConfig
from fractureguard.detector import Detection, FractureDetector, draw_detections
from fractureguard.metrics import load_report
from fractureguard.preprocessing import ImageError, load_image, preprocess

logger = logging.getLogger(__name__)

INTRO = """# 🦴 FractureGuard
Upload an X-ray image to look for possible bone fractures.

**Educational prototype only. Not a medical device, and not for diagnosis.**"""


def build_ui(detector: FractureDetector, config: AppConfig) -> gr.Blocks:
    """Build the interface around a loaded detector."""

    def detect_fracture(image_path: str | None) -> tuple[np.ndarray | None, str]:
        if image_path is None:
            return None, "Please upload an image first."
        try:
            image = preprocess(load_image(image_path), config.image_size)
            detections = detector.detect(image)
        except ImageError:
            return None, "This file could not be read as an image. Try a PNG or JPEG."
        except Exception:
            logger.exception("Detection failed")
            return None, "Detection failed. See the server log for details."
        return draw_detections(image, detections), format_result(detections)

    def clear() -> tuple[None, None, str]:
        return None, None, "Image cleared. Upload a new one."

    with gr.Blocks(title="FractureGuard") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            # A file path with image_mode=None hands over the original file, so uploads
            # go through the same load_image() as the training data.
            image_input = gr.Image(type="filepath", image_mode=None, label="📤 Upload Image")
            image_output = gr.Image(label="🖼️ Detection Output", interactive=False)
        result_text = gr.Textbox(label="📊 Detection Result", lines=3, interactive=False)
        with gr.Row():
            detect_button = gr.Button("🔍 Detect Fracture", variant="primary")
            clear_button = gr.Button("🗑️ Clear Image")
        gr.Markdown(format_metrics(config))

        detect_button.click(
            detect_fracture, inputs=image_input, outputs=[image_output, result_text]
        )
        clear_button.click(clear, outputs=[image_input, image_output, result_text])
    return demo


def format_result(detections: list[Detection]) -> str:
    """Describe the detections in one image."""
    if not detections:
        return "No fracture detected. This does not rule one out."
    lines = [f"Possible fracture detected: {len(detections)} region(s)"]
    lines += [f"- {d.label}, confidence {d.confidence:.2f}" for d in detections]
    return "\n".join(lines)


def format_metrics(config: AppConfig) -> str:
    """Describe the model's measured performance, or say that there is none."""
    report = load_report(config.metrics_report)
    if report is None:
        return "**Model metrics:** not evaluated yet. Run `python -m scripts.evaluate`."
    if not report.matches(config):
        return (
            "**Model metrics:** the saved report is for different weights or settings. "
            "Run `python -m scripts.evaluate` again."
        )
    metrics = report.image_level
    return (
        f"**Model metrics** (measured on {metrics.images} images, {report.dataset}, "
        f"`{report.split}` split): Precision {metrics.precision:.2f} · "
        f"Recall {metrics.recall:.2f} · F1 {metrics.f1:.2f}"
    )
