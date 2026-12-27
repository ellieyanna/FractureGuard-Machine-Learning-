# FractureGuard

**Automated Bone Fracture Detection in X-Ray Imaging with YOLOv8**

FractureGuard began as a machine learning course project at the University of the Cordilleras. This repository is a rebuild of that prototype, with modular code, real training and evaluation scripts, and tests.

> **Not a medical device.** This is an educational portfolio prototype. Do not use it to diagnose, rule out or treat an injury.

## Background

- Bone fractures require prompt and accurate diagnosis.
- Reading X-rays is time-consuming and subject to human error.
- New tools could help make it more accurate and efficient.

## Objectives

1. Develop a YOLO-based model
2. Evaluate model accuracy
3. Implement using Google Colab

## Conceptual framework

```mermaid
flowchart LR
    A[User Upload] --> B[Image Processing] --> C[Fracture Detection] --> D[Output]
```

## Implementation

**Model:** YOLOv8, through the Ultralytics library.

**Interface:** built with Gradio, with buttons to detect fractures and clear the image.

**Image processing:**

1. Color conversion: BGR to RGB
2. Image resizing: 640 x 640
3. Contrast improvement: histogram equalization on the luminance channel

**Performance metrics**, measured on labelled test images:

- Precision: how many detected fractures are real
- Recall: how many real fractures are detected
- F1 score: the balance between precision and recall

**Output:** the processed image with bounding boxes and confidence scores, also saved to `outputs/`.

## Project status

| Part | Status |
| --- | --- |
| Preprocessing, detection, web app, training and evaluation code | Working, with automated tests |
| Sample data | 100 labelled X-rays from FracAtlas, in `sample_data/` |
| Trained fracture weights | Not included. `configs/sample.yaml` has settings to train a small demo model |

## Future directions

- Improve the model with larger and more diverse datasets
- Encourage collaboration between AI tools and healthcare practitioners
