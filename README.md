# FractureGuard

Bone fracture detection in X-ray images with YOLO and a Gradio web interface.

FractureGuard began as a machine learning course project at the University of the Cordilleras. This repository is a rebuild of that prototype, with modular code, real training and evaluation scripts, and tests.

> **Not a medical device.** This is an educational portfolio prototype. Do not use it to diagnose, rule out or treat an injury.

## Project status

| Part | Status |
| --- | --- |
| Preprocessing, detection, web app, training and evaluation code | Working, with automated tests |
| Sample data | 100 labelled X-rays from FracAtlas, in `sample_data/` |
| Trained fracture weights | Not included. The quick demo trains a small one |
| Measured performance | Demo model only, and it is poor. See [Results](#results) |

## How it works

```mermaid
flowchart LR
    A[Upload X-ray] --> B[Preprocess]
    B --> C[YOLO detection]
    C --> D[Boxes and confidence scores]
    E[Labelled dataset] --> F[Prepare: same preprocessing]
    F --> G[Train]
    G -->|weights| C
    F --> H[Evaluate]
    G --> H
    H -->|metrics.json| D
```

Preprocessing converts the image to RGB, resizes it to 640 x 640, and equalises the histogram of its luminance (Y) channel to raise contrast. Training images go through the same steps, so the model sees the same kind of input in training and in the app.

The app refuses weights that have no fracture class. This stops a general-purpose YOLO model from reporting everyday objects as fractures.

## Project structure

```text
app.py                      Starts the web app
fractureguard/
  config.py                 Typed settings, loaded from YAML
  preprocessing.py          Image loading, resizing and contrast
  detector.py               YOLO wrapper and box drawing
  metrics.py                Precision, recall, F1 and the saved report
  dataset.py                Reads YOLO-format datasets
  ui.py                     Gradio interface
scripts/
  prepare_dataset.py        Preprocesses a labelled dataset
  train.py                  Fine-tunes YOLO
  evaluate.py               Measures the model and saves the report
  predict.py                Annotates image files from the command line
  build_sample_dataset.py   Recreates sample_data from the FracAtlas archive
configs/                    Default and demo settings, and a dataset template
sample_data/                100 labelled X-rays (CC BY 4.0)
notebooks/train_colab.ipynb Runs the same scripts on a Colab GPU
tests/                      Unit tests, which need no trained weights
```

## Setup

You need Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick demo

This trains a small model on the bundled X-rays in about 4 minutes on a laptop CPU. Expect poor detections: 60 training images are enough to show the pipeline, not to find fractures reliably.

```bash
python -m scripts.prepare_dataset --data sample_data/dataset.yaml --config configs/sample.yaml
python -m scripts.train --data data/prepared/dataset.yaml --config configs/sample.yaml
python -m scripts.evaluate --data data/prepared/dataset.yaml --config configs/sample.yaml --name "FracAtlas sample (sample_data)"
python app.py --config configs/sample.yaml
```

Delete `data/prepared` before you prepare another dataset.

## Train a full model

The full [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012) dataset (4,083 X-rays, 338 MB) is a good starting point, once you sort it into train, val and test folders. Any **detection** dataset works: X-rays with a bounding box around each fracture, in YOLO format. Images sorted into folders by fracture type are not enough, because they do not say where the fracture is. Include X-rays without fractures too, or false alarms will go unmeasured.

1. Copy `configs/dataset.example.yaml` to `data/raw/dataset.yaml` and edit it to match your dataset. The folder paths in it are relative to the YAML file.
2. Set `fracture_classes` in `configs/default.yaml` to the class names your dataset uses.
3. Run the scripts:

```bash
python -m scripts.prepare_dataset --data data/raw/dataset.yaml
python -m scripts.train --data data/prepared/dataset.yaml
python -m scripts.evaluate --data data/prepared/dataset.yaml --split test --name "Your dataset"
```

Training on a CPU is very slow. To use a free GPU, open `notebooks/train_colab.ipynb` in Google Colab.

## Run the app

```bash
python app.py
```

Open http://127.0.0.1:7860. To annotate files without the app, run `python -m scripts.predict xray.png`; the results go to `outputs/`.

Settings are in `configs/default.yaml`. These environment variables, which can also go in a `.env` file, override them for the app:

| Variable | Default |
| --- | --- |
| `FRACTUREGUARD_CONFIG` | `configs/default.yaml` |
| `FRACTUREGUARD_WEIGHTS` | `models/fractureguard.pt` |
| `FRACTUREGUARD_HOST` | `127.0.0.1` |
| `FRACTUREGUARD_PORT` | `7860` |

## Results

The only model measured so far is the quick demo: YOLOv8n, trained for 30 epochs on 60 images at 320 x 320, then tested on 20 images it had not seen (10 with a fracture).

| Test metric | Image level | Box level |
| --- | --- | --- |
| Precision | 0.40 | 0.41 |
| Recall | 0.20 | 0.10 |
| F1 | 0.27 | |
| Accuracy | 0.45 | |
| mAP50 | | 0.06 |

**This model does not work as a fracture detector.** It found 2 of the 10 fractured X-rays and raised 3 false alarms. The run shows that the pipeline works from end to end. A useful model needs far more data, and with only 20 test images these figures are rough. The full report is in [reports/sample_metrics.json](reports/sample_metrics.json), and your own run may differ slightly.

The original course presentation reported 95% accuracy. That number was a fixed value in the demo code, not a measurement. The demo also ran on general-purpose COCO weights that had not been trained on fractures. It should not be read as this project's performance.

`scripts/evaluate.py` measures two things:

- **Image level:** accuracy, precision, recall and F1 for "does this X-ray contain a fracture?"
- **Box level:** precision, recall, mAP50 and mAP50-95 for "are the boxes in the right place?"

Precision, recall and F1 need labelled images, so they cannot be calculated for a single upload. The app shows the image-level figures from the last evaluation, and only if they were measured with the weights and settings in use.

## Limitations

- Performance depends entirely on the training data, and may drop on other body parts, X-ray machines or patient groups.
- Resizing to a square distorts images that are not square.
- Histogram equalisation can amplify noise as well as detail.
- DICOM files are not supported. Convert them to PNG or JPEG, and remove patient information first.
- Confidence scores are not calibrated probabilities of a fracture.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Credits

The sample X-rays come from FracAtlas by Abedeen et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [sample_data/README.md](sample_data/README.md) for the full citation.

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [Gradio](https://www.gradio.app/), [OpenCV](https://opencv.org/) and [scikit-learn](https://scikit-learn.org/). Ultralytics is licensed under AGPL-3.0, so check its terms before you reuse or deploy this project.
