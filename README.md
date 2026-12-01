# PawPrint AI

PawPrint AI is an intelligent deep learning system that identifies animal species from photos of footprint tracks (paw prints) and provides automated age estimation, wildness level classification, and human risk assessment.

---

## Overview

Identifying animal footprints in field conditions is a critical task for wildlife researchers, park rangers, field biologists, and outdoor enthusiasts. PawPrint AI uses computer vision and deep convolutional neural networks to simplify footprint analysis into a fast, single-step automated inspection.

When an image is uploaded:
1. **Species Classification**: EfficientNetV2-S classifies the animal footprint into supported species classes.
2. **Confidence Filtering**: Test-Time Augmentation (TTA), temperature scaling, and entropy checks filter out overconfident or uncertain predictions.
3. **Footprint Contour Analysis**: OpenCV processes the footprint image to extract contour area metrics.
4. **Age Group Estimation**: Contour area metrics are mapped against species metadata to estimate whether the print belongs to a Juvenile, Sub-Adult, or Adult animal.
5. **Risk Assessment**: The identified species is mapped to field-evaluated wildness levels and human safety risk levels.

---

## Supported Animal Species

- Black Bear (`black_bear`)
- Bobcat (`bob_cat`)
- Coyote (`coyote`)
- Canada Goose (`goose`)
- Gray Fox (`gray_fox`)
- Horse (`horse`)
- American Mink (`mink`)
- Mule Deer (`muledeer`)
- Raccoon (`raccoon`)
- Western Grey Squirrel (`western_grey_squirrel`)

---

## Model Performance

Active model: EfficientNetV2-S, ten classes, verified on the **482-image held-out test split**.

| Metric | Value |
|---|---:|
| Top-1 accuracy | **71.99%** |
| Top-3 accuracy | 89.21% |
| Macro F1 | 71.48% |
| Weighted F1 | 72.0% |

See [`backend/model/MODEL_CARD.md`](backend/model/MODEL_CARD.md) for provenance,
per-class metrics, the inference contract, and rollback instructions, and
[`reports/model_performance_report.md`](reports/model_performance_report.md)
for the full evaluation report.

---

## Technology Stack

| Layer | Technology | Description |
|---|---|---|
| **Frontend** | HTML5, CSS3, Vanilla JavaScript | Responsive single-page interface with real-time analysis overlay and scan history drawer |
| **Backend API** | Python 3.10+, Flask, Gunicorn | REST API serving inference endpoints, static assets, rate limiting, and CORS |
| **Machine Learning** | TensorFlow / Keras (EfficientNetV2-S) | Transfer learning deep neural network for footprint feature extraction |
| **Computer Vision** | OpenCV, NumPy | Image preprocessing, adaptive Otsu thresholding, contour extraction, and visual debugging |
| **Data Storage** | SQLite3 | Embedded database for logging scan history and metadata |

---

## Project Structure

```text
PawPrintAI/
├── backend/
│   ├── app.py               # Flask REST API server & inference handlers
│   ├── app_config.json      # Runtime config (port, limits, inference gate)
│   ├── database.py          # SQLite connection and scan-history logging
│   ├── model/               # Active model, class map, metrics, MODEL_CARD.md
│   ├── logs/                # Runtime logs
│   └── utils/               # Preprocessing, validation, age/risk analysis
├── frontend/
│   ├── index.html           # Web application layout
│   ├── style.css            # Styling
│   └── script.js            # Frontend logic & API communication
├── dataset/                 # Local data, not committed (train / val / test)
├── demo_samples/            # 20 verified demo images (2 per species)
├── docs/
│   ├── RUNBOOK.md           # Live-demo checklist and script
│   ├── ARCHITECTURE.md      # Technical architecture
│   └── TECHNICAL_ANALYSIS.txt
├── notebooks/               # Colab training notebook (+ archived runs)
├── reports/                 # Evaluation reports and plots
├── scripts/                 # Dataset, training, evaluation, verification tools
├── tests/                   # Pytest suite for API endpoints
├── config.json              # Training configuration / accuracy target
├── requirements.txt         # Local dependencies (Python 3.10/3.11)
├── requirements-colab.txt   # Colab-only extras
├── Dockerfile               # Container definition
├── docker-compose.yml       # Docker service orchestration
├── gunicorn.conf.py         # Production WSGI configuration
├── run.sh                   # Local launcher
└── README.md
```

---

## Quick Start Guide

> New here? Follow the full walkthrough in [`STEPS_TO_RUN.md`](STEPS_TO_RUN.md).

### Prerequisites
- Python 3.10 or 3.11 installed
- Git

### 1. Clone the Repository & Setup Virtual Environment

```bash
git clone https://github.com/PavanNyalapally/PawPrint-AI.git
cd PawPrint-AI

python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Application

```bash
./run.sh --open     # starts the server and opens the browser
# or
./run.sh            # starts the server only
```

The application runs at **http://127.0.0.1:5000**.

Before a live demo, run the pre-flight checks and follow
[`docs/RUNBOOK.md`](docs/RUNBOOK.md):

```bash
./venv/bin/python scripts/diagnose.py
./venv/bin/python scripts/verify_model.py
./venv/bin/python -m pytest -q
```

---

## API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web frontend interface |
| `GET` | `/health` | Health check endpoint returning API status, model load status, and version |
| `POST` | `/predict` | Upload a footprint image (`multipart/form-data`) and receive AI prediction results |
| `GET` | `/history` | Fetches the last 20 footprint scan records from the local database |
| `GET` | `/classes` | Lists all supported animal classes |

### Example Prediction Request

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -F "file=@/path/to/footprint.jpg"
```

### Example JSON Response

```json
{
  "animal": "black_bear",
  "confidence": 87.4,
  "wildness_level": "Very High",
  "human_risk_level": "Extreme",
  "estimated_age_group": "Adult",
  "debug_image": "data:image/jpeg;base64,...",
  "request_id": "2026-08-14T23-50-00.000000",
  "disclaimer": "For educational and research use only. Do not use for wildlife safety or emergency decisions."
}
```

---

## Training & Model Development

The active dataset is configured for ten species in `config.json`. Before training,
validate the image folders, file integrity, and split leakage:

```bash
python scripts/validate_dataset.py
```

The validator writes `reports/dataset_manifest.json`. Structural problems (missing
classes, unreadable files, cross-split duplicates) are fatal; images below
`validation.minimum_image_side` are reported as warnings and do not block training
(set `validation.fail_on_small_images` to `true` to make them fatal). Run training
after it passes.

The default backbone is EfficientNetV2-S; EfficientNetV2-L can be selected in the
`model.base_model` setting for a later controlled comparison.

### Train in Google Colab (T4 GPU)

Use `notebooks/PawPrintAI_Colab.ipynb`. It mounts Drive, copies the project and
dataset into the runtime, validates, trains, evaluates, and writes the model and
reports back to Drive. Install `requirements-colab.txt` there — **not**
`requirements.txt`, which pins older TensorFlow/numpy and can break Colab's runtime.
The configured target is 70–80% test accuracy (`training.accuracy_target`), and the
training log reports whether the run landed inside that band.

### Check Dataset Statistics

```bash
PYTHONPATH=. python scripts/dataset_stats.py
```

### Balance Class Distributions

```bash
PYTHONPATH=. python scripts/balance_dataset.py
```

### Train Model (Two-Phase Transfer Learning)

```bash
PYTHONPATH=. python scripts/train_model.py
```

Training saves the model checkpoint to `backend/model/footprint_cnn_final.keras` and class mappings to `backend/model/class_indices.json`.

### Evaluate Model Performance

```bash
PYTHONPATH=. python scripts/evaluate_model.py
```

This generates an evaluation report saved to `reports/model_performance_report.md`.
It also refreshes the confusion matrix and t-SNE plots in `backend/model/`.

### Verify the Active Model

```bash
PYTHONPATH=. python scripts/verify_model.py
```

Prints top-1/top-3 accuracy and macro F1 on the test split, checks the model
output dimension against `class_indices.json`, and exits non-zero when the
model falls outside `training.accuracy_target`. Use `--model PATH` to check an
archived model and `--split val` for the validation split.

> **Preprocessing parity:** training used `ImageDataGenerator`, which resizes
> with NEAREST interpolation. `backend/utils/preprocess.py` intentionally
> mirrors that; switching to bilinear resizing costs ~4 accuracy points.

---

## Testing

Run the automated test suite using `pytest`:

```bash
PYTHONPATH=. pytest tests/ -v
```

---

## Production Deployment

### Using Gunicorn (Linux / macOS)

```bash
gunicorn -c gunicorn.conf.py backend.app:app
```

### Using Docker

```bash
docker compose up --build
```

---

## Disclaimer

This software is designed for educational, analytical, and research purposes only. Predictions generated by machine learning models may be incorrect or uncalibrated depending on image quality, lighting, and camera perspective. Do not rely on PawPrint AI for wildlife safety, threat assessment, or emergency decision-making. Always consult local authorities or wildlife experts.
