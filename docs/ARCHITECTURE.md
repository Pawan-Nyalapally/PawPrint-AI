# PawPrint AI — System Architecture & Design Specification

This document provides a comprehensive technical overview of the **PawPrint AI** system architecture, component interactions, machine learning pipeline, computer vision utilities, and data flow.

---

## 1. System Overview

PawPrint AI is built as a lightweight, modular web application combining deep learning image classification with rule-based computer vision and metadata heuristics.

```mermaid
graph TD
    Client[Web Browser Client] -->|HTTP GET /| Flask[Flask Web Server]
    Client -->|HTTP POST /predict| Flask
    Client -->|HTTP GET /history| Flask
    
    subgraph Backend [Flask Backend Service]
        Flask --> Security[Security Headers & Limiter]
        Security --> Handlers[API Route Handlers]
        
        Handlers -->|Raw Image| TTA[Test-Time Augmentation Engine]
        TTA -->|5 Augmented Batches| Model[EfficientNetV2-S Keras Model]
        Model -->|Softmax Probs| Calib[Temperature & Entropy Scaler]
        
        Handlers -->|Raw Image| CV[OpenCV Contour Feature Extractor]
        CV -->|Footprint Area in px| AgeEngine[Age Estimation Engine]
        
        Calib --> Metadata[Species Metadata Lookup]
        AgeEngine --> Metadata
        Metadata -->|Wildness & Risk| ResultComposer[Response Composer]
        
        Handlers -->|Save Scan Metadata| DB[(SQLite Database - pawprint.db)]
    end
```

---

## 2. Layered Architecture

### Layer 1: Frontend Interface
- **Location**: `frontend/` (`index.html`, `style.css`, `script.js`)
- **Role**: Serves a responsive single-page web UI.
- **Key Features**:
  - Drag-and-drop footprint image uploader.
  - Live preview with toggle switch between original upload and OpenCV visual debug contour overlay.
  - Dynamic result cards displaying confidence percentage bars, species name, age group, wildness rating, and human risk level.
  - Slide-out history sidebar fetching scan records asynchronously via `GET /history`.

### Layer 2: API & Middleware Layer
- **Location**: `backend/app.py`, `backend/app_config.json`
- **Framework**: Flask WSGI application (served via Gunicorn in production).
- **Middleware Controls**:
  - **CORS (`flask_cors`)**: Cross-origin resource sharing configuration.
  - **Rate Limiting (`flask_limiter`)**: IP-based rate limiting (100 requests / hour per IP).
  - **Security Headers**: Standard OWASP HTTP response headers (`X-Content-Type-Options`, `X-Frame-Options`, `Content-Security-Policy`, `Strict-Transport-Security`).
  - **File Size Validation**: Rejects payload sizes exceeding configured limits (default 10 MB).

### Layer 3: Machine Learning & Classification Pipeline
- **Base Architecture**: `EfficientNetV2-S` pre-trained on ImageNet.
- **Transfer Learning Setup**: Custom classifier top comprising `GlobalAveragePooling2D` $\rightarrow$ `Dense(512, ReLU)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(256, ReLU)` $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `Dense(N, Softmax)` where N = number of configured species (currently 10).
- **Test-Time Augmentation (TTA)**:
  - Generates 5 variants per incoming image (Original, Horizontal Flip, Vertical Flip, 90° Rotation, 270° Rotation).
  - Averages predictions across all 5 views to improve prediction stability.
- **Uncertainty & Calibration Controls** (all tunable in `backend/app_config.json → inference`):
  - **Temperature Scaling**: Raw probabilities are used unchanged ($T = 1.0$).
  - **Entropy Filter**: Calculates prediction entropy $H(p) = -\sum p_i \log p_i$. Rejects predictions with $H > 2.20$ as `Unknown`.
  - **Top-2 Probability Gap**: Rejects predictions where top probability minus second top probability is less than 3.0%.
  - **Minimum Confidence**: Rejects predictions below 25%.
  - Thresholds were calibrated on the held-out test split: ~96.5% of images are classified and ~73% of accepted predictions are correct.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Frontend
    participant API as Flask API (/predict)
    participant TTA as TTA Preprocessor
    participant Model as EfficientNetV2 Model
    participant CV as OpenCV Utilities
    participant DB as SQLite DB

    User->>Frontend: Uploads footprint image
    Frontend->>API: POST /predict (multipart/form-data)
    API->>API: Validate file extension & image integrity
    API->>TTA: Generate TTA 5-view batch
    TTA->>Model: Run model.predict(batch)
    Model-->>API: Return raw predictions (5, num_classes)
    API->>API: Apply temperature scaling & entropy/top-2 filter
    API->>CV: extract_footprint_area(file_path)
    CV-->>API: Return footprint contour area (px)
    API->>API: Estimate age group & lookup severity risk
    API->>CV: generate_debug_overlay(file_path)
    CV-->>API: Return base64 visual debug image
    API->>DB: save_scan(response_data)
    API-->>Frontend: HTTP 200 JSON Response
    Frontend-->>User: Render prediction card & update history
```

### Layer 4: Computer Vision & Feature Extraction
- **Location**: `backend/utils/`
- **Modules**:
  - `preprocess.py`: Image resizing $(224 \times 224)$, RGB conversion, EfficientNet scaling.
  - `age_features.py`: Performs Gaussian blurring, Otsu's binary inversion thresholding, morphological opening/closing operations, and contour area calculation.
  - `age_estimation.py`: Compares computed contour area against predefined species thresholds in `species_metadata.py` to classify as `Juvenile`, `Sub-Adult`, or `Adult`.
  - `severity.py`: Maps identified species to `wildness` and `human_risk` ratings.
  - `visualize.py`: Renders visual bounding contours onto the footprint image and returns a Base64 JPEG data URL for display in the frontend toggle view.

### Layer 5: Data Persistence Layer
- **Location**: `backend/database.py`
- **Database Engine**: SQLite 3 (`pawprint.db`)
- **Schema Specification**:

```sql
CREATE TABLE IF NOT EXISTS scans (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT    NOT NULL,
    animal     TEXT    NOT NULL,
    confidence REAL    NOT NULL,
    age_group  TEXT,
    wildness   TEXT,
    risk       TEXT
);

CREATE INDEX IF NOT EXISTS idx_scans_timestamp ON scans (timestamp DESC);
```

- **Connection Management**: Functions initialize context-managed connections (`with sqlite3.connect(...) as conn:`) with write-ahead logging (WAL) support for thread-safe concurrent reads.

---

## 3. Configuration Management

The application separates runtime service parameters from ML model training hyper-parameters:
- **`backend/app_config.json`**: Controls host interface, port, rate limits, upload directory, file extensions, log levels, and model artifact paths.
- **`config.json`**: Controls ML training pipeline settings (seed, batch size, learning rates, data paths, augmentation ranges, callbacks).

---

## 4. Security & Operational Reliability

1. **Input Sanitization**: File uploads are secured via `werkzeug.utils.secure_filename` and validated using Pillow image verification to prevent execution of malicious payloads.
2. **Resource Protection**: File uploads are automatically cleaned up from `backend/uploads/` immediately after inference completion.
3. **Graceful Fallbacks**: If post-processing or contour detection fails, the API gracefully falls back to returning the species classification without crashing the web service.
