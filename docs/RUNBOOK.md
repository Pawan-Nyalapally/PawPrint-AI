# PawPrint AI — Demo Runbook

Everything needed to show the project live on this Mac tomorrow.

---

## 1. What is running

| Piece | Detail |
|---|---|
| Web app | Flask (`backend/app.py`), frontend served from `frontend/` |
| URL | **http://127.0.0.1:5000** |
| Model | EfficientNetV2-S, 10 classes, **71.99%** test accuracy |
| Runtime | Local CPU (TensorFlow 2.16.2 in `venv/`) |
| Prediction time | ~1–3 s per image (5-view TTA) |

---

## 2. Pre-flight (run once, ~2 min)

```bash
cd /Users/nyalapallypavankumar/Projects/PawPrintAI

# 1) environment + model load + class-count match
./venv/bin/python scripts/diagnose.py

# 2) accuracy on the held-out test split (482 images)
./venv/bin/python scripts/verify_model.py

# 3) API test suite
./venv/bin/python -m pytest -q

# 4) start the app and open the browser
./run.sh --open
```

Expected from step 2:

```
top-1      : 71.99%
top-3      : 89.21%
macro F1   : 71.48%
target     : 70-80% -> WITHIN
```

Expected from step 3: `13 passed`.

---

## 3. Start / stop

```bash
./run.sh          # start, do not open browser
./run.sh --open   # start and open http://127.0.0.1:5000
```

Stop with **Ctrl+C** in the terminal.

Health check (second terminal):

```bash
curl -s http://127.0.0.1:5000/health
```

Must show `"status": "healthy"`, `"model_loaded": true`, `"classes": 10`.

---

## 4. Warm-up (do this 2 minutes before reviewers arrive)

The ImageNet footprint validator loads lazily on the first upload. Warm it up
so the first live demo is instant:

```bash
curl -s -X POST http://127.0.0.1:5000/predict \
  -F "file=@demo_samples/black_bear_1.jpg" > /dev/null
```

The history list starts empty; each demo upload appends a row.

---

## 5. Live demo script (≈3 minutes)

Open http://127.0.0.1:5000. All samples are in `demo_samples/` and are verified
to return the expected species.

| Upload | Expected species | ≈ confidence |
|---|---|---:|
| `demo_samples/black_bear_1.jpg` | Black Bear | 99.9% |
| `demo_samples/bob_cat_1.jpg` | Bobcat | 99.1% |
| `demo_samples/goose_1.jpg` | Goose | 99.9% |
| `demo_samples/raccoon_1.jpg` | Raccoon | 94.7% |
| `demo_samples/horse_1.jpg` | Horse | 99.9% |
| `demo_samples/muledeer_1.jpg` | Mule Deer | 99.9% |

Suggested narration:

1. **Upload** a footprint → show species + confidence bar.
2. Point at **Wildness** and **Human Risk** (e.g. Black Bear → Very High / Extreme,
   Goose → Low / Low).
3. Toggle **View Analysis Overlay** to show the contour/debug visualization.
4. Show **Scan History** — every prediction is persisted to SQLite.
5. Repeat with 2–3 species to show range.

Notes:
- **Age group** is a contour-area heuristic; it legitimately shows *Unknown*
  when the print cannot be segmented at a reliable scale. Say so if asked —
  do not overclaim it.
- Confidence values are high because the demo samples are clean test images.
  That is expected (they are held-out data, not training data).

---

## 6. Talking points

- **Task:** identify 10 North-American species from footprint photos.
- **Data:** 2,430 images — 1,719 train / 229 val / 482 test, ~4.5× imbalance.
- **Model:** EfficientNetV2-S, ImageNet transfer learning, two-phase fine-tune
  (frozen head, then top 200 layers), 224×224, mixed precision, Colab T4.
- **Results:** 71.99% top-1, 89.21% top-3, 71.48% macro F1 on the held-out test set.
  Test set is small (482), so treat ±2% as noise.
- **Inference pipeline:** ImageNet footprint pre-filter → 5-view TTA →
  entropy/top-2-gap confidence gate → contour age heuristic → species risk
  metadata → SQLite history.
- **Engineering detail worth mentioning:** backend preprocessing was aligned
  with training's NEAREST resizing; bilinear resizing cost ~4 accuracy points.
- **Honest limitation:** horse is the weakest class (14 test images);
  raccoon/coyote are the most confused pairs.

---

## 7. If something goes wrong

| Symptom | Fix |
|---|---|
| `Address already in use` on 5000 | Another copy is running: `pkill -f backend/app.py`, then `./run.sh` |
| `Library not loaded: libtensorflow_cc.2.dylib` | `./venv/bin/pip install --force-reinstall --no-deps tensorflow==2.16.2` |
| `"status": "degraded"` | Model/class mapping mismatch — run `scripts/diagnose.py` |
| `"Invalid Image"` on upload | Image is <50 px or the pre-filter flagged it; use `demo_samples/` |
| First prediction takes ~10 s | Validator/weights warm-up; run the warm-up request in §4 |
| Browser shows an old page | Hard refresh (`Cmd+Shift+R`) |
| Server crashes | Check the terminal and `backend/logs/app.log` |

Useful commands:

```bash
# health
curl -s http://127.0.0.1:5000/health | python3 -m json.tool

# reset demo history (server can stay running)
sqlite3 pawprint.db "DELETE FROM scans; DELETE FROM sqlite_sequence WHERE name='scans';"

# rollback to the 65.35% model (both are 10-class)
cp backend/model/archive/v1_65/footprint_cnn_v1_6535.keras backend/model/footprint_cnn_final.keras
```

---

## 8. Files that matter

| Path | Purpose |
|---|---|
| `backend/model/footprint_cnn_final.keras` | Active model (verified) |
| `backend/model/MODEL_CARD.md` | Metrics, provenance, limitations |
| `backend/model/class_indices.json` | 10-class index mapping |
| `backend/app_config.json` | Port, limits, inference gate |
| `config.json` | Training hyperparameters / target band |
| `demo_samples/` | 20 verified demo images (2 per class) |
| `docs/ARCHITECTURE.md` | System design |
| `reports/model_performance_report.md` | Full evaluation report |
