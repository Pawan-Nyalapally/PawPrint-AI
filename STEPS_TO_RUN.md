# How to Run PawPrint AI Locally — Step by Step

Follow these steps in order. Everything runs on your Mac; no internet is needed
once the dependencies are installed.

---

## Step 1 — Open a terminal in the project folder

```bash
cd /Users/nyalapallypavankumar/Projects/PawPrintAI
```

Confirm you are in the right place — this should list `backend`, `frontend`,
`run.sh`, and `config.json`:

```bash
ls
```

---

## Step 2 — Check the prerequisites

The project needs Python 3.10/3.11, the local `venv`, and the trained model.

```bash
# Python inside the virtual environment
./venv/bin/python --version
# Expected: Python 3.11.x

# Active trained model
ls -lh backend/model/footprint_cnn_final.keras
# Expected: ~298M file

# Class mapping
cat backend/model/class_indices.json
# Expected: 10 species (black_bear ... western_grey_squirrel)
```

If `venv` is missing (only on a fresh machine), create it and install dependencies:

```bash
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt
```

> The model file is **not** stored in git (it is too large). If it is missing,
> restore it from `backend/model/archive/v2_7199/` or retrain via
> `notebooks/PawPrintAI_Colab.ipynb`.

---

## Step 3 — Run the pre-flight checks (recommended, ~2 minutes)

```bash
# 1) Environment, TensorFlow, model load, class-count match
./venv/bin/python scripts/diagnose.py

# 2) Accuracy on the held-out test split (482 images)
./venv/bin/python scripts/verify_model.py

# 3) API test suite
./venv/bin/python -m pytest -q
```

Expected results:

| Check | Expected |
|---|---|
| `diagnose.py` | ends with `Diagnostics complete.` |
| `verify_model.py` | `top-1 : 71.99%` and `target : 70-80% -> WITHIN` |
| `pytest` | `13 passed` |

If any check fails, see **Troubleshooting** at the bottom before continuing.

---

## Step 4 — Start the application

```bash
./run.sh --open
```

This starts the Flask server **and** opens your browser automatically.

If you prefer to open the browser yourself:

```bash
./run.sh
```

Expected terminal output:

```text
🐾 PawPrint AI
   python  : /Users/.../PawPrintAI/venv/bin/python
   model   : backend/model/footprint_cnn_final.keras (298M)
   classes : 10
   url     : http://127.0.0.1:5000
   stop    : Ctrl+C
```

Leave this terminal running. The first prediction takes a few seconds while
TensorFlow and the pre-filter load; later predictions take ~1–3 s.

---

## Step 5 — Open the web app

Go to:

**http://127.0.0.1:5000**

You should see the PawPrint AI upload page. If you used `--open`, the browser
should already be there.

Optional health check in a second terminal:

```bash
curl -s http://127.0.0.1:5000/health
```

Expected: `"status": "healthy"`, `"model_loaded": true`, `"classes": 10`.

---

## Step 6 — Upload a footprint image

1. Drag an image onto the upload area (or click to browse).
2. Click **Analyze**.
3. Read the result:
   - **Species** (e.g. Black Bear)
   - **Confidence** percentage
   - **Age group** (may show `Unknown` when the print cannot be measured reliably)
   - **Wildness level**
   - **Human risk level**
4. Toggle **View Analysis Overlay** to see the contour/debug image.
5. Previous scans appear in **Scan History** (stored in `pawprint.db`).

Verified sample images are included in `demo_samples/` (2 per species), e.g.:

```bash
open demo_samples          # macOS Finder
```

Use `demo_samples/black_bear_1.jpg`, `demo_samples/bob_cat_1.jpg`,
`demo_samples/goose_1.jpg`, etc. Each returns the expected species.

---

## Step 7 — Stop the application

Go back to the terminal running `run.sh` and press:

```text
Ctrl+C
```

The server stops and the port is released.

---

## Optional — Reset the scan history

With the server stopped (or running):

```bash
./venv/bin/python - <<'PY'
import sqlite3
c = sqlite3.connect("pawprint.db")
c.execute("DELETE FROM scans")
c.execute("DELETE FROM sqlite_sequence WHERE name='scans'")
c.commit()
print("history cleared")
PY
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `Address already in use` on port 5000 | Another copy is running: `pkill -f backend/app.py`, then `./run.sh` |
| `Library not loaded: libtensorflow_cc.2.dylib` | `./venv/bin/pip install --force-reinstall --no-deps tensorflow==2.16.2` |
| `"status": "degraded"` from `/health` | Model/class mapping mismatch — run `scripts/diagnose.py` |
| `"Invalid Image"` on upload | Image is smaller than 50 px or the pre-filter rejected it; use `demo_samples/` |
| First prediction is slow (~10 s) | Normal warm-up; subsequent predictions are fast |
| Browser shows an old page | Hard refresh: `Cmd+Shift+R` |
| Server exits immediately | Read the terminal output and `backend/logs/app.log` |
| Model file missing | Restore from `backend/model/archive/v2_7199/` |

---

## Quick reference

| Action | Command |
|---|---|
| Start + open browser | `./run.sh --open` |
| Start only | `./run.sh` |
| Stop | `Ctrl+C` |
| Health check | `curl -s http://127.0.0.1:5000/health` |
| Verify model | `./venv/bin/python scripts/verify_model.py` |
| Run tests | `./venv/bin/python -m pytest -q` |
| API base URL | `http://127.0.0.1:5000` |
| Full demo script | [`docs/RUNBOOK.md`](docs/RUNBOOK.md) |
| Model details | [`backend/model/MODEL_CARD.md`](backend/model/MODEL_CARD.md) |
