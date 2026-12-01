"""
Startup Diagnostics Script for PawPrint AI.

Verifies system dependencies, Python environment, TensorFlow installation,
model artifact loadability, and utility module importability.

Usage:
    python scripts/diagnose.py
"""

import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

print("=" * 60)
print("PawPrint AI — STARTUP DIAGNOSTICS")
print("=" * 60)

# 1. Python environment
print(f"\n[1] Python Version: {sys.version}")

# 2. TensorFlow verification
try:
    import tensorflow as tf
    print(f"[2] TensorFlow Version: {tf.__version__} [PASSED]")
except Exception as e:
    print(f"[2] TensorFlow Import [FAILED]: {e}")

# 3. NumPy verification
try:
    import numpy as np
    print(f"[3] NumPy Version: {np.__version__} [PASSED]")
except Exception as e:
    print(f"[3] NumPy Import [FAILED]: {e}")

# 4. Keras model artifact verification
try:
    from tensorflow.keras.models import load_model
    model_path = os.path.join(ROOT, "backend", "model", "footprint_cnn_final.keras")
    print(f"\n[4] Loading Model Artifact: {model_path}")
    if os.path.exists(model_path):
        model = load_model(model_path)
        print(f"    Model Loaded [PASSED] — Input: {model.input_shape}, Output: {model.output_shape}")
        # Verify output dimension matches configured species count
        import json
        with open(os.path.join(ROOT, "config.json")) as f:
            cfg = json.load(f)
        expected_classes = len(cfg.get("species", []))
        actual_output = model.output_shape[-1] if model.output_shape else None
        if actual_output and actual_output != expected_classes:
            print(f"    ⚠️  CLASS COUNT MISMATCH: model outputs {actual_output}, config expects {expected_classes}")
        elif actual_output:
            print(f"    ✅ Class count matches config ({expected_classes} species)")
    else:
        print(f"    Model Load [SKIPPED] — Model file does not exist at {model_path}")
except Exception as e:
    print(f"[4] Model Load [FAILED]: {type(e).__name__}: {e}")

# 5. Internal utilities import check
utils = [
    ("backend.utils.preprocess",     "preprocess_image"),
    ("backend.utils.age_features",   "extract_footprint_area"),
    ("backend.utils.age_estimation", "estimate_age_group"),
    ("backend.utils.severity",       "estimate_severity"),
    ("backend.utils.visualize",      "generate_debug_overlay"),
    ("backend.database",             "init_db"),
]
print("\n[5] Utility Modules Verification:")
for mod, fn in utils:
    try:
        m = __import__(mod, fromlist=[fn])
        getattr(m, fn)
        print(f"    {mod}.{fn} [PASSED]")
    except Exception as e:
        print(f"    {mod}.{fn} [FAILED]: {type(e).__name__}: {e}")

# 6. Configuration load check
try:
    import json
    with open(os.path.join(ROOT, "backend", "app_config.json")) as f:
        cfg = json.load(f)
    print(f"\n[6] Application Config Loaded [PASSED] — Port: {cfg['flask']['port']}")
except Exception as e:
    print(f"\n[6] Application Config [FAILED]: {e}")

print("\n" + "=" * 60)
print("Diagnostics complete.")
print("=" * 60)
