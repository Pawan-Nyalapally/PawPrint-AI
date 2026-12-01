"""
verify_model.py — Verify a saved PawPrint AI model against a dataset split.

Checks:
  1. the model file loads,
  2. its output dimension matches backend/model/class_indices.json,
  3. top-1 / top-3 accuracy and macro F1 on the chosen split,
  4. whether accuracy lands inside training.accuracy_target.

Usage (from project root):
    python scripts/verify_model.py
    python scripts/verify_model.py --model backend/model/archive/v1_65/footprint_cnn_v1_6535.keras
    python scripts/verify_model.py --split val

Exit code is 0 when the model is structurally valid and accuracy is inside the
configured target band, 1 otherwise. It never writes files.
"""

import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input  # noqa: E402
from tensorflow.keras.models import load_model  # noqa: E402
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # noqa: E402


def load_config() -> dict:
    with open(os.path.join(ROOT, "config.json")) as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a PawPrint AI model artifact.")
    parser.add_argument("--model", default=None, help="Path to a .keras model (default: active model)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    config = load_config()
    model_path = args.model or os.path.join(
        ROOT, config["data"]["model_dir"], "footprint_cnn_final.keras"
    )
    if not os.path.exists(model_path):
        print(f"[FAIL] model not found: {model_path}")
        return 1

    class_map_path = os.path.join(ROOT, config["data"]["model_dir"], "class_indices.json")
    with open(class_map_path) as f:
        class_indices = json.load(f)
    idx_to_class = {int(v): k for k, v in class_indices.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    img_size = tuple(config["training"]["image_size"])
    batch_size = config["training"]["batch_size"]
    split_dir = os.path.join(ROOT, config["data"][f"{args.split}_dir"])

    print(f"model      : {model_path} ({os.path.getsize(model_path) / 1e6:.0f} MB)")
    print(f"class map  : {len(class_names)} classes")
    print(f"split      : {args.split} ({split_dir})")

    model = load_model(model_path, compile=False)
    out_dim = int(model.output_shape[-1])
    print(f"output dim : {out_dim}")
    if out_dim != len(class_names):
        print(f"[FAIL] model outputs {out_dim} classes but class_indices.json has {len(class_names)}")
        return 1

    generator = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
        split_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    if generator.num_classes != len(class_names):
        print(f"[FAIL] split has {generator.num_classes} classes, expected {len(class_names)}")
        return 1

    probs = model.predict(generator, verbose=0)
    y_true = generator.classes
    y_pred = probs.argmax(axis=1)

    top1 = float((y_true == y_pred).mean())
    top3 = float(np.mean([y_true[i] in np.argsort(probs[i])[-3:] for i in range(len(probs))]))
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3, zero_division=0)
    macro_f1 = float(classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )["macro avg"]["f1-score"])

    print(report)
    print(f"samples    : {len(y_true)}")
    print(f"top-1      : {top1 * 100:.2f}%")
    print(f"top-3      : {top3 * 100:.2f}%")
    print(f"macro F1   : {macro_f1 * 100:.2f}%")

    low, high = config["training"]["accuracy_target"]
    verdict = "WITHIN" if low <= top1 <= high else ("BELOW" if top1 < low else "ABOVE")
    print(f"target     : {low * 100:.0f}-{high * 100:.0f}% -> {verdict}")

    return 0 if verdict == "WITHIN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
