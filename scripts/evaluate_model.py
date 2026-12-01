"""
evaluate_model.py — Standalone model evaluation + report generator for PawPrint AI.

Run from project root:
    python scripts/evaluate_model.py

Outputs:
    reports/model_evaluation_report.json
    reports/model_performance_report.md
    backend/model/confusion_matrix.png          (refreshed)
    backend/model/feature_embeddings_tsne.png   (refreshed)
"""

import os
import sys
import json
import logging
import numpy as np
from datetime import datetime

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("PawPrint-Eval")

# ── Deferred imports (large libs) ───────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model, Model
    from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.layers import GlobalAveragePooling2D
    from sklearn.metrics import (
        classification_report, confusion_matrix,
        accuracy_score, f1_score, precision_score, recall_score
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    VIZ = True
except ImportError as e:
    logger.error(f"❌ Missing dependency: {e}")
    sys.exit(1)

try:
    from sklearn.manifold import TSNE
    TSNE_OK = True
except ImportError:
    TSNE_OK = False


# ── Config loader ────────────────────────────────────────────────────────────
def load_config() -> dict:
    p = os.path.join(ROOT, "config.json")
    with open(p) as f:
        return json.load(f)


# ── Plots ────────────────────────────────────────────────────────────────────
def save_confusion_matrix(cm, class_names: list, save_path: str):
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.5),
                                    max(5, len(class_names) * 1.3)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"✅ Confusion matrix → {save_path}")


def save_class_distribution(report_dict: dict, save_path: str):
    classes = [c for c in report_dict
               if c not in ("accuracy", "macro avg", "weighted avg")]
    metrics = ["precision", "recall", "f1-score"]
    colors  = ["#4CAF50", "#2196F3", "#FF9800"]

    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(classes) * 1.5), 5))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = [report_dict[cls][m] for cls in classes]
        ax.bar(x + i * width, vals, width, label=m.capitalize(), color=c, alpha=0.85)
    ax.set_xticks(x + width)
    ax.set_xticklabels([c.replace("_", " ").title() for c in classes], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision / Recall / F1", fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"✅ Per-class metrics → {save_path}")


def save_tsne(model, data_gen, class_names: list, save_path: str, max_samples: int = 600):
    if not TSNE_OK:
        logger.warning("⚠️  TSNE not available — skipping")
        return
    gap = next((l for l in model.layers if isinstance(l, GlobalAveragePooling2D)), None)
    if gap is None:
        logger.warning("⚠️  GlobalAveragePooling2D not found — skipping TSNE")
        return
    extractor = Model(inputs=model.input, outputs=gap.output)
    feats, lbls = [], []
    data_gen.reset()
    for _ in range(len(data_gen)):
        bx, by = next(data_gen)
        feats.append(extractor.predict(bx, verbose=0))
        lbls.append(np.argmax(by, axis=1))
        if sum(len(f) for f in feats) >= max_samples:
            break
    feats = np.concatenate(feats)[:max_samples]
    lbls  = np.concatenate(lbls)[:max_samples]
    proj  = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(feats)
    plt.figure(figsize=(9, 7))
    sc = plt.scatter(proj[:, 0], proj[:, 1], c=lbls, cmap="tab10", alpha=0.65, s=28)
    plt.legend(handles=sc.legend_elements()[0], labels=class_names, title="Class")
    plt.title("t-SNE Feature Projection", fontweight="bold"); plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()
    logger.info(f"✅ t-SNE → {save_path}")


# ── Markdown report generator ────────────────────────────────────────────────
def write_markdown_report(report_dict: dict, cm: list, metrics: dict,
                          class_names: list, save_path: str):
    acc  = metrics["test_accuracy"]
    top3 = metrics["test_top3_accuracy"]
    loss = metrics["test_loss"]
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# 🐾 PawPrint AI — Model Performance Report",
        f"\n_Generated: {ts}_\n",
        "---",
        "\n## Summary\n",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Test Accuracy | **{acc*100:.2f}%** |",
        f"| Test Top-3 Accuracy | {top3*100:.2f}% |",
        f"| Test Loss | {loss:.4f} |",
        f"| Macro F1 | {report_dict['macro avg']['f1-score']*100:.2f}% |",
        f"| Weighted F1 | {report_dict['weighted avg']['f1-score']*100:.2f}% |",
        "\n---",
        "\n## Per-Class Metrics\n",
        "| Class | Precision | Recall | F1-Score | Support |",
        "|---|---|---|---|---|",
    ]
    for cls in class_names:
        r = report_dict.get(cls, {})
        p = r.get("precision", 0)
        rc = r.get("recall", 0)
        f1 = r.get("f1-score", 0)
        sup = int(r.get("support", 0))
        flag = " ⚠️" if f1 < 0.6 else ("  ✅" if f1 >= 0.8 else "")
        lines.append(
            f"| {cls.replace('_', ' ').title()}{flag} "
            f"| {p:.3f} | {rc:.3f} | {f1:.3f} | {sup} |"
        )
    lines += [
        f"| **Macro Avg** | "
        f"{report_dict['macro avg']['precision']:.3f} | "
        f"{report_dict['macro avg']['recall']:.3f} | "
        f"{report_dict['macro avg']['f1-score']:.3f} | "
        f"{int(report_dict['macro avg']['support'])} |",
        f"| **Weighted Avg** | "
        f"{report_dict['weighted avg']['precision']:.3f} | "
        f"{report_dict['weighted avg']['recall']:.3f} | "
        f"{report_dict['weighted avg']['f1-score']:.3f} | "
        f"{int(report_dict['weighted avg']['support'])} |",
    ]

    # Confusion matrix section
    lines += ["\n---", "\n## Confusion Matrix\n", "```"]
    header = f"{'':>15}" + "".join(f"{c[:8]:>10}" for c in class_names)
    lines.append(header)
    for i, row in enumerate(cm):
        row_str = f"{class_names[i][:15]:>15}" + "".join(f"{v:>10}" for v in row)
        lines.append(row_str)
    lines.append("```")

    # Failure analysis
    lines += ["\n---", "\n## Failure Analysis\n"]
    cm_arr = np.array(cm)
    for i, cls in enumerate(class_names):
        total = int(cm_arr[i].sum())
        correct = int(cm_arr[i, i])
        if total == 0:
            continue
        err_rate = 1 - correct / total
        if err_rate > 0.3:
            confused_with_idx = np.argsort(cm_arr[i])[::-1]
            confused_with = [
                f"{class_names[j]} ({cm_arr[i,j]})"
                for j in confused_with_idx if j != i and cm_arr[i, j] > 0
            ][:3]
            lines.append(
                f"- **{cls.replace('_',' ').title()}**: "
                f"{err_rate*100:.0f}% error rate — "
                f"confused with: {', '.join(confused_with)}"
            )

    # Recommendations
    lines += [
        "\n---",
        "\n## Recommendations to Exceed 85% Accuracy\n",
        "1. **Balance the dataset** — run `python scripts/balance_dataset.py` to ensure ≥300 images/class in train.",
        "2. **Retrain with upgraded config** — `config.json` now uses 100 fine-tune layers vs 50 previously.",
        "3. **Address high-confusion class pairs** — add more diverse images for the underperforming classes.",
        "4. **Apply test-time augmentation (TTA)** — average predictions over flipped/rotated variants at inference.",
        "5. **Use a larger backbone** — upgrade to `EfficientNetV2M` if memory allows (224→240px input).",
        "6. **Increase training set** — target ≥400 images/class with diverse lighting and soil backgrounds.",
    ]

    with open(save_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"✅ Markdown report → {save_path}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    config = load_config()

    MODEL_DIR  = os.path.join(ROOT, config["data"]["model_dir"])
    TEST_DIR   = os.path.join(ROOT, config["data"]["test_dir"])
    REPORT_DIR = os.path.join(ROOT, "reports")
    os.makedirs(REPORT_DIR, exist_ok=True)

    # ── Load model ──────────────────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "footprint_cnn_final.keras")
    if not os.path.exists(model_path):
        logger.error(f"❌ Model not found at {model_path}. Run train_model.py first.")
        sys.exit(1)
    logger.info(f"🔹 Loading model from {model_path} …")
    model = load_model(model_path)
    logger.info("✅ Model loaded")

    # ── Load class indices ───────────────────────────────────────────────────
    ci_path = os.path.join(MODEL_DIR, "class_indices.json")
    with open(ci_path) as f:
        class_indices = json.load(f)
    idx2class    = {int(v): k for k, v in class_indices.items()}
    num_classes  = len(class_indices)
    target_names = [idx2class[i] for i in range(num_classes)]
    logger.info(f"✅ Classes: {target_names}")

    # ── Test generator ───────────────────────────────────────────────────────
    img_size   = tuple(config["training"]["image_size"])
    batch_size = config["training"]["batch_size"]
    datagen    = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_data  = datagen.flow_from_directory(
        TEST_DIR, target_size=img_size, batch_size=batch_size,
        class_mode="categorical", shuffle=False
    )

    # ── Predict ──────────────────────────────────────────────────────────────
    logger.info("📊 Running predictions on test set …")
    eval_res = model.evaluate(test_data, verbose=1)
    test_loss, test_acc = eval_res[0], eval_res[1]
    test_top3 = eval_res[2] if len(eval_res) > 2 else None

    preds  = model.predict(test_data, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_data.classes

    # ── Metrics ──────────────────────────────────────────────────────────────
    rpt_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    rpt_str  = classification_report(y_true, y_pred, target_names=target_names)
    cm       = confusion_matrix(y_true, y_pred)

    logger.info(f"\n{rpt_str}")

    metrics = {
        "test_loss":         float(test_loss),
        "test_accuracy":     float(test_acc),
        "test_top3_accuracy": float(test_top3) if test_top3 is not None else None,
        "class_report":      rpt_dict,
        "confusion_matrix":  cm.tolist(),
        "evaluated_at":      datetime.now().isoformat(),
    }

    # ── Save JSON ────────────────────────────────────────────────────────────
    json_path = os.path.join(REPORT_DIR, "model_evaluation_report.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"✅ JSON report → {json_path}")

    # ── Plots ────────────────────────────────────────────────────────────────
    save_confusion_matrix(cm, target_names,
                          os.path.join(MODEL_DIR, "confusion_matrix.png"))
    save_class_distribution(rpt_dict,
                             os.path.join(REPORT_DIR, "class_metrics.png"))
    save_tsne(model, test_data, target_names,
              os.path.join(MODEL_DIR, "feature_embeddings_tsne.png"))

    # ── Markdown report ──────────────────────────────────────────────────────
    write_markdown_report(
        rpt_dict, cm.tolist(), metrics, target_names,
        os.path.join(REPORT_DIR, "model_performance_report.md")
    )

    logger.info("\n" + "=" * 55)
    logger.info(f"  Accuracy  : {test_acc*100:.2f}%")
    logger.info(f"  Macro F1  : {rpt_dict['macro avg']['f1-score']*100:.2f}%")
    if test_top3:
        logger.info(f"  Top-3 Acc : {test_top3*100:.2f}%")
    logger.info(f"  Reports   : {REPORT_DIR}")
    logger.info("=" * 55 + "\n")


if __name__ == "__main__":
    main()
