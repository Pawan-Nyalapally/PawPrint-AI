"""
train_model.py — Two-phase EfficientNetV2-S training pipeline for PawPrint AI.

Phase 1: Train classifier head (backbone frozen)
Phase 2: Fine-tune top-N backbone layers at low LR

Run from project root:
    python train_model.py
"""

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetV2S, EfficientNetV2L
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense, Dropout,
    BatchNormalization, LayerNormalization
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard, Callback
)
from tensorflow.keras import mixed_precision

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

try:
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import seaborn as sns
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False

import numpy as np
import os
import json
import random
import logging
import sys
from datetime import datetime
from pathlib import Path
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ─── Logging ─────────────────────────────────────────────────────────────────
def setup_logging(log_file: str = None) -> logging.Logger:
    logger = logging.getLogger("PawPrintAI")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


logger = setup_logging()

# ─── Config ──────────────────────────────────────────────────────────────────
def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = os.path.join(ROOT, "config.json")
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        logger.info(f"✅ Config loaded from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"❌ Config not found: {config_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"❌ Bad JSON in config: {e}")
        raise


config = load_config()

# ─── Seeds ───────────────────────────────────────────────────────────────────
SEED = config["training"]["seed"]
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
logger.info(f"✅ Reproducibility seed = {SEED}")

# ─── Mixed precision ─────────────────────────────────────────────────────────
if config["training"]["mixed_precision"]:
    mixed_precision.set_global_policy("mixed_float16")
    logger.info("✅ Mixed precision (float16) enabled")

# ─── Hyperparameters ─────────────────────────────────────────────────────────
TRAIN_DIR      = os.path.join(ROOT, config["data"]["train_dir"])
VAL_DIR        = os.path.join(ROOT, config["data"]["val_dir"])
TEST_DIR       = os.path.join(ROOT, config["data"]["test_dir"])
MODEL_DIR      = os.path.join(ROOT, config["data"]["model_dir"])
IMAGE_SIZE     = tuple(config["training"]["image_size"])
BATCH_SIZE     = config["training"]["batch_size"]
EPOCHS         = config["training"]["epochs"]
FT_EPOCHS      = config["training"]["fine_tune_epochs"]
LR             = config["training"]["learning_rate"]
FT_LR_FACTOR   = config["training"]["fine_tune_learning_rate_factor"]
LABEL_SMOOTH   = config["training"]["label_smoothing"]
DENSE_1        = config["model"]["dense_units"]
DENSE_2        = config["model"].get("dense_units_2", 0)
DROP_1         = config["model"]["dropout_rate"]
DROP_2         = config["model"].get("dropout_rate_2", 0.3)
FT_LAYERS      = config["callbacks"]["fine_tune_layers"]
MONITOR        = config["callbacks"].get("monitor", "val_loss")
CKPT_MONITOR   = config["callbacks"].get("checkpoint_monitor", "val_accuracy")
CKPT_MODE      = "max" if "accuracy" in CKPT_MONITOR else "min"
ACC_MIN, ACC_MAX = config["training"].get("accuracy_target", [0.70, 0.80])
TIMESTAMP      = datetime.now().strftime("%Y%m%d_%H%M%S")

os.makedirs(MODEL_DIR, exist_ok=True)
logger.info(f"✅ Model dir: {MODEL_DIR}")

# ─── Dataset validation ──────────────────────────────────────────────────────
def validate_dir(directory: str, min_imgs: int = 5) -> bool:
    if not os.path.isdir(directory):
        logger.error(f"❌ Not found: {directory}")
        return False
    classes = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
    if not classes:
        logger.error(f"❌ No class subdirs in {directory}")
        return False
    valid_ext = tuple(config["validation"]["supported_formats"])
    total = 0
    for cls in classes:
        n = len([f for f in os.listdir(os.path.join(directory, cls))
                 if f.lower().endswith(valid_ext)])
        if n < min_imgs:
            logger.warning(f"  ⚠️  '{cls}' has only {n} images (min={min_imgs})")
        total += n
    logger.info(f"  ✅ {directory}: {len(classes)} classes, {total} images")
    return True


logger.info("\n📂 Validating datasets …")
min_imgs = config["validation"]["min_images_per_class"]
if not all([
    validate_dir(TRAIN_DIR, min_imgs),
    validate_dir(VAL_DIR, min_imgs),
    validate_dir(TEST_DIR, min_imgs),
]):
    logger.error("❌ Dataset validation failed — aborting.")
    sys.exit(1)
logger.info("✅ All datasets valid\n")

# ─── Callback: training logger ───────────────────────────────────────────────
class TrainingLogger(Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        logger.debug(
            f"Epoch {epoch+1}: "
            f"loss={logs.get('loss', 0):.4f}  acc={logs.get('accuracy', 0):.4f}  "
            f"val_loss={logs.get('val_loss', 0):.4f}  val_acc={logs.get('val_accuracy', 0):.4f}"
        )

# ─── Visualizations ──────────────────────────────────────────────────────────
def plot_training_history(history_dict: dict, save_dir: str):
    if not VIZ_AVAILABLE:
        logger.warning("⚠️  matplotlib not available — skipping training curves")
        return
    try:
        acc, val_acc, loss, val_loss = [], [], [], []
        for phase in ("phase1", "phase2"):
            h = history_dict.get(phase, {})
            acc.extend(h.get("accuracy", []))
            val_acc.extend(h.get("val_accuracy", []))
            loss.extend(h.get("loss", []))
            val_loss.extend(h.get("val_loss", []))
        if not acc:
            return
        epochs = range(1, len(acc) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(epochs, acc,     label="Train",      linewidth=2)
        axes[0].plot(epochs, val_acc, label="Validation", linewidth=2, linestyle="--")
        axes[0].set_title("Accuracy",  fontsize=13)
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
        axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, loss,     label="Train",      linewidth=2)
        axes[1].plot(epochs, val_loss, label="Validation", linewidth=2, linestyle="--")
        axes[1].set_title("Loss",  fontsize=13)
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
        axes[1].legend(); axes[1].grid(alpha=0.3)

        plt.tight_layout()
        p = os.path.join(save_dir, "training_curves.png")
        plt.savefig(p, dpi=150); plt.close()
        logger.info(f"✅ Training curves → {p}")
    except Exception as e:
        logger.error(f"❌ plot_training_history: {e}")


def plot_confusion_matrix_heatmap(cm, class_names: list, save_dir: str):
    if not VIZ_AVAILABLE:
        logger.warning("⚠️  seaborn not available — skipping confusion matrix")
        return
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel("Predicted"); plt.ylabel("True")
        plt.title("Confusion Matrix"); plt.tight_layout()
        p = os.path.join(save_dir, "confusion_matrix.png")
        plt.savefig(p, dpi=150); plt.close()
        logger.info(f"✅ Confusion matrix → {p}")
    except Exception as e:
        logger.error(f"❌ plot_confusion_matrix_heatmap: {e}")


def visualize_embeddings(model, data_gen, class_names: list, save_dir: str,
                         max_samples: int = 800):
    if not VIZ_AVAILABLE:
        logger.warning("⚠️  sklearn/matplotlib not available — skipping t-SNE")
        return
    try:
        logger.info("📊 Generating t-SNE embeddings …")
        # Find GAP layer for feature extraction
        gap_layer = next(
            (l for l in model.layers if isinstance(l, GlobalAveragePooling2D)),
            None
        )
        if gap_layer is None:
            logger.warning("⚠️  GAP layer not found — skipping t-SNE")
            return
        extractor = Model(inputs=model.input, outputs=gap_layer.output)

        features, labels = [], []
        data_gen.reset()
        for _ in range(len(data_gen)):
            bx, by = next(data_gen)
            features.append(extractor.predict(bx, verbose=0))
            labels.append(np.argmax(by, axis=1))
            if sum(len(f) for f in features) >= max_samples:
                break
        features = np.concatenate(features)[:max_samples]
        labels   = np.concatenate(labels)[:max_samples]

        tsne     = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
        proj     = tsne.fit_transform(features)

        plt.figure(figsize=(10, 8))
        sc = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap="tab10", alpha=0.65, s=30)
        plt.legend(handles=sc.legend_elements()[0], labels=class_names, title="Class")
        plt.title("t-SNE Feature Projection"); plt.tight_layout()
        p = os.path.join(save_dir, "feature_embeddings_tsne.png")
        plt.savefig(p, dpi=150); plt.close()
        logger.info(f"✅ t-SNE → {p}")
    except Exception as e:
        logger.error(f"❌ visualize_embeddings: {e}")

# ─── Data generators ─────────────────────────────────────────────────────────
logger.info("📂 Creating data generators …")
aug = config["augmentation"]
br  = aug.get("brightness_range", None)

try:
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=aug["rotation_range"],
        width_shift_range=aug["width_shift_range"],
        height_shift_range=aug["height_shift_range"],
        zoom_range=aug["zoom_range"],
        horizontal_flip=aug["horizontal_flip"],
        vertical_flip=aug["vertical_flip"],
        shear_range=aug["shear_range"],
        fill_mode=aug["fill_mode"],
        brightness_range=br,
        channel_shift_range=aug.get("channel_shift_range", 0.0),
    )
    val_test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", seed=SEED
    )
    val_data = val_test_datagen.flow_from_directory(
        VAL_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False
    )
    test_data = val_test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False
    )
    NUM_CLASSES = train_data.num_classes
    expected_classes = set(config.get("species", train_data.class_indices.keys()))
    if set(train_data.class_indices) != expected_classes:
        raise ValueError(
            f"Dataset classes {sorted(train_data.class_indices)} do not match "
            f"configured species {sorted(expected_classes)}"
        )
    if val_data.class_indices != train_data.class_indices or test_data.class_indices != train_data.class_indices:
        raise ValueError("Train, validation, and test class mappings differ")
    logger.info(f"✅ Loaded: {NUM_CLASSES} classes, "
                f"{len(train_data.classes)} train / {len(val_data.classes)} val / "
                f"{len(test_data.classes)} test")
    logger.info(f"   Class map: {train_data.class_indices}")
except Exception as e:
    logger.error(f"❌ Data loading failed: {e}")
    sys.exit(1)

# ─── Save class indices (critical for inference) ──────────────────────────────
ci_path = os.path.join(MODEL_DIR, "class_indices.json")
try:
    with open(ci_path, "w") as f:
        json.dump(train_data.class_indices, f, indent=2)
    logger.info(f"✅ Class indices saved → {ci_path}")
except Exception as e:
    logger.error(f"❌ Could not save class indices: {e}"); sys.exit(1)

# ─── Class weights ───────────────────────────────────────────────────────────
try:
    cw_vals = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_data.classes),
        y=train_data.classes
    )
    class_weights = dict(enumerate(cw_vals))
    logger.info(f"✅ Class weights: {class_weights}")
except Exception as e:
    logger.error(f"❌ Class weight computation failed: {e}"); sys.exit(1)

# ─── Model architecture ───────────────────────────────────────────────────────
logger.info("\n🔨 Building EfficientNetV2-S …")
try:
    backbone_name = config["model"].get("base_model", "EfficientNetV2S")
    backbones = {"EfficientNetV2S": EfficientNetV2S, "EfficientNetV2L": EfficientNetV2L}
    if backbone_name not in backbones:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    base_model = backbones[backbone_name](
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(DENSE_1, activation="relu")(x)
    x = Dropout(DROP_1)(x)
    if DENSE_2 > 0:
        x = Dense(DENSE_2, activation="relu")(x)
        x = Dropout(DROP_2)(x)
    outputs = Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    logger.info(f"✅ Model built  (dense={DENSE_1}→{DENSE_2 or '–'}, dropout={DROP_1}/{DROP_2})")
except Exception as e:
    logger.error(f"❌ Model build failed: {e}"); sys.exit(1)

# ─── Compile — Phase 1 ───────────────────────────────────────────────────────
try:
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTH),
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")]
    )
    logger.info("✅ Compiled (Phase 1)")
except Exception as e:
    logger.error(f"❌ Compile failed: {e}"); sys.exit(1)

# ─── Callbacks ───────────────────────────────────────────────────────────────
ckpt_path = os.path.join(MODEL_DIR, f"best_model_{TIMESTAMP}.keras")
callbacks = [
    ModelCheckpoint(
        filepath=ckpt_path,
        monitor=CKPT_MONITOR, mode=CKPT_MODE,
        save_best_only=True, verbose=1
    ),
    EarlyStopping(
        monitor=MONITOR,
        mode="min" if MONITOR.endswith("loss") else "max",
        patience=config["callbacks"]["early_stopping_patience"],
        restore_best_weights=True, verbose=1
    ),
    ReduceLROnPlateau(
        monitor=MONITOR,
        mode="min" if MONITOR.endswith("loss") else "max",
        factor=config["callbacks"]["reduce_lr_factor"],
        patience=config["callbacks"]["reduce_lr_patience"],
        min_lr=config["callbacks"]["min_lr"], verbose=1
    ),
    TensorBoard(
        log_dir=os.path.join(MODEL_DIR, f"logs_{TIMESTAMP}"),
        histogram_freq=0          # 0 = faster, no weight histograms
    ),
    TrainingLogger(),
]

# ─── Phase 1: head training ───────────────────────────────────────────────────
try:
    logger.info("\n🔹 Phase 1: Training classifier head (backbone frozen)\n")
    h1 = model.fit(
        train_data, validation_data=val_data,
        epochs=EPOCHS, callbacks=callbacks,
        class_weight=class_weights, verbose=1
    )
    logger.info("✅ Phase 1 complete")
except Exception as e:
    logger.error(f"❌ Phase 1 failed: {e}"); sys.exit(1)

# ─── Phase 2: fine-tuning ─────────────────────────────────────────────────────
try:
    logger.info(f"\n🔹 Phase 2: Fine-tuning top {FT_LAYERS} backbone layers\n")
    base_model.trainable = True
    for layer in base_model.layers[:-FT_LAYERS]:
        layer.trainable = False

    # Freeze all BatchNorm layers in backbone during fine-tune for stability
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=LR / FT_LR_FACTOR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTH),
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")]
    )
    logger.info(f"✅ Fine-tune LR = {LR / FT_LR_FACTOR:.2e}")

    h2 = model.fit(
        train_data, validation_data=val_data,
        epochs=FT_EPOCHS, callbacks=callbacks,
        class_weight=class_weights, verbose=1
    )
    logger.info("✅ Phase 2 complete")
except Exception as e:
    logger.error(f"❌ Phase 2 failed: {e}"); sys.exit(1)

# ─── Evaluation ──────────────────────────────────────────────────────────────
try:
    # Evaluate the best checkpoint (selected on CKPT_MONITOR), not whatever
    # weights EarlyStopping restored — the saved artifact must match the report.
    if os.path.exists(ckpt_path):
        logger.info(f"\n🔹 Loading best checkpoint ({CKPT_MONITOR}) → {ckpt_path}")
        model = tf.keras.models.load_model(ckpt_path)
    logger.info("\n📊 Evaluating on test set …\n")
    eval_res = model.evaluate(test_data, verbose=1)
    test_loss, test_acc, test_top3 = eval_res[0], eval_res[1], eval_res[2]

    logger.info(f"  Test Loss         : {test_loss:.4f}")
    logger.info(f"  Test Accuracy     : {test_acc:.4f} ({test_acc*100:.2f}%)")
    logger.info(f"  Test Top-3 Acc    : {test_top3:.4f} ({test_top3*100:.2f}%)")

    preds       = model.predict(test_data, verbose=0)
    y_pred      = np.argmax(preds, axis=1)
    y_true      = test_data.classes
    idx2class   = {v: k for k, v in train_data.class_indices.items()}
    target_names = [idx2class[i] for i in range(NUM_CLASSES)]

    report_str  = classification_report(y_true, y_pred, target_names=target_names)
    report_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    conf_mat    = confusion_matrix(y_true, y_pred)

    logger.info(f"\n{report_str}")
    logger.info(f"\nConfusion Matrix:\n{conf_mat}")

    plot_confusion_matrix_heatmap(conf_mat, target_names, MODEL_DIR)
    visualize_embeddings(model, test_data, target_names, MODEL_DIR)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_top3_accuracy": float(test_top3),
        "class_report": report_dict,
        "confusion_matrix": conf_mat.tolist(),
    }
    mp = os.path.join(MODEL_DIR, f"metrics_{TIMESTAMP}.json")
    with open(mp, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"✅ Metrics → {mp}")

except Exception as e:
    logger.error(f"❌ Evaluation failed: {e}"); sys.exit(1)

# ─── Save final model & history ───────────────────────────────────────────────
try:
    final_path = os.path.join(MODEL_DIR, "footprint_cnn_final.keras")
    model.save(final_path)
    logger.info(f"✅ Final model → {final_path}")

    history = {
        "phase1": {k: [float(v) for v in vs] for k, vs in h1.history.items()},
        "phase2": {k: [float(v) for v in vs] for k, vs in h2.history.items()},
    }
    hp = os.path.join(MODEL_DIR, f"training_history_{TIMESTAMP}.json")
    with open(hp, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"✅ History → {hp}")

    plot_training_history(history, MODEL_DIR)

    meta = {
        "timestamp": TIMESTAMP,
        "backbone": backbone_name,
        "config": config,
        "num_classes": NUM_CLASSES,
        "class_indices": train_data.class_indices,
        "train_samples": len(train_data.classes),
        "val_samples": len(val_data.classes),
        "test_samples": len(test_data.classes),
        "accuracy_target": [ACC_MIN, ACC_MAX],
        "final_metrics": {
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "test_top3_accuracy": float(test_top3),
        },
    }
    mmp = os.path.join(MODEL_DIR, f"training_metadata_{TIMESTAMP}.json")
    with open(mmp, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"✅ Metadata → {mmp}")

except Exception as e:
    logger.error(f"❌ Save failed: {e}"); sys.exit(1)

# ─── Summary ─────────────────────────────────────────────────────────────────
if test_acc < ACC_MIN:
    target_verdict = (
        f"BELOW target band ({ACC_MIN*100:.0f}-{ACC_MAX*100:.0f}%). "
        "Inspect the confusion matrix; add real images for weak classes."
    )
elif test_acc > ACC_MAX:
    target_verdict = (
        f"ABOVE target band ({ACC_MIN*100:.0f}-{ACC_MAX*100:.0f}%). "
        "Confirm there is no train/test leakage before reporting this result."
    )
else:
    target_verdict = f"WITHIN target band ({ACC_MIN*100:.0f}-{ACC_MAX*100:.0f}%)."

logger.info("\n" + "=" * 60)
logger.info("🎉 Training complete!")
logger.info(f"   Accuracy  : {test_acc*100:.2f}%")
logger.info(f"   Top-3 Acc : {test_top3*100:.2f}%")
logger.info(f"   Macro F1  : {report_dict['macro avg']['f1-score']*100:.2f}%")
logger.info(f"   Target    : {target_verdict}")
logger.info(f"   Model     : {final_path}")
logger.info(f"   TensorBoard: tensorboard --logdir={MODEL_DIR}/logs_{TIMESTAMP}")
logger.info("=" * 60 + "\n")
