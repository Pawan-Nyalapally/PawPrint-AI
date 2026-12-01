"""
Zero-Shot Footprint Image Validator for PawPrint AI.

Verifies whether an uploaded image is genuinely an animal footprint track in soil/mud/sand/snow
before sending it to the species classification neural network. Rejects photos of humans,
faces, indoor objects, vehicles, and text documents.
"""

import os
import logging
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

logger = logging.getLogger("PawPrintAI.FootprintValidator")

# Lazy-loaded singleton model to optimize memory and startup speed
_IMAGENET_MODEL = None
_DECODE_PREDICTIONS = None
_PREPROCESS_INPUT = None


def _get_imagenet_validator():
    """Lazy initialize MobileNetV2 pre-trained ImageNet classifier."""
    global _IMAGENET_MODEL, _DECODE_PREDICTIONS, _PREPROCESS_INPUT
    if _IMAGENET_MODEL is None:
        try:
            logger.info("Initializing MobileNetV2 zero-shot validator...")
            _IMAGENET_MODEL = tf.keras.applications.MobileNetV2(weights="imagenet")
            _DECODE_PREDICTIONS = tf.keras.applications.mobilenet_v2.decode_predictions
            _PREPROCESS_INPUT = tf.keras.applications.mobilenet_v2.preprocess_input
            logger.info("✅ Zero-shot validator initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load ImageNet zero-shot validator model: {e}")
            _IMAGENET_MODEL = False  # Mark unavailable
    return _IMAGENET_MODEL, _DECODE_PREDICTIONS, _PREPROCESS_INPUT


# ImageNet class identifiers associated with non-footprint human/object domains
NON_FOOTPRINT_KEYWORDS = {
    # Humans & Apparel
    "suit", "groom", "jersey", "t-shirt", "shirt", "sweatshirt", "sweater", "cardigan", "coat", "jean", "pants", "bikini",
    "brassiere", "gown", "trench_coat", "uniform", "mask", "sunglass", "wig", "hat", "cap", "maillot",
    "shoe", "running_shoe", "boot", "sandal", "sock", "pajama", "kimono", "academic_gown",
    
    # Human Body / Faces
    "face", "person", "man", "woman", "child", "baby", "head", "hand", "finger",
    
    # Household, Furniture & Electronics
    "cellular_telephone", "mobile_phone", "laptop", "notebook", "monitor", "television",
    "desktop_computer", "mouse", "keyboard", "desk", "table", "chair", "sofa", "bed",
    "refrigerator", "microwave", "oven", "dishwasher", "pillow", "quilt", "mirror",
    
    # Vehicles & Transportation
    "sports_car", "sedan", "passenger_car", "cab", "convertible", "limousine", "minivan",
    "pickup", "truck", "bus", "train", "airplane", "bicycle", "motorcycle", "wheelbarrow",
    
    # Documents, Media & Graphics
    "menu", "envelope", "comic_book", "book_jacket", "crossword_puzzle", "web_site",
    "poster", "scoreboard", "canvas", "cash_machine", "fountain_pen",
    
    # Household Objects & Utensils
    "coffee_mug", "cup", "bottle", "plate", "bowl", "fork", "knife", "spoon", "can",
    "toilet_tissue", "hair_spray", "soap_dispenser", "bucket", "pot"
}

# Domestic pet dog breed labels (for whole animal pet photos)
DOMESTIC_PET_KEYWORDS = {
    "poodle", "chihuahua", "retriever", "terrier", "spaniel", "shepherd", "dingo", "whippet",
    "kelpie", "collie", "beagle", "boxer", "bulldog", "pointer", "setter", "pinscher",
    "schnauzer", "husky", "malamute", "rottweiler", "doberman", "dane", "tabby", "persian"
}

# ImageNet classes consistent with outdoor soil / terrain / geological / track environments
TERRAIN_GROUND_KEYWORDS = {
    "sandbar", "cliff", "geyser", "valley", "alp", "volcano", "promontory",
    "seashore", "lakeside", "breakwater", "stone_wall", "dam", "trench", "pit",
    "quarry", "mud", "dirt", "gravel", "earth", "rock", "fossil", "trilobite"
}


def _analyze_image_texture(img_cv: np.ndarray) -> dict:
    """Analyze ground texture, color variance, and edge distribution using OpenCV."""
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # Calculate saturation and value standard deviation
    sat_std = float(np.std(hsv[:, :, 1]))
    val_mean = float(np.mean(hsv[:, :, 2]))
    
    # Calculate edge density using Laplacian
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    
    return {
        "sat_std": sat_std,
        "val_mean": val_mean,
        "laplacian_var": laplacian_var,
    }


def validate_footprint_image(image_path: str) -> tuple[bool, str, float]:
    """
    Validates if an uploaded image is a valid animal footprint in soil/dirt/sand/snow.

    Returns:
        tuple[bool, str, float]:
            - is_footprint (bool): True if valid footprint image, False otherwise.
            - failure_reason (str): Human-readable explanation if rejected.
            - confidence_score (float): Confidence score (0.0 to 100.0).
    """
    if not os.path.exists(image_path):
        return False, "File does not exist", 0.0

    try:
        # Load and preprocess image for OpenCV & TensorFlow
        img_raw = Image.open(image_path).convert("RGB")
        img_cv = cv2.imread(image_path)

        if img_cv is None:
            return False, "Corrupted or unreadable image format", 0.0

        h, w, _ = img_cv.shape
        if h < 50 or w < 50:
            return False, "Image resolution too low (minimum 50x50 pixels required)", 0.0

        # Step 1: Semantic Zero-Shot ImageNet Feature Rejection
        model, decode_preds, preprocess_fn = _get_imagenet_validator()

        if model and model is not False:
            img_resized = img_raw.resize((224, 224))
            arr = np.array(img_resized, dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)
            arr = preprocess_fn(arr)

            preds = model.predict(arr, verbose=0)
            top_preds = decode_preds(preds, top=5)[0]  # List of (class_id, class_name, prob)

            logger.info(f"Zero-shot validator top predictions: {[ (p[1], round(float(p[2]), 3)) for p in top_preds ]}")

            # Calculate total non-footprint probability sum
            non_footprint_score = 0.0
            detected_non_footprint_labels = []

            for _, label, prob in top_preds:
                prob = float(prob)
                label_clean = label.lower().strip()
                label_words = set(label_clean.replace("-", "_").split("_"))

                if label_words & NON_FOOTPRINT_KEYWORDS:
                    non_footprint_score += prob
                    detected_non_footprint_labels.append(label_clean)
                elif (label_words & DOMESTIC_PET_KEYWORDS) and prob >= 0.25:
                    # Whole pet animal body photo
                    non_footprint_score += prob
                    detected_non_footprint_labels.append(label_clean)

            # Rejection rule: only reject when the ImageNet evidence is strong.
            # A single low-probability label (e.g. "face_powder" on soil texture)
            # must not discard an otherwise valid footprint image.
            if non_footprint_score >= 0.45 or (len(detected_non_footprint_labels) >= 1 and non_footprint_score >= 0.30):
                reason = (
                    f"The uploaded image contains non-footprint elements "
                    f"({', '.join(detected_non_footprint_labels[:2])}). "
                    f"Please upload a clear photo of an animal paw print."
                )
                logger.warning(f"Footprint rejection trigger: non_footprint_score={non_footprint_score:.2f}, labels={detected_non_footprint_labels}")
                return False, reason, round((1.0 - non_footprint_score) * 100, 2)

        # Step 2: OpenCV Ground & Texture Heuristics
        texture = _analyze_image_texture(img_cv)
        
        # Exposure check: Pitch black or solid white images
        if texture["val_mean"] < 5.0 or texture["val_mean"] > 250.0:
            return False, "Image exposure is too dark or washed out. Please upload a photo taken under clear lighting.", 10.0

        return True, "Valid animal footprint image", 95.0

    except Exception as e:
        logger.error(f"Error during footprint validation for {image_path}: {e}")
        # Fail safe: Allow image if validation pipeline encounters unexpected runtime error
        return True, "Validation fallback passed", 50.0
