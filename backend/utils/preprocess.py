"""
Image Preprocessing and Test-Time Augmentation (TTA) Utility.

Handles loading, color conversion, resizing, scaling, and TTA batch generation
for EfficientNetV2-S inference.

IMPORTANT — keep this in sync with training:
``tf.keras.preprocessing.image.ImageDataGenerator`` resizes images with
NEAREST-neighbour interpolation. Using bilinear/bicubic here silently shifts
the input distribution and cost ~4-5 accuracy points in local testing
(67.8% vs 72.0% on the held-out test split). Do not "improve" this resize
without re-validating the model.
"""

import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input


def _load_rgb(image_path: str, target_size: tuple[int, int]) -> np.ndarray | None:
    """Load an image as an RGB float32 array resized exactly like training."""
    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (int(target_size[0]), int(target_size[1])),
                Image.Resampling.NEAREST,
            )
            return np.asarray(image, dtype=np.float32)
    except Exception:
        return None


def preprocess_image(image_path: str, target_size: tuple[int, int] = (224, 224)) -> np.ndarray | None:
    """
    Load and preprocess a single image for EfficientNetV2-S inference.

    Args:
        image_path (str): File path to the target image.
        target_size (tuple): Target (width, height) resolution (default: 224x224).

    Returns:
        np.ndarray of shape (1, target_size[1], target_size[0], 3), or None if image loading fails.
    """
    image = _load_rgb(image_path, target_size)
    if image is None:
        return None
    return np.expand_dims(preprocess_input(image), axis=0)


def preprocess_image_tta(image_path: str, target_size: tuple[int, int] = (224, 224)) -> np.ndarray | None:
    """
    Test-Time Augmentation (TTA) - creates a batch of 5 augmented variations of the image.

    Variants generated:
        0: Original view
        1: Horizontal flip
        2: Vertical flip
        3: 90-degree rotation
        4: 270-degree rotation

    Averaging model predictions over these augmented views reduces variance and improves stability.

    Args:
        image_path (str): File path to input image.
        target_size (tuple): Target (width, height) resolution.

    Returns:
        np.ndarray of shape (5, target_size[1], target_size[0], 3), or None if image loading fails.
    """
    image = _load_rgb(image_path, target_size)
    if image is None:
        return None

    variants = [
        image,                        # Original
        np.fliplr(image),             # Horizontal flip
        np.flipud(image),             # Vertical flip
        np.rot90(image, k=1),         # 90 degrees
        np.rot90(image, k=3),         # 270 degrees
    ]

    return np.stack([preprocess_input(v.copy()) for v in variants], axis=0)
