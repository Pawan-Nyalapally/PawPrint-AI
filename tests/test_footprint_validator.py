"""
Unit tests for the Zero-Shot Footprint Image Validator module.
"""

import os
import pytest
from PIL import Image
from backend.utils.footprint_validator import validate_footprint_image


@pytest.fixture
def temp_images(tmp_path):
    """Generate temporary test images for validation tests."""
    # 1. Valid Earthy Ground Footprint Test Image
    footprint_path = tmp_path / "footprint_test.jpg"
    img = Image.new("RGB", (224, 224), color=(100, 70, 45))
    img.save(footprint_path)

    # 2. Extremely Low Resolution Image
    tiny_path = tmp_path / "tiny_test.jpg"
    img_tiny = Image.new("RGB", (20, 20), color=(100, 100, 100))
    img_tiny.save(tiny_path)

    # 3. Completely Black Image
    black_path = tmp_path / "black_test.jpg"
    img_black = Image.new("RGB", (224, 224), color=(0, 0, 0))
    img_black.save(black_path)

    return {
        "footprint": str(footprint_path),
        "tiny": str(tiny_path),
        "black": str(black_path),
        "nonexistent": str(tmp_path / "does_not_exist.jpg")
    }


def test_validate_nonexistent_file(temp_images):
    is_valid, reason, conf = validate_footprint_image(temp_images["nonexistent"])
    assert is_valid is False
    assert "File does not exist" in reason


def test_validate_low_resolution(temp_images):
    is_valid, reason, conf = validate_footprint_image(temp_images["tiny"])
    assert is_valid is False
    assert "resolution too low" in reason.lower()


def test_validate_dark_image(temp_images):
    is_valid, reason, conf = validate_footprint_image(temp_images["black"])
    assert is_valid is False
    assert "too dark" in reason.lower()


def test_validate_valid_image(temp_images):
    is_valid, reason, conf = validate_footprint_image(temp_images["footprint"])
    assert is_valid is True


def test_validate_non_footprint_rejection(temp_images, monkeypatch):
    """Test that zero-shot filter rejects images with human/object labels."""
    from unittest.mock import MagicMock
    import backend.utils.footprint_validator as validator

    mock_model = MagicMock()
    mock_decode = lambda preds, top=5: [[("n000", "suit", 0.85), ("n001", "groom", 0.10)]]
    mock_preprocess = lambda x: x

    monkeypatch.setattr(validator, "_get_imagenet_validator", lambda: (mock_model, mock_decode, mock_preprocess))

    is_valid, reason, conf = validate_footprint_image(temp_images["footprint"])
    assert is_valid is False
    assert "non-footprint elements" in reason.lower()
    assert "suit" in reason.lower()

