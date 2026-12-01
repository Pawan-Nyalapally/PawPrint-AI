"""Shared pytest fixtures — stub TensorFlow before app import."""

import os
import shutil
import sys
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Keep tests away from the real demo database (pawprint.db).
_TEST_TMPDIR = tempfile.mkdtemp(prefix="pawprint-tests-")
os.environ["PAWPRINT_DB_PATH"] = os.path.join(_TEST_TMPDIR, "test.db")

_real_exists = os.path.exists

# 10-class mock model output (matches config.json species list order)
MOCK_CLASSES = [
    "black_bear", "bob_cat", "coyote", "goose", "gray_fox",
    "horse", "mink", "muledeer", "raccoon", "western_grey_squirrel"
]
mock_model = MagicMock()
# Return high confidence for last class (western_grey_squirrel)
mock_pred = np.zeros((1, 10))
mock_pred[0, -1] = 0.95
mock_model.predict.return_value = mock_pred
mock_model.output_shape = (None, 10)


def _install_tf_mock():
    """Inject a lightweight TensorFlow stub so tests run without TF installed."""
    tf = MagicMock()
    keras = MagicMock()
    models = MagicMock()
    models.load_model.return_value = mock_model
    keras.models = models

    efficientnet_v2 = MagicMock()
    efficientnet_v2.preprocess_input = lambda x: x
    mobilenet_v2 = MagicMock()
    mobilenet_v2.preprocess_input = lambda x: x
    mobilenet_v2.decode_predictions = lambda preds, top=5: [[("n000", "sandbar", 0.95)]]

    applications = MagicMock()
    applications.efficientnet_v2 = efficientnet_v2
    applications.mobilenet_v2 = mobilenet_v2
    applications.MobileNetV2.return_value = MagicMock()
    keras.applications = applications

    tf.keras = keras

    sys.modules["tensorflow"] = tf
    sys.modules["tensorflow.keras"] = keras
    sys.modules["tensorflow.keras.models"] = models
    sys.modules["tensorflow.keras.applications"] = applications
    sys.modules["tensorflow.keras.applications.efficientnet_v2"] = efficientnet_v2


def _exists(path: str) -> bool:
    if "footprint_cnn" in path:
        return True
    if "class_indices.json" in path:
        return True
    return _real_exists(path)


_install_tf_mock()

_exists_patch = patch("os.path.exists", side_effect=_exists)
_exists_patch.start()

# Also patch class_indices.json loading
import json as _json
import io
_real_open = open
def _mock_open(path, *args, **kwargs):
    if "class_indices.json" in str(path):
        class_indices = {cls: i for i, cls in enumerate(MOCK_CLASSES)}
        return io.StringIO(_json.dumps(class_indices))
    return _real_open(path, *args, **kwargs)

_open_patch = patch("builtins.open", side_effect=_mock_open)
_open_patch.start()

from backend.app import app  # noqa: E402


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def pytest_sessionfinish(session, exitstatus):
    _exists_patch.stop()
    _open_patch.stop()
    shutil.rmtree(_TEST_TMPDIR, ignore_errors=True)
