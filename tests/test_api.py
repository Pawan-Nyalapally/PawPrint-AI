"""API endpoint tests for PawPrintAI."""

import io

import pytest
from PIL import Image


def _make_test_image() -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(120, 80, 40)).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert "disclaimer" in data


def test_get_classes(client):
    response = client.get("/classes")
    assert response.status_code == 200
    data = response.get_json()
    assert data["count"] == 10
    expected_classes = {"black_bear", "bob_cat", "coyote", "goose", "gray_fox", "horse", "mink", "muledeer", "raccoon", "western_grey_squirrel"}
    assert set(data["classes"]) == expected_classes


def test_get_history(client):
    response = client.get("/history")
    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


def test_predict_no_file(client):
    response = client.post("/predict")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_invalid_extension(client):
    data = {"file": (io.BytesIO(b"not an image"), "test.txt")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 400


def test_predict_success(client):
    image = _make_test_image()
    data = {"file": (image, "footprint.jpg")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    body = response.get_json()
    assert "animal" in body
    assert "confidence" in body
    assert "disclaimer" in body


def test_serve_frontend(client):
    response = client.get("/")
    assert response.status_code == 200


def test_404_unknown_route(client):
    response = client.get("/nonexistent-endpoint")
    assert response.status_code == 404
