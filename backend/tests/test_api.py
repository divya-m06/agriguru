import io
import pytest
from PIL import Image


def test_health_endpoint(client):
    """GET /api/v1/health returns app and model statuses."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app"] == "ok"
    assert "models" in data
    assert "crop_recommendation" in data["models"]
    assert "yield_prediction" in data["models"]
    assert "fertilizer_recommendation" in data["models"]
    assert "disease_detection" in data["models"]


def test_models_endpoint(client):
    """GET /api/v1/models returns catalog with metrics and plain-language limitations."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert len(data["models"]) == 4
    for model in data["models"]:
        assert "key" in model
        assert "name" in model
        assert "version" in model
        assert "limitations" in model
        assert len(model["limitations"]) > 5


def test_meta_options_endpoint(client):
    """GET /api/v1/meta/options returns form options, ranges and crop name mapping."""
    response = client.get("/api/v1/meta/options")
    assert response.status_code == 200
    data = response.json()
    assert "crop_recommendation" in data
    assert "yield_prediction" in data
    assert "fertilizer_recommendation" in data
    assert "crop_names" in data
    assert len(data["crop_names"]) > 0


# --- CROP RECOMMENDATION ---

def test_crop_predict_validation_error(client):
    """POST /api/v1/predict/crop with out-of-range pH returns 422 with standard error shape."""
    payload = {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": -2.0,  # Invalid: negative pH
        "rainfall": 202.9,
    }
    response = client.post("/api/v1/predict/crop", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "validation_error"
    assert "message" in data["error"]


def test_crop_predict_happy_path(client, registry):
    """POST /api/v1/predict/crop with valid features returns top-3 recommendations."""
    model_info = registry.get_model("crop_recommendation")
    if not model_info or not model_info.is_loaded:
        pytest.skip(f"Crop model not loaded: {model_info.error if model_info else 'Not found'}")

    payload = {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    response = client.post("/api/v1/predict/crop", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "top_crop" in data
    assert "recommendations" in data
    assert len(data["recommendations"]) == 3
    assert data["recommendations"][0]["crop"] == data["top_crop"]


# --- YIELD PREDICTION ---

def test_yield_predict_validation_error(client):
    """POST /api/v1/predict/yield with invalid crop returns 422."""
    payload = {
        "crop": "NonExistentCrop123",
        "year": 2005,
        "rainfall_mm": 1200.0,
        "pesticides_tonnes": 500.0,
        "temperature_c": 24.0,
    }
    response = client.post("/api/v1/predict/yield", json=payload)
    # If model is loaded, it rejects with 422. If model not loaded, returns 503
    assert response.status_code in [422, 503]
    data = response.json()
    assert "error" in data


def test_yield_predict_happy_path(client, registry):
    """POST /api/v1/predict/yield returns yield predictions and intervals."""
    model_info = registry.get_model("yield_prediction")
    if not model_info or not model_info.is_loaded:
        pytest.skip(f"Yield model not loaded: {model_info.error if model_info else 'Not found'}")

    payload = {
        "crop": "Maize",
        "year": 2005,
        "rainfall_mm": 1100.0,
        "pesticides_tonnes": 1200.0,
        "temperature_c": 22.5,
        "area": "India",
    }
    response = client.post("/api/v1/predict/yield", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "Maize"
    assert data["yield_hg_ha"] > 0
    assert data["yield_t_ha"] > 0
    assert "variant_used" in data


# --- FERTILIZER RECOMMENDATION ---

def test_fertilizer_predict_validation_error(client):
    """POST /api/v1/predict/fertilizer with unknown soil type returns 422."""
    payload = {
        "temperature": 26.0,
        "humidity": 52.0,
        "moisture": 38.0,
        "soil_type": "MartianSoil",
        "crop_type": "Maize",
        "nitrogen": 37.0,
        "potassium": 0.0,
        "phosphorous": 0.0,
    }
    response = client.post("/api/v1/predict/fertilizer", json=payload)
    assert response.status_code in [422, 503]
    data = response.json()
    assert "error" in data


def test_fertilizer_predict_happy_path(client, registry):
    """POST /api/v1/predict/fertilizer returns top-3 fertilizers."""
    model_info = registry.get_model("fertilizer_recommendation")
    if not model_info or not model_info.is_loaded:
        pytest.skip(f"Fertilizer model not loaded: {model_info.error if model_info else 'Not found'}")

    payload = {
        "temperature": 26.0,
        "humidity": 52.0,
        "moisture": 38.0,
        "soil_type": "Sandy",
        "crop_type": "Maize",
        "nitrogen": 37.0,
        "potassium": 0.0,
        "phosphorous": 0.0,
    }
    response = client.post("/api/v1/predict/fertilizer", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "top_fertilizer" in data
    assert len(data["recommendations"]) == 3


# --- DISEASE DETECTION ---

def test_disease_predict_invalid_media_type(client):
    """POST /api/v1/predict/disease with text file renamed .jpg returns 415."""
    fake_jpg = io.BytesIO(b"This is just plain text content masquerading as an image.")
    files = {"file": ("leaf.jpg", fake_jpg, "image/jpeg")}
    response = client.post("/api/v1/predict/disease", files=files)
    assert response.status_code == 415
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "unsupported_media_type"


def test_disease_predict_oversized_file(client):
    """POST /api/v1/predict/disease with file > 8MB returns 413."""
    oversized = io.BytesIO(b"0" * (9 * 1024 * 1024))  # 9MB
    files = {"file": ("huge_leaf.jpg", oversized, "image/jpeg")}
    response = client.post("/api/v1/predict/disease", files=files)
    assert response.status_code == 413
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "file_too_large"


def test_disease_predict_synthetic_image(client, registry):
    """POST /api/v1/predict/disease with valid synthetic image tests Grad-CAM on and off."""
    model_info = registry.get_model("disease_detection")
    if not model_info or not model_info.is_loaded:
        pytest.skip(f"Disease model not loaded: {model_info.error if model_info else 'Not found'}")

    # Generate synthetic 224x224 RGB image
    img = Image.new("RGB", (224, 224), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    # 1. Grad-CAM enabled
    files = {"file": ("leaf_test.jpg", io.BytesIO(img_bytes), "image/jpeg")}
    res_with_cam = client.post("/api/v1/predict/disease?gradcam=true", files=files)
    assert res_with_cam.status_code == 200
    data_cam = res_with_cam.json()
    assert "predicted_crop" in data_cam
    assert "predicted_disease" in data_cam
    assert "confidence" in data_cam
    assert "uncertain" in data_cam
    assert len(data_cam["top_predictions"]) == 3

    # 2. Grad-CAM disabled
    files_no_cam = {"file": ("leaf_test.jpg", io.BytesIO(img_bytes), "image/jpeg")}
    res_no_cam = client.post("/api/v1/predict/disease?gradcam=false", files=files_no_cam)
    assert res_no_cam.status_code == 200
    data_no_cam = res_no_cam.json()
    assert data_no_cam["gradcam_base64"] is None


# --- HISTORY ROUND TRIP ---

def test_history_round_trip(client):
    """GET and DELETE /api/v1/history round trip."""
    # 1. Fetch initial history
    res = client.get("/api/v1/history?limit=10&offset=0")
    assert res.status_code == 200
    data = res.json()
    assert "items" in data
    assert "total" in data

    # 2. If records exist, test deleting one
    if data["items"]:
        first_id = data["items"][0]["id"]
        del_res = client.delete(f"/api/v1/history/{first_id}")
        assert del_res.status_code == 200
        del_data = del_res.json()
        assert del_data["success"] is True
        assert del_data["id"] == first_id

        # Deleting again should return 404
        del_404 = client.delete(f"/api/v1/history/{first_id}")
        assert del_404.status_code == 404
        assert del_404.json()["error"]["code"] == "not_found"
    else:
        # Test 404 for nonexistent ID
        del_404 = client.delete("/api/v1/history/999999")
        assert del_404.status_code == 404
        assert del_404.json()["error"]["code"] == "not_found"
