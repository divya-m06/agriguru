"""API contract tests. Tests for a model whose artifact is missing are skipped with the reason."""
import base64
import io
import json

import pytest
from PIL import Image

from conftest import DATA_DIR, require_loaded

CROP_ROW = {  # first row of Crop_recommendation.csv (label: rice)
    "N": 90, "P": 42, "K": 43, "temperature": 20.87974371,
    "humidity": 82.00274423, "ph": 6.502985292, "rainfall": 202.9355362,
}
FERT_ROW = {  # first row of Fertilizer Prediction.csv (label: Urea)
    "temperature": 26, "humidity": 52, "moisture": 38, "soil_type": "Sandy",
    "crop_type": "Maize", "nitrogen": 37, "potassium": 0, "phosphorous": 0,
}
YIELD_ROW = {  # first row of yield_df.csv (Albania, Maize, 1990)
    "crop": "Maize", "year": 1990, "rainfall_mm": 1485.0,
    "pesticides_tonnes": 121.0, "temperature_c": 16.37, "area": "Albania",
}


def assert_error(response, status: int, code: str):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}
    assert body["error"]["code"] == code
    assert "Traceback" not in response.text
    return body["error"]


def jpeg_bytes(size=(320, 240), color=(40, 140, 60), fmt="JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------- health / meta

def test_health_lists_all_models(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["app"] == "ok"
    assert data["status"] in ("ok", "degraded")
    assert set(data["models"]) == {"crop_recommendation", "fertilizer_recommendation",
                                   "yield_prediction", "disease_detection"}
    for status in data["models"].values():
        assert status["loaded"] or status["error"]  # unavailable models say why
        assert ":\\" not in (status["error"] or "")  # no absolute Windows paths leaked


def test_models_catalog(client):
    res = client.get("/api/v1/models")
    assert res.status_code == 200
    models = res.json()["models"]
    assert len(models) == 4
    assert all(m["limitations"] for m in models)


def test_meta_options_ranges_come_from_artifacts(client, registry):
    require_loaded(registry, "crop_recommendation")
    from app.config import settings
    from app.services.ranges import allowed_bounds

    data = client.get("/api/v1/meta/options").json()
    raw = json.loads((settings.model_dir("crop_recommendation") / "input_ranges.json").read_text())
    ph = data["crop_recommendation"]["allowed_ranges"]["ph"]
    assert ph["training_min"] == raw["ph"]["min"] and ph["training_max"] == raw["ph"]["max"]
    assert (ph["min"], ph["max"]) == allowed_bounds(raw["ph"]["min"], raw["ph"]["max"], 0.20, 0.0, 14.0)
    assert data["crop_recommendation"]["allowed_ranges"]["humidity"]["max"] <= 100
    assert data["crop_names"]["kidneybeans"] == "Kidney beans"


def test_unknown_route_uses_error_shape(client):
    assert_error(client.get("/api/v1/does-not-exist"), 404, "not_found")


# ---------------------------------------------------------------- crop

def test_crop_happy_path(client, registry):
    require_loaded(registry, "crop_recommendation")
    res = client.post("/api/v1/predict/crop", json=CROP_ROW)
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["top_crop"] == "rice"
    assert len(data["recommendations"]) == 3
    assert data["inputs"]["rainfall"] == 202.9355362  # exact value, no rounding
    probs = [r["probability"] for r in data["recommendations"]]
    assert probs == sorted(probs, reverse=True)


@pytest.mark.parametrize("field,value", [("ph", 15), ("ph", -2), ("humidity", 120), ("N", -1), ("rainfall", 1e300)])
def test_crop_out_of_range(client, registry, field, value):
    require_loaded(registry, "crop_recommendation")
    err = assert_error(client.post("/api/v1/predict/crop", json={**CROP_ROW, field: value}), 422, "validation_error")
    assert "must be between" in err["message"]


@pytest.mark.parametrize("payload", [
    {k: v for k, v in CROP_ROW.items() if k != "ph"},  # missing
    {**CROP_ROW, "ph": "6.5"},                          # string, not a number
    {**CROP_ROW, "ph": None},                           # null / empty
    {**CROP_ROW, "ph": True},                           # boolean
    {**CROP_ROW, "Humidity ": 80},                      # misspelled extra field
])
def test_crop_schema_errors(client, payload):
    assert_error(client.post("/api/v1/predict/crop", json=payload), 422, "validation_error")


def test_crop_rejects_nan(client):
    body = json.dumps(CROP_ROW).replace("6.502985292", "NaN")
    res = client.post("/api/v1/predict/crop", content=body, headers={"Content-Type": "application/json"})
    assert_error(res, 422, "validation_error")


# ---------------------------------------------------------------- yield

def test_yield_with_country(client, registry):
    require_loaded(registry, "yield_prediction")
    data = client.post("/api/v1/predict/yield", json=YIELD_ROW).json()
    assert data["variant_used"] == "with_country"
    assert data["area"] == "Albania"
    assert data["yield_hg_ha"] > 0
    assert abs(data["yield_t_ha"] * 10_000 - data["yield_hg_ha"]) < 1  # 1 t/ha = 10,000 hg/ha
    lo, hi = data["prediction_interval_80_t_ha"]
    assert lo <= hi
    assert data["warnings"] == []


def test_yield_unknown_country_falls_back(client, registry):
    require_loaded(registry, "yield_prediction")
    if not client.get("/api/v1/health").json()["models"]["yield_prediction"]["details"].get("no_country_variant_loaded"):
        pytest.skip("variant_a/ (no-country model) not available")
    data = client.post("/api/v1/predict/yield", json={**YIELD_ROW, "area": "Atlantis", "year": 2020}).json()
    assert data["variant_used"] == "no_country"
    assert data["area"] is None
    assert any("Atlantis" in w for w in data["warnings"])
    assert any("2020" in w for w in data["warnings"])  # outside 1990-2013

    no_area = client.post("/api/v1/predict/yield", json={**YIELD_ROW, "area": None}).json()
    assert no_area["variant_used"] == "no_country"


@pytest.mark.parametrize("patch,status", [
    ({"crop": "Bananas123"}, 422),
    ({"year": 2005.5}, 422),
    ({"year": 1800}, 422),
    ({"rainfall_mm": -5}, 422),
    ({"pesticides_tonnes": 1e12}, 422),
])
def test_yield_validation(client, registry, patch, status):
    require_loaded(registry, "yield_prediction")
    assert_error(client.post("/api/v1/predict/yield", json={**YIELD_ROW, **patch}), status, "validation_error")


# ---------------------------------------------------------------- fertilizer

def test_fertilizer_happy_path(client, registry):
    require_loaded(registry, "fertilizer_recommendation")
    res = client.post("/api/v1/predict/fertilizer", json={**FERT_ROW, "soil_type": " sandy "})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["top_fertilizer"] == "Urea"
    assert data["inputs"]["soil_type"] == "Sandy"  # canonical spelling sent to the model
    assert len(data["recommendations"]) == 3


@pytest.mark.parametrize("patch", [{"soil_type": "Martian"}, {"crop_type": "Banana"}, {"humidity": 101}, {"moisture": -1}])
def test_fertilizer_validation(client, registry, patch):
    require_loaded(registry, "fertilizer_recommendation")
    assert_error(client.post("/api/v1/predict/fertilizer", json={**FERT_ROW, **patch}), 422, "validation_error")


# ---------------------------------------------------------------- disease

def test_disease_fake_image(client):
    files = {"file": ("leaf.jpg", b"just text pretending to be a JPEG", "image/jpeg")}
    assert_error(client.post("/api/v1/predict/disease", files=files), 415, "unsupported_media_type")


def test_disease_wrong_real_format(client):
    files = {"file": ("leaf.png", jpeg_bytes(fmt="BMP"), "image/png")}
    assert_error(client.post("/api/v1/predict/disease", files=files), 415, "unsupported_media_type")


def test_disease_oversized_file(client):
    from app.config import settings
    big = b"0" * (settings.MAX_UPLOAD_MB * 1024 * 1024 + 10)
    files = {"file": ("huge.jpg", big, "image/jpeg")}
    assert_error(client.post("/api/v1/predict/disease", files=files), 413, "file_too_large")


def test_disease_valid_image_without_model_returns_503(client, registry):
    if registry.get_model("disease_detection").is_loaded:
        pytest.skip("disease model is loaded; covered by test_disease_real_model")
    files = {"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")}
    assert_error(client.post("/api/v1/predict/disease", files=files), 503, "model_unavailable")


def test_disease_real_model(client, registry):
    require_loaded(registry, "disease_detection")
    files = {"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")}
    data = client.post("/api/v1/predict/disease?gradcam=true", files=files).json()
    assert len(data["top_predictions"]) == 3
    assert data["uncertain"] == (data["confidence"] < data["uncertainty_threshold"])
    overlay = Image.open(io.BytesIO(base64.b64decode(data["gradcam_base64"])))
    assert overlay.format == "PNG"
    files = {"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")}
    assert client.post("/api/v1/predict/disease?gradcam=false", files=files).json()["gradcam_base64"] is None


class _StubDiseasePredictor:
    """Stands in for the Keras model so the API plumbing can be tested without the artifact."""

    def __init__(self):
        self.seen_size = None

    def predict(self, image, top_k=3, return_gradcam=False):
        self.seen_size = image.size
        overlay = io.BytesIO()
        Image.new("RGB", (224, 224), (255, 0, 0)).save(overlay, format="JPEG")
        top = [
            {"class_index": i, "class_label": f"Tomato___d{i}", "crop_name": "Tomato",
             "disease_name": f"d{i}", "confidence": c}
            for i, c in enumerate([0.41, 0.33, 0.26])
        ]
        return {
            "predicted_crop": "Tomato", "predicted_disease": "d0", "predicted_class": "Tomato___d0",
            "confidence": 0.41, "uncertain": True, "uncertainty_threshold": 0.65, "calibrated": True,
            "top_predictions": top[:top_k],
            "gradcam_base64": base64.b64encode(overlay.getvalue()).decode() if return_gradcam else None,
        }


def test_disease_pipeline_with_stub_model(client, registry, monkeypatch):
    """EXIF rotation, uncertain flag and overlay aspect ratio, independent of the real model."""
    info = registry.get_model("disease_detection")
    stub = _StubDiseasePredictor()
    monkeypatch.setattr(info, "predictor", stub)
    monkeypatch.setattr(info, "is_loaded", True)

    img = Image.new("RGB", (400, 200), (30, 120, 40))
    exif = img.getexif()
    exif[0x0112] = 6  # orientation: rotate 90° -> displayed as 200x400
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    res = client.post("/api/v1/predict/disease", files={"file": ("p.jpg", buf.getvalue(), "image/jpeg")})
    assert res.status_code == 200, res.text
    data = res.json()
    assert stub.seen_size == (200, 400)          # EXIF orientation applied before inference
    assert data["uncertain"] is True              # low confidence is flagged, never presented as certain
    overlay = Image.open(io.BytesIO(base64.b64decode(data["gradcam_base64"])))
    assert overlay.format == "PNG"
    assert overlay.size[0] / overlay.size[1] == pytest.approx(0.5, rel=0.02)  # same aspect as the photo

    history = client.get("/api/v1/history?model=disease_detection&limit=1").json()["items"][0]
    assert "gradcam_base64" not in history["output"]  # images never stored


# ---------------------------------------------------------------- history

def test_history_round_trip(client, registry):
    require_loaded(registry, "crop_recommendation")
    assert client.post("/api/v1/predict/crop", json=CROP_ROW).status_code == 200

    listing = client.get("/api/v1/history?model=crop_recommendation&limit=5").json()
    item = listing["items"][0]
    assert item["model"] == "crop_recommendation"
    assert item["input"] == {k: float(v) for k, v in CROP_ROW.items()}
    assert item["output"]["top_crop"] == "rice"
    assert item["created_at"].endswith("+00:00")

    deleted = client.delete(f"/api/v1/history/{item['id']}")
    assert deleted.status_code == 200 and deleted.json()["id"] == item["id"]
    assert_error(client.delete(f"/api/v1/history/{item['id']}"), 404, "not_found")


def test_history_rejects_unknown_model_filter(client):
    assert_error(client.get("/api/v1/history?model=nope"), 422, "validation_error")


# ---------------------------------------------------------------- dataset smoke tests

def test_crop_agrees_with_dataset_labels(client, registry):
    require_loaded(registry, "crop_recommendation")
    pd = pytest.importorskip("pandas")
    path = DATA_DIR / "crop_recommendation" / "Crop_recommendation.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not found in data/")
    rows = pd.read_csv(path).iloc[::20]  # 110 rows covering all 22 crops
    hits = 0
    for _, r in rows.iterrows():
        body = {k: float(r[k]) for k in CROP_ROW}
        hits += client.post("/api/v1/predict/crop", json=body).json()["top_crop"] == r["label"]
    assert hits / len(rows) >= 0.9


def test_fertilizer_agrees_with_dataset_labels(client, registry):
    require_loaded(registry, "fertilizer_recommendation")
    pd = pytest.importorskip("pandas")
    path = DATA_DIR / "fertilizer_recommendation" / "Fertilizer Prediction.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not found in data/")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]  # raw CSV has 'Temparature' and 'Humidity '
    hits = 0
    for _, r in df.iterrows():
        body = {
            "temperature": float(r["Temparature"]), "humidity": float(r["Humidity"]),
            "moisture": float(r["Moisture"]), "soil_type": r["Soil Type"], "crop_type": r["Crop Type"],
            "nitrogen": float(r["Nitrogen"]), "potassium": float(r["Potassium"]),
            "phosphorous": float(r["Phosphorous"]),
        }
        hits += client.post("/api/v1/predict/fertilizer", json=body).json()["top_fertilizer"] == r["Fertilizer Name"]
    assert hits / len(df) >= 0.9


def test_yield_tracks_dataset_values(client, registry):
    require_loaded(registry, "yield_prediction")
    pd = pytest.importorskip("pandas")
    path = DATA_DIR / "yield_prediction" / "yield_df.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not found in data/")
    rows = pd.read_csv(path)
    rows = rows[rows["Year"] >= 2011].sample(60, random_state=0)  # held-out test years
    pred, true = [], []
    for _, r in rows.iterrows():
        body = {"crop": r["Item"], "year": int(r["Year"]), "rainfall_mm": float(r["average_rain_fall_mm_per_year"]),
                "pesticides_tonnes": float(r["pesticides_tonnes"]), "temperature_c": float(r["avg_temp"]),
                "area": r["Area"]}
        pred.append(client.post("/api/v1/predict/yield", json=body).json()["yield_hg_ha"])
        true.append(float(r["hg/ha_yield"]))
    mean = sum(true) / len(true)
    r2 = 1 - sum((p - t) ** 2 for p, t in zip(pred, true)) / sum((t - mean) ** 2 for t in true)
    assert r2 > 0.7
