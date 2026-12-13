"""API contract tests. Tests for a model whose artifact is missing are skipped with the reason."""
import base64
import io
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from conftest import DATA_DIR, REPO_ROOT, require_loaded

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
    for m in models:
        assert "metadata.json" not in m["limitations"] and "selected" not in m["limitations"]


def test_meta_options_limits_and_training_ranges(client, registry):
    require_loaded(registry, "crop_recommendation")
    from app.config import settings
    from app.services.ranges import input_limits

    data = client.get("/api/v1/meta/options").json()
    raw = json.loads((settings.model_dir("crop_recommendation") / "input_ranges.json").read_text())
    ph = data["crop_recommendation"]["allowed_ranges"]["ph"]
    assert ph["training_min"] == raw["ph"]["min"] and ph["training_max"] == raw["ph"]["max"]
    for model, fields in input_limits().items():  # every limit in the config file is the one enforced
        ranges = data[model]["allowed_ranges"]
        assert {f: [r["min"], r["max"]] for f, r in ranges.items()} == fields
        assert all(r["min"] <= r["training_min"] <= r["training_max"] <= r["max"] for r in ranges.values())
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


@pytest.mark.parametrize("field,value", [("ph", 14.01), ("ph", -2), ("humidity", 100.5), ("N", -1), ("temperature", 200), ("rainfall", 1e300)])
def test_crop_impossible_value(client, registry, field, value):
    require_loaded(registry, "crop_recommendation")
    err = assert_error(client.post("/api/v1/predict/crop", json={**CROP_ROW, field: value}), 422, "validation_error")
    assert "must be between" in err["message"]


def test_crop_outside_training_range_is_answered_with_a_warning(client, registry):
    require_loaded(registry, "crop_recommendation")
    assert client.post("/api/v1/predict/crop", json=CROP_ROW).json()["warnings"] == []
    res = client.post("/api/v1/predict/crop", json={**CROP_ROW, "temperature": 48, "rainfall": 1083})
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["inputs"]["rainfall"] == 1083 and len(data["recommendations"]) == 3
    assert data["warnings"] == [
        "Temperature 48 is outside the range the model learned from (8.82 to 43.68). The result may be unreliable.",
        "Rainfall 1083 is outside the range the model learned from (20.21 to 298.57). The result may be unreliable.",
    ]


@pytest.mark.parametrize("model", ["crop_recommendation", "yield_prediction", "fertilizer_recommendation"])
def test_every_limit_can_be_predicted(client, registry, model):
    """Values at the edge of the config file must give a result, not a server error."""
    require_loaded(registry, model)
    from app.services.ranges import input_limits
    path, row = {"crop_recommendation": ("crop", CROP_ROW), "yield_prediction": ("yield", YIELD_ROW),
                 "fertilizer_recommendation": ("fertilizer", FERT_ROW)}[model]
    for field, bounds in input_limits()[model].items():
        for value in bounds:
            res = client.post(f"/api/v1/predict/{path}", json={**row, field: value})
            assert res.status_code == 200, (field, value, res.text)
            assert all(len(w) > 10 for w in res.json()["warnings"])
            assert "NaN" not in res.text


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


def test_yield_outside_training_range_is_answered_with_a_warning(client, registry):
    require_loaded(registry, "yield_prediction")
    data = client.post("/api/v1/predict/yield", json={**YIELD_ROW, "rainfall_mm": 5000, "year": 1975}).json()
    assert data["yield_t_ha"] > 0
    assert any(w.startswith("Average annual rainfall 5000 is outside the range") for w in data["warnings"])
    assert any("1975" in w for w in data["warnings"])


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


@pytest.mark.parametrize("patch", [{"soil_type": "Martian"}, {"crop_type": "Banana"}, {"humidity": 101}, {"moisture": -1},
                                   {"moisture": 101}, {"nitrogen": -0.5}])
def test_fertilizer_validation(client, registry, patch):
    require_loaded(registry, "fertilizer_recommendation")
    assert_error(client.post("/api/v1/predict/fertilizer", json={**FERT_ROW, **patch}), 422, "validation_error")


def test_fertilizer_outside_training_range_is_answered_with_a_warning(client, registry):
    require_loaded(registry, "fertilizer_recommendation")
    assert client.post("/api/v1/predict/fertilizer", json=FERT_ROW).json()["warnings"] == []
    res = client.post("/api/v1/predict/fertilizer", json={**FERT_ROW, "temperature": 48})
    assert res.status_code == 200, res.text
    assert res.json()["warnings"] == [
        "Temperature 48 is outside the range the model learned from (25 to 38). The result may be unreliable."
    ]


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
        pytest.skip("disease model is loaded; covered by test_disease_real_leaf_is_ok")
    files = {"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")}
    assert_error(client.post("/api/v1/predict/disease", files=files), 503, "model_unavailable")


def post_photo(client, data: bytes, gradcam: bool = True):
    res = client.post(f"/api/v1/predict/disease?gradcam={str(gradcam).lower()}",
                      files={"file": ("photo.png", data, "image/png")})
    assert res.status_code == 200, res.text
    return res.json()


def disease_history_total(client) -> int:
    return client.get("/api/v1/history?model=disease_detection&limit=1").json()["total"]


def png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def text_image() -> Image.Image:
    img = Image.new("RGB", (640, 400), "white")
    draw = ImageDraw.Draw(img)
    for y in range(10, 390, 26):
        draw.text((20, y), "Invoice 2026-114   Total due: 1,250.00   Thank you for your order", fill="black", font_size=18)
    return img


def noise_image() -> Image.Image:
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 300, 3), dtype=np.uint8))


def real_leaf() -> bytes:
    """A real photo, kept out of git; see docs/DISEASE_VALIDITY.md for building the folder."""
    folder = REPO_ROOT / "reports" / "disease_detection" / "ood_eval" / "images" / "leaf_original15"
    path = folder / "Strawberry___Leaf_scorch.jpg"
    if not path.exists():
        pytest.skip("no local evaluation photos (reports/disease_detection/ood_eval)")
    return path.read_bytes()


def assert_rejected(data: dict, reasons) -> None:
    assert data["status"] == "rejected" and data["reason"] in reasons, data
    assert data["message"]
    for field in ("predicted_crop", "predicted_disease", "predicted_class", "confidence", "gradcam_base64"):
        assert data[field] is None, field
    assert data["top_predictions"] == [] and data["uncertain"] is False


@pytest.mark.parametrize("image, reason", [
    (Image.new("RGB", (300, 300), "white"), "image_too_bright"),
    (Image.new("RGB", (300, 300), "black"), "image_too_dark"),
    (Image.new("RGB", (300, 300), (40, 90, 200)), "image_too_uniform"),
    (noise_image(), "image_too_noisy"),
    (Image.new("RGB", (40, 40), (60, 140, 50)), "image_too_small"),
    (Image.new("RGB", (10, 10), (60, 140, 50)), "image_too_small"),
    (Image.linear_gradient("L").convert("RGB"), "image_too_blurry"),
], ids=["white", "black", "blue", "noise", "tiny", "very-tiny", "gradient"])
def test_disease_unusable_photo_is_rejected(client, registry, image, reason):
    require_loaded(registry, "disease_detection")
    before = disease_history_total(client)
    assert_rejected(post_photo(client, png(image)), {reason})
    assert disease_history_total(client) == before  # rejected photos are not predictions


def test_disease_text_image_is_rejected(client, registry):
    require_loaded(registry, "disease_detection")
    assert_rejected(post_photo(client, png(text_image())), {"not_leaf_like", "image_too_noisy"})


def test_disease_real_leaf_is_ok(client, registry):
    require_loaded(registry, "disease_detection")
    photo = real_leaf()
    before = disease_history_total(client)
    data = post_photo(client, photo)
    assert data["status"] == "ok" and data["reason"] is None and data["message"] is None
    assert data["predicted_class"] == "Strawberry___Leaf_scorch"
    assert len(data["top_predictions"]) == 3
    assert Image.open(io.BytesIO(base64.b64decode(data["gradcam_base64"]))).format == "PNG"
    assert disease_history_total(client) == before + 1
    assert post_photo(client, photo, gradcam=False)["gradcam_base64"] is None


class _StubDiseasePredictor:
    """Stands in for the Keras model so the API plumbing can be tested without the artifact."""

    uncertainty_threshold = 0.65

    def __init__(self, confidence=0.98, energy=25.0):
        self.confidence, self.energy = confidence, energy
        self.seen_size = None
        self.explained = []

    def preprocess_image(self, image):
        self.seen_size = image.size
        return np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)

    def predict(self, image, top_k=3, return_gradcam=False):
        rest = (1 - self.confidence) / 2
        top = [
            {"class_index": i, "class_label": f"Tomato___d{i}", "crop_name": "Tomato",
             "disease_name": f"d{i}", "confidence": c}
            for i, c in enumerate([self.confidence, rest, rest])
        ]
        return {
            "predicted_crop": "Tomato", "predicted_disease": "d0", "predicted_class": "Tomato___d0",
            "confidence": self.confidence, "calibrated": True, "top_predictions": top[:top_k], "gradcam_base64": None,
            "signals": {"max_probability": self.confidence, "margin": self.confidence - rest,
                        "entropy": 0.1, "energy": self.energy},
        }

    def explain(self, image, class_index):
        self.explained.append(class_index)
        return base64.b64encode(jpeg_bytes((224, 224), (255, 0, 0))).decode()


class _StubLeafGate:
    def __init__(self, probability):
        self.probability = probability

    def leaf_probability(self, image):
        return self.probability


def textured(color, size=(400, 200)) -> Image.Image:
    """A colour with a soft brightness pattern: passes the quality checks."""
    x, y = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    shade = 1 + 0.5 * np.sin(x / 3) * np.sin(y / 3)
    return Image.fromarray(np.clip(shade[..., None] * np.array(color), 0, 255).astype(np.uint8))


GREEN, BROWN = (60, 140, 50), (130, 85, 45)


@pytest.fixture
def stub_model(registry, monkeypatch):
    def install(gate=None, **kwargs):
        info = registry.get_model("disease_detection")
        stub = _StubDiseasePredictor(**kwargs)
        monkeypatch.setattr(info, "predictor", stub)
        monkeypatch.setattr(info, "is_loaded", True)
        monkeypatch.setattr(registry, "leaf_gate", _StubLeafGate(gate) if gate is not None else None)
        return stub
    return install


@pytest.mark.parametrize("color, confidence, energy, gate, status, reason", [
    (GREEN, 0.98, 25.0, None, "ok", None),
    (GREEN, 0.41, 25.0, None, "uncertain", "low_confidence"),
    (GREEN, 0.98, 11.0, None, "uncertain", "unfamiliar_image"),
    (GREEN, 0.98, 5.0, None, "rejected", "not_leaf_like"),
    (BROWN, 0.98, 30.0, None, "uncertain", "few_leaf_colours"),  # colour alone never rejects
    (BROWN, 0.98, 20.0, None, "rejected", "not_leaf_like"),
    (BROWN, 0.98, 20.0, 0.9, "uncertain", "few_leaf_colours"),   # the gate recognised a leaf
    (GREEN, 0.98, 25.0, 0.1, "rejected", "not_leaf_like"),
])
def test_disease_status_rules(client, stub_model, color, confidence, energy, gate, status, reason):
    stub = stub_model(gate=gate, confidence=confidence, energy=energy)
    data = post_photo(client, png(textured(color)))
    assert (data["status"], data["reason"]) == (status, reason)
    assert data["uncertain"] is (status == "uncertain")
    if status == "rejected":
        assert_rejected(data, {reason})
        assert stub.explained == []  # no heat map is computed either
    else:
        assert data["predicted_disease"] == "d0" and data["gradcam_base64"]


def test_leaf_gate_failure_is_reported_and_not_fatal(client, registry, stub_model, monkeypatch, tmp_path):
    from app.config import settings
    stub_model()
    monkeypatch.setattr(registry, "leaf_gate_error", None)
    monkeypatch.setattr(settings, "LEAF_GATE", "clip")
    monkeypatch.setattr(settings, "LEAF_GATE_DIR", tmp_path / "missing")
    registry._load_leaf_gate()
    details = client.get("/api/v1/health").json()["models"]["disease_detection"]["details"]
    assert details["leaf_gate"] == "off" and details["leaf_gate_error"]
    assert post_photo(client, png(textured(GREEN)))["status"] == "ok"  # built-in checks still work


def test_disease_validity_thresholds_come_from_settings(client, stub_model, monkeypatch):
    from app.config import settings
    stub_model(energy=11.0)
    monkeypatch.setattr(settings.DISEASE_VALIDITY, "uncertain_below_energy", 10.0)
    assert post_photo(client, png(textured(GREEN)))["status"] == "ok"


def test_disease_exif_rotation_and_overlay_shape(client, stub_model):
    stub = stub_model()
    img = textured(GREEN, (400, 200))
    exif = img.getexif()
    exif[0x0112] = 6  # orientation: rotate 90° -> displayed as 200x400
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    data = post_photo(client, buf.getvalue())
    assert stub.seen_size == (200, 400)          # EXIF orientation applied before inference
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
