from app.config import Settings


def test_disease_validity_single_override(monkeypatch):
    monkeypatch.setenv("DISEASE_VALIDITY__MIN_GREEN_FRACTION", "0.05")
    limits = Settings().DISEASE_VALIDITY
    assert limits.min_green_fraction == 0.05 and limits.min_side_px == 64


def test_cors_origins_accepts_comma_list(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173, http://127.0.0.1:5173")
    assert Settings().CORS_ORIGINS == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_cors_origins_accepts_json_list(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", '["http://example.test"]')
    assert Settings().CORS_ORIGINS == ["http://example.test"]
