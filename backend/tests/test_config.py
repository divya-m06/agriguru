from app.config import Settings


def test_cors_origins_accepts_comma_list(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173, http://127.0.0.1:5173")
    assert Settings().CORS_ORIGINS == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_cors_origins_accepts_json_list(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", '["http://example.test"]')
    assert Settings().CORS_ORIGINS == ["http://example.test"]
