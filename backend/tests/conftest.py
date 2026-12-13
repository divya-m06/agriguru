import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
for p in (str(BACKEND_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Use a throw-away SQLite file so tests never touch the real history database.
# Must be set before app.config is imported.
_TMP_DIR = tempfile.mkdtemp(prefix="sfa-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_DIR, 'test.db').as_posix()}"
os.environ["LEAF_GATE"] = "off"  # the optional gate needs extra packages and weights

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.registry import get_registry  # noqa: E402

DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(scope="session")
def client():
    """TestClient that runs the real lifespan (loads and warms every model once)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def registry(client):
    return get_registry()


def require_loaded(registry, key: str) -> None:
    info = registry.get_model(key)
    if info is None or not info.is_loaded:
        reason = info.error if info else "not registered"
        pytest.skip(f"{key} artifact not available on this machine: {reason}")
