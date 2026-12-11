import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Ensure repo root and backend are in python path
backend_dir = str(Path(__file__).resolve().parent.parent)
repo_root = str(Path(__file__).resolve().parent.parent.parent)
for p in [backend_dir, repo_root]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.main import app
from app.registry import get_registry


@pytest.fixture(scope="session")
def client():
    """Create a TestClient instance running application startup lifespan."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def registry():
    return get_registry()
