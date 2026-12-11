import json
import logging
from functools import lru_cache
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.config import settings
from app.errors import ModelUnavailableException
from app.models import PredictionRecord
from app.registry import ModelInfo, get_registry

logger = logging.getLogger("backend.services")


def require_model(key: str) -> ModelInfo:
    """Return a loaded model or raise 503 model_unavailable."""
    info = get_registry().get_model(key)
    if info is None or not info.is_loaded or info.predictor is None:
        raise ModelUnavailableException(key, (info.error if info else None) or "Model is not loaded.")
    return info


@lru_cache(maxsize=1)
def crop_display_names() -> Dict[str, str]:
    path = settings.PROJECT_ROOT / "ml" / "common" / "crop_names.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return dict(json.load(f).get("display_names", {}))
    except (OSError, ValueError) as e:
        logger.warning("Could not read %s: %s", path, e)
        return {}


def display_name(label: str) -> str:
    return crop_display_names().get(label) or label.replace("_", " ").strip().capitalize()


def record_prediction(db: Session, model_key: str, inputs: Dict[str, Any], output: Dict[str, Any]) -> None:
    """Store one history row. Never stores image bytes or Grad-CAM payloads.

    A history failure is logged but does not turn a successful prediction into an error.
    """
    info = get_registry().get_model(model_key)
    try:
        db.add(PredictionRecord(
            model=model_key,
            input_json=json.dumps(inputs),
            output_json=json.dumps(output),
            model_version=info.version if info else "unknown",
        ))
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Could not save %s prediction to history", model_key)
