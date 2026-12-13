import difflib
from typing import Any, Dict

from app.errors import AppException
from app.services.common import require_model
from app.services.notes import model_note
from app.services.ranges import check_ranges, training_range_warnings


def _canonical(value: str, valid: Dict[str, str], what: str) -> str:
    """Map a category to the exact spelling the model was trained on (case/space-insensitive)."""
    key = value.strip().lower()
    if key in valid:
        return valid[key]
    squashed = {k.replace(" ", ""): v for k, v in valid.items()}
    if key.replace(" ", "") in squashed:  # e.g. 'Ground Nuts' -> 'GroundNuts'
        return squashed[key.replace(" ", "")]
    allowed = sorted(valid.values())
    matches = difflib.get_close_matches(value, allowed, n=3, cutoff=0.4)
    hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
    raise AppException(
        code="validation_error",
        message=f"Unknown {what} '{value}'.{hint} Allowed: {', '.join(allowed)}.",
        status_code=422,
        details=[f"{what}: must be one of {', '.join(allowed)}"],
    )


def predict_fertilizer_recommendation(payload: Dict[str, Any], k: int = 3) -> Dict[str, Any]:
    info = require_model("fertilizer_recommendation")
    predictor = info.predictor
    soil = _canonical(payload["soil_type"], predictor.valid_soils, "soil type")
    crop = _canonical(payload["crop_type"], predictor.valid_crops, "crop type")
    numeric = {k_: v for k_, v in payload.items() if k_ not in ("soil_type", "crop_type")}
    check_ranges("fertilizer_recommendation", numeric)

    try:
        result = predictor.predict_top_k(soil_type=soil, crop_type=crop, k=k, **numeric)
    except ValueError as ve:
        raise AppException(code="validation_error", message=str(ve), status_code=422)

    return {
        "top_fertilizer": result["top_fertilizer"],
        "top_confidence": result["top_confidence"],
        "recommendations": result["recommendations"],
        "warnings": training_range_warnings("fertilizer_recommendation", numeric),
        "inputs": {**numeric, "soil_type": soil, "crop_type": crop},
        "note": model_note("fertilizer_recommendation", info.metadata),
    }
