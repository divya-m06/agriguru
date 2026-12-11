import difflib
from typing import Any, Dict
from app.registry import get_registry
from app.errors import ModelUnavailableException, AppException


def predict_fertilizer_recommendation(
    temperature: float,
    humidity: float,
    moisture: float,
    soil_type: str,
    crop_type: str,
    nitrogen: float,
    potassium: float,
    phosphorous: float,
    k: int = 3,
) -> Dict[str, Any]:
    """Execute fertilizer recommendation inference using loaded model."""
    registry = get_registry()
    model_info = registry.get_model("fertilizer_recommendation")
    if not model_info or not model_info.is_loaded or model_info.predictor is None:
        raise ModelUnavailableException("fertilizer_recommendation", model_info.error if model_info else "Not registered")

    predictor = model_info.predictor

    # Validate categories with helpful close-match suggestions
    valid_soils = list(predictor.valid_soils.values())
    if soil_type.strip().lower() not in predictor.valid_soils:
        matches = difflib.get_close_matches(soil_type, valid_soils, n=3, cutoff=0.4)
        suggestion = f" Did you mean: {', '.join(matches)}?" if matches else ""
        raise AppException(
            code="validation_error",
            message=f"Unknown soil type '{soil_type}'.{suggestion} Allowed: {', '.join(sorted(valid_soils))}",
            status_code=422,
        )

    valid_crops = list(predictor.valid_crops.values())
    if crop_type.strip().lower() not in predictor.valid_crops:
        matches = difflib.get_close_matches(crop_type, valid_crops, n=3, cutoff=0.4)
        suggestion = f" Did you mean: {', '.join(matches)}?" if matches else ""
        raise AppException(
            code="validation_error",
            message=f"Unknown crop type '{crop_type}'.{suggestion} Allowed: {', '.join(sorted(valid_crops))}",
            status_code=422,
        )

    try:
        raw_result = predictor.predict_top_k(
            temperature=temperature,
            humidity=humidity,
            moisture=moisture,
            soil_type=soil_type,
            crop_type=crop_type,
            nitrogen=nitrogen,
            potassium=potassium,
            phosphorous=phosphorous,
            k=k,
        )
    except ValueError as ve:
        raise AppException(code="validation_error", message=str(ve), status_code=422)

    return raw_result
