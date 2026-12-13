from typing import Any, Dict

from app.errors import AppException
from app.services.common import display_name, require_model
from app.services.ranges import check_ranges, training_range_warnings


def predict_crop_recommendation(features: Dict[str, float], k: int = 3) -> Dict[str, Any]:
    info = require_model("crop_recommendation")
    check_ranges("crop_recommendation", features)
    try:
        ranked = info.predictor.predict_top_k(features, k=k)
    except ValueError as ve:
        raise AppException(code="validation_error", message=str(ve), status_code=422)

    recommendations = [
        {
            "crop": crop,
            "display_name": display_name(crop),
            "probability": round(float(prob), 4),
            "percentage": f"{float(prob) * 100:.1f}%",
        }
        for crop, prob in ranked
    ]
    return {
        "top_crop": recommendations[0]["crop"],
        "top_crop_display_name": recommendations[0]["display_name"],
        "top_probability": recommendations[0]["probability"],
        "recommendations": recommendations,
        "warnings": training_range_warnings("crop_recommendation", features),
        "inputs": dict(features),
    }
