from typing import Any, Dict, List
from app.registry import get_registry
from app.errors import ModelUnavailableException


def predict_crop_recommendation(features: Dict[str, float], k: int = 3) -> Dict[str, Any]:
    """Execute crop recommendation prediction using loaded model."""
    registry = get_registry()
    model_info = registry.get_model("crop_recommendation")
    if not model_info or not model_info.is_loaded or model_info.predictor is None:
        raise ModelUnavailableException("crop_recommendation", model_info.error if model_info else "Not registered")

    raw_results = model_info.predictor.predict_top_k(features, k=k)
    # raw_results is List[Tuple[crop_name, probability]]
    recommendations = []
    for crop_name, prob in raw_results:
        prob_float = float(prob)
        recommendations.append({
            "crop": crop_name,
            "probability": round(prob_float, 4),
            "percentage": f"{prob_float * 100:.1f}%",
        })

    return {
        "top_crop": recommendations[0]["crop"],
        "top_probability": recommendations[0]["probability"],
        "recommendations": recommendations,
    }
