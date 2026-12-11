import json
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import PredictionRecord
from app.registry import get_registry
from app.schemas.fertilizer import FertilizerPredictRequest, FertilizerPredictResponse
from app.services.fertilizer_service import predict_fertilizer_recommendation

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/fertilizer",
    response_model=FertilizerPredictResponse,
    summary="Predict Recommended Fertilizers",
    description="Recommends optimal chemical/mineral fertilizers with multiclass probability scores based on soil characteristics and crop type.",
)
def predict_fertilizer(
    payload: FertilizerPredictRequest,
    db: Session = Depends(get_db),
) -> FertilizerPredictResponse:
    result = predict_fertilizer_recommendation(
        temperature=payload.temperature,
        humidity=payload.humidity,
        moisture=payload.moisture,
        soil_type=payload.soil_type,
        crop_type=payload.crop_type,
        nitrogen=payload.nitrogen,
        potassium=payload.potassium,
        phosphorous=payload.phosphorous,
        k=3,
    )

    registry = get_registry()
    model_info = registry.get_model("fertilizer_recommendation")
    version = model_info.version if model_info else "1.0.0"

    record = PredictionRecord(
        model="fertilizer_recommendation",
        input_json=json.dumps(payload.model_dump()),
        output_json=json.dumps(result),
        model_version=version,
    )
    db.add(record)
    db.commit()

    return FertilizerPredictResponse(**result)
