import json
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import PredictionRecord
from app.registry import get_registry
from app.schemas.crop import CropPredictRequest, CropPredictResponse
from app.services.crop_service import predict_crop_recommendation

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/crop",
    response_model=CropPredictResponse,
    summary="Predict Recommended Crops",
    description="Takes soil nutrient levels and environmental climate metrics to return top-3 recommended crops with calibrated probabilities.",
)
def predict_crop(
    payload: CropPredictRequest,
    db: Session = Depends(get_db),
) -> CropPredictResponse:
    features = payload.model_dump()
    result = predict_crop_recommendation(features, k=3)

    # Persist prediction in database
    registry = get_registry()
    model_info = registry.get_model("crop_recommendation")
    version = model_info.version if model_info else "1.0.0"

    record = PredictionRecord(
        model="crop_recommendation",
        input_json=json.dumps(features),
        output_json=json.dumps(result),
        model_version=version,
    )
    db.add(record)
    db.commit()

    return CropPredictResponse(**result)
