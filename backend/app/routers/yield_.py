import json
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import PredictionRecord
from app.registry import get_registry
from app.schemas.yield_ import YieldPredictRequest, YieldPredictResponse
from app.services.yield_service import predict_crop_yield

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/yield",
    response_model=YieldPredictResponse,
    summary="Predict Crop Yield & Intervals",
    description="Estimates crop harvest yield in hg/ha and t/ha with optional 80% prediction intervals and agronomic domain warning checks.",
)
def predict_yield(
    payload: YieldPredictRequest,
    db: Session = Depends(get_db),
) -> YieldPredictResponse:
    result = predict_crop_yield(
        crop=payload.crop,
        year=payload.year,
        rainfall_mm=payload.rainfall_mm,
        pesticides_tonnes=payload.pesticides_tonnes,
        temperature_c=payload.temperature_c,
        area=payload.area,
    )

    registry = get_registry()
    model_info = registry.get_model("yield_prediction")
    version = model_info.version if model_info else "1.0.0"

    record = PredictionRecord(
        model="yield_prediction",
        input_json=json.dumps(payload.model_dump()),
        output_json=json.dumps(result),
        model_version=version,
    )
    db.add(record)
    db.commit()

    return YieldPredictResponse(**result)
