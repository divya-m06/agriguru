from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.schemas.common import ErrorResponse
from app.schemas.fertilizer import FertilizerPredictRequest, FertilizerPredictResponse
from app.services.common import record_prediction
from app.services.fertilizer_service import predict_fertilizer_recommendation

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/fertilizer",
    response_model=FertilizerPredictResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Recommend fertilizers",
    description="Top-3 fertilizers for the soil, crop and nutrient levels. Categories must be from /meta/options.",
)
def predict_fertilizer(payload: FertilizerPredictRequest, db: Session = Depends(get_db)) -> FertilizerPredictResponse:
    inputs = payload.model_dump()
    result = predict_fertilizer_recommendation(inputs, k=3)
    record_prediction(db, "fertilizer_recommendation", inputs, result)
    return FertilizerPredictResponse(**result)
