from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.schemas.common import ErrorResponse
from app.schemas.crop import CropPredictRequest, CropPredictResponse
from app.services.common import record_prediction
from app.services.crop_service import predict_crop_recommendation

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/crop",
    response_model=CropPredictResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Recommend crops",
    description="Top-3 crops for the given soil nutrients and climate. Impossible values are rejected with 422; values outside the training range are answered with a warning.",
)
def predict_crop(payload: CropPredictRequest, db: Session = Depends(get_db)) -> CropPredictResponse:
    inputs = payload.model_dump()
    result = predict_crop_recommendation(inputs, k=3)
    record_prediction(db, "crop_recommendation", inputs, result)
    return CropPredictResponse(**result)
