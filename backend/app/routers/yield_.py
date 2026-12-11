from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.schemas.common import ErrorResponse
from app.schemas.yield_ import YieldPredictRequest, YieldPredictResponse
from app.services.common import record_prediction
from app.services.yield_service import predict_crop_yield

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/yield",
    response_model=YieldPredictResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Forecast crop yield",
    description=(
        "Yield in t/ha and hg/ha with a 10th-90th percentile interval. A known country uses the "
        "with-country model; an empty or unknown country uses the no-country model."
    ),
)
def predict_yield(payload: YieldPredictRequest, db: Session = Depends(get_db)) -> YieldPredictResponse:
    inputs = payload.model_dump()
    result = predict_crop_yield(**inputs)
    record_prediction(db, "yield_prediction", inputs, result)
    return YieldPredictResponse(**result)
