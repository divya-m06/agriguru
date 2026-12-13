from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.errors import FileTooLargeException
from app.schemas.common import ErrorResponse
from app.schemas.disease import DiseasePredictResponse
from app.services.common import record_prediction
from app.services.disease_service import predict_plant_disease

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/disease",
    response_model=DiseasePredictResponse,
    responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
               415: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Detect leaf disease (with optional Grad-CAM)",
    description="Multipart upload of one JPEG, PNG or WEBP leaf photo (field name 'file'). "
                "Photos that are unusable or do not look like a leaf return 200 with status 'rejected' and no result.",
)
def predict_disease(
    file: UploadFile = File(..., description="Leaf photo: JPEG, PNG or WEBP"),
    gradcam: bool = Query(True, description="Attach a Grad-CAM overlay (base64 PNG)"),
    db: Session = Depends(get_db),
) -> DiseasePredictResponse:
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    file_bytes = file.file.read(limit + 1)  # never read more than the limit + 1 byte
    if len(file_bytes) > limit:
        raise FileTooLargeException(max_mb=settings.MAX_UPLOAD_MB)

    result = predict_plant_disease(file_bytes=file_bytes, return_gradcam=gradcam, top_k=3)

    if result["status"] == "rejected":  # nothing was predicted, so nothing goes into the history
        return DiseasePredictResponse(**result)

    inputs = {
        "filename": (file.filename or "upload")[:120],
        "content_type": file.content_type,
        "size_bytes": len(file_bytes),
        "gradcam": gradcam,
    }
    record_prediction(db, "disease_detection", inputs, {k: v for k, v in result.items() if k != "gradcam_base64"})
    return DiseasePredictResponse(**result)
