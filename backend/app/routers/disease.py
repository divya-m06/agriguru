import json
from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import PredictionRecord
from app.registry import get_registry
from app.schemas.disease import DiseasePredictResponse
from app.services.disease_service import predict_plant_disease

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "/disease",
    response_model=DiseasePredictResponse,
    summary="Classify Plant Leaf Pathology & Grad-CAM",
    description="Upload a leaf photo (JPEG, PNG, WEBP) to classify disease among 38 crop pathologies, returning uncertainty flags and Grad-CAM attention heatmap overlay.",
)
def predict_disease(
    file: UploadFile = File(..., description="Leaf image file (JPEG, PNG, WEBP, max 8MB)"),
    gradcam: bool = Query(True, description="Whether to generate and attach Grad-CAM attention overlay"),
    db: Session = Depends(get_db),
) -> DiseasePredictResponse:
    # Read image bytes safely
    file_bytes = file.file.read()

    result = predict_plant_disease(
        file_bytes=file_bytes,
        return_gradcam=gradcam,
        top_k=3,
    )

    # Persist record in database (EXCLUDING the large base64 Grad-CAM image payload)
    registry = get_registry()
    model_info = registry.get_model("disease_detection")
    version = model_info.version if model_info else "1.0.0"

    db_input = {
        "filename": file.filename or "uploaded_image",
        "content_type": file.content_type,
        "size_bytes": len(file_bytes),
        "gradcam_requested": gradcam,
    }
    db_output = {k: v for k, v in result.items() if k != "gradcam_base64"}

    record = PredictionRecord(
        model="disease_detection",
        input_json=json.dumps(db_input),
        output_json=json.dumps(db_output),
        model_version=version,
    )
    db.add(record)
    db.commit()

    return DiseasePredictResponse(**result)
