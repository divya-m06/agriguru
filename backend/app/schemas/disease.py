from typing import List, Optional

from pydantic import BaseModel, Field


class DiseasePredictionItem(BaseModel):
    class_index: int
    class_label: str = Field(..., examples=["Apple___Apple_scab"])
    crop_name: str = Field(..., examples=["Apple"])
    disease_name: str = Field(..., examples=["Apple scab"])
    confidence: float = Field(..., description="Calibrated probability in [0, 1]")
    percentage: str = Field(..., examples=["97.5%"])


class DiseasePredictResponse(BaseModel):
    predicted_crop: str
    predicted_disease: str
    predicted_class: str
    confidence: float = Field(..., description="Calibrated (temperature-scaled) probability of the top class")
    uncertain: bool = Field(..., description="True when confidence is below uncertainty_threshold; the result must not be presented as certain")
    uncertainty_threshold: float
    calibrated: bool = Field(..., description="True when temperature scaling from metadata.json was applied")
    top_predictions: List[DiseasePredictionItem]
    gradcam_base64: Optional[str] = Field(None, description="Grad-CAM overlay as base64 PNG (no data: prefix), same aspect ratio as the uploaded image")
    note: str
