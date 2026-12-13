from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class DiseasePredictionItem(BaseModel):
    class_index: int
    class_label: str = Field(..., examples=["Apple___Apple_scab"])
    crop_name: str = Field(..., examples=["Apple"])
    disease_name: str = Field(..., examples=["Apple scab"])
    confidence: float = Field(..., description="Calibrated probability in [0, 1]")
    percentage: str = Field(..., examples=["97.5%"])


class DiseasePredictResponse(BaseModel):
    status: Literal["ok", "uncertain", "rejected"] = Field(
        ..., description="rejected: the photo is unusable or does not look like a leaf, and there is no result")
    reason: Optional[str] = Field(None, description="Why the status is not ok", examples=["not_leaf_like"])
    message: Optional[str] = Field(None, description="The reason in plain words; null when status is ok")
    predicted_crop: Optional[str] = Field(..., description="null when rejected, like the next three fields")
    predicted_disease: Optional[str]
    predicted_class: Optional[str]
    confidence: Optional[float] = Field(..., description="Calibrated (temperature-scaled) probability of the top class")
    uncertain: bool = Field(..., description="True when status is uncertain; the result must not be presented as certain")
    uncertainty_threshold: float
    calibrated: bool = Field(..., description="True when temperature scaling from metadata.json was applied")
    top_predictions: List[DiseasePredictionItem]
    gradcam_base64: Optional[str] = Field(None, description="Grad-CAM overlay as base64 PNG (no data: prefix), same aspect ratio as the uploaded image")
    note: str
