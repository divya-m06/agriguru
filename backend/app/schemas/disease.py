from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DiseasePredictionItem(BaseModel):
    class_index: int = Field(..., description="Target class index in model registry", examples=[0])
    class_label: str = Field(..., description="Raw dataset class identifier", examples=["Apple___Apple_scab"])
    crop_name: str = Field(..., description="Parsed plant crop species", examples=["Apple"])
    disease_name: str = Field(..., description="Parsed pathology diagnosis name", examples=["Apple scab"])
    confidence: float = Field(..., description="Calibrated confidence probability [0, 1]", examples=[0.9754])
    percentage: str = Field(..., description="Formatted confidence percentage", examples=["97.5%"])


class DiseasePredictResponse(BaseModel):
    predicted_crop: str = Field(..., description="Top predicted plant crop", examples=["Apple"])
    predicted_disease: str = Field(..., description="Top predicted plant pathology diagnosis", examples=["Apple scab"])
    predicted_class: str = Field(..., description="Raw label identifier", examples=["Apple___Apple_scab"])
    confidence: float = Field(..., description="Top class calibrated confidence score", examples=[0.9754])
    uncertain: bool = Field(..., description="Flag true if confidence falls below uncertainty threshold (0.65)", examples=[False])
    top_predictions: List[DiseasePredictionItem] = Field(..., description="Ranked top-k predictions with confidence probabilities")
    gradcam_base64: Optional[str] = Field(None, description="Base64 encoded Grad-CAM PNG overlay image without data: prefix")
    note: str = Field(
        default="Trained on laboratory single-leaf images against uniform backgrounds. Accuracy on real field photos with complex shadows or multiple leaves may differ.",
        description="Agronomic pathology domain notice"
    )
