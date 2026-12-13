from typing import Any, Dict, List

from pydantic import BaseModel, Field

from app.schemas.common import Number, StrictRequest


class FertilizerPredictRequest(StrictRequest):
    temperature: Number = Field(..., description="Temperature in °C", examples=[26])
    humidity: Number = Field(..., description="Relative humidity in %", examples=[52])
    moisture: Number = Field(..., description="Soil moisture in %", examples=[38])
    soil_type: str = Field(..., min_length=1, max_length=50, description="One of /meta/options soil_types", examples=["Sandy"])
    crop_type: str = Field(..., min_length=1, max_length=50, description="One of /meta/options crop_types", examples=["Maize"])
    nitrogen: Number = Field(..., description="Nitrogen (dataset units)", examples=[37])
    potassium: Number = Field(..., description="Potassium (dataset units)", examples=[0])
    phosphorous: Number = Field(..., description="Phosphorous (dataset units)", examples=[0])


class FertilizerRecommendationItem(BaseModel):
    fertilizer: str = Field(..., examples=["Urea"])
    probability: float = Field(..., examples=[0.9234])
    confidence_pct: str = Field(..., examples=["92.3%"])


class FertilizerPredictResponse(BaseModel):
    top_fertilizer: str = Field(..., examples=["Urea"])
    top_confidence: float = Field(..., examples=[0.9234])
    recommendations: List[FertilizerRecommendationItem]
    warnings: List[str] = Field(default_factory=list, description="Values outside the range the model was trained on")
    inputs: Dict[str, Any] = Field(..., description="The exact values the model received (categories in canonical spelling)")
    note: str
