from typing import Any, Dict, List
from pydantic import BaseModel, Field


class FertilizerPredictRequest(BaseModel):
    temperature: float = Field(..., ge=15.0, le=50.0, description="Ambient temperature in Celsius", examples=[26.0])
    humidity: float = Field(..., ge=20.0, le=100.0, description="Relative humidity percentage", examples=[52.0])
    moisture: float = Field(..., ge=10.0, le=90.0, description="Soil moisture percentage", examples=[38.0])
    soil_type: str = Field(..., description="Soil category (e.g. Sandy, Loamy, Black, Red, Clayey)", examples=["Sandy"])
    crop_type: str = Field(..., description="Crop category (e.g. Maize, Sugarcane, Cotton, etc.)", examples=["Maize"])
    nitrogen: float = Field(..., ge=0.0, le=60.0, description="Nitrogen nutrient value in soil", examples=[37.0])
    potassium: float = Field(..., ge=0.0, le=40.0, description="Potassium nutrient value in soil", examples=[0.0])
    phosphorous: float = Field(..., ge=0.0, le=60.0, description="Phosphorous nutrient value in soil", examples=[0.0])


class FertilizerRecommendationItem(BaseModel):
    fertilizer: str = Field(..., description="Recommended fertilizer brand/type", examples=["Urea"])
    probability: float = Field(..., description="Model confidence score [0, 1]", examples=[0.9234])
    confidence_pct: str = Field(..., description="Percentage confidence string", examples=["92.3%"])


class FertilizerPredictResponse(BaseModel):
    top_fertilizer: str = Field(..., description="Top recommended fertilizer", examples=["Urea"])
    top_confidence: float = Field(..., description="Confidence probability for top fertilizer", examples=[0.9234])
    recommendations: List[FertilizerRecommendationItem] = Field(..., description="Ranked top-3 recommendations")
    inputs: Dict[str, Any] = Field(..., description="Echoed input values")
    note: str = Field(
        default="Trained on a compact experimental dataset (99 rows). Treat as advisory and verify with local agronomists.",
        description="Dataset limitation advisory"
    )
