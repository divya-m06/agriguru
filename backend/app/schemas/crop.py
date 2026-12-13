from typing import Dict, List

from pydantic import BaseModel, Field

from app.schemas.common import Number, StrictRequest


class CropPredictRequest(StrictRequest):
    N: Number = Field(..., description="Nitrogen content (dataset ratio)", examples=[90])
    P: Number = Field(..., description="Phosphorus content (dataset ratio)", examples=[42])
    K: Number = Field(..., description="Potassium content (dataset ratio)", examples=[43])
    temperature: Number = Field(..., description="Temperature in °C", examples=[20.87974371])
    humidity: Number = Field(..., description="Relative humidity in %", examples=[82.00274423])
    ph: Number = Field(..., description="Soil pH", examples=[6.502985292])
    rainfall: Number = Field(..., description="Rainfall in mm", examples=[202.9355362])


class CropRecommendationItem(BaseModel):
    crop: str = Field(..., description="Crop label as the model knows it", examples=["rice"])
    display_name: str = Field(..., description="Human-readable crop name", examples=["Rice"])
    probability: float = Field(..., description="Predicted probability in [0, 1]", examples=[0.8954])
    percentage: str = Field(..., description="Probability formatted as a percentage", examples=["89.5%"])


class CropPredictResponse(BaseModel):
    top_crop: str = Field(..., examples=["rice"])
    top_crop_display_name: str = Field(..., examples=["Rice"])
    top_probability: float = Field(..., examples=[0.8954])
    recommendations: List[CropRecommendationItem]
    warnings: List[str] = Field(default_factory=list, description="Values outside the range the model was trained on")
    inputs: Dict[str, float] = Field(..., description="The exact values the model received")
