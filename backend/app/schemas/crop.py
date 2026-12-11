from typing import List
from pydantic import BaseModel, Field


class CropPredictRequest(BaseModel):
    N: float = Field(..., ge=0.0, le=200.0, description="Nitrogen content ratio in soil", examples=[90.0])
    P: float = Field(..., ge=0.0, le=200.0, description="Phosphorous content ratio in soil", examples=[42.0])
    K: float = Field(..., ge=0.0, le=250.0, description="Potassium content ratio in soil", examples=[43.0])
    temperature: float = Field(..., ge=0.0, le=55.0, description="Ambient temperature in Celsius", examples=[20.8])
    humidity: float = Field(..., ge=0.0, le=100.0, description="Relative humidity percentage", examples=[82.0])
    ph: float = Field(..., ge=1.0, le=14.0, description="Soil pH value", examples=[6.5])
    rainfall: float = Field(..., ge=0.0, le=500.0, description="Rainfall in mm", examples=[202.9])


class CropRecommendationItem(BaseModel):
    crop: str = Field(..., description="Recommended crop name", examples=["rice"])
    probability: float = Field(..., description="Calibrated prediction probability [0, 1]", examples=[0.8954])
    percentage: str = Field(..., description="Formatted probability percentage", examples=["89.5%"])


class CropPredictResponse(BaseModel):
    top_crop: str = Field(..., description="Highest probability recommended crop", examples=["rice"])
    top_probability: float = Field(..., description="Top crop probability", examples=[0.8954])
    recommendations: List[CropRecommendationItem] = Field(..., description="Top-3 recommended crops with probabilities")
