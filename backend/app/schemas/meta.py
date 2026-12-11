from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelHealthStatus(BaseModel):
    loaded: bool = Field(..., description="Whether the model is loaded and available for inference", examples=[True])
    version: str = Field(..., description="Model artifact semantic version", examples=["1.0.0"])
    run_mode: str = Field(..., description="Training run mode (e.g. full or quick)", examples=["full"])
    error: Optional[str] = Field(None, description="Error message if model initialization failed")


class HealthResponse(BaseModel):
    status: str = Field("ok", description="Overall system health status", examples=["ok"])
    app: str = Field("ok", description="API server application status", examples=["ok"])
    models: Dict[str, ModelHealthStatus] = Field(..., description="Per-model health and initialization status")


class ModelDetailItem(BaseModel):
    key: str = Field(..., description="Unique model identifier", examples=["crop_recommendation"])
    name: str = Field(..., description="Friendly model display name", examples=["Crop Recommendation (GaussianNB)"])
    version: str = Field(..., description="Artifact version", examples=["1.0.0"])
    training_date: Optional[str] = Field(None, description="ISO UTC timestamp of training or export")
    headline_metrics: Dict[str, Any] = Field(default_factory=dict, description="Key performance test metrics")
    input_schema: Dict[str, Any] = Field(default_factory=dict, description="Required input features and ranges")
    limitations: str = Field(..., description="Plain-language limitations and agronomic boundaries read from metadata")


class ModelsListResponse(BaseModel):
    models: List[ModelDetailItem] = Field(..., description="Catalog of all models served by the backend")


class MetaOptionsResponse(BaseModel):
    crop_recommendation: Dict[str, Any] = Field(..., description="Valid feature ranges and class list for crop recommendation")
    yield_prediction: Dict[str, Any] = Field(..., description="Valid crops, countries, year bounds and physical ranges for yield forecasting")
    fertilizer_recommendation: Dict[str, Any] = Field(..., description="Soil types, crop types and nutrient bounds for fertilizer recommendation")
    crop_names: Dict[str, str] = Field(..., description="Mapping of crop keys to clean display titles")
