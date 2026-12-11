from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ModelHealthStatus(BaseModel):
    loaded: bool
    version: str
    run_mode: str = Field(..., description="'full' or 'quick' training run, from metadata.json")
    error: Optional[str] = Field(None, description="Why the model is unavailable")
    load_seconds: Optional[float] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok' when every model is loaded, otherwise 'degraded'")
    app: str = "ok"
    models: Dict[str, ModelHealthStatus]


class ModelDetailItem(BaseModel):
    key: str
    name: str
    version: str
    run_mode: str
    loaded: bool
    training_date: Optional[str] = None
    headline_metrics: Dict[str, Any] = Field(default_factory=dict)
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    limitations: str


class ModelsListResponse(BaseModel):
    models: List[ModelDetailItem]


class MetaOptionsResponse(BaseModel):
    crop_recommendation: Dict[str, Any]
    yield_prediction: Dict[str, Any]
    fertilizer_recommendation: Dict[str, Any]
    disease_detection: Dict[str, Any]
    crop_names: Dict[str, str]
