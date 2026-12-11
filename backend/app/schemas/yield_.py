from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.schemas.common import Number, StrictRequest


class YieldPredictRequest(StrictRequest):
    crop: str = Field(..., min_length=1, max_length=60, description="One of /meta/options yield_prediction.crops", examples=["Maize"])
    year: int = Field(..., strict=True, description="Harvest year (integer)", examples=[2005])
    rainfall_mm: Number = Field(..., description="Average annual rainfall in mm per year", examples=[1485])
    pesticides_tonnes: Number = Field(..., description="Pesticides used, in tonnes (national total)", examples=[121])
    temperature_c: Number = Field(..., description="Average temperature in °C", examples=[16.37])
    area: Optional[str] = Field(None, max_length=80, description="Country. Known country -> with-country model; empty or unknown -> no-country model", examples=["Albania"])


class YieldPredictResponse(BaseModel):
    crop: str
    year: int
    area: Optional[str] = Field(None, description="Country used by the model, or null when the no-country model was used")
    yield_t_ha: float = Field(..., description="Predicted yield in tonnes per hectare")
    yield_hg_ha: float = Field(..., description="Predicted yield in hectograms per hectare (1 t/ha = 10,000 hg/ha)")
    prediction_interval_80_t_ha: Optional[Tuple[float, float]] = Field(None, description="10th-90th percentile interval in t/ha")
    prediction_interval_80_hg_ha: Optional[Tuple[float, float]] = Field(None, description="10th-90th percentile interval in hg/ha")
    variant_used: Literal["with_country", "no_country"]
    variant_label: str = Field(..., examples=["With-country model (Variant B)"])
    warnings: List[str] = Field(default_factory=list)
    inputs: Dict[str, Any] = Field(..., description="The exact values the model received")
    note: str
