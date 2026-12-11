from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class YieldPredictRequest(BaseModel):
    crop: str = Field(..., description="Crop name (e.g. Maize, Potatoes, Wheat)", examples=["Maize"])
    year: int = Field(..., ge=1950, le=2050, description="Harvest year", examples=[2010])
    rainfall_mm: float = Field(..., ge=0.0, le=5000.0, description="Average annual rainfall in mm", examples=[1100.0])
    pesticides_tonnes: float = Field(..., ge=0.0, le=500000.0, description="Pesticide usage in metric tonnes", examples=[1200.0])
    temperature_c: float = Field(..., ge=-10.0, le=50.0, description="Average ambient temperature in Celsius", examples=[22.5])
    area: Optional[str] = Field(None, description="Country / Area name (optional). If omitted or unknown, Variant A model without area is used.", examples=["India"])


class YieldPredictResponse(BaseModel):
    crop: str = Field(..., description="Crop item evaluated", examples=["Maize"])
    year: int = Field(..., description="Crop harvest season year", examples=[2010])
    yield_hg_ha: float = Field(..., description="Predicted yield in hectograms per hectare (hg/ha)", examples=[42510.5])
    yield_t_ha: float = Field(..., description="Predicted yield in metric tonnes per hectare (t/ha)", examples=[4.2511])
    prediction_interval_80_hg_ha: Optional[Tuple[float, float]] = Field(
        None, description="10th-90th percentile interval in hg/ha", examples=[(38200.0, 46900.0)]
    )
    prediction_interval_80_t_ha: Optional[Tuple[float, float]] = Field(
        None, description="10th-90th percentile interval in t/ha", examples=[(3.82, 4.69)]
    )
    variant_used: str = Field(..., description="Model variant utilized (with_country or no_country)", examples=["with_country (Variant B)"])
    warnings: List[str] = Field(default_factory=list, description="Agronomic or domain warnings (e.g. extrapolation or country fallback)")
    note: str = Field(
        default="Trained on national yearly FAO statistical datasets, representing national macro averages rather than micro field-level soil precision.",
        description="Dataset limitation note"
    )
