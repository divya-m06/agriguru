from typing import Any, Dict, List
from pydantic import BaseModel, Field


class HistoryItem(BaseModel):
    id: int = Field(..., description="Unique prediction log identifier", examples=[1])
    created_at: str = Field(..., description="Timestamp in UTC ISO 8601 format", examples=["2026-11-13T10:00:00Z"])
    model: str = Field(..., description="Model key identifier", examples=["crop_recommendation"])
    input: Dict[str, Any] = Field(..., description="Input parameters provided to prediction")
    output: Dict[str, Any] = Field(..., description="Prediction output summary (excluding large image payloads)")
    model_version: str = Field(..., description="Model version at prediction time", examples=["1.0.0"])


class HistoryListResponse(BaseModel):
    items: List[HistoryItem] = Field(..., description="Paginated list of prediction records")
    total: int = Field(..., description="Total available records for the query", examples=[42])
    limit: int = Field(..., description="Page limit applied", examples=[20])
    offset: int = Field(..., description="Offset applied", examples=[0])


class HistoryDeleteResponse(BaseModel):
    success: bool = Field(..., description="True if record was deleted", examples=[True])
    id: int = Field(..., description="Deleted record ID", examples=[1])
    message: str = Field(..., description="Status message", examples=["Prediction record deleted successfully."])
