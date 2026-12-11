from typing import Any, List, Optional
from pydantic import BaseModel, Field


class ErrorContent(BaseModel):
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable explanation of error")
    details: List[Any] = Field(default_factory=list, description="List of specific error details")


class ErrorResponse(BaseModel):
    error: ErrorContent
