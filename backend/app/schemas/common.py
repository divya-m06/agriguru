from typing import Annotated, Any, List

from pydantic import BaseModel, ConfigDict, Field

# A finite JSON number: rejects NaN/Infinity, numeric strings and booleans.
# Ranges are checked in the service layer against limits derived from the artifacts.
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class StrictRequest(BaseModel):
    """Base for request bodies: unknown or misspelled fields are an error, not ignored."""

    model_config = ConfigDict(extra="forbid")


class ErrorContent(BaseModel):
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable explanation of error")
    details: List[Any] = Field(default_factory=list, description="List of specific error details")


class ErrorResponse(BaseModel):
    error: ErrorContent
