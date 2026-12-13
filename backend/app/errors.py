import logging
from typing import Any, Dict, List, Optional
from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("backend.errors")


class AppException(Exception):
    """Base API application exception."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: Optional[List[Any]] = None,
    ):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or []
        super().__init__(message)


class ModelUnavailableException(AppException):
    def __init__(self, model_key: str, reason: str = "Its files could not be loaded."):
        super().__init__(
            code="model_unavailable",
            message=f"The {model_key.replace('_', ' ')} model is unavailable. {reason}",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class FileTooLargeException(AppException):
    def __init__(self, max_mb: int):
        super().__init__(
            code="file_too_large",
            message=f"Uploaded file exceeds maximum allowed size of {max_mb} MB.",
            status_code=413,
        )


class UnsupportedMediaTypeException(AppException):
    def __init__(self, message: str = "Unsupported media type. Accepted formats: jpeg, png, webp."):
        super().__init__(
            code="unsupported_media_type",
            message=message,
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


class NotFoundException(AppException):
    def __init__(self, message: str = "Resource not found."):
        super().__init__(
            code="not_found",
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
        )


def format_error_response(code: str, message: str, details: Optional[List[Any]] = None, status_code: int = 400) -> JSONResponse:
    """Format standard error response dictionary."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or [],
            }
        },
    )


async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    logger.warning("Application error on %s %s: [%s] %s", request.method, request.url.path, exc.code, exc.message)
    return format_error_response(exc.code, exc.message, exc.details, status_code=exc.status_code)


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = []
    for err in exc.errors():
        loc = " -> ".join([str(x) for x in err.get("loc", []) if x != "body"])
        msg = err.get("msg", "Validation error")
        details.append(f"{loc}: {msg}" if loc else msg)
    message = "Request validation failed. Please check your input parameters."
    if details:
        message = f"Validation error: {details[0]}"
    logger.info("Validation error on %s %s: %s", request.method, request.url.path, details)
    return format_error_response(
        code="validation_error",
        message=message,
        details=details,
        status_code=422,
    )


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Render framework HTTP errors (unknown route, wrong method, ...) in the unified shape."""
    codes = {404: "not_found", 405: "method_not_allowed", 413: "file_too_large"}
    code = codes.get(exc.status_code, f"http_{exc.status_code}")
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return format_error_response(code, message, [], status_code=exc.status_code)


async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unexpected 500 error on %s %s", request.method, request.url.path)
    return format_error_response(
        code="internal_server_error",
        message="An unexpected internal server error occurred.",
        details=[],
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
