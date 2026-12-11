import sys
from pathlib import Path

# Make `app` (backend/) and `ml` (repo root) importable however uvicorn is started.
# Packages come from the interpreter that runs uvicorn (use .venv\Scripts\python.exe);
# never splice another environment's site-packages into sys.path.
backend_dir = Path(__file__).resolve().parent.parent
repo_root = backend_dir.parent
for p in (str(backend_dir), str(repo_root)):
    if p not in sys.path:
        sys.path.insert(0, p)

import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings
from app.db import init_db
from app.errors import (
    AppException,
    app_exception_handler,
    http_exception_handler,
    validation_exception_handler,
    global_exception_handler,
)
from app.registry import get_registry
from app.routers import health, meta, crop, yield_, fertilizer, disease, history

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend.app")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware logging HTTP method, path, status, and duration without logging request payloads or raw bytes."""

    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                "%s %s -> %d (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
            return response
        except Exception:
            duration_ms = (time.perf_counter() - start_time) * 1000
            logger.error(
                "%s %s -> 500 error (%.2f ms)",
                request.method,
                request.url.path,
                duration_ms,
            )
            raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan event: initializes database and warms ML models."""
    logger.info("Initializing SQLite database tables...")
    init_db()

    logger.info("Loading and warming ML models via ModelRegistry...")
    registry = get_registry()
    registry.load_all_models()
    for key, info in registry.models.items():
        logger.info("  %-26s %s (%.2fs) %s", key, "ready" if info.is_loaded else "UNAVAILABLE",
                    info.load_seconds or 0.0, info.error or "")

    yield

    logger.info("Shutting down Smart Farming Assistant API...")


def create_app() -> FastAPI:
    """FastAPI application factory."""
    app = FastAPI(
        title="Smart Farming Assistant API",
        version="1.0.0",
        description="Production REST API serving Agricultural ML models for crop recommendation, disease classification with Grad-CAM, yield forecasting, and fertilizer planning.",
        lifespan=lifespan,
    )

    # 1. CORS Middleware (strictly specified origins from CORS_ORIGINS; no wildcard)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    # 2. Request Logging Middleware
    app.add_middleware(RequestLoggingMiddleware)

    # 3. Custom Error Handlers (Unified JSON shape {"error": {"code": "...", "message": "...", "details": [...]}})
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, global_exception_handler)

    # 4. Include Routers under /api/v1
    api_v1_prefix = "/api/v1"
    app.include_router(health.router, prefix=api_v1_prefix)
    app.include_router(meta.router, prefix=api_v1_prefix)
    app.include_router(crop.router, prefix=api_v1_prefix)
    app.include_router(yield_.router, prefix=api_v1_prefix)
    app.include_router(fertilizer.router, prefix=api_v1_prefix)
    app.include_router(disease.router, prefix=api_v1_prefix)
    app.include_router(history.router, prefix=api_v1_prefix)

    return app


app = create_app()
