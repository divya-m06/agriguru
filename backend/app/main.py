import sys
from pathlib import Path

# Ensure backend directory, project root, and .venv site-packages are in sys.path
backend_dir = Path(__file__).resolve().parent.parent
repo_root = backend_dir.parent
venv_site = repo_root / ".venv" / "Lib" / "site-packages"
for p in [str(backend_dir), str(repo_root), str(venv_site)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings
from app.db import init_db
from app.errors import (
    AppException,
    app_exception_handler,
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
    registry = get_registry(settings.ARTIFACTS_DIR)
    registry.load_all_models()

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
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # 2. Request Logging Middleware
    app.add_middleware(RequestLoggingMiddleware)

    # 3. Custom Error Handlers (Unified JSON shape {"error": {"code": "...", "message": "...", "details": [...]}})
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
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
