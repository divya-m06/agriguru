from fastapi import APIRouter
from app.schemas.meta import HealthResponse
from app.services.meta_service import get_health_status

router = APIRouter(tags=["Health & Status"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application & Model Health Status",
    description="Returns API application health and status for all four underlying ML models.",
)
def get_health() -> HealthResponse:
    return HealthResponse(**get_health_status())
