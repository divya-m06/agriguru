from fastapi import APIRouter
from app.schemas.meta import ModelsListResponse, MetaOptionsResponse
from app.services.meta_service import get_models_catalog, get_form_options

router = APIRouter(tags=["Metadata & Options"])


@router.get(
    "/models",
    response_model=ModelsListResponse,
    summary="Model Metadata Catalog",
    description="Returns detailed metadata, test metrics, and plain-language limitations read directly from artifact metadata for all four models.",
)
def list_models() -> ModelsListResponse:
    return ModelsListResponse(**get_models_catalog())


@router.get(
    "/meta/options",
    response_model=MetaOptionsResponse,
    summary="Frontend Form Validation Options & Categories",
    description="Returns dynamic form constraints, ranges, allowed soil/crop types, country lists, and crop display names.",
)
def get_options() -> MetaOptionsResponse:
    return MetaOptionsResponse(**get_form_options())
