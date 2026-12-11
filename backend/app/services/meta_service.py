import json
from pathlib import Path
from typing import Any, Dict, List
from app.config import settings
from app.registry import get_registry


def get_health_status() -> Dict[str, Any]:
    """Compile health and readiness status for the app and all models."""
    registry = get_registry()
    models_status = {}
    for key, info in registry.models.items():
        models_status[key] = {
            "loaded": info.is_loaded,
            "version": info.version,
            "run_mode": info.run_mode,
            "error": info.error,
        }

    return {
        "status": "ok",
        "app": "ok",
        "models": models_status,
    }


def get_models_catalog() -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve catalog of models with headline metrics and limitations read directly from metadata."""
    registry = get_registry()
    models_list = []

    for key, info in registry.models.items():
        meta = info.metadata

        # Extract headline metrics from metadata
        headline_metrics = {}
        if "test_metrics" in meta:
            headline_metrics = meta["test_metrics"]
        elif "nested_cv_metrics" in meta:
            headline_metrics = meta["nested_cv_metrics"]
        elif "test_metrics_temporal" in meta:
            headline_metrics = meta["test_metrics_temporal"]

        # Extract or construct plain language limitations text directly from metadata
        limitations = (
            meta.get("limitations")
            or meta.get("selection_reason")
            or meta.get("split_description")
            or meta.get("dataset_characteristics", {}).get("note")
            or f"Model trained with {meta.get('model_name', 'supervised algorithm')} on benchmark agricultural data."
        )

        input_schema = {}
        if "feature_order" in meta:
            input_schema["feature_order"] = meta["feature_order"]
        if "input_dimensions" in meta:
            input_schema["input_dimensions"] = meta["input_dimensions"]

        models_list.append({
            "key": key,
            "name": info.name,
            "version": info.version,
            "training_date": info.training_date,
            "headline_metrics": headline_metrics,
            "input_schema": input_schema,
            "limitations": str(limitations),
        })

    return {"models": models_list}


def get_form_options() -> Dict[str, Any]:
    """Compile all validation ranges, categories, and crop name mappings required by forms."""
    artifacts_dir = settings.ARTIFACTS_DIR

    # 1. Crop recommendation input ranges
    crop_ranges = {}
    crop_ranges_path = artifacts_dir / "crop_recommendation" / "input_ranges.json"
    if crop_ranges_path.exists():
        with open(crop_ranges_path, "r", encoding="utf-8") as f:
            crop_ranges = json.load(f)

    crop_classes = []
    crop_classes_path = artifacts_dir / "crop_recommendation" / "classes.json"
    if crop_classes_path.exists():
        with open(crop_classes_path, "r", encoding="utf-8") as f:
            crop_classes = json.load(f)

    # 2. Yield prediction categories and ranges
    yield_crops = []
    yield_areas = []
    yield_cat_path = artifacts_dir / "yield_prediction" / "valid_categories.json"
    if yield_cat_path.exists():
        with open(yield_cat_path, "r", encoding="utf-8") as f:
            y_cats = json.load(f)
            yield_crops = y_cats.get("crops", [])
            yield_areas = y_cats.get("areas", [])

    yield_ranges = {}
    yield_ranges_path = artifacts_dir / "yield_prediction" / "input_ranges.json"
    if yield_ranges_path.exists():
        with open(yield_ranges_path, "r", encoding="utf-8") as f:
            yield_ranges = json.load(f)

    # 3. Fertilizer allowed categories and ranges
    fert_soils = []
    fert_crops = []
    fert_cat_path = artifacts_dir / "fertilizer_recommendation" / "allowed_categories.json"
    if fert_cat_path.exists():
        with open(fert_cat_path, "r", encoding="utf-8") as f:
            f_cats = json.load(f)
            fert_soils = f_cats.get("soil_types", [])
            fert_crops = f_cats.get("crop_types", [])

    fert_ranges = {}
    fert_ranges_path = artifacts_dir / "fertilizer_recommendation" / "numeric_ranges.json"
    if fert_ranges_path.exists():
        with open(fert_ranges_path, "r", encoding="utf-8") as f:
            fert_ranges = json.load(f)

    # 4. Crop name mapping: read from ml/common/crop_names.json if present, else build clean title mapping
    crop_names_map = {}
    crop_names_file = settings.PROJECT_ROOT / "ml" / "common" / "crop_names.json"
    if crop_names_file.exists():
        try:
            with open(crop_names_file, "r", encoding="utf-8") as f:
                crop_names_map = json.load(f)
        except Exception:
            pass

    if not crop_names_map:
        # Generate friendly human-readable titles for all crops in classes.json and valid_categories.json
        for c in crop_classes:
            crop_names_map[c] = c.replace("_", " ").title()
        for c in yield_crops:
            if c not in crop_names_map:
                crop_names_map[c] = c

    return {
        "crop_recommendation": {
            "input_ranges": crop_ranges,
            "classes": crop_classes,
        },
        "yield_prediction": {
            "crops": sorted(yield_crops),
            "areas": sorted(yield_areas),
            "input_ranges": yield_ranges,
            "year_range": {
                "min": int(yield_ranges.get("Year", {}).get("min", 1990)),
                "max": int(yield_ranges.get("Year", {}).get("max", 2008)),
                "training_max": 2013,
            },
        },
        "fertilizer_recommendation": {
            "soil_types": sorted(fert_soils),
            "crop_types": sorted(fert_crops),
            "numeric_ranges": fert_ranges,
        },
        "crop_names": crop_names_map,
    }
