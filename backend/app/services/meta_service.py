import json
from pathlib import Path
from typing import Any, Dict, List

from app.config import settings
from app.registry import get_registry
from app.services.common import crop_display_names, display_name
from app.services.ranges import get_allowed_ranges


def _read_json(path: Path, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def get_health_status() -> Dict[str, Any]:
    registry = get_registry()
    models: Dict[str, Any] = {}
    for key, info in registry.models.items():
        details: Dict[str, Any] = {}
        if key == "yield_prediction" and info.is_loaded:
            details["no_country_variant_loaded"] = registry.yield_variant_a_predictor is not None
            if registry.yield_variant_a_error:
                details["no_country_variant_error"] = registry.yield_variant_a_error
        if key == "disease_detection" and info.is_loaded:
            details["leaf_gate"] = settings.LEAF_GATE if registry.leaf_gate else "off"
            if registry.leaf_gate_error:
                details["leaf_gate_error"] = registry.leaf_gate_error
        models[key] = {
            "loaded": info.is_loaded,
            "version": info.version,
            "run_mode": info.run_mode,
            "error": info.error,
            "load_seconds": info.load_seconds,
            "details": details,
        }
    all_ok = all(m["loaded"] for m in models.values())
    return {"status": "ok" if all_ok else "degraded", "app": "ok", "models": models}


def _headline_metrics(meta: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("test_metrics", "nested_cv_metrics", "test_metrics_temporal"):
        value = meta.get(key)
        if isinstance(value, dict):
            return {k: v for k, v in value.items() if isinstance(v, (int, float, str))}
    return {}


def get_models_catalog() -> Dict[str, List[Dict[str, Any]]]:
    registry = get_registry()
    out = []
    for key, info in registry.models.items():
        meta = info.metadata
        characteristics = meta.get("dataset_characteristics")
        limitations = (
            meta.get("limitations")
            or meta.get("split_description")
            or (characteristics.get("note") if isinstance(characteristics, dict) else None)
            or meta.get("selection_reason")
            or ("Model artifact not found." if not meta else "No limitations recorded in metadata.json.")
        )
        input_schema: Dict[str, Any] = {}
        if "feature_order" in meta:
            input_schema["feature_order"] = meta["feature_order"]
        if "input_dimensions" in meta:
            input_schema["input_dimensions"] = meta["input_dimensions"]
        out.append({
            "key": key,
            "name": info.name,
            "version": info.version,
            "run_mode": info.run_mode,
            "loaded": info.is_loaded,
            "training_date": info.training_date,
            "headline_metrics": _headline_metrics(meta),
            "input_schema": input_schema,
            "limitations": str(limitations),
        })
    return {"models": out}


def get_form_options() -> Dict[str, Any]:
    """Everything the forms need, read from the artifact folders (nothing hand-copied)."""
    ranges = get_allowed_ranges()

    crop_dir = settings.model_dir("crop_recommendation")
    crop_classes: List[str] = _read_json(crop_dir / "classes.json", [])

    yield_dir = settings.model_dir("yield_prediction")
    y_cats = _read_json(yield_dir / "valid_categories.json", {})
    yield_ranges = ranges.get("yield_prediction", {})
    year = yield_ranges.get("year", {})

    fert_dir = settings.model_dir("fertilizer_recommendation")
    f_cats = _read_json(fert_dir / "allowed_categories.json", {})

    labels = set(crop_classes) | set(y_cats.get("crops", [])) | set(f_cats.get("crop_types", []))
    names = {label: display_name(label) for label in sorted(labels)}
    names.update({k: v for k, v in crop_display_names().items() if k in labels})

    return {
        "crop_recommendation": {
            "allowed_ranges": ranges.get("crop_recommendation", {}),
            "input_ranges": _read_json(crop_dir / "input_ranges.json", {}),
            "classes": crop_classes,
        },
        "yield_prediction": {
            "crops": sorted(y_cats.get("crops", [])),
            "areas": sorted(y_cats.get("areas", [])),
            "allowed_ranges": yield_ranges,
            "input_ranges": _read_json(yield_dir / "input_ranges.json", {}),
            "year_range": {
                "min": year.get("min"),
                "max": year.get("max"),
                "training_min": year.get("training_min"),
                "training_max": year.get("training_max"),
            },
        },
        "fertilizer_recommendation": {
            "soil_types": sorted(f_cats.get("soil_types", [])),
            "crop_types": sorted(f_cats.get("crop_types", [])),
            "classes": _read_json(fert_dir / "classes.json", []),
            "allowed_ranges": ranges.get("fertilizer_recommendation", {}),
            "numeric_ranges": _read_json(fert_dir / "numeric_ranges.json", {}),
        },
        "disease_detection": {
            "max_upload_mb": settings.MAX_UPLOAD_MB,
            "accepted_formats": ["image/jpeg", "image/png", "image/webp"],
            "num_classes": len(_read_json(settings.model_dir("disease_detection") / "class_names.json", [])),
        },
        "crop_names": names,
    }
