import difflib
from typing import Any, Dict, List, Optional
from app.registry import get_registry
from app.errors import ModelUnavailableException, AppException


def predict_crop_yield(
    crop: str,
    year: int,
    rainfall_mm: float,
    pesticides_tonnes: float,
    temperature_c: float,
    area: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute crop yield prediction with dual-variant fallback and agronomic warnings."""
    registry = get_registry()
    model_info = registry.get_model("yield_prediction")
    if not model_info or not model_info.is_loaded or model_info.predictor is None:
        raise ModelUnavailableException("yield_prediction", model_info.error if model_info else "Not registered")

    main_predictor = model_info.predictor
    variant_a_predictor = registry.yield_variant_a_predictor

    valid_crops = list(main_predictor.valid_crops)
    valid_areas = list(main_predictor.valid_areas)

    # Validate crop item
    if crop not in main_predictor.valid_crops:
        # Check case-insensitive match or close match
        crop_lower_map = {c.lower(): c for c in valid_crops}
        if crop.strip().lower() in crop_lower_map:
            crop = crop_lower_map[crop.strip().lower()]
        else:
            matches = difflib.get_close_matches(crop, valid_crops, n=3, cutoff=0.4)
            suggestion = f" Did you mean: {', '.join(matches)}?" if matches else ""
            raise AppException(
                code="validation_error",
                message=f"Unknown crop item '{crop}'.{suggestion} Valid crops: {', '.join(sorted(valid_crops))}",
                status_code=422,
            )

    warnings_list: List[str] = []

    # Check temporal extrapolation warning
    if year < 1990 or year > 2013:
        warnings_list.append(
            f"Year {year} is outside the training period (1990-2013). "
            "Tree-based regressors cannot extrapolate temporal trends; predictions may saturate."
        )

    # Determine model variant to use
    use_variant_b = False
    chosen_area: Optional[str] = None

    if area and area.strip():
        area_clean = area.strip()
        area_lower_map = {a.lower(): a for a in valid_areas}
        if area_clean.lower() in area_lower_map:
            chosen_area = area_lower_map[area_clean.lower()]
            use_variant_b = True
        else:
            matches = difflib.get_close_matches(area_clean, valid_areas, n=3, cutoff=0.4)
            match_hint = f" (Closest matches: {', '.join(matches)})" if matches else ""
            warnings_list.append(
                f"Country '{area_clean}' is not recognized in training records{match_hint}. "
                "Defaulting to Variant A model trained without country features."
            )
            use_variant_b = False
    else:
        use_variant_b = False

    try:
        if use_variant_b:
            raw_res = main_predictor.predict_yield(
                crop=crop,
                year=year,
                rainfall_mm=rainfall_mm,
                pesticides_tonnes=pesticides_tonnes,
                temperature_c=temperature_c,
                area=chosen_area,
            )
            variant_used = "with_country (Variant B)"
        else:
            # Fall back to Variant A
            if variant_a_predictor is not None:
                raw_res = variant_a_predictor.predict_yield(
                    crop=crop,
                    year=year,
                    rainfall_mm=rainfall_mm,
                    pesticides_tonnes=pesticides_tonnes,
                    temperature_c=temperature_c,
                    area=None,
                )
                variant_used = "no_country (Variant A)"
            else:
                # If variant A wasn't loaded separately, fallback to main model with dummy area or raise
                raise ModelUnavailableException("yield_prediction_variant_a", "Variant A model not available.")
    except ValueError as ve:
        raise AppException(code="validation_error", message=str(ve), status_code=422)

    return {
        "crop": raw_res["crop"],
        "year": raw_res["year"],
        "yield_hg_ha": raw_res["yield_hg_ha"],
        "yield_t_ha": raw_res["yield_t_ha"],
        "prediction_interval_80_hg_ha": raw_res.get("prediction_interval_80_hg_ha"),
        "prediction_interval_80_t_ha": raw_res.get("prediction_interval_80_t_ha"),
        "variant_used": variant_used,
        "warnings": warnings_list,
        "note": (
            "Trained on national yearly FAO statistical datasets, representing national macro averages "
            "rather than micro field-level soil precision."
        ),
    }
