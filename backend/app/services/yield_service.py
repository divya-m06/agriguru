import difflib
import warnings
from typing import Any, Dict, List, Optional

from app.errors import AppException, ModelUnavailableException
from app.registry import get_registry
from app.services.common import require_model
from app.services.ranges import check_ranges, get_allowed_ranges

# The inference module warns (UserWarning) for years after its training split; the API
# returns its own, clearer warning in the response, so silence the duplicate log line.
warnings.filterwarnings("ignore", message=r"Year \d+ is outside the model training range", category=UserWarning)

HG_PER_T = 10_000  # 1 t/ha = 10,000 hg/ha

NOTE = (
    "Trained on national yearly FAO statistics (country averages), not field-level "
    "measurements. Rainfall is the country's long-term average in mm per year and "
    "pesticides are the country's total use in tonnes."
)

VARIANT_LABELS = {
    "with_country": "With-country model (Variant B)",
    "no_country": "No-country model (Variant A)",
}


def _match_crop(crop: str, valid: List[str]) -> str:
    lookup = {c.lower(): c for c in valid}
    key = crop.strip().lower()
    if key in lookup:
        return lookup[key]
    matches = difflib.get_close_matches(crop, valid, n=3, cutoff=0.4)
    hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
    raise AppException(
        code="validation_error",
        message=f"Unknown crop '{crop}'.{hint} Valid crops: {', '.join(sorted(valid))}.",
        status_code=422,
        details=[f"crop: must be one of {', '.join(sorted(valid))}"],
    )


def predict_crop_yield(crop: str, year: int, rainfall_mm: float, pesticides_tonnes: float,
                       temperature_c: float, area: Optional[str] = None) -> Dict[str, Any]:
    info = require_model("yield_prediction")
    with_country = info.predictor
    no_country = get_registry().yield_variant_a_predictor

    crop = _match_crop(crop, sorted(with_country.valid_crops))
    check_ranges("yield_prediction", {
        "year": year,
        "rainfall_mm": rainfall_mm,
        "pesticides_tonnes": pesticides_tonnes,
        "temperature_c": temperature_c,
    })

    warnings: List[str] = []
    year_info = get_allowed_ranges()["yield_prediction"]["year"]
    if year < year_info["training_min"] or year > year_info["training_max"]:
        warnings.append(
            f"Year {year} is outside the data period ({year_info['training_min']}-{year_info['training_max']}). "
            "Tree models cannot extrapolate trends, so the forecast stays close to the last known years."
        )

    chosen_area: Optional[str] = None
    if area and area.strip():
        lookup = {a.lower(): a for a in with_country.valid_areas}
        chosen_area = lookup.get(area.strip().lower())
        if chosen_area is None:
            matches = difflib.get_close_matches(area.strip(), sorted(with_country.valid_areas), n=3, cutoff=0.5)
            hint = f" Closest known countries: {', '.join(matches)}." if matches else ""
            warnings.append(
                f"Country '{area.strip()}' is not in the training data, so the no-country model was used.{hint}"
            )

    kwargs = dict(crop=crop, year=year, rainfall_mm=rainfall_mm,
                  pesticides_tonnes=pesticides_tonnes, temperature_c=temperature_c)
    try:
        if chosen_area is not None:
            raw = with_country.predict_yield(area=chosen_area, **kwargs)
            variant = "with_country"
        else:
            if no_country is None:
                raise ModelUnavailableException(
                    "yield_prediction (no-country variant)",
                    "variant_a/ is missing, so a known country must be selected.",
                )
            raw = no_country.predict_yield(area=None, **kwargs)
            variant = "no_country"
    except ValueError as ve:
        raise AppException(code="validation_error", message=str(ve), status_code=422)

    # Derive both units from the same hg/ha value so they always agree exactly.
    hg = float(raw["yield_hg_ha"])
    interval_hg = raw.get("prediction_interval_80_hg_ha")
    interval_t = None
    if interval_hg is not None:
        lo, hi = float(interval_hg[0]), float(interval_hg[1])
        interval_hg = (round(lo, 2), round(hi, 2))
        interval_t = (round(lo / HG_PER_T, 4), round(hi / HG_PER_T, 4))
        if not lo <= hg <= hi:
            warnings.append(
                "The point forecast lies outside the 10th-90th percentile interval "
                "(they come from different models); treat this input as uncertain."
            )

    return {
        "crop": crop,
        "year": int(year),
        "area": chosen_area,
        "yield_t_ha": round(hg / HG_PER_T, 4),
        "yield_hg_ha": round(hg, 2),
        "prediction_interval_80_t_ha": interval_t,
        "prediction_interval_80_hg_ha": interval_hg,
        "variant_used": variant,
        "variant_label": VARIANT_LABELS[variant],
        "warnings": warnings,
        "inputs": {
            "crop": crop,
            "year": int(year),
            "rainfall_mm": rainfall_mm,
            "pesticides_tonnes": pesticides_tonnes,
            "temperature_c": temperature_c,
            "area": area.strip() if area and area.strip() else None,
        },
        "note": NOTE,
    }
