"""Allowed input ranges derived from the trained artifacts (never hand-copied).

Each ml/*/inference.py accepts values up to a margin beyond the observed training
extremes (crop and yield: 20 % of the span, fertilizer: 25 %). The same rule is
applied here, clamped to physical limits (humidity 0-100 %, pH 0-14, amounts >= 0)
and rounded *inwards* to 2 decimals. The backend is therefore never looser than
the model's own check, and the numbers shown to users are exactly the numbers
that are enforced.
"""
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.errors import AppException

# Margins copied from the strict range checks in ml/*/inference.py.
CROP_MARGIN = 0.20
YIELD_MARGIN = 0.20
FERTILIZER_MARGIN = 0.25


@dataclass(frozen=True)
class FieldSpec:
    api_name: str        # name used in the REST request
    artifact_name: str   # name used in the artifact's range file
    label: str           # human label used in error messages
    unit: str
    phys_min: Optional[float] = None
    phys_max: Optional[float] = None


CROP_FIELDS: List[FieldSpec] = [
    FieldSpec("N", "N", "Nitrogen (N)", "", 0.0),
    FieldSpec("P", "P", "Phosphorus (P)", "", 0.0),
    FieldSpec("K", "K", "Potassium (K)", "", 0.0),
    FieldSpec("temperature", "temperature", "Temperature", "°C"),
    FieldSpec("humidity", "humidity", "Humidity", "%", 0.0, 100.0),
    FieldSpec("ph", "ph", "pH", "", 0.0, 14.0),
    FieldSpec("rainfall", "rainfall", "Rainfall", "mm", 0.0),
]

YIELD_FIELDS: List[FieldSpec] = [
    FieldSpec("rainfall_mm", "average_rain_fall_mm_per_year", "Average annual rainfall", "mm/year", 0.0),
    FieldSpec("pesticides_tonnes", "pesticides_tonnes", "Pesticides used", "tonnes", 0.0),
    FieldSpec("temperature_c", "avg_temp", "Average temperature", "°C"),
]

FERTILIZER_FIELDS: List[FieldSpec] = [
    FieldSpec("temperature", "temperature", "Temperature", "°C"),
    FieldSpec("humidity", "humidity", "Humidity", "%", 0.0, 100.0),
    FieldSpec("moisture", "moisture", "Soil moisture", "%", 0.0, 100.0),
    FieldSpec("nitrogen", "nitrogen", "Nitrogen (N)", "", 0.0),
    FieldSpec("potassium", "potassium", "Potassium (K)", "", 0.0),
    FieldSpec("phosphorous", "phosphorous", "Phosphorous (P)", "", 0.0),
]


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ceil2(x: float) -> float:
    return math.ceil(round(x * 100, 6)) / 100


def _floor2(x: float) -> float:
    return math.floor(round(x * 100, 6)) / 100


def allowed_bounds(obs_min: float, obs_max: float, margin: float,
                   phys_min: Optional[float], phys_max: Optional[float]) -> Tuple[float, float]:
    span = obs_max - obs_min
    lo = obs_min - margin * span
    if obs_min >= 0:  # same rule as inference.py
        lo = max(0.0, lo)
    hi = obs_max + margin * span
    if phys_min is not None:
        lo = max(lo, phys_min)
    if phys_max is not None:
        hi = min(hi, phys_max)
    return _ceil2(lo), _floor2(hi)


def _build(fields: List[FieldSpec], ranges: Dict[str, Dict[str, float]], margin: float) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for spec in fields:
        r = ranges.get(spec.artifact_name)
        if not r:
            continue
        lo, hi = allowed_bounds(float(r["min"]), float(r["max"]), margin, spec.phys_min, spec.phys_max)
        out[spec.api_name] = {
            "min": lo,
            "max": hi,
            "training_min": float(r["min"]),
            "training_max": float(r["max"]),
            "unit": spec.unit,
            "label": spec.label,
            "integer": False,
        }
    return out


def _year_bounds(yield_dir: Path, ranges: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Year range of the whole dataset (train..test split) from metadata.json.

    Years inside the data range give no warning. Later years (up to one data span
    beyond) are accepted with a warning, since tree models cannot extrapolate trends.
    """
    data_min = int(ranges.get("Year", {}).get("min", 1990))
    data_max = int(ranges.get("Year", {}).get("max", 2013))
    meta_path = yield_dir / "metadata.json"
    if meta_path.exists():
        split = _read_json(meta_path).get("full_config", {}).get("split", {})
        years = [y for key in ("train_years_range", "val_years_range", "test_years_range")
                 for y in split.get(key, [])]
        if years:
            data_min, data_max = int(min(years)), int(max(years))
    span = data_max - data_min
    return {
        "min": data_min,
        "max": data_max + span,
        "training_min": data_min,
        "training_max": data_max,
        "unit": "",
        "label": "Year",
        "integer": True,
    }


@lru_cache(maxsize=1)
def get_allowed_ranges() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Allowed ranges per model and API field, read once from the artifact folders."""
    result: Dict[str, Dict[str, Dict[str, Any]]] = {}

    crop_file = settings.model_dir("crop_recommendation") / "input_ranges.json"
    if crop_file.exists():
        result["crop_recommendation"] = _build(CROP_FIELDS, _read_json(crop_file), CROP_MARGIN)

    yield_dir = settings.model_dir("yield_prediction")
    yield_file = yield_dir / "input_ranges.json"
    if yield_file.exists():
        y_ranges = _read_json(yield_file)
        fields = {"year": _year_bounds(yield_dir, y_ranges)}
        fields.update(_build(YIELD_FIELDS, y_ranges, YIELD_MARGIN))
        result["yield_prediction"] = fields

    fert_file = settings.model_dir("fertilizer_recommendation") / "numeric_ranges.json"
    if fert_file.exists():
        result["fertilizer_recommendation"] = _build(FERTILIZER_FIELDS, _read_json(fert_file), FERTILIZER_MARGIN)

    return result


def _fmt(x: float) -> str:
    return f"{x:g}" if abs(x) < 1e6 else f"{x:.0f}"


def check_ranges(model_key: str, values: Dict[str, float]) -> None:
    """Raise a 422 validation_error listing every field outside its allowed range."""
    ranges = get_allowed_ranges().get(model_key, {})
    problems: List[str] = []
    for name, value in values.items():
        r = ranges.get(name)
        if r is None:
            continue
        if value < r["min"] or value > r["max"]:
            unit = f" {r['unit']}" if r["unit"] else ""
            problems.append(
                f"{r['label']} must be between {_fmt(r['min'])} and {_fmt(r['max'])}{unit} "
                f"(you entered {_fmt(value)})."
            )
    if problems:
        raise AppException(
            code="validation_error",
            message=problems[0] if len(problems) == 1 else f"{len(problems)} values are out of range: " + " ".join(problems),
            status_code=422,
            details=problems,
        )
