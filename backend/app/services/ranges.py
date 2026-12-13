"""Input limits and training ranges.

Limits (what is refused) come from app/input_limits.yaml: physically impossible values only.
Training ranges (what is warned about) come from the trained artifacts and are never hand-copied.
"""
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

from app.config import settings
from app.errors import AppException

LIMITS_FILE = Path(__file__).resolve().parent.parent / "input_limits.yaml"


@dataclass(frozen=True)
class FieldSpec:
    api_name: str        # name used in the REST request
    artifact_name: str   # name used in the artifact's range file
    label: str           # human label used in messages
    unit: str = ""


CROP_FIELDS: List[FieldSpec] = [
    FieldSpec("N", "N", "Nitrogen (N)"),
    FieldSpec("P", "P", "Phosphorus (P)"),
    FieldSpec("K", "K", "Potassium (K)"),
    FieldSpec("temperature", "temperature", "Temperature", "°C"),
    FieldSpec("humidity", "humidity", "Relative humidity", "%"),
    FieldSpec("ph", "ph", "Soil pH"),
    FieldSpec("rainfall", "rainfall", "Rainfall", "mm"),
]

YIELD_FIELDS: List[FieldSpec] = [
    FieldSpec("rainfall_mm", "average_rain_fall_mm_per_year", "Average annual rainfall", "mm/year"),
    FieldSpec("pesticides_tonnes", "pesticides_tonnes", "Pesticides used (national total)", "tonnes"),
    FieldSpec("temperature_c", "avg_temp", "Average temperature", "°C"),
]

FERTILIZER_FIELDS: List[FieldSpec] = [
    FieldSpec("temperature", "temperature", "Temperature", "°C"),
    FieldSpec("humidity", "humidity", "Relative humidity", "%"),
    FieldSpec("moisture", "moisture", "Soil moisture", "%"),
    FieldSpec("nitrogen", "nitrogen", "Nitrogen (N)"),
    FieldSpec("potassium", "potassium", "Potassium (K)"),
    FieldSpec("phosphorous", "phosphorous", "Phosphorus (P)"),
]


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def input_limits() -> Dict[str, Dict[str, List[float]]]:
    with open(LIMITS_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _entry(limits: List[float], training_min: float, training_max: float, unit: str, label: str,
           integer: bool = False) -> Dict[str, Any]:
    number = int if integer else float
    return {
        "min": number(limits[0]),
        "max": number(limits[1]),
        "training_min": number(training_min),
        "training_max": number(training_max),
        "unit": unit,
        "label": label,
        "integer": integer,
    }


def _build(model_key: str, fields: List[FieldSpec], training: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
    limits = input_limits()[model_key]
    return {
        spec.api_name: _entry(limits[spec.api_name], training[spec.artifact_name]["min"],
                              training[spec.artifact_name]["max"], spec.unit, spec.label)
        for spec in fields
        if spec.artifact_name in training
    }


def _year_entry(yield_dir: Path, training: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Years covered by the whole dataset (train to test split) according to metadata.json."""
    years = [training["Year"]["min"], training["Year"]["max"]]
    meta_path = yield_dir / "metadata.json"
    if meta_path.exists():
        split = _read_json(meta_path).get("full_config", {}).get("split", {})
        years += [y for key in ("train_years_range", "val_years_range", "test_years_range")
                  for y in split.get(key, [])]
    return _entry(input_limits()["yield_prediction"]["year"], min(years), max(years), "", "Year", integer=True)


@lru_cache(maxsize=1)
def get_allowed_ranges() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Limits and training range per model and API field, read once."""
    result: Dict[str, Dict[str, Dict[str, Any]]] = {}

    crop_file = settings.model_dir("crop_recommendation") / "input_ranges.json"
    if crop_file.exists():
        result["crop_recommendation"] = _build("crop_recommendation", CROP_FIELDS, _read_json(crop_file))

    yield_dir = settings.model_dir("yield_prediction")
    yield_file = yield_dir / "input_ranges.json"
    if yield_file.exists():
        training = _read_json(yield_file)
        result["yield_prediction"] = {
            "year": _year_entry(yield_dir, training),
            **_build("yield_prediction", YIELD_FIELDS, training),
        }

    fert_file = settings.model_dir("fertilizer_recommendation") / "numeric_ranges.json"
    if fert_file.exists():
        result["fertilizer_recommendation"] = _build(
            "fertilizer_recommendation", FERTILIZER_FIELDS, _read_json(fert_file))

    return result


def _fmt(x: float) -> str:
    """Plain number without thousands separators (the app reads a comma as a decimal point)."""
    return f"{x:.10g}"


def check_ranges(model_key: str, values: Dict[str, float]) -> None:
    """Raise a 422 validation_error listing every physically impossible value."""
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
            message=problems[0] if len(problems) == 1 else f"{len(problems)} values are not possible: " + " ".join(problems),
            status_code=422,
            details=problems,
        )


def training_range_warnings(model_key: str, values: Dict[str, float]) -> List[str]:
    """One sentence per value outside the range the model was trained on.

    The range is rounded outwards to 2 decimals, so the numbers shown are the numbers compared with.
    """
    ranges = get_allowed_ranges().get(model_key, {})
    warnings: List[str] = []
    for name, value in values.items():
        r = ranges.get(name)
        if r is None:
            continue
        low = math.floor(round(r["training_min"] * 100, 6)) / 100
        high = math.ceil(round(r["training_max"] * 100, 6)) / 100
        if value < low or value > high:
            warnings.append(
                f"{r['label']} {_fmt(value)} is outside the range the model learned from "
                f"({_fmt(low)} to {_fmt(high)}). The result may be unreliable."
            )
    return warnings
