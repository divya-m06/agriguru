"""What each model was trained on and where it is weak. Shown in /models and next to results.

Numbers are read from the model's metadata.json; the reasoning is in docs/ML_IMPROVEMENT_PLAN.md.
"""
from typing import Any, Dict


def _rows(count: Any, noun: str) -> str:
    return f"{count} {noun}" if isinstance(count, int) else noun


def model_note(key: str, metadata: Dict[str, Any] | None = None) -> str:
    meta = metadata or {}
    if key == "crop_recommendation":
        return (
            f"Trained on {_rows(meta.get('train_row_count'), 'rows')} of a public dataset whose values appear to be "
            "generated rather than measured on farms. Results for real fields can be less accurate than the test scores."
        )
    if key == "fertilizer_recommendation":
        return (
            f"Trained on a small public dataset ({_rows(meta.get('train_row_count'), 'rows')}). Treat the result as "
            "advisory and confirm with a soil test or a local agronomist."
        )
    if key == "yield_prediction":
        return (
            "Trained on national yearly FAO statistics (country averages), not field-level measurements. "
            "Rainfall is the country's long-term average and pesticides are the country's total use."
        )
    return (
        "Trained on laboratory photos of single leaves on plain backgrounds (PlantVillage). "
        "Accuracy on field photos with shadows, soil or several leaves can be much lower."
    )
