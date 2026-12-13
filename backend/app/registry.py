"""Loads every model once at startup, warms it, and keeps the app alive if one fails.

Prediction logic lives in ml/*/inference.py; this module only constructs those
predictors and records whether each one is usable. The predictors' own range check is off:
services/ranges.py refuses impossible values and warns about values outside the training range.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from app.config import MODEL_KEYS, settings

# TensorFlow: CPU only, quiet logs. Must be set before TensorFlow is imported.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

logger = logging.getLogger("backend.registry")

DISPLAY_NAMES = {
    "crop_recommendation": "Crop Recommendation",
    "fertilizer_recommendation": "Fertilizer Recommendation",
    "yield_prediction": "Yield Forecast",
    "disease_detection": "Disease Detection",
}


def _safe_error(exc: BaseException) -> str:
    """Error text for /health without absolute local paths."""
    msg = f"{type(exc).__name__}: {exc}"
    root = str(settings.PROJECT_ROOT)
    for variant in (root, root.replace("\\", "/")):
        msg = msg.replace(variant + os.sep, "").replace(variant + "/", "").replace(variant, ".")
    return msg[:300]


class ModelInfo:
    def __init__(self, key: str, artifact_path: Path):
        self.key = key
        self.artifact_path = artifact_path
        self.is_loaded = False
        self.error: Optional[str] = None
        self.predictor: Any = None
        self.metadata: Dict[str, Any] = {}
        self.version: str = "unknown"
        self.run_mode: str = "unknown"
        self.algorithm: Optional[str] = None
        self.training_date: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self._load_metadata()

    @property
    def name(self) -> str:
        base = DISPLAY_NAMES.get(self.key, self.key)
        return f"{base} ({self.algorithm})" if self.algorithm else base

    def _load_metadata(self) -> None:
        meta_file = self.artifact_path / "metadata.json"
        if not meta_file.exists():
            return
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("Invalid metadata.json for %s: %s", self.key, e)
            return
        # Colab disease exports have no artifact_version; identify them by the training commit instead.
        commit = str(self.metadata.get("git_commit") or "")
        self.version = str(
            self.metadata.get("artifact_version") or (f"git-{commit[:7]}" if len(commit) == 40 else "unknown")
        )
        self.run_mode = str(self.metadata.get("run_mode", "full"))
        self.algorithm = self.metadata.get("model_name") or self.metadata.get("architecture")
        self.training_date = (
            self.metadata.get("timestamp_utc")
            or self.metadata.get("export_timestamp_utc")
            or self.metadata.get("training_date")
        )


class ModelRegistry:
    """Holds one predictor per model for the lifetime of the app."""

    def __init__(self) -> None:
        self.models: Dict[str, ModelInfo] = {
            key: ModelInfo(key, settings.model_dir(key)) for key in MODEL_KEYS
        }
        self.yield_variant_a_predictor: Any = None
        self.yield_variant_a_error: Optional[str] = None
        # Keras models are not guaranteed to be safe for concurrent calls from
        # FastAPI's worker threads; scikit-learn predict() is read-only.
        self.disease_lock = threading.Lock()
        self.leaf_gate: Any = None
        self.leaf_gate_error: Optional[str] = None

    def load_all_models(self) -> None:
        for key, loader in (
            ("crop_recommendation", self._load_crop),
            ("fertilizer_recommendation", self._load_fertilizer),
            ("yield_prediction", self._load_yield),
            ("disease_detection", self._load_disease),
        ):
            info = self.models[key]
            start = time.perf_counter()
            try:
                info.predictor = loader(info.artifact_path)
                info.is_loaded = True
                info.error = None
                logger.info("Loaded and warmed %s from %s", key, info.artifact_path)
            except Exception as exc:  # one broken model must not stop the app
                info.predictor = None
                info.is_loaded = False
                info.error = _safe_error(exc)
                logger.warning("Model %s unavailable: %s", key, info.error)
            info.load_seconds = round(time.perf_counter() - start, 2)

    @staticmethod
    def _load_crop(path: Path) -> Any:
        from ml.crop_recommendation.inference import CropRecommendationPredictor

        predictor = CropRecommendationPredictor(path, strict_range_check=False)
        predictor.predict_top_k(
            {"N": 90.0, "P": 42.0, "K": 43.0, "temperature": 20.9, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9},
            k=3,
        )
        return predictor

    @staticmethod
    def _load_fertilizer(path: Path) -> Any:
        from ml.fertilizer_recommendation.inference import FertilizerPredictor

        predictor = FertilizerPredictor(path, strict_range_check=False)
        predictor.predict_top_k(
            temperature=26.0, humidity=52.0, moisture=38.0,
            soil_type=predictor.allowed_categories["soil_types"][0],
            crop_type=predictor.allowed_categories["crop_types"][0],
            nitrogen=37.0, potassium=0.0, phosphorous=0.0, k=3,
        )
        return predictor

    def _load_yield(self, path: Path) -> Any:
        from ml.yield_prediction.inference import CropYieldPredictor

        predictor = CropYieldPredictor(path, strict_range_check=False)
        crop = sorted(predictor.valid_crops)[0]
        area = sorted(predictor.valid_areas)[0] if predictor.valid_areas else None
        predictor.predict_yield(crop=crop, year=2000, rainfall_mm=1000.0,
                                pesticides_tonnes=100.0, temperature_c=20.0, area=area)

        # Variant A (no country) lives in variant_a/ and is used for unknown countries.
        self.yield_variant_a_predictor = None
        var_a_path = path / "variant_a"
        try:
            var_a = CropYieldPredictor(var_a_path, strict_range_check=False)
            var_a.predict_yield(crop=crop, year=2000, rainfall_mm=1000.0,
                                pesticides_tonnes=100.0, temperature_c=20.0)
            self.yield_variant_a_predictor = var_a
            self.yield_variant_a_error = None
        except Exception as exc:
            self.yield_variant_a_error = _safe_error(exc)
            logger.warning("Yield variant A (no country) unavailable: %s", self.yield_variant_a_error)
        return predictor

    def _load_leaf_gate(self) -> None:
        """Optional; if it cannot load, the built-in checks still run and /health says so."""
        self.leaf_gate, self.leaf_gate_error = None, None
        if settings.LEAF_GATE == "off":
            return
        try:
            from ml.disease_detection.src.leaf_gate import ClipLeafGate

            self.leaf_gate = ClipLeafGate(settings.resolve(settings.LEAF_GATE_DIR))
        except Exception as exc:
            self.leaf_gate_error = _safe_error(exc)
            logger.warning("LEAF_GATE=%s unavailable, using the built-in checks only: %s",
                           settings.LEAF_GATE, self.leaf_gate_error)

    def _load_disease(self, path: Path) -> Any:
        if not (path / "disease_model.keras").exists():
            # Avoid importing TensorFlow (slow, memory heavy) when there is no model.
            raise FileNotFoundError(f"disease_model.keras not found in {path}")
        from ml.disease_detection.src.inference import PlantDiseasePredictor

        predictor = PlantDiseasePredictor(path)
        if predictor.model is None:
            raise RuntimeError("TensorFlow is not installed, so the Keras model cannot be loaded.")
        # return_gradcam=True also compiles the Grad-CAM graph, so the first user does not wait for it.
        predictor.predict(np.zeros((224, 224, 3), dtype=np.uint8), top_k=3, return_gradcam=True)
        self._load_leaf_gate()
        return predictor

    def get_model(self, key: str) -> Optional[ModelInfo]:
        return self.models.get(key)


_registry: Optional[ModelRegistry] = None
_registry_lock = threading.Lock()


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = ModelRegistry()
    return _registry
