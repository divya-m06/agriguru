import os
import sys
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

# Force CPU only and silence TensorFlow noisy logs
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

logger = logging.getLogger("backend.registry")


class ModelInfo:
    def __init__(self, key: str, name: str, artifact_path: Path):
        self.key = key
        self.name = name
        self.artifact_path = artifact_path
        self.is_loaded = False
        self.error: Optional[str] = None
        self.predictor: Any = None
        self.metadata: Dict[str, Any] = {}
        self.version: str = "1.0.0"
        self.run_mode: str = "full"
        self.training_date: Optional[str] = None
        self.load_metadata()

    def load_metadata(self) -> None:
        meta_file = self.artifact_path / "metadata.json"
        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                self.version = self.metadata.get("artifact_version", "1.0.0")
                self.run_mode = self.metadata.get("run_mode", "full")
                self.training_date = (
                    self.metadata.get("timestamp_utc")
                    or self.metadata.get("export_timestamp_utc")
                    or self.metadata.get("training_date")
                )
            except Exception as e:
                logger.warning("Could not read metadata for %s: %s", self.key, e)


class ModelRegistry:
    """Central registry loading and caching ML models during application lifespan."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        # Ensure project root and .venv site-packages are in sys.path
        project_root = str(self.artifacts_dir.parent.resolve())
        venv_site = str(self.artifacts_dir.parent / ".venv" / "Lib" / "site-packages")
        for p in [project_root, venv_site]:
            if p not in sys.path:
                sys.path.insert(0, p)
        self.models: Dict[str, ModelInfo] = {
            "crop_recommendation": ModelInfo(
                "crop_recommendation",
                "Crop Recommendation (GaussianNB)",
                artifacts_dir / "crop_recommendation",
            ),
            "fertilizer_recommendation": ModelInfo(
                "fertilizer_recommendation",
                "Fertilizer Recommendation (RandomForest)",
                artifacts_dir / "fertilizer_recommendation",
            ),
            "yield_prediction": ModelInfo(
                "yield_prediction",
                "Crop Yield Prediction (ExtraTrees Variant B)",
                artifacts_dir / "yield_prediction",
            ),
            "disease_detection": ModelInfo(
                "disease_detection",
                "Plant Disease Detection (EfficientNetB0)",
                artifacts_dir / "disease_detection",
            ),
        }
        self.yield_variant_a_predictor: Any = None

    def load_all_models(self) -> None:
        """Attempt to load and warm all models. Never crashes app if a model fails."""
        # Ensure project root is in sys.path so ml.* can be imported cleanly
        project_root = str(self.artifacts_dir.parent.resolve())
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        self._load_crop_recommendation()
        self._load_fertilizer_recommendation()
        self._load_yield_prediction()
        self._load_disease_detection()

    def _load_crop_recommendation(self) -> None:
        info = self.models["crop_recommendation"]
        try:
            from ml.crop_recommendation.inference import CropRecommendationPredictor
            predictor = CropRecommendationPredictor(info.artifact_path, strict_range_check=False)
            # Warm up with dummy prediction
            dummy_input = {"N": 90.0, "P": 42.0, "K": 43.0, "temperature": 20.8, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}
            predictor.predict_top_k(dummy_input, k=3)
            info.predictor = predictor
            info.is_loaded = True
            logger.info("Successfully loaded and warmed %s", info.name)
        except Exception as e:
            info.is_loaded = False
            info.error = str(e)
            logger.warning("Failed to load %s: %s", info.name, e)

    def _load_fertilizer_recommendation(self) -> None:
        info = self.models["fertilizer_recommendation"]
        try:
            from ml.fertilizer_recommendation.inference import FertilizerPredictor
            predictor = FertilizerPredictor(info.artifact_path, strict_range_check=False)
            # Warm up with dummy prediction
            predictor.predict_top_k(
                temperature=26.0,
                humidity=52.0,
                moisture=38.0,
                soil_type="Sandy",
                crop_type="Maize",
                nitrogen=37.0,
                potassium=0.0,
                phosphorous=0.0,
                k=3,
            )
            info.predictor = predictor
            info.is_loaded = True
            logger.info("Successfully loaded and warmed %s", info.name)
        except Exception as e:
            info.is_loaded = False
            info.error = str(e)
            logger.warning("Failed to load %s: %s", info.name, e)

    def _load_yield_prediction(self) -> None:
        info = self.models["yield_prediction"]
        try:
            from ml.yield_prediction.inference import CropYieldPredictor
            # Load main model (Variant B with country)
            predictor = CropYieldPredictor(info.artifact_path, strict_range_check=False)
            # Warm up
            predictor.predict_yield(
                crop="Maize",
                year=2000,
                rainfall_mm=1000.0,
                pesticides_tonnes=100.0,
                temperature_c=25.0,
                area="India",
            )
            info.predictor = predictor
            info.is_loaded = True

            # Attempt to load Variant A (without country) as well
            var_a_path = info.artifact_path / "variant_a"
            if var_a_path.exists():
                try:
                    self.yield_variant_a_predictor = CropYieldPredictor(var_a_path, strict_range_check=False)
                    self.yield_variant_a_predictor.predict_yield(
                        crop="Maize",
                        year=2000,
                        rainfall_mm=1000.0,
                        pesticides_tonnes=100.0,
                        temperature_c=25.0,
                    )
                except Exception as var_a_err:
                    logger.warning("Could not load Yield Variant A: %s", var_a_err)

            logger.info("Successfully loaded and warmed %s", info.name)
        except Exception as e:
            info.is_loaded = False
            info.error = str(e)
            logger.warning("Failed to load %s: %s", info.name, e)

    def _load_disease_detection(self) -> None:
        info = self.models["disease_detection"]
        try:
            from ml.disease_detection.src.inference import PlantDiseasePredictor
            predictor = PlantDiseasePredictor(info.artifact_path)
            if predictor.model is not None:
                # Warm up with dummy (224, 224, 3) image
                dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
                predictor.predict(dummy_img, top_k=3, return_gradcam=False)
                info.predictor = predictor
                info.is_loaded = True
                logger.info("Successfully loaded and warmed %s", info.name)
            else:
                info.is_loaded = False
                info.error = "TensorFlow model could not be initialized."
        except Exception as e:
            info.is_loaded = False
            info.error = str(e)
            logger.warning("Failed to load %s: %s", info.name, e)

    def get_model(self, key: str) -> ModelInfo:
        return self.models.get(key)


_registry: Optional[ModelRegistry] = None


def get_registry(artifacts_dir: Optional[Path] = None) -> ModelRegistry:
    global _registry
    if _registry is None:
        from app.config import settings
        _registry = ModelRegistry(artifacts_dir or settings.ARTIFACTS_DIR)
    return _registry
