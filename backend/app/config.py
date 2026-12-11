from pathlib import Path
import json
from typing import Annotated, List, Optional, Union

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Repository root: backend/app/config.py -> backend/app -> backend -> <root>
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_KEYS = (
    "crop_recommendation",
    "fertilizer_recommendation",
    "yield_prediction",
    "disease_detection",
)


class Settings(BaseSettings):
    """Application settings. Values come from environment variables or <repo>/.env.

    Relative paths are resolved against the repository root, so the server behaves
    the same whether uvicorn is started from the repo root or from backend/.
    """

    PROJECT_ROOT: Path = PROJECT_ROOT

    # Folder holding one sub-folder per model (crop_recommendation/, yield_prediction/, ...).
    ARTIFACTS_DIR: Path = Path("artifacts")

    # Optional per-model overrides, e.g. YIELD_MODEL_DIR=artifacts/yield_prediction_quick
    CROP_MODEL_DIR: Optional[Path] = None
    FERTILIZER_MODEL_DIR: Optional[Path] = None
    YIELD_MODEL_DIR: Optional[Path] = None
    DISEASE_MODEL_DIR: Optional[Path] = None

    DATABASE_URL: str = "sqlite:///backend/data/app.db"
    # NoDecode: accept "a,b" from .env as well as a JSON list.
    CORS_ORIGINS: Annotated[List[str], NoDecode] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    MAX_UPLOAD_MB: int = 8

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.strip().startswith("["):
                return json.loads(v)
            return [i.strip() for i in v.split(",") if i.strip()]
        return v

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.PROJECT_ROOT / path).resolve()

    def model_dir(self, key: str) -> Path:
        """Artifact directory for a model key, honouring the per-model overrides."""
        overrides = {
            "crop_recommendation": self.CROP_MODEL_DIR,
            "fertilizer_recommendation": self.FERTILIZER_MODEL_DIR,
            "yield_prediction": self.YIELD_MODEL_DIR,
            "disease_detection": self.DISEASE_MODEL_DIR,
        }
        override = overrides.get(key)
        if override is not None and str(override).strip():
            return self.resolve(override)
        return self.resolve(self.ARTIFACTS_DIR) / key


settings = Settings()
