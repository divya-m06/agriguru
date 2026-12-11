from pathlib import Path
from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings loaded from environment or defaults."""

    # Project root is two levels up from backend/app/
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
    ARTIFACTS_DIR: Path = Path(__file__).resolve().parent.parent.parent / "artifacts"
    DATABASE_URL: str = "sqlite:///backend/data/app.db"
    CORS_ORIGINS: List[str] = ["http://localhost:5173"]
    MAX_UPLOAD_MB: int = 8
    STORE_IMAGES: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, (list, str)):
            return v
        raise ValueError(f"Invalid CORS_ORIGINS: {v}")


settings = Settings()
