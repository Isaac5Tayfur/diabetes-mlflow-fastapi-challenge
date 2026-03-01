from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

ModelSource = Literal["local", "mlflow"]


def _get_bool_env(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Central application settings loaded from environment variables."""

    app_name: str
    app_version: str
    environment: str
    log_level: str
    json_logs: bool
    api_key: str
    api_key_header_name: str
    model_source: ModelSource
    local_model_path: str
    mlflow_tracking_uri: str
    mlflow_model_uri: str
    host: str
    port: int
    project_root: Path

    @property
    def is_development(self) -> bool:
        return self.environment.lower() == "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    model_source = os.getenv("MODEL_SOURCE", "local").strip().lower()
    if model_source not in {"local", "mlflow"}:
        raise ValueError("MODEL_SOURCE must be either 'local' or 'mlflow'")

    return Settings(
        app_name=os.getenv("APP_NAME", "Diabetes Prediction API"),
        app_version=os.getenv("APP_VERSION", "1.1.0"),
        environment=os.getenv("ENVIRONMENT", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        json_logs=_get_bool_env("JSON_LOGS", True),
        api_key=os.getenv("API_KEY", "change-me-in-production"),
        api_key_header_name=os.getenv("API_KEY_HEADER_NAME", "X-API-Key"),
        model_source=cast(ModelSource, model_source),
        local_model_path=os.getenv("LOCAL_MODEL_PATH", str(PROJECT_ROOT / "models" / "model.pkl")),
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        mlflow_model_uri=os.getenv("MLFLOW_MODEL_URI", "models:/diabetes-classifier@champion"),
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        project_root=PROJECT_ROOT,
    )
