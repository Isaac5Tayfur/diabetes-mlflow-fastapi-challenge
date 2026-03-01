from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from api.config import get_settings
from training.pipeline import FEATURE_COLUMNS, NEGATIVE_LABEL, POSITIVE_LABEL


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    source: str
    name: str
    version: str | None
    uri: str
    loaded_at_utc: str

    def predict(self, features: dict[str, int | float]) -> tuple[str, float, float]:
        data = pd.DataFrame([{column: features[column] for column in FEATURE_COLUMNS}])
        label = self.model.predict(data)[0]
        probabilities = self.model.predict_proba(data)[0]
        classes = list(self.model.classes_)
        positive_index = classes.index(POSITIVE_LABEL)
        negative_index = classes.index(NEGATIVE_LABEL)
        probability_positive = float(probabilities[positive_index])
        probability_negative = float(probabilities[negative_index])
        return str(label), probability_positive, probability_negative


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_registry_uri(uri: str) -> tuple[str, str | None]:
    alias_match = re.fullmatch(r"models:/([^@/]+)@(.+)", uri)
    if alias_match:
        return alias_match.group(1), alias_match.group(2)

    version_match = re.fullmatch(r"models:/([^@/]+)/(.+)", uri)
    if version_match:
        return version_match.group(1), version_match.group(2)

    return "mlflow-model", None


def _load_from_mlflow() -> LoadedModel:
    settings = get_settings()
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError(
            "MLflow is required to load the model from the registry",
        ) from exc

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(settings.mlflow_model_uri)

    model_name, version_or_alias = _parse_registry_uri(settings.mlflow_model_uri)
    resolved_version: str | None = None
    if model_name != "mlflow-model":
        try:
            client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
            if "@" in settings.mlflow_model_uri and version_or_alias is not None:
                model_version = client.get_model_version_by_alias(
                    model_name,
                    version_or_alias,
                )
                resolved_version = model_version.version
            else:
                resolved_version = version_or_alias
        except Exception:
            resolved_version = version_or_alias

    return LoadedModel(
        model=model,
        source="mlflow",
        name=model_name,
        version=resolved_version,
        uri=settings.mlflow_model_uri,
        loaded_at_utc=_utc_now(),
    )


def _load_from_local() -> LoadedModel:
    settings = get_settings()
    local_path = Path(settings.local_model_path)
    if not local_path.exists():
        raise FileNotFoundError(f"Local model file not found: {local_path}")

    model = joblib.load(local_path)
    return LoadedModel(
        model=model,
        source="local",
        name=local_path.stem,
        version=None,
        uri=str(local_path),
        loaded_at_utc=_utc_now(),
    )


def load_model() -> LoadedModel:
    settings = get_settings()
    model = _load_from_mlflow() if settings.model_source == "mlflow" else _load_from_local()

    if not hasattr(model.model, "predict") or not hasattr(model.model, "predict_proba"):
        raise TypeError("Loaded object is not a compatible probabilistic classifier")
    return model


@lru_cache(maxsize=1)
def get_model() -> LoadedModel:
    return load_model()
