from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from training.pipeline import build_training_pipeline

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "data2.csv"


@pytest.fixture()
def valid_payload() -> dict[str, int | float]:
    return {
        "preg": 6,
        "plas": 148,
        "pres": 72,
        "skin": 35,
        "insu": 0,
        "mass": 33.6,
        "pedi": 0.627,
        "age": 50,
    }


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["class"])
    y = df["class"]

    model = build_training_pipeline(random_state=42)
    model.fit(X, y)

    model_path = tmp_path / "model.pkl"
    joblib.dump(model, model_path)

    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(model_path))
    monkeypatch.setenv("APP_NAME", "Diabetes Prediction API")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("JSON_LOGS", "false")

    from api import model_loader
    from api.app import create_app, monitoring
    from api.config import get_settings

    get_settings.cache_clear()
    model_loader.get_model.cache_clear()
    monitoring.reset()

    with TestClient(create_app()) as test_client:
        yield test_client

    get_settings.cache_clear()
    model_loader.get_model.cache_clear()
