from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["docs"] == "/docs"
    assert payload["health"] == "/health"


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model"]["source"] == "local"
    assert payload["environment"] == "test"


def test_predict_requires_api_key(
    client: TestClient,
    valid_payload: dict[str, int | float],
) -> None:
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 401
    assert response.json()["error"] == "authentication_error"


def test_predict_rejects_invalid_api_key(
    client: TestClient,
    valid_payload: dict[str, int | float],
) -> None:
    response = client.post(
        "/predict",
        headers={"X-API-Key": "wrong"},
        json=valid_payload,
    )
    assert response.status_code == 401
    assert response.json()["error"] == "authentication_error"


def test_predict_success(
    client: TestClient,
    valid_payload: dict[str, int | float],
) -> None:
    response = client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key", "X-Request-ID": "manual-request-id"},
        json=valid_payload,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"] == "manual-request-id"
    assert payload["prediction"]["label"] in {"tested_negative", "tested_positive"}
    assert 0.0 <= payload["prediction"]["probability_positive"] <= 1.0
    assert payload["model"]["name"] == "model"
    assert payload["input_quality"]["warning_count"] >= 0
    assert response.headers["X-Request-ID"] == "manual-request-id"
    assert float(response.headers["X-Process-Time-Ms"]) >= 0.0


def test_predict_invalid_payload_returns_422(
    client: TestClient,
    valid_payload: dict[str, int | float],
) -> None:
    invalid_payload = valid_payload | {"age": -1}
    response = client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key"},
        json=invalid_payload,
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_predict_business_rule_error_returns_400(
    client: TestClient,
    valid_payload: dict[str, int | float],
) -> None:
    suspicious_payload = valid_payload | {"preg": 10, "age": 18}
    response = client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key"},
        json=suspicious_payload,
    )
    assert response.status_code == 400
    assert response.json()["error"] == "business_rule_error"


def test_metrics_endpoint_reflects_errors_and_predictions(
    client: TestClient,
    valid_payload: dict[str, int | float],
) -> None:
    client.post("/predict", json=valid_payload)
    client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key"},
        json=valid_payload | {"age": -1},
    )
    client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key"},
        json=valid_payload | {"preg": 10, "age": 18},
    )
    client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key"},
        json=valid_payload,
    )

    response = client.get("/metrics", headers={"X-API-Key": "test-api-key"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_predictions"] >= 1
    assert payload["total_errors"] >= 3
    assert payload["error_breakdown"]["auth"] >= 1
    assert payload["error_breakdown"]["validation"] >= 1
    assert payload["error_breakdown"]["business"] >= 1
    assert payload["avg_prediction_latency_ms"] >= 0.0
    assert payload["max_prediction_latency_ms"] >= payload["min_prediction_latency_ms"]


def test_app_startup_fails_if_model_file_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing_model_path = tmp_path / "missing.pkl"
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(missing_model_path))
    monkeypatch.setenv("JSON_LOGS", "false")

    from api import model_loader
    from api.app import create_app, monitoring
    from api.config import get_settings

    get_settings.cache_clear()
    model_loader.get_model.cache_clear()
    monitoring.reset()

    with pytest.raises(FileNotFoundError), TestClient(create_app()):
        pass

    get_settings.cache_clear()
    model_loader.get_model.cache_clear()
