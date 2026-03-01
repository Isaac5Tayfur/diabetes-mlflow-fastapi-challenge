from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    """Validated request payload for diabetes prediction."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    preg: int = Field(..., ge=0, le=20, description="Number of pregnancies")
    plas: int = Field(..., ge=0, le=250, description="Plasma glucose concentration")
    pres: int = Field(..., ge=0, le=150, description="Diastolic blood pressure")
    skin: int = Field(..., ge=0, le=120, description="Triceps skin fold thickness")
    insu: int = Field(..., ge=0, le=1000, description="2-hour serum insulin")
    mass: float = Field(..., ge=0, le=80, description="Body mass index")
    pedi: float = Field(..., ge=0, le=3.0, description="Diabetes pedigree function")
    age: int = Field(..., ge=18, le=120, description="Age in years")

    @field_validator("mass", "pedi")
    @classmethod
    def round_float_inputs(cls, value: float) -> float:
        return round(float(value), 4)

    def quality_warnings(self) -> list[str]:
        warnings: list[str] = []
        if self.plas == 0:
            warnings.append(
                "plas=0 is unusual and often behaves like a missing value in this dataset",
            )
        if self.pres == 0:
            warnings.append(
                "pres=0 is unusual and often behaves like a missing value in this dataset",
            )
        if self.skin == 0:
            warnings.append(
                "skin=0 is unusual and often behaves like a missing value in this dataset",
            )
        if self.insu == 0:
            warnings.append(
                "insu=0 is unusual and often behaves like a missing value in this dataset",
            )
        if self.mass == 0:
            warnings.append(
                "mass=0 is unusual and often behaves like a missing value in this dataset",
            )
        return warnings

    def business_rule_errors(self) -> list[str]:
        errors: list[str] = []
        if self.preg > 0 and self.age < 12 + self.preg:
            errors.append("preg is not coherent with the provided age")
        if self.plas > 0 and self.insu == 0 and self.plas >= 180:
            errors.append(
                "very high glucose with zero insulin is suspicious; review the input values",
            )
        return errors

    def to_feature_dict(self) -> dict[str, int | float]:
        return self.model_dump()


class PredictionResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    label: Literal["tested_negative", "tested_positive"]
    probability_positive: float = Field(..., ge=0.0, le=1.0)
    probability_negative: float = Field(..., ge=0.0, le=1.0)


class ModelRuntimeInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    source: Literal["local", "mlflow"]
    name: str
    version: str | None = None
    uri: str
    loaded_at_utc: datetime | None = None


class InputQuality(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    warning_count: int
    warnings: list[str]


class ErrorBreakdown(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    auth: int
    validation: int
    business: int
    internal: int


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    timestamp_utc: datetime
    latency_ms: float
    prediction: PredictionResult
    model: ModelRuntimeInfo
    input_quality: InputQuality


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    app_name: str
    environment: str
    uptime_seconds: float
    model_loaded: bool
    model: ModelRuntimeInfo
    timestamp_utc: datetime


class MetricsResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    total_requests: int
    total_predictions: int
    total_errors: int
    error_breakdown: ErrorBreakdown
    avg_prediction_latency_ms: float
    min_prediction_latency_ms: float
    max_prediction_latency_ms: float
    last_prediction_latency_ms: float
    last_prediction_at_utc: datetime | None = None
    uptime_seconds: float
    model: ModelRuntimeInfo


class ErrorResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str | None = None
    error: str
    detail: str | dict[str, Any] | list[dict[str, Any]] | list[str]
