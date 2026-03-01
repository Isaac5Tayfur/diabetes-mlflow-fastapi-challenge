from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass
class MonitoringState:
    """In-memory counters and lightweight metrics for observability."""

    started_at: float = field(default_factory=time.time)
    total_requests: int = 0
    total_predictions: int = 0
    total_errors: int = 0
    auth_errors: int = 0
    validation_errors: int = 0
    business_errors: int = 0
    internal_errors: int = 0
    total_prediction_latency_ms: float = 0.0
    min_prediction_latency_ms: float | None = None
    max_prediction_latency_ms: float | None = None
    last_prediction_latency_ms: float = 0.0
    last_prediction_at_utc: str | None = None
    model_source: str = "local"
    model_name: str = "model"
    model_version: str | None = None
    model_uri: str = "models/model.pkl"
    model_loaded_at_utc: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reset(self) -> None:
        with self._lock:
            self.started_at = time.time()
            self.total_requests = 0
            self.total_predictions = 0
            self.total_errors = 0
            self.auth_errors = 0
            self.validation_errors = 0
            self.business_errors = 0
            self.internal_errors = 0
            self.total_prediction_latency_ms = 0.0
            self.min_prediction_latency_ms = None
            self.max_prediction_latency_ms = None
            self.last_prediction_latency_ms = 0.0
            self.last_prediction_at_utc = None
            self.model_source = "local"
            self.model_name = "model"
            self.model_version = None
            self.model_uri = "models/model.pkl"
            self.model_loaded_at_utc = None

    def record_request(self) -> None:
        with self._lock:
            self.total_requests += 1

    def record_prediction(self, latency_ms: float) -> None:
        with self._lock:
            self.total_predictions += 1
            self.total_prediction_latency_ms += latency_ms
            self.last_prediction_latency_ms = latency_ms
            self.min_prediction_latency_ms = (
                latency_ms
                if self.min_prediction_latency_ms is None
                else min(self.min_prediction_latency_ms, latency_ms)
            )
            self.max_prediction_latency_ms = (
                latency_ms
                if self.max_prediction_latency_ms is None
                else max(self.max_prediction_latency_ms, latency_ms)
            )
            self.last_prediction_at_utc = datetime.now(UTC).isoformat()

    def record_error(self, kind: str) -> None:
        with self._lock:
            self.total_errors += 1
            if kind == "auth":
                self.auth_errors += 1
            elif kind == "validation":
                self.validation_errors += 1
            elif kind == "business":
                self.business_errors += 1
            else:
                self.internal_errors += 1

    def set_model_info(
        self,
        *,
        source: str,
        name: str,
        version: str | None,
        uri: str,
        loaded_at_utc: str,
    ) -> None:
        with self._lock:
            self.model_source = source
            self.model_name = name
            self.model_version = version
            self.model_uri = uri
            self.model_loaded_at_utc = loaded_at_utc

    def uptime_seconds(self) -> float:
        return round(time.time() - self.started_at, 2)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                self.total_prediction_latency_ms / self.total_predictions
                if self.total_predictions
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "error_breakdown": {
                    "auth": self.auth_errors,
                    "validation": self.validation_errors,
                    "business": self.business_errors,
                    "internal": self.internal_errors,
                },
                "avg_prediction_latency_ms": round(avg_latency, 4),
                "min_prediction_latency_ms": round(
                    self.min_prediction_latency_ms or 0.0,
                    4,
                ),
                "max_prediction_latency_ms": round(
                    self.max_prediction_latency_ms or 0.0,
                    4,
                ),
                "last_prediction_latency_ms": round(
                    self.last_prediction_latency_ms,
                    4,
                ),
                "last_prediction_at_utc": self.last_prediction_at_utc,
                "uptime_seconds": self.uptime_seconds(),
                "model": {
                    "source": self.model_source,
                    "name": self.model_name,
                    "version": self.model_version,
                    "uri": self.model_uri,
                    "loaded_at_utc": self.model_loaded_at_utc,
                },
            }
