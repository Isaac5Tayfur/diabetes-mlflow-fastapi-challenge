from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from api.config import get_settings
from api.logging_utils import configure_logging
from api.model_loader import get_model
from api.monitoring import MonitoringState
from api.schemas import (
    ErrorResponse,
    HealthResponse,
    InputQuality,
    MetricsResponse,
    ModelRuntimeInfo,
    PredictionRequest,
    PredictionResponse,
    PredictionResult,
)
from api.security import require_api_key

logger = logging.getLogger("diabetes_api")
monitoring = MonitoringState()


def _model_info_from_runtime() -> ModelRuntimeInfo:
    model = get_model()
    return ModelRuntimeInfo(
        source=cast("Any", model.source),
        name=model.name,
        version=model.version,
        uri=model.uri,
        loaded_at_utc=datetime.fromisoformat(model.loaded_at_utc),
    )


def _build_error_payload(
    request: Request,
    error: str,
    detail: str | dict[str, Any] | list[dict[str, Any]] | list[str],
) -> ErrorResponse:
    return ErrorResponse(
        request_id=getattr(request.state, "request_id", None),
        error=error,
        detail=detail,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    del app
    model = get_model()
    monitoring.set_model_info(
        source=model.source,
        name=model.name,
        version=model.version,
        uri=model.uri,
        loaded_at_utc=model.loaded_at_utc,
    )
    logger.info(
        "startup_complete",
        extra={
            "event": "startup_complete",
            "model_source": model.source,
            "model_name": model.name,
            "model_version": model.version,
            "model_uri": model.uri,
        },
    )
    yield
    logger.info("shutdown_complete", extra={"event": "shutdown_complete"})


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.json_logs)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Production-style evolution of the classroom ML API example.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_request_context(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid4()))
        request.state.request_id = request_id
        monitoring.record_request()
        start = time.perf_counter()

        logger.info(
            "request_started",
            extra={
                "event": "request_started",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "client_host": request.client.host if request.client else None,
            },
        )

        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 4)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(duration_ms)

        logger.info(
            "request_finished",
            extra={
                "event": "request_finished",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        monitoring.record_error("validation")
        payload = _build_error_payload(
            request,
            "validation_error",
            list(exc.errors()),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            monitoring.record_error("auth")
            error_name = "authentication_error"
        elif exc.status_code == status.HTTP_400_BAD_REQUEST:
            monitoring.record_error("business")
            error_name = "business_rule_error"
        else:
            monitoring.record_error("internal")
            error_name = "http_error"

        payload = _build_error_payload(request, error_name, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        monitoring.record_error("internal")
        logger.exception(
            "unhandled_exception",
            extra={
                "event": "unhandled_exception",
                "request_id": getattr(request.state, "request_id", None),
                "path": request.url.path,
            },
        )
        logger.debug("exception_object=%r", exc)
        payload = _build_error_payload(
            request,
            "internal_server_error",
            "Unexpected server error",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "message": f"{settings.app_name} is running",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        current_settings = get_settings()
        return HealthResponse(
            status="ok",
            app_name=current_settings.app_name,
            environment=current_settings.environment,
            uptime_seconds=monitoring.uptime_seconds(),
            model_loaded=True,
            model=_model_info_from_runtime(),
            timestamp_utc=datetime.now(UTC),
        )

    @app.get(
        "/metrics",
        response_model=MetricsResponse,
        dependencies=[Depends(require_api_key)],
    )
    async def metrics() -> MetricsResponse:
        return MetricsResponse(**monitoring.snapshot())

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        dependencies=[Depends(require_api_key)],
    )
    async def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        business_errors = payload.business_rule_errors()
        if business_errors:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=business_errors,
            )

        start = time.perf_counter()
        model = get_model()
        warnings = payload.quality_warnings()
        label, prob_positive, prob_negative = model.predict(payload.to_feature_dict())
        latency_ms = round((time.perf_counter() - start) * 1000, 4)
        monitoring.record_prediction(latency_ms)

        logger.info(
            "prediction_completed",
            extra={
                "event": "prediction_completed",
                "request_id": request.state.request_id,
                "label": label,
                "probability_positive": round(prob_positive, 6),
                "latency_ms": latency_ms,
                "warning_count": len(warnings),
            },
        )

        return PredictionResponse(
            request_id=request.state.request_id,
            timestamp_utc=datetime.now(UTC),
            latency_ms=latency_ms,
            prediction=PredictionResult(
                label=cast("Any", label),
                probability_positive=round(prob_positive, 6),
                probability_negative=round(prob_negative, 6),
            ),
            model=_model_info_from_runtime(),
            input_quality=InputQuality(
                warning_count=len(warnings),
                warnings=warnings,
            ),
        )

    return app


app = create_app()


def run() -> None:
    settings = get_settings()
    uvicorn.run("api.app:app", host=settings.host, port=settings.port, reload=settings.is_development)


if __name__ == "__main__":
    run()
