from __future__ import annotations

from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader

from api.config import get_settings


def _api_key_header() -> APIKeyHeader:
    settings = get_settings()
    return APIKeyHeader(name=settings.api_key_header_name, auto_error=False)


def require_api_key(
    api_key: Annotated[str | None, Depends(_api_key_header())],
) -> str:
    expected_api_key = get_settings().api_key
    if api_key is None or not compare_digest(api_key, expected_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return api_key
