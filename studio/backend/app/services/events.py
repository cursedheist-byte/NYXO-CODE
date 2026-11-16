"""Audit-style event logging with secret redaction."""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import EventLog, utcnow

logger = logging.getLogger("nyxo.studio")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

_SENSITIVE_KEYS = {
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "credentials",
    "private_key",
}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            if any(marker in key.lower() for marker in _SENSITIVE_KEYS):
                redacted[key] = "[redacted]"
            else:
                redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return [_redact(item) for item in value]
    if isinstance(value, str) and len(value) > 4000:
        return value[:4000] + "…[truncated]"
    return value


def log_event(
    message: str,
    *,
    level: str = "info",
    source: str = "studio",
    details: dict[str, Any] | None = None,
    repository_id: str | None = None,
    job_id: str | None = None,
    run_id: str | None = None,
    session: Session | None = None,
) -> None:
    payload = _redact(details or {})
    record = EventLog(
        created_at=utcnow(),
        level=level,
        source=source,
        message=_redact(message)[:2000],
        details=payload or None,
        repository_id=repository_id,
        job_id=job_id,
        run_id=run_id,
    )
    if session is not None:
        session.add(record)
    else:
        with SessionLocal() as own_session:
            own_session.add(record)
            own_session.commit()
    getattr(logger, level if level in {"debug", "info", "warning", "error"} else "info")(message)


def serialize_details(details: dict[str, Any] | None) -> str:
    return json.dumps(_redact(details or {}), ensure_ascii=False, sort_keys=True)