"""Best-effort alert delivery for breaking schema changes (a webhook; nothing blocks the pipeline)."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from kp.common.observability import get_logger, log

logger = get_logger(__name__)
ENV_WEBHOOK = "KP_ALERT_WEBHOOK_URL"


def webhook_url(ops: Any, ws: str) -> str:
    """Per-workspace setting first (``kp alert-webhook``), then the environment."""
    return str(ops.get_setting(ws, "alert_webhook_url", "") or os.environ.get(ENV_WEBHOOK, ""))


def send_alert(url: str, payload: dict[str, Any], client: httpx.Client | None = None, timeout: float = 5.0) -> bool:
    if not url:
        return False
    try:
        resp = (client or httpx.Client()).post(url, json=payload, timeout=timeout)
        ok = resp.status_code < 300
    except httpx.HTTPError as exc:
        log(logger, logging.WARNING, "alert webhook failed", url=url, error=str(exc))
        return False
    if not ok:
        log(logger, logging.WARNING, "alert webhook rejected", url=url, status=resp.status_code)
    return ok
