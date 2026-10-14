"""Secrets at rest: source credentials are encrypted before they reach the ops database, and masked before they
reach a browser. Fernet (AES-128-CBC + HMAC) from the ``cryptography`` package; the key comes from
``KP_SECRET_KEY`` or is generated once into ``<state_dir>/secret.key``."""

from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

SECRET_FIELD = re.compile(r"(password|passwd|secret|token|api_key|apikey|private_key|credentials)", re.I)
URL_PASSWORD = re.compile(r"(://[^:/@\s]+:)([^@/\s]+)(@)")
MASK = "********"


def load_key(state_dir: Path, configured: str = "") -> bytes:
    """The Fernet key for this installation: the configured one, else a key file created on first use."""
    if configured:
        return configured.encode()
    path = Path(state_dir) / "secret.key"
    if path.exists():
        return path.read_bytes().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    path.write_bytes(key)
    with contextlib.suppress(OSError):  # Windows has no POSIX modes
        path.chmod(0o600)
    return key


class SecretBox:
    def __init__(self, key: bytes) -> None:
        self._f = Fernet(key)

    def seal(self, config: dict[str, Any]) -> dict[str, Any]:
        """A connector config as stored: everything encrypted into one token (the connector type is kept
        outside, in its own column, so listings never need the key)."""
        return {"enc": self._f.encrypt(json.dumps(config, sort_keys=True).encode()).decode()}

    def open(self, stored: dict[str, Any]) -> dict[str, Any]:
        """The plaintext config; configs written before encryption existed are returned as they are."""
        if "enc" not in stored:
            return dict(stored)
        try:
            return json.loads(self._f.decrypt(stored["enc"].encode()))
        except InvalidToken as e:
            raise ValueError("source credentials cannot be decrypted with this installation's secret key") from e


def mask_config(config: dict[str, Any]) -> dict[str, Any]:
    """What a page may show: passwords inside URLs and any secret-looking field replaced by a mask."""
    out: dict[str, Any] = {}
    for k, v in config.items():
        if k == "enc":
            continue
        if SECRET_FIELD.search(k):
            out[k] = MASK if v else v
        elif isinstance(v, str):
            out[k] = URL_PASSWORD.sub(rf"\g<1>{MASK}\g<3>", v)
        elif isinstance(v, dict):
            out[k] = mask_config(v)
        else:
            out[k] = v
    return out
