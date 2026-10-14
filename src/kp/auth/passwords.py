"""Password hashing with the standard library only.

Stored form: ``scrypt$<salt_b64>$<hash_b64>`` with a fresh 16-byte salt per password and scrypt
parameters n=2**14, r=8, p=1 (about 16 MiB of memory, tens of milliseconds per check)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
HASH_BYTES = 32


def _derive(password: str, salt: bytes, length: int = HASH_BYTES) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=length)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _derive(password, salt)
    return "scrypt$" + base64.b64encode(salt).decode("ascii") + "$" + base64.b64encode(digest).decode("ascii")


def verify_password(password: str, stored: str) -> bool:
    """True when ``password`` produced ``stored``. Malformed stored values never verify (and never raise)."""
    try:
        algorithm, salt_b64, hash_b64 = (stored or "").split("$")
        if algorithm != "scrypt":
            return False
        salt = base64.b64decode(salt_b64, validate=True)
        expected = base64.b64decode(hash_b64, validate=True)
    except (ValueError, binascii.Error):
        return False
    if not salt or not expected:
        return False
    return hmac.compare_digest(_derive(password, salt, len(expected)), expected)
