"""Accounts, browser sessions and user-created API keys.

``passwords`` hashes passwords (stdlib scrypt), ``service`` holds the rules (sign-up, login, throttling, roles,
API keys) and ``http`` exposes them as a FastAPI router plus the ``Authenticator`` dependency that resolves a
request to a :class:`kp.governance.rbac.Principal`."""

from kp.auth.http import SESSION_COOKIE, Authenticator, build_router
from kp.auth.passwords import hash_password, verify_password
from kp.auth.service import AuthError, AuthService

__all__ = ["SESSION_COOKIE", "AuthError", "AuthService", "Authenticator", "build_router", "hash_password",
           "verify_password"]
