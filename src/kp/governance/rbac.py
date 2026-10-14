"""Roles, permissions and API-key authentication.

Keys are stored only as SHA-256 hashes. In production, put an OIDC provider in front and map its
groups to these roles; the permission checks below don't change."""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from kp.common.observability import get_logger, log
from kp.governance.policies import Policies, parse_policies

logger = get_logger(__name__)

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"context:read"},
    "agent": {"context:read", "sql:run"},
    "analyst": {"context:read", "sql:run", "pii:read"},
    "steward": {"context:read", "review:read", "review:decide", "sql:run", "pii:read"},
    "admin": {"*"},
}


@dataclass(frozen=True)
class Principal:
    id: str
    role: str
    workspaces: frozenset[str] = field(default_factory=lambda: frozenset({"*"}))
    policies: Policies = field(default_factory=Policies)  # row filters and PII masking applied to sql:run
    user_id: str | None = None  # the application account behind a session or a user-created API key

    def can(self, permission: str, workspace: str | None = None) -> bool:
        perms = ROLE_PERMISSIONS.get(self.role, set())
        if "*" not in perms and permission not in perms:
            return False
        return workspace is None or "*" in self.workspaces or workspace in self.workspaces


class PermissionDenied(Exception):
    pass


def require(p: Principal, permission: str, workspace: str | None = None) -> None:
    if not p.can(permission, workspace):
        raise PermissionDenied(f"{p.id} ({p.role}) lacks {permission} on {workspace or 'platform'}")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


DEV_KEYS = {"kp-dev-admin": ("dev-admin", "admin"), "kp-dev-steward": ("dev-steward", "steward"),
            "kp-dev-analyst": ("dev-analyst", "analyst"), "kp-dev-viewer": ("dev-viewer", "viewer"),
            "kp-dev-agent": ("dev-agent", "agent")}


class ApiKeyAuth:
    def __init__(self, keys_file: Path | None) -> None:
        self._by_hash: dict[str, Principal] = {}
        if keys_file and Path(keys_file).exists():
            for h, row in (yaml.safe_load(Path(keys_file).read_text()) or {}).items():
                self._by_hash[h] = Principal(row["id"], row["role"], frozenset(row.get("workspaces", ["*"])),
                                             parse_policies(row.get("policies")))
        else:
            log(logger, logging.WARNING, "no KP_API_KEYS_FILE configured: using insecure development keys")
            for k, (pid, role) in DEV_KEYS.items():
                self._by_hash[hash_key(k)] = Principal(pid, role)

    def authenticate(self, key: str | None) -> Principal | None:
        if not key:
            return None
        h = hash_key(key)
        for stored, p in self._by_hash.items():
            if hmac.compare_digest(stored, h):
                return p
        return None


def new_key_entry(principal_id: str, role: str, workspaces: list[str],
                  policies: dict | None = None) -> tuple[str, dict]:
    if role not in ROLE_PERMISSIONS:
        raise ValueError(f"unknown role {role!r}; choose from {sorted(ROLE_PERMISSIONS)}")
    parse_policies(policies)  # fail early on a malformed policy block
    key = "kp_" + secrets.token_urlsafe(32)
    row: dict = {"id": principal_id, "role": role, "workspaces": workspaces}
    if policies:
        row["policies"] = policies
    return key, {hash_key(key): row}
