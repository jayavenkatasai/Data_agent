"""Account rules: sign-up, login with throttling, sessions, password changes, user administration and
user-created API keys. Nothing here knows about HTTP; ``kp.auth.http`` maps :class:`AuthError` codes to statuses.

Only hashes are stored: scrypt for passwords, SHA-256 for session tokens and API keys."""

from __future__ import annotations

import re
import secrets
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.exc import IntegrityError

from kp.auth.passwords import hash_password, verify_password
from kp.common.settings import Settings
from kp.governance.rbac import ROLE_PERMISSIONS, Principal, hash_key
from kp.store.ops import OpsStore

# ROLE_PERMISSIONS is declared least- to most-privileged (viewer < agent < analyst < steward < admin).
ROLE_RANK: dict[str, int] = {role: i for i, role in enumerate(ROLE_PERMISSIONS)}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8
THROTTLE_ATTEMPTS = 10
THROTTLE_WINDOW_S = 15 * 60
LOGIN_FAILED = "invalid email or password"

User = dict[str, Any]


class AuthError(Exception):
    """codes: invalid | exists | closed | throttled | forbidden | not_found"""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def _now() -> datetime:
    return datetime.now(UTC)


def _public(user: User) -> User:
    out = {k: v for k, v in user.items() if k != "password_hash"}
    out["disabled"] = bool(out.get("disabled"))
    return out


class AuthService:
    def __init__(self, ops: OpsStore, settings: Settings) -> None:
        self.ops = ops
        self.settings = settings
        self._failures: dict[str, deque[float]] = {}  # email -> monotonic times of recent failed logins
        self._dummy_hash: str | None = None  # keeps the timing of "unknown email" close to "wrong password"

    # -- accounts --------------------------------------------------------------------------------
    def has_users(self) -> bool:
        return self.ops.count_users() > 0

    def signup(self, email: str, name: str, password: str) -> User:
        email = (email or "").strip().lower()
        name = (name or "").strip()
        if not EMAIL_RE.match(email) or len(email) > 320:
            raise AuthError("enter a valid email address", "invalid")
        if not name:
            raise AuthError("enter your name", "invalid")
        self._check_password(password)
        first = not self.has_users()
        if not first and not self.settings.signup_open:
            raise AuthError("sign-up is closed; ask an administrator for an account", "closed")
        if self.ops.user_by_email(email) is not None:
            raise AuthError("an account with that email already exists", "exists")
        role = "admin" if first else "analyst"
        try:
            row = self.ops.create_user(email, name, hash_password(password), role)
        except IntegrityError as exc:  # lost a race with a concurrent sign-up for the same email
            raise AuthError("an account with that email already exists", "exists") from exc
        self.ops.audit(email, "auth.signup", resource=row["id"], details={"role": role, "first_user": first})
        return _public(row)

    def login(self, email: str, password: str, user_agent: str | None = None) -> tuple[User, str]:
        email = (email or "").strip().lower()
        if self._throttled(email):
            self.ops.audit(email, "auth.login", outcome="throttled")
            raise AuthError("too many failed attempts; try again in a few minutes", "throttled")
        user = self.ops.user_by_email(email) if email else None
        if user is None:
            verify_password(password or "", self._dummy())
            self._fail(email, "unknown email")
        elif user["disabled"]:
            self._fail(email, "account disabled")
        elif not verify_password(password or "", user["password_hash"]):
            self._fail(email, "wrong password")
        assert user is not None
        self._failures.pop(email, None)
        now = _now()
        self.ops.update_user(user["id"], last_login_at=now)
        user["last_login_at"] = now
        token = self.open_session(user, user_agent)
        self.ops.audit(email, "auth.login", resource=user["id"])
        return _public(user), token

    def open_session(self, user: User, user_agent: str | None = None) -> str:
        """Start a browser session for an already-authenticated user (login, or right after sign-up)."""
        token = secrets.token_urlsafe(32)
        self.ops.create_session(hash_key(token), user["id"], _now() + timedelta(days=self.settings.session_days),
                                user_agent)
        return token

    def logout(self, token: str | None) -> None:
        if token:
            self.ops.delete_session(hash_key(token))

    def user_for_token(self, token: str | None) -> User | None:
        if not token:
            return None
        row = self.ops.session_user(hash_key(token))
        return _public(row) if row else None

    def change_password(self, user_id: str, current: str, new: str, *, keep_token: str | None = None) -> None:
        """Verify ``current``, store ``new`` and sign the user out everywhere except the session ``keep_token``."""
        user = self.ops.user(user_id)
        if user is None:
            raise AuthError("unknown user", "not_found")
        if not verify_password(current or "", user["password_hash"]):
            raise AuthError("current password is incorrect", "invalid")
        self._check_password(new)
        self.ops.update_user(user_id, password_hash=hash_password(new))
        self.ops.delete_user_sessions(user_id)
        if keep_token:
            self.ops.create_session(hash_key(keep_token), user_id,
                                    _now() + timedelta(days=self.settings.session_days), None)
        self.ops.audit(user["email"], "auth.password_change", resource=user_id)

    def workspaces_of(self, user: User) -> dict[str, str]:
        return self.ops.workspaces_of(user["id"])

    def principal_for_user(self, user: User) -> Principal:
        ws = frozenset({"*"}) if user["role"] == "admin" else frozenset(self.ops.workspaces_of(user["id"]))
        return Principal(user["email"], user["role"], ws, user_id=user["id"])

    # -- administration --------------------------------------------------------------------------
    def list_users(self) -> list[User]:
        return [_public(u) for u in self.ops.list_users()]

    def set_role(self, actor: Principal, user_id: str, role: str) -> User:
        target = self._admin_target(actor, user_id, "change your own role")
        if role not in ROLE_PERMISSIONS:
            raise AuthError(f"unknown role {role!r}; choose from {sorted(ROLE_PERMISSIONS)}", "invalid")
        self.ops.update_user(user_id, role=role)
        self.ops.audit(actor.id, "auth.set_role", resource=user_id,
                       details={"email": target["email"], "from": target["role"], "to": role})
        return _public({**target, "role": role})

    def set_disabled(self, actor: Principal, user_id: str, disabled: bool) -> User:
        target = self._admin_target(actor, user_id, "disable yourself")
        self.ops.update_user(user_id, disabled=int(disabled))
        if disabled:
            self.ops.delete_user_sessions(user_id)
        self.ops.audit(actor.id, "auth.set_disabled", resource=user_id,
                       details={"email": target["email"], "disabled": disabled})
        return _public({**target, "disabled": int(disabled)})

    # -- API keys --------------------------------------------------------------------------------
    def create_api_key(self, user: User, label: str, role: str, workspaces: list[str]) -> tuple[str, dict[str, Any]]:
        """Mint a key for ``user``. Returns the plaintext (shown once) and the stored row (no hash)."""
        label = (label or "").strip()
        if not label:
            raise AuthError("give the key a label", "invalid")
        if role not in ROLE_PERMISSIONS:
            raise AuthError(f"unknown role {role!r}; choose from {sorted(ROLE_PERMISSIONS)}", "invalid")
        if ROLE_RANK[role] > ROLE_RANK.get(user["role"], -1):
            raise AuthError(f"a key may not outrank its owner: your role is {user['role']}", "forbidden")
        wanted = [w.strip() for w in (workspaces or []) if w and w.strip()]
        if user["role"] == "admin":
            wanted = wanted or ["*"]
        else:
            mine = self.ops.workspaces_of(user["id"])
            wanted = wanted or sorted(mine)
            outside = sorted(set(wanted) - set(mine))
            if outside:
                raise AuthError(f"you are not a member of {', '.join(outside)}", "forbidden")
            if not wanted:
                raise AuthError("you do not belong to any workspace yet", "invalid")
        key = "kp_" + secrets.token_urlsafe(32)
        row = self.ops.create_api_key(hash_key(key), user["id"], label, role, wanted, key[:8])
        self.ops.audit(user["email"], "auth.api_key.create", resource=row["id"],
                       details={"label": label, "role": role, "workspaces": wanted})
        return key, row

    def list_api_keys(self, user: User) -> list[dict[str, Any]]:
        return self.ops.list_api_keys(user["id"])

    def revoke_api_key(self, user: User, key_id: str) -> None:
        owner = None if user["role"] == "admin" else user["id"]
        live = {k["id"] for k in self.ops.list_api_keys(owner)}  # the store's UPDATE also "succeeds" on revoked rows
        if key_id not in live or not self.ops.revoke_api_key(key_id, owner):
            raise AuthError("no such API key", "not_found")
        self.ops.audit(user["email"], "auth.api_key.revoke", resource=key_id)

    def principal_for_api_key(self, key: str | None) -> Principal | None:
        if not key:
            return None
        row = self.ops.api_key_by_hash(hash_key(key))
        if row is None:
            return None
        owner = self.ops.user(row["user_id"])
        if owner is None or owner["disabled"]:
            return None
        ws = frozenset(row["workspaces"] or ["*"])
        return Principal(f"{owner['email']}#{row['label']}", row["role"], ws, user_id=owner["id"])

    # -- helpers ---------------------------------------------------------------------------------
    def _check_password(self, password: str) -> None:
        if len(password or "") < MIN_PASSWORD_LENGTH:
            raise AuthError(f"password must be at least {MIN_PASSWORD_LENGTH} characters", "invalid")

    def _admin_target(self, actor: Principal, user_id: str, self_action: str) -> User:
        if actor.role != "admin":
            raise AuthError("admin role required", "forbidden")
        if actor.user_id is not None and actor.user_id == user_id:
            raise AuthError(f"you cannot {self_action}", "forbidden")
        target = self.ops.user(user_id)
        if target is None:
            raise AuthError("unknown user", "not_found")
        return target

    def _throttled(self, email: str) -> bool:
        recent = self._failures.get(email)
        if not recent:
            return False
        cutoff = time.monotonic() - THROTTLE_WINDOW_S
        while recent and recent[0] < cutoff:
            recent.popleft()
        if not recent:
            self._failures.pop(email, None)
        return len(recent) >= THROTTLE_ATTEMPTS

    def _fail(self, email: str, reason: str) -> None:
        self._failures.setdefault(email, deque()).append(time.monotonic())
        self.ops.audit(email or "-", "auth.login", outcome="denied", details={"reason": reason})
        raise AuthError(LOGIN_FAILED, "invalid")

    def _dummy(self) -> str:
        if self._dummy_hash is None:
            self._dummy_hash = hash_password(secrets.token_urlsafe(16))
        return self._dummy_hash
