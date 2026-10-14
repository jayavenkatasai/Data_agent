"""The ``/auth`` router and the ``Authenticator`` dependency.

A request is resolved to a Principal in this order: ``X-API-Key`` through the YAML/dev keys, then through the
user-created keys in the database, then the ``kp_session`` cookie. The authenticator records on ``request.state``
how the principal was obtained (``auth_kind``: ``session`` | ``api_key``) and, for sessions, the user row
(``auth_user``), so routes can tell a person from a program.

No ``from __future__ import annotations`` here: FastAPI must see the real ``Annotated[..., Depends(...)]`` objects,
not strings naming locals of ``build_router``."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from kp.auth.service import AuthError, AuthService
from kp.common.settings import Settings
from kp.governance.rbac import ApiKeyAuth, Principal

SESSION_COOKIE = "kp_session"
UNAUTHENTICATED = "sign in or send a valid X-API-Key"

# AuthError code -> HTTP status; "invalid" depends on the route (401 for login, 422 for sign-up, ...)
STATUS_BY_CODE = {"invalid": 401, "exists": 409, "closed": 403, "throttled": 429, "forbidden": 403, "not_found": 404}


class Authenticator:
    def __init__(self, api_keys: ApiKeyAuth, auth: AuthService) -> None:
        self.api_keys = api_keys
        self.auth = auth

    def resolve(self, request: Request, x_api_key: str | None) -> Principal | None:
        if x_api_key:
            pr = self.api_keys.authenticate(x_api_key) or self.auth.principal_for_api_key(x_api_key)
            if pr is not None:
                request.state.auth_kind = "api_key"
                request.state.auth_user = None
                return pr
        user = self.auth.user_for_token(request.cookies.get(SESSION_COOKIE))
        if user is not None:
            request.state.auth_kind = "session"
            request.state.auth_user = user
            return self.auth.principal_for_user(user)
        return None

    def __call__(self, request: Request, x_api_key: Annotated[str | None, Header()] = None) -> Principal:
        pr = self.resolve(request, x_api_key)
        if pr is None:
            raise HTTPException(401, UNAUTHENTICATED)
        return pr

    def optional(self, request: Request, x_api_key: Annotated[str | None, Header()] = None) -> Principal | None:
        return self.resolve(request, x_api_key)


# -- request bodies ------------------------------------------------------------------------------
class SignupBody(BaseModel):
    email: str = Field(..., max_length=320)
    name: str = Field(..., max_length=200)
    password: str = Field(..., max_length=1000)


class LoginBody(BaseModel):
    email: str = Field(..., max_length=320)
    password: str = Field(..., max_length=1000)


class PasswordBody(BaseModel):
    current: str = Field(..., max_length=1000)
    new: str = Field(..., max_length=1000)


class UserPatch(BaseModel):
    role: str | None = Field(None, max_length=32)
    disabled: bool | None = None


class ApiKeyBody(BaseModel):
    label: str = Field(..., max_length=200)
    role: str = Field(..., max_length=32)
    workspaces: list[str] = Field(default_factory=list, max_length=100)


@contextmanager
def _mapped(invalid: int = 401) -> Iterator[None]:
    """Turn an AuthError into the HTTP error for its code."""
    try:
        yield
    except AuthError as exc:
        status = invalid if exc.code == "invalid" else STATUS_BY_CODE.get(exc.code, 400)
        raise HTTPException(status, exc.message) from exc


def build_router(auth: AuthService, authenticator: Authenticator, settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/auth", tags=["auth"])
    P = Annotated[Principal, Depends(authenticator)]

    def user_view(user: dict[str, Any]) -> dict[str, Any]:
        return {**user, "workspaces": auth.workspaces_of(user)}

    def set_cookie(response: Response, token: str) -> None:
        response.set_cookie(SESSION_COOKIE, token, max_age=settings.session_days * 86400, path="/", httponly=True,
                            samesite="lax", secure=settings.cookie_secure)

    def clear_cookie(response: Response) -> None:
        response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax", secure=settings.cookie_secure)

    def session_user(request: Request, _: P) -> dict[str, Any]:
        """The signed-in person; API keys (of either kind) may not manage accounts or keys."""
        user = getattr(request.state, "auth_user", None)
        if user is None:
            raise HTTPException(403, "sign in with your account to do this; API keys cannot")
        return user

    def admin(pr: P) -> Principal:
        if pr.role != "admin":
            raise HTTPException(403, "admin role required")
        return pr

    SessionUser = Annotated[dict[str, Any], Depends(session_user)]
    Admin = Annotated[Principal, Depends(admin)]

    # -- public ----------------------------------------------------------------------------------
    @router.get("/config")
    def config() -> dict[str, Any]:
        return {"app_name": settings.app_name, "signup_open": settings.signup_open, "has_users": auth.has_users()}

    @router.post("/signup", status_code=201)
    def signup(body: SignupBody, request: Request, response: Response) -> dict[str, Any]:
        with _mapped(invalid=422):
            user = auth.signup(body.email, body.name, body.password)
        set_cookie(response, auth.open_session(user, request.headers.get("user-agent")))
        return {"user": user_view(user)}

    @router.post("/login")
    def login(body: LoginBody, request: Request, response: Response) -> dict[str, Any]:
        with _mapped(invalid=401):
            user, token = auth.login(body.email, body.password, request.headers.get("user-agent"))
        set_cookie(response, token)
        return {"user": user_view(user)}

    @router.post("/logout")
    def logout(request: Request, response: Response) -> dict[str, bool]:
        auth.logout(request.cookies.get(SESSION_COOKIE))
        clear_cookie(response)
        return {"ok": True}

    # -- the signed-in identity ------------------------------------------------------------------
    @router.get("/me")
    def me(request: Request, pr: P) -> dict[str, Any]:
        user = getattr(request.state, "auth_user", None)
        if user is not None:
            return {**user_view(user), "kind": "session"}
        return {"id": pr.id, "role": pr.role, "workspaces": sorted(pr.workspaces), "user_id": pr.user_id,
                "kind": "api_key"}

    @router.post("/password")
    def change_password(body: PasswordBody, request: Request, user: SessionUser) -> dict[str, bool]:
        with _mapped(invalid=400):
            auth.change_password(user["id"], body.current, body.new, keep_token=request.cookies.get(SESSION_COOKIE))
        return {"ok": True}

    # -- administration --------------------------------------------------------------------------
    @router.get("/users")
    def users(_: Admin) -> list[dict[str, Any]]:
        return auth.list_users()

    @router.patch("/users/{user_id}")
    def patch_user(user_id: str, body: UserPatch, actor: Admin) -> dict[str, Any]:
        if body.role is None and body.disabled is None:
            raise HTTPException(422, "send role and/or disabled")
        with _mapped(invalid=422):
            if body.role is not None:
                user = auth.set_role(actor, user_id, body.role)
            if body.disabled is not None:
                user = auth.set_disabled(actor, user_id, body.disabled)
        return user

    # -- API keys --------------------------------------------------------------------------------
    @router.get("/api-keys")
    def api_keys(user: SessionUser) -> list[dict[str, Any]]:
        return auth.list_api_keys(user)

    @router.post("/api-keys", status_code=201)
    def create_api_key(body: ApiKeyBody, user: SessionUser) -> dict[str, Any]:
        with _mapped(invalid=422):
            key, row = auth.create_api_key(user, body.label, body.role, body.workspaces)
        return {"key": key, "api_key": row}

    @router.delete("/api-keys/{key_id}")
    def revoke_api_key(key_id: str, user: SessionUser) -> dict[str, bool]:
        with _mapped():
            auth.revoke_api_key(user, key_id)
        return {"ok": True}

    return router
