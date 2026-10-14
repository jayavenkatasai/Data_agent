"""Accounts, sessions, administration and user-created API keys. Offline: the ``fresh`` platform, a TestClient."""

from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from kp.auth import Authenticator, AuthError, AuthService, build_router, hash_password, verify_password
from kp.governance.rbac import ApiKeyAuth, Principal

ADMIN = {"email": "ada@example.com", "name": "Ada", "password": "correct horse"}
SECOND = {"email": "bob@example.com", "name": "Bob", "password": "battery staple"}


def build(fresh, **overrides) -> tuple[FastAPI, AuthService]:
    settings = fresh.settings.model_copy(update=overrides) if overrides else fresh.settings
    auth = AuthService(fresh.ops, settings)
    authenticator = Authenticator(ApiKeyAuth(settings.api_keys_file), auth)
    # a bare app: create_app wires its own auth router with the real settings, which would shadow this one
    app = FastAPI()
    app.include_router(build_router(auth, authenticator, settings))

    @app.get("/protected")  # a route that depends on the Authenticator, as the lead's routes will
    def protected(pr: Principal = Depends(authenticator)) -> dict[str, Any]:  # noqa: B008
        return {"id": pr.id, "role": pr.role, "workspaces": sorted(pr.workspaces), "user_id": pr.user_id}

    @app.get("/maybe")
    def maybe(pr: Principal | None = Depends(authenticator.optional)) -> dict[str, Any]:  # noqa: B008
        return {"id": None if pr is None else pr.id}

    return app, auth


@pytest.fixture
def stack(fresh):
    app, auth = build(fresh)
    return app, auth


@pytest.fixture
def client(stack):
    return TestClient(stack[0])


def signup(client: TestClient, who: dict[str, str]) -> dict[str, Any]:
    r = client.post("/auth/signup", json=who)
    assert r.status_code == 201, r.text
    return r.json()["user"]


def token_of(client: TestClient) -> str:
    return client.cookies["kp_session"]


def with_token(token: str) -> dict[str, str]:
    return {"Cookie": f"kp_session={token}"}


# -- passwords -------------------------------------------------------------------------------------
def test_password_hash_round_trip():
    stored = hash_password("s3cret-pass")
    assert stored.startswith("scrypt$") and stored.count("$") == 2
    assert "s3cret-pass" not in stored
    assert verify_password("s3cret-pass", stored)
    assert not verify_password("s3cret-pasS", stored)
    assert hash_password("s3cret-pass") != stored  # a fresh salt every time
    assert not verify_password("anything", "garbage")
    assert not verify_password("anything", "md5$abc$def")
    assert not verify_password("anything", "")


# -- sign-up ---------------------------------------------------------------------------------------
def test_first_user_is_admin_then_analyst(client):
    assert client.get("/auth/config").json() == {"app_name": "Knowledge Platform", "signup_open": True,
                                                 "has_users": False}
    first = signup(client, ADMIN)
    assert first["role"] == "admin" and first["email"] == "ada@example.com" and "password_hash" not in first
    assert first["workspaces"] == {}
    assert "kp_session" in client.cookies  # sign-up signs the person in
    assert client.get("/auth/me").json()["kind"] == "session"
    assert client.get("/auth/config").json()["has_users"] is True

    other = TestClient(client.app)
    second = signup(other, SECOND)
    assert second["role"] == "analyst"
    assert other.get("/auth/me").json()["email"] == "bob@example.com"


def test_signup_validation_and_duplicates(client):
    assert client.post("/auth/signup", json={**ADMIN, "email": "not-an-email"}).status_code == 422
    assert client.post("/auth/signup", json={**ADMIN, "password": "short"}).status_code == 422
    assert client.post("/auth/signup", json={**ADMIN, "name": "  "}).status_code == 422
    signup(client, ADMIN)
    r = TestClient(client.app).post("/auth/signup", json={**ADMIN, "email": "ADA@example.com"})
    assert r.status_code == 409


def test_signup_closed(fresh):
    app, auth = build(fresh, signup_open=False)
    c = TestClient(app)
    assert c.get("/auth/config").json()["signup_open"] is False
    assert signup(c, ADMIN)["role"] == "admin"  # the very first account is always allowed
    r = TestClient(app).post("/auth/signup", json=SECOND)
    assert r.status_code == 403
    with pytest.raises(AuthError) as exc:
        auth.signup(**SECOND)
    assert exc.value.code == "closed"


# -- login / logout --------------------------------------------------------------------------------
def test_login_sets_cookie_usable_on_me(client):
    signup(client, ADMIN)
    client.post("/auth/logout")
    assert client.get("/auth/me").status_code == 401

    r = client.post("/auth/login", json={"email": "Ada@Example.com", "password": ADMIN["password"]})
    assert r.status_code == 200, r.text
    assert r.json()["user"]["email"] == "ada@example.com" and r.json()["user"]["last_login_at"]
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("kp_session=") and "HttpOnly" in cookie and "SameSite=lax" in cookie.replace(
        "Lax", "lax") and "Path=/" in cookie and f"Max-Age={14 * 86400}" in cookie
    assert "Secure" not in cookie  # cookie_secure is off in tests

    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["kind"] == "session" and me.json()["role"] == "admin" and "password_hash" not in me.json()
    # the token itself is enough; a bare session token also works on a protected route
    r = TestClient(client.app).get("/protected", headers=with_token(token_of(client)))
    assert r.status_code == 200 and r.json()["id"] == "ada@example.com" and r.json()["user_id"]


def test_wrong_password_and_unknown_email_are_401_with_one_message(client):
    signup(client, ADMIN)
    wrong = client.post("/auth/login", json={"email": ADMIN["email"], "password": "nope nope nope"})
    unknown = client.post("/auth/login", json={"email": "ghost@example.com", "password": ADMIN["password"]})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"] == "invalid email or password"


def test_throttling_after_ten_failures(client):
    signup(client, ADMIN)
    other = TestClient(client.app)
    bad = {"email": ADMIN["email"], "password": "wrong password"}
    for _ in range(10):
        assert other.post("/auth/login", json=bad).status_code == 401
    r = other.post("/auth/login", json=ADMIN)  # even the right password is refused now
    assert r.status_code == 429
    # another account is not affected
    TestClient(client.app).post("/auth/signup", json=SECOND)
    assert TestClient(client.app).post("/auth/login", json=SECOND).status_code == 200


def test_logout_invalidates_the_session(client):
    signup(client, ADMIN)
    token = token_of(client)
    r = client.post("/auth/logout")
    assert r.status_code == 200 and "kp_session" not in client.cookies
    assert TestClient(client.app).get("/auth/me", headers=with_token(token)).status_code == 401
    assert client.post("/auth/logout").status_code == 200  # idempotent


def test_change_password_invalidates_other_sessions(client):
    signup(client, ADMIN)
    other = TestClient(client.app)
    assert other.post("/auth/login", json=ADMIN).status_code == 200
    assert other.get("/auth/me").status_code == 200

    assert client.post("/auth/password", json={"current": "wrong", "new": "new password 1"}).status_code == 400
    assert client.post("/auth/password", json={"current": ADMIN["password"], "new": "short"}).status_code == 400
    r = client.post("/auth/password", json={"current": ADMIN["password"], "new": "new password 1"})
    assert r.status_code == 200
    assert client.get("/auth/me").status_code == 200  # the session that changed it survives
    assert other.get("/auth/me").status_code == 401  # every other session is gone
    assert other.post("/auth/login", json=ADMIN).status_code == 401
    assert other.post("/auth/login", json={"email": ADMIN["email"], "password": "new password 1"}).status_code == 200


# -- administration --------------------------------------------------------------------------------
def test_admin_role_change_and_self_protection(client):
    admin = signup(client, ADMIN)
    bob_client = TestClient(client.app)
    bob = signup(bob_client, SECOND)

    assert bob_client.get("/auth/users").status_code == 403
    assert bob_client.patch(f"/auth/users/{admin['id']}", json={"role": "viewer"}).status_code == 403
    users = client.get("/auth/users")
    assert users.status_code == 200 and [u["email"] for u in users.json()] == [ADMIN["email"], SECOND["email"]]
    assert all("password_hash" not in u for u in users.json())

    r = client.patch(f"/auth/users/{bob['id']}", json={"role": "steward"})
    assert r.status_code == 200 and r.json()["role"] == "steward"
    assert bob_client.get("/auth/me").json()["role"] == "steward"
    assert client.patch(f"/auth/users/{bob['id']}", json={"role": "god"}).status_code == 422
    assert client.patch(f"/auth/users/{bob['id']}", json={}).status_code == 422
    assert client.patch("/auth/users/nope", json={"role": "viewer"}).status_code == 404

    assert client.patch(f"/auth/users/{admin['id']}", json={"role": "viewer"}).status_code == 403
    assert client.patch(f"/auth/users/{admin['id']}", json={"disabled": True}).status_code == 403
    assert client.get("/auth/me").json()["role"] == "admin"

    r = client.patch(f"/auth/users/{bob['id']}", json={"disabled": True})
    assert r.status_code == 200 and r.json()["disabled"] is True
    assert bob_client.get("/auth/me").status_code == 401  # sessions dropped
    assert bob_client.post("/auth/login", json=SECOND).status_code == 401  # and no new ones
    assert client.patch(f"/auth/users/{bob['id']}", json={"disabled": False}).status_code == 200
    assert bob_client.post("/auth/login", json=SECOND).status_code == 200


# -- API keys --------------------------------------------------------------------------------------
def test_api_key_creation_respects_the_role_ceiling(fresh, client):
    signup(client, ADMIN)
    bob_client = TestClient(client.app)
    bob = signup(bob_client, SECOND)  # analyst
    fresh.ops.add_member("sales", bob["id"])

    r = bob_client.post("/auth/api-keys", json={"label": "ci", "role": "admin", "workspaces": ["sales"]})
    assert r.status_code == 403
    r = bob_client.post("/auth/api-keys", json={"label": "ci", "role": "steward", "workspaces": ["sales"]})
    assert r.status_code == 403
    assert bob_client.post("/auth/api-keys", json={"label": "", "role": "viewer"}).status_code == 422
    assert bob_client.post("/auth/api-keys", json={"label": "x", "role": "root"}).status_code == 422

    r = bob_client.post("/auth/api-keys", json={"label": "ci", "role": "agent", "workspaces": ["sales"]})
    assert r.status_code == 201, r.text
    key, row = r.json()["key"], r.json()["api_key"]
    assert key.startswith("kp_") and len(key) > 30
    assert row["prefix"] == key[:8] and row["label"] == "ci" and row["role"] == "agent"
    assert row["workspaces"] == ["sales"] and "key_hash" not in row and row["revoked"] == 0
    assert [k["id"] for k in bob_client.get("/auth/api-keys").json()] == [row["id"]]
    assert client.get("/auth/api-keys").json() == []  # listing is per owner

    # admins may mint any role; an empty workspace list means everything
    r = client.post("/auth/api-keys", json={"label": "root", "role": "admin"})
    assert r.status_code == 201 and r.json()["api_key"]["workspaces"] == ["*"]

    # keys cannot be managed with a key
    headers = {"X-API-Key": key}
    assert TestClient(client.app).get("/auth/api-keys", headers=headers).status_code == 403
    assert TestClient(client.app).post("/auth/password", json={"current": "a", "new": "b" * 8},
                                       headers=headers).status_code == 403


def test_api_key_authenticates_through_the_authenticator(fresh, client):
    admin = signup(client, ADMIN)
    r = client.post("/auth/api-keys", json={"label": "bot", "role": "analyst", "workspaces": ["demo"]})
    key = r.json()["key"]
    anon = TestClient(client.app)

    r = anon.get("/protected", headers={"X-API-Key": key})
    assert r.status_code == 200
    assert r.json() == {"id": "ada@example.com#bot", "role": "analyst", "workspaces": ["demo"], "user_id": admin["id"]}
    me = anon.get("/auth/me", headers={"X-API-Key": key}).json()
    assert me == {"id": "ada@example.com#bot", "role": "analyst", "workspaces": ["demo"], "user_id": admin["id"],
                  "kind": "api_key"}
    assert fresh.ops.list_api_keys(admin["id"])[0]["last_used_at"] is not None

    # the YAML/dev keys still work, ahead of the database
    r = anon.get("/protected", headers={"X-API-Key": "kp-dev-steward"})
    assert r.status_code == 200 and r.json()["id"] == "dev-steward" and r.json()["user_id"] is None
    # nothing, or rubbish, is 401 with a hint
    r = anon.get("/protected")
    assert r.status_code == 401 and r.json()["detail"] == "sign in or send a valid X-API-Key"
    assert anon.get("/protected", headers={"X-API-Key": "kp_nonsense"}).status_code == 401
    # the optional dependency says None instead
    assert anon.get("/maybe").json() == {"id": None}
    assert anon.get("/maybe", headers={"X-API-Key": key}).json() == {"id": "ada@example.com#bot"}
    # an API key takes precedence over a session cookie on the same request
    assert client.get("/auth/me", headers={"X-API-Key": "kp-dev-viewer"}).json()["kind"] == "api_key"


def test_revoked_key_fails(client):
    signup(client, ADMIN)
    bob_client = TestClient(client.app)
    signup(bob_client, SECOND)
    anon = TestClient(client.app)

    r = client.post("/auth/api-keys", json={"label": "one", "role": "viewer"})
    key, key_id = r.json()["key"], r.json()["api_key"]["id"]
    assert anon.get("/protected", headers={"X-API-Key": key}).status_code == 200

    assert bob_client.delete(f"/auth/api-keys/{key_id}").status_code == 404  # not Bob's key
    assert anon.get("/protected", headers={"X-API-Key": key}).status_code == 200
    assert client.delete(f"/auth/api-keys/{key_id}").status_code == 200
    assert anon.get("/protected", headers={"X-API-Key": key}).status_code == 401
    assert client.get("/auth/api-keys").json() == []
    assert client.delete(f"/auth/api-keys/{key_id}").status_code == 404
    # Bob belongs to no workspace yet, so there is nothing a key of his could be scoped to
    assert bob_client.post("/auth/api-keys", json={"label": "b", "role": "viewer"}).status_code == 422


def test_admin_revokes_anyones_key_and_disabled_owner_keys_stop(fresh, client):
    signup(client, ADMIN)
    bob_client = TestClient(client.app)
    bob = signup(bob_client, SECOND)
    fresh.ops.add_member("sales", bob["id"], role="owner")
    anon = TestClient(client.app)

    k1 = bob_client.post("/auth/api-keys", json={"label": "k1", "role": "viewer", "workspaces": ["sales"]}).json()
    k2 = bob_client.post("/auth/api-keys", json={"label": "k2", "role": "viewer", "workspaces": ["sales"]}).json()
    assert client.delete(f"/auth/api-keys/{k1['api_key']['id']}").status_code == 200
    assert anon.get("/protected", headers={"X-API-Key": k1["key"]}).status_code == 401
    assert anon.get("/protected", headers={"X-API-Key": k2["key"]}).status_code == 200
    client.patch(f"/auth/users/{bob['id']}", json={"disabled": True})
    assert anon.get("/protected", headers={"X-API-Key": k2["key"]}).status_code == 401


# -- workspaces in the principal -------------------------------------------------------------------
def test_principal_workspaces_come_from_memberships(fresh, stack):
    app, auth = stack
    client = TestClient(app)
    admin = signup(client, ADMIN)
    bob_client = TestClient(app)
    bob = signup(bob_client, SECOND)

    assert client.get("/protected").json()["workspaces"] == ["*"]  # admins see everything
    assert bob_client.get("/protected").json()["workspaces"] == []
    fresh.ops.add_member("sales", bob["id"])
    fresh.ops.add_member("hr", bob["id"], role="owner")
    assert bob_client.get("/protected").json()["workspaces"] == ["hr", "sales"]
    assert bob_client.get("/auth/me").json()["workspaces"] == {"sales": "member", "hr": "owner"}

    pr = auth.principal_for_user(fresh.ops.user(bob["id"]))
    assert pr == Principal("bob@example.com", "analyst", frozenset({"hr", "sales"}), user_id=bob["id"])
    assert pr.can("sql:run", "sales") and not pr.can("sql:run", "finance")
    assert auth.principal_for_user(fresh.ops.user(admin["id"])).workspaces == frozenset({"*"})

    # keys: only workspaces the owner belongs to; an empty list means all of them
    r = bob_client.post("/auth/api-keys", json={"label": "x", "role": "viewer", "workspaces": ["finance"]})
    assert r.status_code == 403 and "finance" in r.json()["detail"]
    r = bob_client.post("/auth/api-keys", json={"label": "x", "role": "viewer"})
    assert r.status_code == 201 and r.json()["api_key"]["workspaces"] == ["hr", "sales"]
    pr = auth.principal_for_api_key(r.json()["key"])
    assert pr is not None and pr.workspaces == frozenset({"hr", "sales"}) and pr.role == "viewer"
    assert auth.principal_for_api_key("kp_unknown") is None and auth.principal_for_api_key(None) is None


# -- audit trail -----------------------------------------------------------------------------------
def test_auth_events_are_audited(fresh, client):
    signup(client, ADMIN)
    client.post("/auth/login", json={"email": ADMIN["email"], "password": "wrong password"})
    client.post("/auth/login", json=ADMIN)
    r = client.post("/auth/api-keys", json={"label": "k", "role": "viewer"})
    client.delete(f"/auth/api-keys/{r.json()['api_key']['id']}")
    actions = [(e["action"], e["outcome"]) for e in fresh.ops.audit_entries()]
    for wanted in [("auth.signup", "ok"), ("auth.login", "denied"), ("auth.login", "ok"),
                   ("auth.api_key.create", "ok"), ("auth.api_key.revoke", "ok")]:
        assert wanted in actions
