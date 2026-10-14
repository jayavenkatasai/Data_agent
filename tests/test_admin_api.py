"""Workspace / source / run / member management API and the background job runner. Offline: SQLite and the
built-in heuristics only (KP_LLM_MODEL is empty)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import sample_acme_db
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kp.common.secrets import mask_config
from kp.common.settings import Settings
from kp.governance.rbac import Principal
from kp.platform import Platform
from kp.service.jobs import INTERRUPTED, JobBusy, JobRunner
from kp.service.routes_admin import build_router

ROOT = Path(__file__).resolve().parents[1]
ACME_DB = sample_acme_db()  # generated: the local datasets/ copy is not in git
ACME_URL = f"sqlite:///{ACME_DB.as_posix()}"
WS = "acme-ws"


@dataclass(frozen=True)
class UserPrincipal(Principal):
    """A signed-in user: the Principal plus the account behind it (memberships are looked up by user_id)."""
    user_id: str | None = None


ADMIN = Principal("tester", "admin")


@pytest.fixture(scope="module")
def platform(tmp_path_factory) -> Platform:
    state = tmp_path_factory.mktemp("admin-state")
    return Platform(Settings(state_dir=state, packs_dir=ROOT / "packs", llm_model="", embed_model=""))


@pytest.fixture(scope="module")
def jobs(platform) -> JobRunner:
    return JobRunner(platform)


@pytest.fixture(scope="module")
def who() -> dict:
    return {"pr": ADMIN}


@pytest.fixture(scope="module")
def client(platform, jobs, who) -> TestClient:
    # a bare app: create_app now wires the real router with the real authenticator, which would shadow this
    # router and its swappable test principal
    app = FastAPI()
    app.include_router(build_router(platform, jobs, lambda: who["pr"]))
    return TestClient(app)


@pytest.fixture(scope="module")
def bare_client(platform, jobs, who) -> TestClient:
    """Only the admin router: create_app's own GET /v1/workspaces shadows ours until the lead removes it."""
    app = FastAPI()
    app.include_router(build_router(platform, jobs, lambda: who["pr"]))
    return TestClient(app)


@pytest.fixture
def as_user(who):
    def switch(pr: Principal) -> None:
        who["pr"] = pr
    yield switch
    who["pr"] = ADMIN


# -- catalogues ------------------------------------------------------------------------------------
def test_connectors_listing(client):
    cs = client.get("/v1/connectors").json()
    by_type = {c["type"]: c for c in cs}
    assert set(by_type) == {"sql", "csv", "documents", "dbt"}
    sql = by_type["sql"]
    url = next(f for f in sql["fields"] if f["name"] == "url")
    assert url["required"] and url["kind"] == "url" and "password@" in url["placeholder"]
    for dialect in ("sqlite", "postgresql", "mysql", "snowflake", "bigquery", "mssql"):
        assert dialect in url["help"]
    assert {f["name"] for f in sql["fields"]} == {"url", "schemas", "query_log", "query_history_sql"}
    for c in cs:
        for f in c["fields"]:
            assert {"name", "label", "required", "kind", "placeholder", "help"} <= set(f)
            assert f["kind"] in {"text", "password", "path", "url", "list", "sql"}
    assert [f["name"] for f in by_type["csv"]["fields"] if f["required"]] == ["path"]
    assert [f["name"] for f in by_type["dbt"]["fields"] if f["required"]] == ["manifest"]


def test_packs_listing(client):
    names = {p["name"] for p in client.get("/v1/packs").json()}
    assert "commerce" in names


# -- workspaces ------------------------------------------------------------------------------------
def test_create_workspace(client, bare_client, platform):
    r = client.post("/v1/workspaces", json={"id": WS, "name": "Acme"})
    assert r.status_code == 201, r.text
    w = r.json()["workspace"]
    assert w["id"] == WS and w["name"] == "Acme" and w["role"] == "admin"
    assert w["sources"] == 0 and w["last_run"] is None and w["pending_reviews"] == 0 and w["packs"] == []
    assert platform.ops.workspace(WS) is not None
    assert client.post("/v1/workspaces", json={"id": WS, "name": "Again"}).status_code == 409
    for bad in ("Acme", "-acme", "a", "has space", "x" * 50):
        assert client.post("/v1/workspaces", json={"id": bad, "name": "x"}).status_code == 422, bad
    listed = {w["id"]: w for w in bare_client.get("/v1/workspaces").json()}
    assert listed[WS]["role"] == "admin"
    assert client.get("/v1/workspaces/nope/overview").status_code == 404


# -- sources ---------------------------------------------------------------------------------------
def test_add_source_masked_listing(client, platform):
    r = client.post(f"/v1/workspaces/{WS}/sources",
                    json={"name": "acme", "connector": "sql", "config": {"url": ACME_URL, "schemas": ""}})
    assert r.status_code == 201, r.text
    assert r.json()["source"]["name"] == "acme" and r.json()["source"]["connector"] == "sql"
    assert "schemas" not in r.json()["source"]["config"]  # blank optional field dropped
    rows = client.get(f"/v1/workspaces/{WS}/sources").json()
    assert len(rows) == 1 and rows[0]["config"] == {"url": ACME_URL}
    assert "enc" not in rows[0]["config"]
    stored = platform.ops.list_sources(WS)[0]["config"]
    assert set(stored) == {"enc"} and stored["enc"] not in r.text  # encrypted at rest, never shown
    assert client.post(f"/v1/workspaces/{WS}/sources",
                       json={"name": "acme", "connector": "sql", "config": {"url": ACME_URL}}).status_code == 409
    assert client.post(f"/v1/workspaces/{WS}/sources",
                       json={"name": "Bad Name", "connector": "sql", "config": {"url": ACME_URL}}).status_code == 422
    # the masking the listing relies on: a password inside a URL and secret-looking keys
    masked = mask_config({"url": "postgresql+psycopg://u:hunter2@db:5432/x", "password": "p", "path": "/d"})
    assert "hunter2" not in masked["url"] and masked["password"] != "p" and masked["path"] == "/d"


def test_bad_source_is_422_with_driver_message(client):
    bad = f"sqlite:///{(ROOT / 'nope' / 'missing' / 'x.db').as_posix()}"
    r = client.post(f"/v1/workspaces/{WS}/sources/test", json={"connector": "sql", "config": {"url": bad}})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str) and r.json()["detail"]
    assert "Background on this error" not in r.json()["detail"]
    r = client.post(f"/v1/workspaces/{WS}/sources", json={"name": "broken", "connector": "sql",
                                                           "config": {"url": "not a url"}})
    assert r.status_code == 422 and "URL" in r.json()["detail"]
    r = client.post(f"/v1/workspaces/{WS}/sources/test", json={"connector": "sql", "config": {}})
    assert r.status_code == 422 and "url" in r.json()["detail"]
    r = client.post(f"/v1/workspaces/{WS}/sources/test", json={"connector": "nope", "config": {}})
    assert r.status_code == 422 and "unknown connector" in r.json()["detail"]
    r = client.post(f"/v1/workspaces/{WS}/sources/test", json={"connector": "csv", "config": {"path": "/nope"}})
    assert r.status_code == 422 and "not found" in r.json()["detail"]
    ok = client.post(f"/v1/workspaces/{WS}/sources/test", json={"connector": "sql", "config": {"url": ACME_URL}})
    assert ok.status_code == 200 and ok.json() == {"ok": True}
    assert [s["name"] for s in client.get(f"/v1/workspaces/{WS}/sources").json()] == ["acme"]


# -- runs ------------------------------------------------------------------------------------------
def test_run_pipeline_and_overview(client, jobs, platform):
    r = client.post(f"/v1/workspaces/{WS}/runs")
    assert r.status_code == 202, r.text
    run = r.json()["run"]
    assert run["status"] == "queued" and run["kind"] == "pipeline" and run["started_by"] == "tester"
    done = jobs.wait(run["id"], timeout=180)
    assert done["status"] == "done", done["message"]
    stages = [s["stage"] for s in done["stages"]]
    assert "acme:discover" in stages and "acme:profile" in stages and "index" in stages
    assert all({"stage", "seconds", "details"} <= set(s) for s in done["stages"])
    assert done["result"]["workspace"] == WS and done["finished_at"]
    assert done["stages"][0]["details"]["events"] > 0

    got = client.get(f"/v1/workspaces/{WS}/runs/{run['id']}").json()
    assert got["id"] == run["id"] and got["status"] == "done"
    assert client.get(f"/v1/workspaces/{WS}/runs").json()[0]["id"] == run["id"]
    assert client.get(f"/v1/workspaces/other/runs/{run['id']}").status_code == 404

    ov = client.get(f"/v1/workspaces/{WS}/overview").json()
    assert ov["workspace"]["id"] == WS and ov["role"] == "admin"
    assert [s["name"] for s in ov["sources"]] == ["acme"] and "enc" not in ov["sources"][0]["config"]
    assert ov["stats"]["graph"]["Asset"] >= 14 and ov["stats"]["graph"]["Field"] > 14
    assert "reviews" in ov["stats"] and ov["runs"][0]["id"] == run["id"] and ov["active_run"] is None
    assert ov["knowledge"] == {"packs": 0, "metrics": 0} and ov["members"] == []

    listed = {w["id"]: w for w in client.get("/v1/workspaces", headers={"X-API-Key": "kp-dev-admin"}).json()}
    assert WS in listed  # the API's own listing still answers until the lead swaps it for ours


def test_second_run_while_active_is_409(client, platform):
    fake = platform.ops.create_run(WS, "pipeline", "someone")
    platform.ops.update_run(fake["id"], status="running")
    try:
        r = client.post(f"/v1/workspaces/{WS}/runs")
        assert r.status_code == 409 and "running" in r.json()["detail"]
        assert client.get(f"/v1/workspaces/{WS}/overview").json()["active_run"]["id"] == fake["id"]
        assert client.delete(f"/v1/workspaces/{WS}/sources/acme").status_code == 409
        assert client.delete(f"/v1/workspaces/{WS}").status_code == 409
    finally:
        platform.ops.update_run(fake["id"], status="done", finished_at=None)


# -- packs -----------------------------------------------------------------------------------------
def test_install_pack(client, jobs, platform):
    assert client.post(f"/v1/workspaces/{WS}/packs", json={"name": "nope", "run": False}).status_code == 404
    r = client.post(f"/v1/workspaces/{WS}/packs", json={"name": "commerce", "run": False})
    assert r.status_code == 201, r.text
    assert r.json()["pack"]["name"] == "commerce" and r.json()["pack"]["metrics"] > 0 and r.json()["run"] is None
    assert platform.ops.workspace(WS)["packs"] == [r.json()["pack"]["ref"]]
    ov = client.get(f"/v1/workspaces/{WS}/overview").json()
    assert ov["knowledge"]["packs"] == 1 and ov["knowledge"]["metrics"] == r.json()["pack"]["metrics"]
    assert ov["stats"]["graph"]["Concept"] > 0

    # with run=true the pack is mapped in a pipeline run (an empty workspace, so it is quick)
    client.post("/v1/workspaces", json={"id": "packs-only", "name": "Packs"})
    r = client.post("/v1/workspaces/packs-only/packs", json={"name": "commerce"})
    assert r.status_code == 201 and r.json()["run"]["status"] in {"queued", "running"}
    assert jobs.wait(r.json()["run"]["id"], timeout=120)["status"] == "done"


# -- members and rights ----------------------------------------------------------------------------
def test_members_and_last_owner(client, bare_client, platform, as_user):
    alice = platform.ops.create_user("alice@example.com", "Alice", "x", "analyst")
    bob = platform.ops.create_user("bob@example.com", "Bob", "x", "analyst")
    as_user(UserPrincipal("alice", "analyst", frozenset({"team"}), user_id=alice["id"]))
    r = client.post("/v1/workspaces", json={"id": "team", "name": "Team"})
    assert r.status_code == 201 and r.json()["workspace"]["role"] == "owner"
    assert platform.ops.workspaces_of(alice["id"]) == {"team": "owner"}

    assert client.post("/v1/workspaces/team/members", json={"email": "nobody@example.com"}).status_code == 404
    r = client.post("/v1/workspaces/team/members", json={"email": "Bob@Example.com", "role": "member"})
    assert r.status_code == 201 and r.json()["member"]["id"] == bob["id"]
    members = {m["id"]: m["role"] for m in client.get("/v1/workspaces/team/members").json()}
    assert members == {alice["id"]: "owner", bob["id"]: "member"}

    # the last owner can neither leave nor be demoted
    assert client.delete(f"/v1/workspaces/team/members/{alice['id']}").status_code == 409
    assert client.post("/v1/workspaces/team/members",
                       json={"email": "alice@example.com", "role": "member"}).status_code == 409
    assert client.delete("/v1/workspaces/team/members/stranger").status_code == 404
    assert client.post("/v1/workspaces/team/members", json={"email": "bob@example.com", "role": "owner"}).status_code \
        == 201
    assert client.delete(f"/v1/workspaces/team/members/{alice['id']}").status_code == 200
    assert platform.ops.workspaces_of(alice["id"]) == {}
    # the next request builds alice's principal from her (now empty) memberships: she is out
    as_user(UserPrincipal("alice", "analyst", frozenset(), user_id=alice["id"]))
    assert client.get("/v1/workspaces/team/overview").status_code == 403
    assert bare_client.get("/v1/workspaces").json() == []


def test_member_reads_but_cannot_manage(client, bare_client, platform, as_user):
    bob = platform.ops.user_by_email("bob@example.com")
    carol = platform.ops.create_user("carol@example.com", "Carol", "x", "viewer")
    platform.ops.add_member("team", carol["id"], "member")
    as_user(UserPrincipal("carol", "viewer", frozenset({"team"}), user_id=carol["id"]))
    ov = client.get("/v1/workspaces/team/overview")
    assert ov.status_code == 200 and ov.json()["role"] == "member"
    assert client.get("/v1/workspaces/team/sources").status_code == 200
    assert client.get("/v1/workspaces/team/members").status_code == 200
    listed = {w["id"]: w["role"] for w in bare_client.get("/v1/workspaces").json()}
    assert listed == {"team": "member"}
    for method, path, body in [
        ("post", "/v1/workspaces/team/sources", {"name": "s", "connector": "sql", "config": {"url": ACME_URL}}),
        ("post", "/v1/workspaces/team/sources/test", {"connector": "sql", "config": {"url": ACME_URL}}),
        ("delete", "/v1/workspaces/team/sources/acme", None),
        ("post", "/v1/workspaces/team/runs", None),
        ("post", "/v1/workspaces/team/packs", {"name": "commerce"}),
        ("post", "/v1/workspaces/team/members", {"email": "alice@example.com"}),
        ("delete", f"/v1/workspaces/team/members/{bob['id']}", None),
        ("delete", "/v1/workspaces/team", None),
    ]:
        r = getattr(client, method)(path, json=body) if body is not None else getattr(client, method)(path)
        assert r.status_code == 403, (method, path, r.text)
    assert client.get(f"/v1/workspaces/{WS}/overview").status_code == 403  # not a member there
    assert client.post("/v1/workspaces", json={"id": "carols", "name": "Mine"}).status_code == 201
    assert platform.ops.workspaces_of(carol["id"])["carols"] == "owner"


# -- deletion --------------------------------------------------------------------------------------
def test_delete_source_removes_vertices(client, platform):
    before = len(platform.graph.vertices("Asset", WS))
    assert before >= 14
    assert client.delete(f"/v1/workspaces/{WS}/sources/nope").status_code == 404
    r = client.delete(f"/v1/workspaces/{WS}/sources/acme")
    assert r.status_code == 200 and r.json()["vertices"] > before
    assert platform.graph.vertices("Asset", WS) == [] and platform.ops.list_sources(WS) == []
    assert client.get(f"/v1/workspaces/{WS}/sources").json() == []
    assert len(platform.graph.vertices("Concept", WS)) > 0  # the pack stays


def test_delete_workspace(client, platform):
    assert len(platform.graph.vertices(None, WS)) > 0
    r = client.delete(f"/v1/workspaces/{WS}")
    assert r.status_code == 200 and r.json()["vertices"] > 0
    assert platform.graph.vertices(None, WS) == []
    assert platform.ops.workspace(WS) is None and platform.ops.list_runs(WS) == []
    assert client.get(f"/v1/workspaces/{WS}/overview").status_code == 404
    assert client.delete(f"/v1/workspaces/{WS}").status_code == 404
    actions = [a["action"] for a in platform.ops.audit_entries(WS)]
    assert "workspace.delete" in actions and "source.delete" in actions and "run.start" in actions


# -- the job runner itself -------------------------------------------------------------------------
def test_job_runner_progress_and_failure(platform):
    runner = JobRunner(platform, recover=False)
    platform.create_workspace("jobs-ws")

    def work(progress):
        progress("message", 0, {"text": "warming up"})
        progress("step-one", 1.23456, {"n": 1})
        return {"answer": 42}

    run = runner.start("jobs-ws", "knowledge", "me", work)
    assert run["status"] == "queued"
    done = runner.wait(run["id"], timeout=30)
    assert done["status"] == "done" and done["result"] == {"answer": 42}
    assert done["stages"] == [{"stage": "step-one", "seconds": 1.235, "details": {"n": 1}}]
    assert done["finished_at"] is not None and done["message"] == "done"

    failed = runner.wait(runner.start("jobs-ws", "knowledge", "me", lambda _: 1 / 0)["id"], timeout=30)
    assert failed["status"] == "failed" and "division" in failed["message"]
    assert platform.ops.active_run("jobs-ws") is None


def test_job_runner_busy_and_serialised(platform):
    runner = JobRunner(platform, recover=False)
    platform.create_workspace("jobs-a")
    platform.create_workspace("jobs-b")
    release = {"go": False}

    def slow(progress):
        while not release["go"]:
            time.sleep(0.01)
        return {}

    a = runner.start("jobs-a", "pipeline", "me", slow)
    with pytest.raises(JobBusy):
        runner.start("jobs-a", "pipeline", "me", slow)
    b = runner.start("jobs-b", "pipeline", "me", lambda _: {})  # another workspace queues behind the lock
    time.sleep(0.2)
    assert platform.ops.run(a["id"])["status"] == "running"
    assert platform.ops.run(b["id"])["status"] == "queued"
    release["go"] = True
    assert runner.wait(a["id"], timeout=30)["status"] == "done"
    assert runner.wait(b["id"], timeout=30)["status"] == "done"


def test_recover_marks_interrupted_runs_failed(platform):
    platform.create_workspace("jobs-r")
    dead = platform.ops.create_run("jobs-r", "pipeline", "ghost")
    platform.ops.update_run(dead["id"], status="running")
    runner = JobRunner(platform)  # a fresh process would do this on startup
    row = platform.ops.run(dead["id"])
    assert row["status"] == "failed" and row["message"] == INTERRUPTED and row["finished_at"] is not None
    assert runner.recover() == 0
