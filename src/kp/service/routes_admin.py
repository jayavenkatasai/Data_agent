"""Workspace management: the routes the application uses to create workspaces, connect sources, install
packs, run the pipeline and manage members. Mounted on the API with ``app.include_router(build_router(...))``.

Rights: reading needs ``context:read`` on the workspace; changing anything needs *manage* rights, which admins
have everywhere and owners have in their own workspaces. Configs are masked before they leave the server.

No ``from __future__ import annotations`` here: FastAPI must see the real ``Annotated[Principal, Depends(...)]``
type of the ``pr`` parameters, which is built inside ``build_router``."""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from kp.common.events import vertex_delete
from kp.common.secrets import mask_config
from kp.connectors.base import available_connectors
from kp.governance.rbac import Principal
from kp.platform import Platform
from kp.service.jobs import JobBusy, JobRunner

WORKSPACE_ID = r"^[a-z0-9][a-z0-9-]{1,40}$"
SOURCE_NAME = r"^[a-z0-9][a-z0-9_-]{0,40}$"
_SQLA_FOOTNOTE = re.compile(r"\s*\(Background on this error at: https?://\S+\)\s*$")

# What a connector needs, as a form: the keys each built-in connector reads from its config.
CONNECTORS: list[dict[str, Any]] = [
    {"type": "sql", "label": "SQL database",
     "description": "Any database SQLAlchemy can reach: SQLite, PostgreSQL, MySQL, Snowflake, BigQuery and "
                    "SQL Server (mssql) through their SQLAlchemy drivers. Reads tables, views, columns, primary "
                    "and foreign keys and view SQL; samples rows for profiling.",
     "fields": [
         {"name": "url", "label": "Connection URL", "required": True, "kind": "url",
          "placeholder": "postgresql+psycopg://user:password@host:5432/db",
          "help": "SQLAlchemy URL. Supported dialects: sqlite, postgresql, mysql, snowflake, bigquery, mssql "
                  "(the matching driver must be installed, e.g. sqlite:///C:/data/app.db, "
                  "mysql+pymysql://..., snowflake://..., bigquery://project, mssql+pyodbc://...). The password "
                  "in the URL is stored encrypted and masked everywhere it is shown."},
         {"name": "schemas", "label": "Schemas", "required": False, "kind": "list",
          "placeholder": "public, sales",
          "help": "Schemas to read; leave empty for the connection's default schema."},
         {"name": "query_log", "label": "Query log", "required": False, "kind": "path",
          "placeholder": "/var/log/warehouse/queries/*.sql",
          "help": "A file or glob of SQL statements people ran. The platform learns which tables are used "
                  "together and which joins are real from them."},
         {"name": "query_history_sql", "label": "Query history SQL", "required": False, "kind": "sql",
          "placeholder": "SELECT query_text FROM snowflake.account_usage.query_history LIMIT 5000",
          "help": "A query against the warehouse's own history (first column = SQL text), used like a query "
                  "log."},
     ]},
    {"type": "csv", "label": "CSV files",
     "description": "A folder of CSV files; every file becomes a table. Keys and relationships are inferred by "
                    "the profiler, and files are queried through an in-memory SQLite database.",
     "fields": [
         {"name": "path", "label": "Folder", "required": True, "kind": "path",
          "placeholder": "C:/data/exports", "help": "Folder on the server that holds the CSV files."},
         {"name": "glob", "label": "File pattern", "required": False, "kind": "text", "placeholder": "*.csv",
          "help": "Which files to read (default *.csv)."},
         {"name": "encoding", "label": "Encoding", "required": False, "kind": "text", "placeholder": "utf-8",
          "help": "Text encoding of the files (default utf-8)."},
     ]},
    {"type": "documents", "label": "Documents",
     "description": "Markdown, text and PDF files (PDF needs the pypdf extra). Each document becomes an asset "
                    "and each section a field carrying its text, so policies and handbooks are searchable and "
                    "mappable like tables.",
     "fields": [
         {"name": "path", "label": "Folder", "required": True, "kind": "path",
          "placeholder": "C:/data/policies", "help": "Folder on the server that holds the documents."},
         {"name": "globs", "label": "File patterns", "required": False, "kind": "list",
          "placeholder": "*.md, *.txt, *.pdf", "help": "Which files to read (default *.md, *.txt, *.pdf)."},
         {"name": "chunk_chars", "label": "Chunk size", "required": False, "kind": "text", "placeholder": "900",
          "help": "Maximum characters per section chunk (default 900)."},
     ]},
    {"type": "dbt", "label": "dbt project",
     "description": "A compiled dbt manifest.json: models, seeds, snapshots and sources become assets with their "
                    "human-written docs, tests become keys and relationships, and model SQL feeds lineage. "
                    "With a warehouse URL the models are also profiled and queryable.",
     "fields": [
         {"name": "manifest", "label": "manifest.json", "required": True, "kind": "path",
          "placeholder": "C:/projects/analytics/target/manifest.json",
          "help": "Path to the manifest dbt compiled (target/manifest.json)."},
         {"name": "url", "label": "Warehouse URL", "required": False, "kind": "url",
          "placeholder": "snowflake://user:password@account/db/schema",
          "help": "Optional SQLAlchemy URL of the warehouse dbt writes to; enables sampling, profiling and SQL. "
                  "Stored encrypted."},
         {"name": "dialect", "label": "SQL dialect", "required": False, "kind": "text", "placeholder": "snowflake",
          "help": "SQL dialect for parsing model SQL when no warehouse URL is given (default: from the "
                  "manifest's adapter)."},
     ]},
]
_LIST_FIELDS = {(c["type"], f["name"]) for c in CONNECTORS for f in c["fields"] if f["kind"] == "list"}
_INT_FIELDS = {("documents", "chunk_chars")}


class WorkspaceIn(BaseModel):
    id: str = Field(..., pattern=WORKSPACE_ID, description="lowercase letters, digits and dashes")
    name: str = Field(..., min_length=1, max_length=200)


class SourceIn(BaseModel):
    name: str = Field(..., pattern=SOURCE_NAME)
    connector: str = Field(..., min_length=1, max_length=100)
    config: dict[str, Any] = Field(default_factory=dict)


class SourceTest(BaseModel):
    name: str | None = Field(None, pattern=SOURCE_NAME)
    connector: str = Field(..., min_length=1, max_length=100)
    config: dict[str, Any] = Field(default_factory=dict)


class PackIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    run: bool = Field(True, description="start a pipeline run after installing, so the pack gets mapped")


class MemberIn(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    role: Literal["owner", "member"] = "member"


def connector_catalogue() -> list[dict[str, Any]]:
    """The built-in connectors that are actually registered, with their form definitions."""
    import kp.connectors.builtin  # noqa: F401 - registers the built-in connectors

    installed = set(available_connectors())
    return [c for c in CONNECTORS if c["type"] in installed]


def normalise_config(connector: str, config: dict[str, Any]) -> dict[str, Any]:
    """What a form posts, as the connector reads it: blank optional fields dropped, comma-separated lists split,
    numbers parsed. Unknown keys pass through so advanced settings still work."""
    out: dict[str, Any] = {}
    for k, v in config.items():
        if isinstance(v, str):
            v = v.strip()
        if v in ("", None, []):
            continue
        if (connector, k) in _LIST_FIELDS and isinstance(v, str):
            v = [s.strip() for s in re.split(r"[,\n]", v) if s.strip()]
        elif (connector, k) in _INT_FIELDS and isinstance(v, str) and v.isdigit():
            v = int(v)
        out[k] = v
    return out


def driver_message(exc: BaseException) -> str:
    """The driver's message without SQLAlchemy's documentation footnote."""
    text = _SQLA_FOOTNOTE.sub("", str(exc)).strip()
    return text or exc.__class__.__name__


def remove_source(p: Platform, ws: str, name: str, by: str) -> int:
    """Forget a source: its vertices and edges leave the graph, its row leaves the ops database. Returns the
    number of vertices deleted."""
    return p.remove_source(ws, name)


def build_router(p: Platform, jobs: JobRunner, principal_dep: Callable[..., Principal]) -> APIRouter:
    router = APIRouter(tags=["workspaces"])
    P = Annotated[Principal, Depends(principal_dep)]
    ops = p.ops

    # -- rights ----------------------------------------------------------------------------------
    def user_id(pr: Principal) -> str | None:
        return getattr(pr, "user_id", None)

    def memberships(pr: Principal) -> dict[str, str]:
        uid = user_id(pr)
        return ops.workspaces_of(uid) if uid else {}

    def role_in(pr: Principal, ws: str) -> str:
        if pr.role == "admin":
            return "admin"
        return memberships(pr).get(ws) or "member"

    def can_read(pr: Principal, ws: str) -> bool:
        return pr.can("context:read", ws) or ws in memberships(pr)

    def can_manage(pr: Principal, ws: str) -> bool:
        return pr.role == "admin" or memberships(pr).get(ws) == "owner"

    def require_read(pr: Principal, ws: str) -> dict[str, Any]:
        if not can_read(pr, ws):
            raise HTTPException(403, f"{pr.id} may not read workspace {ws!r}")
        return get_workspace(ws)

    def require_manage(pr: Principal, ws: str) -> dict[str, Any]:
        if not can_manage(pr, ws):
            raise HTTPException(403, f"{pr.id} may not manage workspace {ws!r} (owner or admin needed)")
        return get_workspace(ws)

    def get_workspace(ws: str) -> dict[str, Any]:
        w = ops.workspace(ws)
        if w is None:
            raise HTTPException(404, f"workspace {ws!r} not found")
        return w

    def no_active_run(ws: str) -> None:
        active = ops.active_run(ws)
        if active is not None:
            raise HTTPException(409, f"a {active['kind']} run is {active['status']} in workspace {ws!r}; "
                                     f"wait for it to finish")

    def actor(pr: Principal) -> str:
        return user_id(pr) or pr.id

    # -- shaping ---------------------------------------------------------------------------------
    def run_brief(r: dict[str, Any] | None) -> dict[str, Any] | None:
        if r is None:
            return None
        return {"id": r["id"], "status": r["status"], "kind": r["kind"], "started_at": r["started_at"],
                "finished_at": r["finished_at"]}

    def masked_sources(ws: str) -> list[dict[str, Any]]:
        return [{**s, "config": mask_config(s["config"])} for s in p.sources(ws)]

    def summary(w: dict[str, Any], role: str) -> dict[str, Any]:
        runs = ops.list_runs(w["id"], limit=1)
        return {"id": w["id"], "name": w["name"], "packs": w["packs"], "created_at": w["created_at"], "role": role,
                "sources": len(ops.list_sources(w["id"])), "last_run": run_brief(runs[0] if runs else None),
                "pending_reviews": ops.review_counts(w["id"]).get("pending", 0)}

    def pack_brief(pack: Any) -> dict[str, Any]:
        return {"name": pack.name, "version": pack.version, "ref": pack.ref, "description": pack.description,
                "entities": len(pack.entities), "metrics": len(pack.metrics), "glossary": len(pack.glossary),
                "rules": len(pack.rules)}

    def check_config(connector: str, config: dict[str, Any]) -> dict[str, Any]:
        spec = next((c for c in connector_catalogue() if c["type"] == connector), None)
        if spec is None and connector not in available_connectors():
            raise HTTPException(422, f"unknown connector {connector!r}; available: {available_connectors()}")
        config = normalise_config(connector, config)
        missing = [f["name"] for f in (spec or {}).get("fields", []) if f["required"] and not config.get(f["name"])]
        if missing:
            raise HTTPException(422, f"missing required field: {', '.join(missing)}")
        return config

    # -- catalogues ------------------------------------------------------------------------------
    @router.get("/v1/connectors")
    def connectors(pr: P) -> list[dict[str, Any]]:
        """The source types a workspace can connect, with the form each one needs."""
        return connector_catalogue()

    @router.get("/v1/packs")
    def packs(pr: P) -> list[dict[str, Any]]:
        """Every domain pack a workspace could install."""
        return p.available_packs()

    # -- workspaces ------------------------------------------------------------------------------
    @router.get("/v1/workspaces")
    def list_workspaces(pr: P) -> list[dict[str, Any]]:
        """The workspaces this principal may use: all for admins, otherwise the ones they belong to."""
        mine = memberships(pr)
        out = []
        for w in ops.list_workspaces():
            if pr.role == "admin" or "*" in pr.workspaces or w["id"] in mine or pr.can("context:read", w["id"]):
                out.append(summary(w, role_in(pr, w["id"])))
        return out

    @router.post("/v1/workspaces", status_code=201)
    def create_workspace(body: WorkspaceIn, pr: P) -> dict[str, Any]:
        """Any signed-in user may create a workspace; they become its owner."""
        if ops.workspace(body.id) is not None:
            raise HTTPException(409, f"workspace {body.id!r} already exists")
        p.create_workspace(body.id, body.name.strip())
        uid = user_id(pr)
        if uid:
            ops.add_member(body.id, uid, "owner", by=uid)
        ops.audit(pr.id, "workspace.create", workspace_id=body.id, details={"name": body.name})
        return {"workspace": summary(get_workspace(body.id), role_in(pr, body.id))}

    @router.get("/v1/workspaces/{ws}/overview")
    def overview(ws: str, pr: P) -> dict[str, Any]:
        """Everything the workspace page shows: sources, packs, graph counts, members, recent runs."""
        w = require_read(pr, ws)
        stats = p.stats(ws)
        metrics = sum(1 for v in p.graph.vertices("Concept", ws) if v.get("concept_kind") == "metric")
        return {"workspace": w, "role": role_in(pr, ws), "sources": masked_sources(ws), "packs": w["packs"],
                "stats": {"graph": stats["graph"], "reviews": stats["reviews"]}, "members": ops.members_of(ws),
                "runs": ops.list_runs(ws, limit=10), "active_run": ops.active_run(ws),
                "knowledge": {"packs": len(w["packs"]), "metrics": metrics}}

    @router.delete("/v1/workspaces/{ws}")
    def delete_workspace(ws: str, pr: P) -> dict[str, Any]:
        """Forget a workspace: its sources, graph vertices, memberships, runs and reviews."""
        require_manage(pr, ws)
        no_active_run(ws)
        removed = 0
        for src in ops.list_sources(ws):
            removed += remove_source(p, ws, src["name"], pr.id)
        leftover = [v.urn for v in p.graph.vertices(None, ws)]  # pack concepts, glossary terms
        if leftover:
            p.publish([vertex_delete(ws, f"admin:{pr.id}", urn) for urn in leftover])
            p.drain()
            p.graph.save()
        ops.delete_workspace(ws)
        ops.audit(pr.id, "workspace.delete", workspace_id=ws, details={"vertices": removed + len(leftover)})
        return {"deleted": ws, "vertices": removed + len(leftover)}

    # -- sources ---------------------------------------------------------------------------------
    @router.get("/v1/workspaces/{ws}/sources")
    def sources(ws: str, pr: P) -> list[dict[str, Any]]:
        require_read(pr, ws)
        return masked_sources(ws)

    @router.post("/v1/workspaces/{ws}/sources", status_code=201)
    def add_source(ws: str, body: SourceIn, pr: P) -> dict[str, Any]:
        """Connect a source: the connection is tested first; the config is stored encrypted."""
        require_manage(pr, ws)
        if any(s["name"] == body.name for s in ops.list_sources(ws)):
            raise HTTPException(409, f"source {body.name!r} already exists in workspace {ws!r}")
        config = check_config(body.connector, body.config)
        try:
            p.add_source(ws, body.name, body.connector, config)
        except Exception as exc:  # noqa: BLE001 - the driver's message is the answer
            msg = driver_message(exc)
            ops.audit(pr.id, "source.add", workspace_id=ws, resource=body.name, outcome="error",
                      details={"connector": body.connector, "error": msg})
            raise HTTPException(422, msg) from exc
        ops.audit(pr.id, "source.add", workspace_id=ws, resource=body.name,
                  details={"connector": body.connector, "config": mask_config(config)})
        row = next(s for s in masked_sources(ws) if s["name"] == body.name)
        return {"source": row}

    @router.post("/v1/workspaces/{ws}/sources/test")
    def test_source(ws: str, body: SourceTest, pr: P) -> dict[str, Any]:
        """Try the connection once without storing anything."""
        if not can_manage(pr, ws):
            raise HTTPException(403, f"{pr.id} may not manage workspace {ws!r} (owner or admin needed)")
        config = check_config(body.connector, body.config)
        try:
            p.test_source(ws, body.name or "test", body.connector, config)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, driver_message(exc)) from exc
        return {"ok": True}

    @router.delete("/v1/workspaces/{ws}/sources/{name}")
    def delete_source(ws: str, name: str, pr: P) -> dict[str, Any]:
        """Forget a source and everything discovered from it."""
        require_manage(pr, ws)
        if not any(s["name"] == name for s in ops.list_sources(ws)):
            raise HTTPException(404, f"source {name!r} not found in workspace {ws!r}")
        no_active_run(ws)
        n = remove_source(p, ws, name, pr.id)
        ops.audit(pr.id, "source.delete", workspace_id=ws, resource=name, details={"vertices": n})
        return {"deleted": name, "vertices": n}

    # -- runs ------------------------------------------------------------------------------------
    @router.post("/v1/workspaces/{ws}/runs", status_code=202)
    def start_run(ws: str, pr: P) -> dict[str, Any]:
        """Run the pipeline over every source in the background; poll the run for progress."""
        require_manage(pr, ws)
        try:
            run = jobs.run_pipeline(ws, pr.id)
        except JobBusy as exc:
            raise HTTPException(409, str(exc)) from exc
        ops.audit(pr.id, "run.start", workspace_id=ws, resource=run["id"], details={"kind": "pipeline"})
        return {"run": run}

    @router.get("/v1/workspaces/{ws}/runs")
    def list_runs(ws: str, pr: P, limit: Annotated[int, Query(ge=1, le=200)] = 20) -> list[dict[str, Any]]:
        require_read(pr, ws)
        return ops.list_runs(ws, limit=limit)

    @router.get("/v1/workspaces/{ws}/runs/{run_id}")
    def get_run(ws: str, run_id: str, pr: P) -> dict[str, Any]:
        require_read(pr, ws)
        r = ops.run(run_id)
        if r is None or r["workspace_id"] != ws:
            raise HTTPException(404, f"run {run_id!r} not found in workspace {ws!r}")
        return r

    # -- packs -----------------------------------------------------------------------------------
    @router.post("/v1/workspaces/{ws}/packs", status_code=201)
    def install_pack(ws: str, body: PackIn, pr: P) -> dict[str, Any]:
        """Install (or refresh) a domain pack and, by default, map it in a pipeline run."""
        require_manage(pr, ws)
        no_active_run(ws)
        try:
            pack = p.install_pack(ws, body.name)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:  # a pack that doesn't validate
            raise HTTPException(422, str(exc)) from exc
        p.graph.save()
        ops.audit(pr.id, "pack.install", workspace_id=ws, resource=pack.ref, details={"run": body.run})
        run = None
        if body.run:
            try:
                run = jobs.run_pipeline(ws, pr.id)
            except JobBusy as exc:
                raise HTTPException(409, str(exc)) from exc
        return {"pack": pack_brief(pack), "run": run}

    # -- members ---------------------------------------------------------------------------------
    @router.get("/v1/workspaces/{ws}/members")
    def members(ws: str, pr: P) -> list[dict[str, Any]]:
        require_read(pr, ws)
        return ops.members_of(ws)

    @router.post("/v1/workspaces/{ws}/members", status_code=201)
    def add_member(ws: str, body: MemberIn, pr: P) -> dict[str, Any]:
        """Add a user by email (or change their role)."""
        require_manage(pr, ws)
        user = ops.user_by_email(body.email)
        if user is None:
            raise HTTPException(404, f"no user with email {body.email.strip().lower()!r}")
        if body.role != "owner" and user["id"] in owners(ws) and len(owners(ws)) == 1:
            raise HTTPException(409, "a workspace keeps at least one owner")
        ops.add_member(ws, user["id"], body.role, by=actor(pr))
        ops.audit(pr.id, "member.add", workspace_id=ws, resource=user["id"],
                  details={"email": user["email"], "role": body.role})
        return {"member": {"id": user["id"], "email": user["email"], "name": user["name"], "role": body.role,
                           "added_at": datetime.now(UTC)}}

    @router.delete("/v1/workspaces/{ws}/members/{member_id}")
    def remove_member(ws: str, member_id: str, pr: P) -> dict[str, Any]:
        require_manage(pr, ws)
        current = {m["id"]: m for m in ops.members_of(ws)}
        if member_id not in current:
            raise HTTPException(404, f"user {member_id!r} is not a member of workspace {ws!r}")
        if current[member_id]["role"] == "owner" and len(owners(ws)) == 1:
            raise HTTPException(409, "a workspace keeps at least one owner")
        ops.remove_member(ws, member_id)
        ops.audit(pr.id, "member.remove", workspace_id=ws, resource=member_id)
        return {"removed": member_id}

    def owners(ws: str) -> set[str]:
        return {m["id"] for m in ops.members_of(ws) if m["role"] == "owner"}

    return router
