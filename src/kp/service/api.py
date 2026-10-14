"""REST API. Thin layer: authentication, request IDs, error mapping. Logic lives in ContextService."""


import json
import logging
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kp.agent.text_to_sql import TextToSQLAgent
from kp.auth.http import Authenticator
from kp.auth.http import build_router as auth_router
from kp.auth.service import AuthService
from kp.common.observability import get_logger, log
from kp.governance.rbac import ApiKeyAuth, PermissionDenied, Principal, require
from kp.governance.sql_guard import UnsafeSQL
from kp.platform import Platform
from kp.service.context import ContextService, NotFound
from kp.service.jobs import JobRunner
from kp.service.routes_admin import build_router as admin_router
from kp.service.routes_catalog import build_router as catalog_router
from kp.service.routes_knowledge import build_router as knowledge_router

logger = get_logger("kp.api")
STATIC = Path(__file__).parent / "static"


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    final_urn: str | None = Field(None, description="Approve a different candidate than the one proposed")
    note: str | None = Field(None, max_length=2000)


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class SQLRequest(BaseModel):
    source: str
    sql: str = Field(..., max_length=20000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    source: str | None = Field(None, description="Pin the answer to one source, e.g. after a clarifying question")
    mode: Literal["auto", "fast", "deep"] = Field("auto", description="deep = always plan a multi-step analysis "
                                                  "with the model; fast = never; auto = when the question reads "
                                                  "like an analysis")


class Feedback(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    correct: bool
    sql: str | None = Field(None, max_length=20000)
    source: str | None = None
    note: str | None = Field(None, max_length=2000)


def create_app(platform: Platform | None = None) -> FastAPI:
    p = platform or Platform()
    ctx = ContextService(p)
    auth = ApiKeyAuth(p.settings.api_keys_file)
    accounts = AuthService(p.ops, p.settings)
    authenticator = Authenticator(auth, accounts)  # X-API-Key (file, dev or account keys) or the session cookie
    jobs = JobRunner(p)
    jobs.recover()
    app = FastAPI(title="Knowledge Platform API", version="0.1.0",
                  description="Governed context about your data, for people and AI agents.")

    P = Annotated[Principal, Depends(authenticator)]

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        response.headers["x-request-id"] = rid
        # pages and their scripts change with every release: browsers must revalidate instead of guessing
        if request.url.path.startswith("/static/") or response.headers.get("content-type", "").startswith("text/html"):
            response.headers["cache-control"] = "no-cache"
        log(logger, logging.INFO, "request", rid=rid, method=request.method, path=request.url.path,
            status=response.status_code, ms=ms)
        return response

    @app.exception_handler(PermissionDenied)
    async def _denied(_: Request, exc: PermissionDenied) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=403)

    @app.exception_handler(NotFound)
    async def _nf(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"detail": f"not found: {exc}"}, status_code=404)

    @app.exception_handler(UnsafeSQL)
    async def _unsafe(_: Request, exc: UnsafeSQL) -> JSONResponse:
        return JSONResponse({"detail": f"query rejected: {exc}"}, status_code=422)

    # -- health ----------------------------------------------------------------------------------
    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    def readyz() -> dict[str, Any]:
        p.ops.list_workspaces()
        gw = p.gateway()
        out = {"status": "ready", "llm": gw.model_name, "llm_provider": gw.provider_name, "embedder": p.embedder.name}
        if gw.provider is not None:  # the last recorded provider failure, so a bad key is visible without a call
            last = p.ops.last_llm_error()
            if last:
                out["llm_last_error"] = last
        return out

    # -- the application layers: accounts, workspace management, knowledge --------------------------
    app.include_router(auth_router(accounts, authenticator, p.settings))
    app.include_router(admin_router(p, jobs, authenticator))
    app.include_router(knowledge_router(p, ctx, authenticator, jobs.start))
    app.include_router(catalog_router(p, ctx, authenticator, jobs.start))

    # -- workspaces ------------------------------------------------------------------------------
    @app.get("/v1/workspaces/{ws}/stats", tags=["workspaces"])
    def stats(ws: str, pr: P) -> dict[str, Any]:
        require(pr, "context:read", ws)
        return p.stats(ws)

    # -- context ---------------------------------------------------------------------------------
    @app.get("/v1/workspaces/{ws}/search", tags=["context"])
    def search(ws: str, pr: P, q: Annotated[str, Query(min_length=1, max_length=500)],
               k: Annotated[int, Query(ge=1, le=50)] = 10, kinds: str | None = None) -> list[dict[str, Any]]:
        return ctx.search(pr, ws, q, k, set(kinds.split(",")) if kinds else None)

    @app.get("/v1/workspaces/{ws}/assets/{urn:path}", tags=["context"])
    def asset(ws: str, urn: str, pr: P) -> dict[str, Any]:
        return ctx.asset(pr, ws, urn)

    @app.get("/v1/workspaces/{ws}/lineage/{urn:path}", tags=["context"])
    def lineage(ws: str, urn: str, pr: P,
                direction: Literal["upstream", "downstream"] = "upstream") -> list[dict[str, Any]]:
        return ctx.lineage(pr, ws, urn, direction)

    @app.get("/v1/workspaces/{ws}/join-path", tags=["context"])
    def join_path(ws: str, pr: P, from_urn: str, to_urn: str) -> dict[str, Any]:
        return ctx.join_path(pr, ws, from_urn, to_urn)

    @app.get("/v1/workspaces/{ws}/concepts/{concept_id}", tags=["context"])
    def concept(ws: str, concept_id: str, pr: P) -> dict[str, Any]:
        return ctx.concept(pr, ws, concept_id)

    @app.get("/v1/workspaces/{ws}/impact/{urn:path}", tags=["context"])
    def impact(ws: str, urn: str, pr: P) -> dict[str, Any]:
        """What would break if this table or column were renamed, retyped or dropped."""
        return ctx.impact(pr, ws, urn)

    @app.get("/v1/workspaces/{ws}/changes", tags=["context"])
    def changes(ws: str, pr: P, breaking: bool | None = None, source: str | None = None,
                limit: Annotated[int, Query(ge=1, le=1000)] = 200) -> list[dict[str, Any]]:
        """Schema changes detected on re-ingest, newest first."""
        require(pr, "context:read", ws)
        return p.ops.list_changes(ws, breaking, source, limit)

    @app.post("/v1/workspaces/{ws}/changes/acknowledge", tags=["context"])
    def changes_ack(ws: str, pr: P, ids: list[int]) -> dict[str, int]:
        require(pr, "review:decide", ws)
        return {"acknowledged": p.ops.acknowledge_changes(ws, ids)}

    @app.get("/v1/workspaces/{ws}/graph", tags=["context"])
    def graph(ws: str, pr: P) -> dict[str, Any]:
        """The whole workspace graph for visualisation: vertices, edges and pending review proposals."""
        return ctx.graph(pr, ws)

    # -- semantic layer --------------------------------------------------------------------------
    @app.get("/v1/workspaces/{ws}/metrics", tags=["semantic layer"])
    def metrics(ws: str, pr: P, source: str | None = None) -> list[dict[str, Any]]:
        """Every metric, resolved to SQL for a source (or the best source for each)."""
        return ctx.metrics(pr, ws, source)

    @app.get("/v1/workspaces/{ws}/metrics/{metric_id}", tags=["semantic layer"])
    def metric(ws: str, metric_id: str, pr: P, source: str | None = None) -> dict[str, Any]:
        return ctx.metric(pr, ws, metric_id, source)

    @app.get("/v1/workspaces/{ws}/rules", tags=["semantic layer"])
    def rules(ws: str, pr: P, concepts: str | None = None,
              q: Annotated[str | None, Query(max_length=500)] = None) -> list[dict[str, Any]]:
        """Safety rules for the given concept ids (comma-separated) or for what a query matches; all when empty."""
        return ctx.rules(pr, ws, concepts.split(",") if concepts else None, q)

    @app.get("/v1/workspaces/{ws}/calibration", tags=["review"])
    def calibration(ws: str, pr: P) -> dict[str, Any]:
        """How precise proposals were at each confidence level, and the threshold the decisions support."""
        require(pr, "review:read", ws)
        return p.calibrate(ws).as_dict()

    @app.post("/v1/workspaces/{ws}/calibration/apply", tags=["review"])
    def calibration_apply(ws: str, pr: P) -> dict[str, Any]:
        require(pr, "review:decide", ws)
        return p.calibrate(ws, apply=True, by=pr.id).as_dict()

    @app.post("/v1/workspaces/{ws}/sql-context", tags=["agents"])
    def sql_context(ws: str, body: Question, pr: P) -> dict[str, Any]:
        return ctx.sql_context(pr, ws, body.question)

    @app.post("/v1/workspaces/{ws}/sql", tags=["agents"])
    def run_sql(ws: str, body: SQLRequest, pr: P) -> dict[str, Any]:
        return ctx.run_sql(pr, ws, body.source, body.sql)

    @app.post("/v1/workspaces/{ws}/ask", tags=["agents"])
    def ask(ws: str, body: Question, pr: P) -> dict[str, Any]:
        return TextToSQLAgent(ctx, p.gateway(ws)).ask(pr, ws, body.question)

    @app.post("/v1/workspaces/{ws}/chat", tags=["agents"])
    def chat(ws: str, body: ChatRequest, pr: P) -> dict[str, Any]:
        """Analyse a question: story, chart, data and explanation; or a clarifying question when ambiguous."""
        from kp.agent.analyst import Analyst

        return Analyst(ctx, p.gateway(ws)).analyze(pr, ws, body.question, body.source, mode=body.mode)

    @app.post("/v1/workspaces/{ws}/chat/stream", tags=["agents"])
    def chat_stream(ws: str, body: ChatRequest, pr: P) -> StreamingResponse:
        """The same analysis as a server-sent event stream: every retrieval and planning step as it happens
        (the graph nodes touched and why), then the answer. Each event is one `data: {json}` line."""
        from kp.agent.analyst import Analyst

        analyst = Analyst(ctx, p.gateway(ws))

        def events():  # type: ignore[no-untyped-def]
            for ev in analyst.stream(pr, ws, body.question, body.source, mode=body.mode):
                yield f"data: {json.dumps(ev, default=str)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/workspaces/{ws}/feedback", tags=["agents"])
    def feedback(ws: str, body: Feedback, pr: P) -> dict[str, Any]:
        """Mark an answer right or wrong. Confirmed answers can be exported as eval questions."""
        require(pr, "context:read", ws)
        fid = p.ops.add_feedback(ws, pr.id, body.question, body.source, body.sql, body.correct, body.note)
        p.ops.audit(pr.id, "feedback", workspace_id=ws, details={"id": fid, "correct": body.correct})
        return {"id": fid, "stored": True}

    @app.get("/v1/workspaces/{ws}/feedback", tags=["agents"])
    def feedback_list(ws: str, pr: P, correct: bool | None = None) -> list[dict[str, Any]]:
        require(pr, "review:read", ws)
        return p.ops.list_feedback(ws, correct)

    # -- human review ----------------------------------------------------------------------------
    @app.get("/v1/workspaces/{ws}/reviews", tags=["review"])
    def reviews(ws: str, pr: P, status: str = "pending", kind: str | None = None,
                limit: Annotated[int, Query(ge=1, le=500)] = 100, offset: int = 0) -> list[dict[str, Any]]:
        require(pr, "review:read", ws)
        items = p.ops.list_reviews(ws, status=status or None, kind=kind, limit=limit, offset=offset)
        for it in items:
            subj, cand = p.graph.get(it["subject_urn"]), p.graph.get(it["candidate_urn"] or "")
            asset_urn = it["subject_urn"].rsplit(".", 1)[0] if subj and subj.label == "Field" else None
            it["subject"] = {"name": subj.get("name") if subj else None, "label": subj.label if subj else None,
                             "business_name": subj.get("business_name") if subj else None,
                             "description": subj.get("description") if subj else None,
                             "asset": p.graph.get(asset_urn).get("name") if asset_urn and p.graph.get(asset_urn)
                             else None,
                             "samples": [] if not subj or subj.get("sensitivity") == "pii"
                             else (subj.get("profile") or {}).get("top_values", [])[:4]}
            it["candidate"] = {"name": cand.get("name") if cand else None,
                               "concept_id": cand.get("concept_id") if cand else None,
                               "description": cand.get("description") if cand else None}
        return items

    @app.post("/v1/workspaces/{ws}/reviews/{review_id}/decision", tags=["review"])
    def decide(ws: str, review_id: str, body: Decision, pr: P) -> dict[str, Any]:
        require(pr, "review:decide", ws)
        try:
            return p.decide_review(ws, review_id, body.decision, pr.id, body.final_urn, body.note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/v1/workspaces/{ws}/audit", tags=["review"])
    def audit(ws: str, pr: P, limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> list[dict[str, Any]]:
        require(pr, "review:read", ws)
        return p.ops.audit_entries(ws, limit)

    @app.get("/review", response_class=HTMLResponse, include_in_schema=False)
    def review_ui() -> str:
        return (STATIC / "review.html").read_text(encoding="utf-8")

    @app.get("/graph", response_class=HTMLResponse, include_in_schema=False)
    def graph_ui() -> str:
        return (STATIC / "graph.html").read_text(encoding="utf-8")

    @app.get("/chat", response_class=HTMLResponse, include_in_schema=False)
    def chat_ui() -> str:
        return (STATIC / "chat.html").read_text(encoding="utf-8")

    def page(name: str) -> str:
        return (STATIC / name).read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home_ui() -> str:
        return page("home.html")

    @app.get("/login", response_class=HTMLResponse, include_in_schema=False)
    def login_ui() -> str:
        return page("login.html")

    @app.get("/workspaces/{ws}", response_class=HTMLResponse, include_in_schema=False)
    def workspace_ui(ws: str) -> str:
        return page("workspace.html")

    @app.get("/workspaces/{ws}/knowledge", response_class=HTMLResponse, include_in_schema=False)
    def knowledge_ui(ws: str) -> str:
        return page("knowledge.html")

    @app.get("/settings", response_class=HTMLResponse, include_in_schema=False)
    def settings_ui() -> str:
        return page("settings.html")

    @app.get("/workspaces/{ws}/data", response_class=HTMLResponse, include_in_schema=False)
    def data_ui(ws: str) -> str:
        return page("catalog.html")

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    return app
