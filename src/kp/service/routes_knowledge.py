"""Knowledge routes: what a workspace knows (packs, entities, metrics, glossary), setting it up from the schema,
and editing it from the application. Thin layer over ``kp.semantic.drafter``: permissions, error mapping, audit.

Readers need ``context:read`` on the workspace. Writers need the admin or steward role, or an "owner" membership
of the workspace (``ops.workspaces_of(principal.user_id)``). Long steps (setup, drafting) run as background jobs
through the ``start_job`` callable the application provides.

No ``from __future__ import annotations`` here: FastAPI must see the real ``Annotated[Principal, Depends(...)]``
alias built inside ``build_router``, not its name as a string."""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from kp.governance.rbac import Principal
from kp.platform import Platform
from kp.semantic import drafter
from kp.service.context import ContextService

WRITER_ROLES = {"admin", "steward"}
StartJob = Callable[[str, str, str, Callable[[drafter.Progress], dict[str, Any]]], dict[str, Any]]


class MetricBody(BaseModel):
    metric: dict[str, Any]


class TermBody(BaseModel):
    term: str = Field(..., min_length=1, max_length=200)
    definition: str = Field("", max_length=2000)
    concept: str = Field(..., min_length=1, max_length=200)


class ConceptPatch(BaseModel):
    name: str | None = Field(None, max_length=200)
    description: str | None = Field(None, max_length=2000)
    synonyms: list[str] | None = None


def can_write(p: Platform, pr: Principal, ws: str) -> bool:
    """Admins and stewards may edit any workspace they can read; an owner membership grants it to anyone else."""
    if not pr.can("context:read", ws):
        return False
    if getattr(pr, "role", "") in WRITER_ROLES:
        return True
    user_id = getattr(pr, "user_id", None) or ""
    return bool(user_id) and p.ops.workspaces_of(user_id).get(ws) == "owner"


def build_router(p: Platform, ctx: ContextService, principal_dep: Callable[..., Principal],
                 start_job: StartJob) -> APIRouter:
    router = APIRouter(tags=["knowledge"])
    P = Annotated[Principal, Depends(principal_dep)]

    def reader(pr: Principal, ws: str) -> None:
        if not pr.can("context:read", ws):
            raise HTTPException(403, f"{pr.id} ({pr.role}) lacks context:read on {ws}")

    def writer(pr: Principal, ws: str) -> None:
        reader(pr, ws)
        if not can_write(p, pr, ws):
            raise HTTPException(403, f"{pr.id} ({pr.role}) may not edit the knowledge of {ws}: needs the admin or "
                                     "steward role, or to own the workspace")

    def workspace(ws: str) -> None:
        if p.ops.workspace(ws) is None:
            raise HTTPException(404, f"workspace {ws!r} not found")

    def audit(pr: Principal, action: str, ws: str, resource: str | None = None, **details: Any) -> None:
        p.ops.audit(pr.id, action, workspace_id=ws, resource=resource, details=details or None)

    # -- reading ---------------------------------------------------------------------------------------
    @router.get("/v1/workspaces/{ws}/knowledge")
    def knowledge(ws: str, pr: P) -> dict[str, Any]:
        """Packs, concepts, entities with their mapped columns, metrics with where they resolve, glossary."""
        reader(pr, ws)
        workspace(ws)
        out = drafter.knowledge_overview(p, ws)
        audit(pr, "knowledge.read", ws, packs=len(out["packs"]), metrics=len(out["metrics"]))
        return out

    # -- jobs ------------------------------------------------------------------------------------------
    @router.post("/v1/workspaces/{ws}/knowledge/setup", status_code=202)
    def setup(ws: str, pr: P) -> dict[str, Any]:
        """Draft a pack from the schema (when there is none), install and map it, draft metrics, index."""
        writer(pr, ws)
        workspace(ws)
        run = start_job(ws, "knowledge", pr.id, lambda progress: drafter.setup_knowledge(p, ws, pr.id, progress))
        audit(pr, "knowledge.setup.started", ws, run=run.get("id") if isinstance(run, dict) else None)
        return {"run": run}

    @router.post("/v1/workspaces/{ws}/knowledge/draft-metrics", status_code=202)
    def draft_metrics(ws: str, pr: P) -> dict[str, Any]:
        """Draft metrics for the installed packs (existing metrics are kept) and re-index."""
        writer(pr, ws)
        workspace(ws)
        if not p.packs_for(ws):
            raise HTTPException(409, f"workspace {ws!r} has no pack: run setup first")
        run = start_job(ws, "knowledge", pr.id, lambda progress: drafter.redraft_metrics(p, ws, pr.id, progress))
        audit(pr, "knowledge.draft_metrics.started", ws, run=run.get("id") if isinstance(run, dict) else None)
        return {"run": run}

    # -- metrics ---------------------------------------------------------------------------------------
    @router.post("/v1/workspaces/{ws}/metrics/validate")
    def validate(ws: str, body: MetricBody, pr: P) -> dict[str, Any]:
        reader(pr, ws)
        workspace(ws)
        return drafter.validate_metric(p, ws, body.metric)

    def _save(pr: Principal, ws: str, metric: dict[str, Any], action: str) -> dict[str, Any]:
        try:
            m = drafter.save_metric(p, ws, metric)
        except drafter.InvalidMetric as exc:
            raise HTTPException(422, {"errors": exc.errors, "resolutions": exc.resolutions}) from exc
        audit(pr, action, ws, resource=m.concept_id, expression=m.expression)
        res = ctx.metric(pr, ws, m.id)
        return {**m.model_dump(), "concept_id": m.concept_id, "resolution": res}

    @router.post("/v1/workspaces/{ws}/metrics", status_code=201)
    def create_metric(ws: str, body: MetricBody, pr: P) -> dict[str, Any]:
        """Add a metric to the pack that owns its first referenced entity. 422 with the errors when invalid,
        409 when the id is taken (use PUT to change it)."""
        writer(pr, ws)
        workspace(ws)
        mid = drafter.slug(body.metric.get("id") or body.metric.get("name") or "")
        if mid and any(m.id == mid for pk in p.packs_for(ws) for m in pk.metrics):
            raise HTTPException(409, f"metric {mid!r} already exists; PUT /metrics/{mid} changes it")
        return _save(pr, ws, body.metric, "knowledge.metric.created")

    @router.put("/v1/workspaces/{ws}/metrics/{metric_id}")
    def update_metric(ws: str, metric_id: str, body: MetricBody, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        workspace(ws)
        mid = metric_id.removeprefix("Metric.")
        if not any(m.id == mid for pk in p.packs_for(ws) for m in pk.metrics):
            raise HTTPException(404, f"metric {mid!r} not found")
        return _save(pr, ws, {**body.metric, "id": mid}, "knowledge.metric.updated")

    @router.delete("/v1/workspaces/{ws}/metrics/{metric_id}")
    def delete_metric(ws: str, metric_id: str, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        workspace(ws)
        try:
            out = drafter.delete_metric(p, ws, metric_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0] if exc.args else exc)) from exc
        audit(pr, "knowledge.metric.deleted", ws, resource=f"Metric.{out['deleted']}", pack=out["pack"])
        return out

    # -- glossary and ontology -------------------------------------------------------------------------
    @router.post("/v1/workspaces/{ws}/glossary", status_code=201)
    def add_term(ws: str, body: TermBody, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        workspace(ws)
        try:
            t = drafter.save_term(p, ws, body.term, body.definition, body.concept)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0] if exc.args else exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        audit(pr, "knowledge.term.saved", ws, resource=t.concept, term=t.term)
        return t.model_dump()

    @router.patch("/v1/workspaces/{ws}/entities/{entity_id}")
    def patch_entity(ws: str, entity_id: str, body: ConceptPatch, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        workspace(ws)
        try:
            out = drafter.update_entity(p, ws, entity_id, body.name, body.description, body.synonyms)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0] if exc.args else exc)) from exc
        audit(pr, "knowledge.entity.updated", ws, resource=entity_id, fields=list(body.model_dump(exclude_none=True)))
        return out

    @router.patch("/v1/workspaces/{ws}/attributes/{attr_id}")
    def patch_attribute(ws: str, attr_id: str, body: ConceptPatch, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        workspace(ws)
        try:
            out = drafter.update_attribute(p, ws, attr_id, body.name, body.description, body.synonyms)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0] if exc.args else exc)) from exc
        audit(pr, "knowledge.attribute.updated", ws, resource=attr_id,
              fields=list(body.model_dump(exclude_none=True)))
        return out

    return router
