"""The data catalog: every table and column of a workspace with the business names and descriptions enrichment
wrote (or a person corrected), the profile, the meaning each column was mapped to, and a way to re-run enrichment.

A description a person saves is marked ``description_status = "human"`` and enrichment never overwrites it again;
releasing it (status "generated") lets the next enrichment rewrite it. Readers need ``context:read``; writers need
the admin or steward role or an owner membership, like the knowledge pages.

No ``from __future__ import annotations`` here: FastAPI must see the ``Annotated`` alias built in the closure."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from kp.common.events import vertex
from kp.enrichment.service import EnrichmentService
from kp.governance.rbac import Principal, require
from kp.graph import queries as q
from kp.platform import Platform, RunReport
from kp.service.context import ContextService, NotFound

PRODUCER = "catalog.editor"


class Description(BaseModel):
    business_name: str | None = Field(None, max_length=200)
    description: str | None = Field(None, max_length=4000)
    status: str | None = Field(None, pattern="^(human|generated)$",
                               description='"generated" releases a human edit so enrichment may rewrite it')


class EnrichRequest(BaseModel):
    urn: str | None = Field(None, description="One table to re-describe; omitted = the whole workspace")


def can_write(p: Platform, pr: Principal, ws: str) -> bool:
    if pr.role in {"admin", "steward"} and pr.can("context:read", ws):
        return True
    user_id = getattr(pr, "user_id", None)
    return bool(user_id) and p.ops.workspaces_of(user_id).get(ws) == "owner"


def build_router(p: Platform, ctx: ContextService, principal_dep: Callable[..., Principal],
                 start_job: Callable[..., dict[str, Any]]) -> APIRouter:
    router = APIRouter(tags=["catalog"])
    P = Annotated[Principal, Depends(principal_dep)]
    g = p.graph

    def writer(pr: Principal, ws: str) -> None:
        require(pr, "context:read", ws)
        if not can_write(p, pr, ws):
            raise HTTPException(403, "editing the catalog needs the steward or admin role, or ownership of the "
                                     "workspace")

    def field_view(pr: Principal, ws: str, f: Any) -> dict[str, Any]:
        out = ctx._field_view(pr, ws, f)
        out["description_status"] = f.get("description_status") or ("generated" if f.get("description") else None)
        out["provenance"] = f.get("description_provenance")
        out["references"] = [q.asset_of(g, e.dst) for e in g.out_edges(f.urn, "REFERENCES")]
        return out

    def table_view(pr: Principal, ws: str, a: Any, with_fields: bool = True) -> dict[str, Any]:
        fields = q.fields_of(g, a.urn)
        described = sum(1 for f in fields if f.get("description"))
        human = sum(1 for f in fields if f.get("description_status") == "human")
        view = {"urn": a.urn, "name": a.get("name"), "qualified_name": a.get("qualified_name"),
                "source": a.get("source"), "asset_type": a.get("asset_type"), "schema": a.get("schema"),
                "business_name": a.get("business_name"), "description": a.get("description"),
                "description_status": a.get("description_status") or ("generated" if a.get("description") else None),
                "provenance": a.get("description_provenance"), "row_count": a.get("row_count"),
                "last_record_at": a.get("last_record_at"), "quality_warnings": a.get("quality_warnings") or [],
                "query_count": a.get("query_count"), "mapping": ctx._mapping(q.accepted_mapping(g, a.urn)),
                "columns": len(fields), "described": described, "human_edits": human,
                "pii": sum(1 for f in fields if f.get("sensitivity") == "pii"),
                "mapped": sum(1 for f in fields if q.accepted_mapping(g, f.urn))}
        if with_fields:
            view["fields"] = [field_view(pr, ws, f) for f in fields]
        return view

    def asset_of(ws: str, urn: str, label: str) -> Any:
        try:
            v = ctx._vertex(ws, urn)
        except NotFound as e:
            raise HTTPException(404, f"not found: {e}") from e
        if v.label != label:
            raise HTTPException(404, f"{urn} is not a {label.lower()}")
        return v

    # -- read ------------------------------------------------------------------------------------
    @router.get("/v1/workspaces/{ws}/catalog")
    def catalog(ws: str, pr: P, source: str | None = None, fields: bool = False) -> dict[str, Any]:
        """Every table of the workspace (one source when ``source`` is given); ``fields=true`` includes columns."""
        require(pr, "context:read", ws)
        assets = [a for a in g.vertices("Asset", ws) if a.get("asset_type") != "document"
                  and (source is None or a.get("source") == source)]
        assets.sort(key=lambda a: (a.get("source") or "", a.get("qualified_name") or a.get("name") or ""))
        tables = [table_view(pr, ws, a, with_fields=fields) for a in assets]
        return {"workspace": ws, "sources": sorted({a.get("source") for a in g.vertices("Asset", ws)
                                                      if a.get("source")}),
                "summary": {"tables": len(tables), "columns": sum(t["columns"] for t in tables),
                            "described_tables": sum(1 for t in tables if t["description"]),
                            "described_columns": sum(t["described"] for t in tables),
                            "human_edits": sum(t["human_edits"] for t in tables)
                            + sum(1 for t in tables if t["description_status"] == "human"),
                            "mapped_columns": sum(t["mapped"] for t in tables)},
                "tables": tables}

    @router.get("/v1/workspaces/{ws}/catalog/{urn:path}")
    def table(ws: str, urn: str, pr: P) -> dict[str, Any]:
        require(pr, "context:read", ws)
        return table_view(pr, ws, asset_of(ws, urn, "Asset"))

    # -- edit ------------------------------------------------------------------------------------
    def save(ws: str, pr: Principal, v: Any, body: Description) -> None:
        props: dict[str, Any] = {}
        if body.business_name is not None:
            props["business_name"] = body.business_name.strip()
        if body.description is not None:
            props["description"] = body.description.strip()
        if body.status == "generated":
            props["description_status"] = "generated"
        elif props or body.status == "human":
            props["description_status"] = "human"
            props["description_provenance"] = {"by": pr.id, "at": datetime.now(UTC).isoformat()}
        if not props:
            raise HTTPException(422, "nothing to change")
        p.publish([vertex(ws, PRODUCER, v.urn, v.label, **props)])
        p.drain()
        g.save()
        p.ops.audit(pr.id, "catalog.edit", workspace_id=ws, resource=v.urn, details=props)

    @router.patch("/v1/workspaces/{ws}/assets/{urn:path}")
    def edit_table(ws: str, urn: str, body: Description, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        save(ws, pr, asset_of(ws, urn, "Asset"), body)
        return table_view(pr, ws, asset_of(ws, urn, "Asset"), with_fields=False)

    @router.patch("/v1/workspaces/{ws}/fields/{urn:path}")
    def edit_column(ws: str, urn: str, body: Description, pr: P) -> dict[str, Any]:
        writer(pr, ws)
        save(ws, pr, asset_of(ws, urn, "Field"), body)
        return field_view(pr, ws, asset_of(ws, urn, "Field"))

    # -- enrichment ------------------------------------------------------------------------------
    def enrich_one(ws: str, urn: str, progress: Callable[..., None]) -> dict[str, Any]:
        a = asset_of(ws, urn, "Asset")
        svc = EnrichmentService(g, p.gateway(ws), p.publish)
        stats = {"assets": 0, "fields": 0, "skipped_human": 0}
        svc.publish(svc.enrich_asset(ws, a, p.abbreviations(ws), stats))
        p.drain()
        g.save()
        progress("enrich", 0.0, stats)
        return {"urn": urn, **stats}

    def enrich_all(ws: str, progress: Callable[..., None]) -> dict[str, Any]:
        report = RunReport(ws, on_stage=progress)
        p.enrich(ws, report)
        p.index(ws, report)  # business names are part of what search matches on
        g.save()
        return report.as_dict()

    @router.post("/v1/workspaces/{ws}/enrich", status_code=202)
    def enrich(ws: str, body: EnrichRequest, pr: P) -> dict[str, Any]:
        """Describe every table and column with the model again (human edits are kept), or one table."""
        writer(pr, ws)
        if body.urn:
            asset_of(ws, body.urn, "Asset")
            run = start_job(ws, "enrich", pr.id, lambda progress: enrich_one(ws, body.urn, progress))
        else:
            run = start_job(ws, "enrich", pr.id, lambda progress: enrich_all(ws, progress))
        p.ops.audit(pr.id, "catalog.enrich", workspace_id=ws, resource=body.urn or ws)
        return {"run": run}

    return router
