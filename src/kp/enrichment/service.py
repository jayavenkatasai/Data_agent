"""Context synthesis: business names + descriptions for every asset and field.

Uses the graph as evidence (keys, lineage, profiles), writes results back as events, never directly.
Human-edited descriptions (description_status == "human") are never overwritten."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from kp.common.events import Event, vertex
from kp.common.text import humanize
from kp.common.urn import parse_urn
from kp.graph import queries as q
from kp.graph.base import GraphStore, Vertex
from kp.llm.gateway import LLMGateway

PRODUCER = "enrichment-engine"


class FieldDoc(BaseModel):
    name: str
    business_name: str
    description: str


class AssetDoc(BaseModel):
    business_name: str
    description: str
    fields: list[FieldDoc] = Field(default_factory=list)


def _title(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


class EnrichmentService:
    def __init__(self, graph: GraphStore, gateway: LLMGateway, publish: Callable[[list[Event]], None]) -> None:
        self.graph, self.gateway, self.publish = graph, gateway, publish

    def enrich_workspace(self, ws: str, abbr: dict[str, str]) -> dict[str, int]:
        stats = {"assets": 0, "fields": 0, "skipped_human": 0}
        for asset in self.graph.vertices("Asset", ws):
            events = self.enrich_asset(ws, asset, abbr, stats)
            self.publish(events)
        return stats

    # ---------------------------------------------------------------------------------------------
    def _evidence(self, asset: Vertex, fields: list[Vertex], abbr: dict[str, str]) -> dict[str, str]:
        refs = q.references(self.graph, asset.urn)
        rel_lines = []
        for r in refs[:20]:
            a, b = self.graph.get(r["from"]), self.graph.get(r["to"])
            fa, fb = q.asset_of(self.graph, r["from"]), q.asset_of(self.graph, r["to"])
            if a and b and fa and fb:
                rel_lines.append(f"- {parse_urn(fa).leaf}.{a.get('name')} -> {parse_urn(fb).leaf}.{b.get('name')} "
                                 f"({r['origin']})")
        lin = [parse_urn(e.dst).leaf for e in self.graph.out_edges(asset.urn, "DERIVED_FROM")]
        flines = []
        for f in fields:
            prof = f.get("profile") or {}
            samples = "" if prof.get("sensitivity") == "pii" else ", ".join(prof.get("top_values", [])[:3])
            flines.append(f"- {f.get('name')} | {f.get('data_type', '?')} | {humanize(f.get('name'), abbr)}"
                          f" | {samples or '(hidden or none)'}")
        return {
            "asset_name": asset.get("name"), "asset_type": asset.get("asset_type"),
            "source_name": asset.get("source", ""), "asset_human": humanize(asset.get("name"), abbr),
            "fields": "\n".join(flines) or "(none)", "relationships": "\n".join(rel_lines) or "(none)",
            "lineage": ", ".join(lin) or "(none)",
        }

    def enrich_asset(self, ws: str, asset: Vertex, abbr: dict[str, str], stats: dict[str, int]) -> list[Event]:
        fields = q.fields_of(self.graph, asset.urn)
        if asset.get("asset_type") == "document":
            return self._document(ws, asset, fields)
        result = self.gateway.complete("describe_asset", self._evidence(asset, fields, abbr), AssetDoc,
                                       fallback=lambda: self._heuristic(asset, fields, abbr))
        doc, prov = result.value, result.provenance
        events: list[Event] = []
        if asset.get("description_status") != "human":
            events.append(vertex(ws, PRODUCER, asset.urn, "Asset", business_name=doc.business_name,
                                 description=doc.description, description_status="generated",
                                 description_provenance=prov))
            stats["assets"] += 1
        else:
            stats["skipped_human"] += 1
        by_name = {fd.name: fd for fd in doc.fields}
        for f in fields:
            fd = by_name.get(f.get("name"))
            if fd is None:
                continue
            if f.get("description_status") == "human":
                stats["skipped_human"] += 1
                continue
            events.append(vertex(ws, PRODUCER, f.urn, "Field", business_name=fd.business_name,
                                 description=fd.description, description_status="generated",
                                 description_provenance=prov))
            stats["fields"] += 1
        return events

    def _document(self, ws: str, asset: Vertex, chunks: list[Vertex]) -> list[Event]:
        first = (chunks[0].get("text", "") if chunks else "").split(".")[0][:240]
        headings = sorted({c.get("heading") for c in chunks if c.get("heading")})
        events = [vertex(ws, PRODUCER, asset.urn, "Asset", business_name=asset.get("title") or asset.get("name"),
                         description=f"Document covering: {', '.join(headings)}. {first}.".strip(),
                         description_status="generated",
                         description_provenance={"prompt": "document-outline@1", "model": "extractive"})]
        for c in chunks:
            events.append(vertex(ws, PRODUCER, c.urn, "Field", business_name=c.get("heading") or c.get("name"),
                                 description=(c.get("text", "")[:200]), description_status="generated"))
        return events

    # -- deterministic fallback (offline / provider failure) --------------------------------------
    def _heuristic(self, asset: Vertex, fields: list[Vertex], abbr: dict[str, str]) -> AssetDoc:
        """Without a model, say what the graph knows: what one row is, its key, what it references, what it was
        built from, and the kinds of columns it carries. Not prose a model would write, but true and specific."""
        human = humanize(asset.get("name"), abbr)
        lin = [humanize(parse_urn(e.dst).leaf, abbr) for e in self.graph.out_edges(asset.urn, "DERIVED_FROM")]
        kind = {"view": "A derived view", "file": "A file", "document": "A document", "table": "A table"}.get(
            asset.get("asset_type"), "An asset")
        rows = next((int((f.get("profile") or {}).get("rows_sampled") or 0) for f in fields
                     if (f.get("profile") or {}).get("rows_sampled")), 0)
        keys = [f.get("name") for f in fields if f.get("is_primary_key")]
        refs: list[str] = []
        for f in fields:
            for e in self.graph.out_edges(f.urn, "REFERENCES"):
                tgt = q.asset_of(self.graph, e.dst)
                name = humanize(parse_urn(tgt).leaf, abbr) if tgt else None
                if name and name not in refs and tgt != asset.urn:
                    refs.append(name)
        dates = [humanize(f.get("name"), abbr) for f in fields if (f.get("profile") or {}).get("pattern") == "date"]
        amounts = [humanize(f.get("name"), abbr) for f in fields
                   if (f.get("profile") or {}).get("pattern") == "decimal" and not f.get("is_primary_key")]
        pii = sum(1 for f in fields if (f.get("profile") or {}).get("sensitivity") == "pii")
        parts = [f"{kind} of {human} records" + (f" ({rows:,} rows sampled)" if rows else "")]
        if lin:
            parts.append(f"built from {', '.join(lin)}")
        if keys:
            parts.append(f"keyed by {', '.join(keys)}")
        if refs:
            parts.append(f"linked to {', '.join(refs[:5])}")
        sentence = "; ".join(parts) + "."
        extras = []
        if dates:
            extras.append(f"is dated by {', '.join(dates[:3])}")
        if amounts:
            extras.append(f"carries amounts such as {', '.join(amounts[:3])}")
        if pii:
            extras.append(f"holds personal data in {pii} column{'s' if pii != 1 else ''}")
        if extras:
            joined = extras[0] if len(extras) == 1 else ", ".join(extras[:-1]) + " and " + extras[-1]
            sentence += f" It {joined}."
        out = []
        for f in fields:
            out.append(FieldDoc(name=f.get("name"), business_name=_title(humanize(f.get("name"), abbr)),
                                description=self._field_desc(f, abbr)))
        return AssetDoc(business_name=_title(human), description=sentence, fields=out)

    def _field_desc(self, f: Vertex, abbr: dict[str, str]) -> str:
        human = humanize(f.get("name"), abbr)
        prof: dict[str, Any] = f.get("profile") or {}
        parts = []
        refs = self.graph.out_edges(f.urn, "REFERENCES")
        if f.get("is_primary_key"):
            parts.append(f"Unique identifier ({human})")
        elif refs:
            tgt = q.asset_of(self.graph, refs[0].dst)
            parts.append(f"Reference to {humanize(parse_urn(tgt).leaf, abbr) if tgt else 'another record'}"
                         f" ({human})")
        else:
            parts.append(_title(human))
        pattern = prof.get("pattern")
        if pattern in {"date", "email", "phone", "code", "boolean"}:
            parts.append(f"value type: {pattern}")
        if prof.get("sensitivity") == "pii":
            parts.append("personal data")
        elif prof.get("top_values"):
            parts.append("e.g. " + ", ".join(prof["top_values"][:3]))
        return "; ".join(parts) + "."
