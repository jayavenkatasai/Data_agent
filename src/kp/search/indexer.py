"""Builds search documents from the graph (read side). Re-runnable: upserts by URN."""

from __future__ import annotations

from kp.common.text import humanize
from kp.common.urn import parse_urn
from kp.graph import queries as q
from kp.graph.base import GraphStore
from kp.llm.embeddings import Embedder
from kp.search.base import SearchDoc, SearchIndex


def _meaning(graph: GraphStore, urn: str) -> str:
    """Words from the business concept this asset/field is mapped to (graph knowledge -> search)."""
    m = q.accepted_mapping(graph, urn)
    if not m:
        return ""
    c = m[0]
    return " ".join([c.get("name", ""), " ".join(c.get("synonyms", []))])


def index_workspace(ws: str, graph: GraphStore, index: SearchIndex, embedder: Embedder,
                    abbr: dict[str, str]) -> int:
    docs: list[SearchDoc] = []
    for a in graph.vertices("Asset", ws):
        fields = q.fields_of(graph, a.urn)
        is_doc = a.get("asset_type") == "document"
        field_words = "" if is_doc else " ".join(
            f"{humanize(f.get('name'), abbr)} {f.get('business_name', '')} {_meaning(graph, f.urn)}" for f in fields)
        docs.append(SearchDoc(a.urn, ws, "asset", " ".join([
            a.get("name", ""), humanize(a.get("name", ""), abbr), a.get("business_name", ""),
            a.get("description", ""), _meaning(graph, a.urn), field_words]),
            {"name": a.get("name"), "asset_type": a.get("asset_type"), "source": a.get("source"),
             "business_name": a.get("business_name")}))
        for f in fields:
            if is_doc:
                docs.append(SearchDoc(f.urn, ws, "chunk", f"{f.get('heading', '')} {f.get('text', '')}",
                                      {"asset": a.urn, "heading": f.get("heading"), "name": f.get("name")}))
                continue
            prof = f.get("profile") or {}
            samples = "" if prof.get("sensitivity") == "pii" else " ".join(prof.get("top_values", [])[:3])
            docs.append(SearchDoc(f.urn, ws, "field", " ".join([
                f.get("name", ""), humanize(f.get("name", ""), abbr), f.get("business_name", ""),
                f.get("description", ""), humanize(a.get("name", ""), abbr), _meaning(graph, f.urn), samples]),
                {"asset": a.urn, "name": f.get("name"), "asset_name": a.get("name")}))
    for c in graph.vertices("Concept", ws):
        terms = [graph.get(e.src) for e in graph.in_edges(c.urn, "DEFINES")]
        term_text = " ".join(f"{t.get('name')} {t.get('definition', '')}" for t in terms if t)
        # metrics and rules are searchable under their own kinds so they never crowd out the ontology
        kind = {"metric": "metric", "rule": "rule"}.get(c.get("concept_kind"), "concept")
        docs.append(SearchDoc(c.urn, ws, kind, " ".join([
            c.get("name", ""), " ".join(c.get("synonyms", [])), c.get("description", ""),
            c.get("entity", "") if kind == "concept" else "", term_text]),
            {"concept_id": c.get("concept_id"), "name": c.get("name"), "pack": c.get("pack"),
             "kind": c.get("concept_kind"), "terms": [t.get("name") for t in terms if t]}))
    if docs:
        index.upsert(docs, embedder.embed([d.text for d in docs]))
        index.save()
    return len(docs)


def leaf(urn: str) -> str:
    return parse_urn(urn).leaf
