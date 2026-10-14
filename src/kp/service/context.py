"""Business logic for reading governed context. The REST API, the MCP server and the agents all call
this, so permission checks, PII masking and audit logging happen in exactly one place."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text

from kp.common.text import humanize, singular, tokens
from kp.common.urn import parse_urn
from kp.governance.policies import guard_with_policies, mask_rows
from kp.governance.rbac import Principal, require
from kp.graph import queries as q
from kp.graph.base import Vertex
from kp.platform import Platform
from kp.semantic import metrics as sm

TABULAR = {"table", "view", "file"}
QUESTION_STOPWORDS = {"what", "which", "who", "how", "many", "much", "is", "was", "were", "show", "list", "give",
                      "me", "per", "each", "by", "total", "number", "most", "top", "highest", "lowest", "average",
                      "did", "do", "does", "have", "has", "from", "all", "get", "find", "bring", "trend",
                      "count", "sum", "day", "days", "month", "year", "place", "placed"}


# What the graph explorer (/graph) needs per vertex label; profiles, evidence and bookkeeping fields are left out.
GRAPH_NODE_KEYS: dict[str, tuple[str, ...]] = {
    "Source": ("name", "source_type", "dialect", "path"),
    "Asset": ("name", "qualified_name", "asset_type", "source", "business_name", "description", "description_status",
              "title", "file"),
    "Field": ("name", "data_type", "is_primary_key", "sensitivity", "business_name", "description", "ordinal", "kind",
              "heading", "nullable"),
    "Concept": ("name", "concept_id", "concept_kind", "entity", "description", "synonyms", "is_key", "pack"),
    "Term": ("name", "definition", "pack"),
}
GRAPH_EDGE_KEYS = ("origin", "confidence", "status", "method", "transform", "relation", "score", "reviewer")


class NotFound(Exception):
    pass


class ContextService:
    def __init__(self, platform: Platform) -> None:
        self.p = platform

    # -- helpers ---------------------------------------------------------------------------------
    def _vertex(self, ws: str, urn: str) -> Vertex:
        try:
            if parse_urn(urn).workspace != ws:
                raise NotFound(urn)
        except ValueError as exc:
            raise NotFound(urn) from exc
        v = self.p.graph.get(urn)
        if v is None:
            raise NotFound(urn)
        return v

    @staticmethod
    def _mapping(m: tuple[Vertex, dict[str, Any]] | None) -> dict[str, Any] | None:
        if not m:
            return None
        return {"concept_id": m[0].get("concept_id"), "concept": m[0].get("name"),
                "confidence": m[1].get("confidence"), "status": m[1].get("status")}

    def _field_view(self, p: Principal, ws: str, f: Vertex) -> dict[str, Any]:
        prof = dict(f.get("profile") or {})
        restricted = f.get("sensitivity") == "pii"
        if restricted and not p.can("pii:read", ws):
            prof.pop("top_values", None)
            prof.pop("min", None)
            prof.pop("max", None)
        return {"urn": f.urn, "name": f.get("name"), "data_type": f.get("data_type"),
                "business_name": f.get("business_name"), "description": f.get("description"),
                "is_primary_key": f.get("is_primary_key", False), "sensitivity": f.get("sensitivity", "none"),
                "profile": prof, "mapping": self._mapping(q.accepted_mapping(self.p.graph, f.urn))}

    # -- read API --------------------------------------------------------------------------------
    def search(self, p: Principal, ws: str, query: str, k: int = 10,
               kinds: set[str] | None = None) -> list[dict[str, Any]]:
        require(p, "context:read", ws)
        vec = self.p.embedder.embed([humanize(query, self.p.abbreviations(ws))])[0]
        hits = self.p.search.search(ws, f"{query} {humanize(query, self.p.abbreviations(ws))}", vec, k, kinds)
        out = []
        for h in hits:
            v = self.p.graph.get(h.doc_id)
            if v is None:
                continue
            out.append({"urn": h.doc_id, "kind": h.kind, "score": round(h.score, 4), "name": v.get("name"),
                        "business_name": v.get("business_name"), "description": v.get("description"),
                        **({"asset": h.metadata.get("asset")} if h.kind in {"field", "chunk"} else {})})
        self.p.ops.audit(p.id, "context.search", workspace_id=ws, details={"query": query[:200], "hits": len(out)})
        return out

    def asset(self, p: Principal, ws: str, urn: str) -> dict[str, Any]:
        require(p, "context:read", ws)
        a = self._vertex(ws, urn)
        if a.label != "Asset":
            raise NotFound(urn)
        g = self.p.graph
        refs = []
        for r in q.references(g, urn):
            fa, fb = q.asset_of(g, r["from"]), q.asset_of(g, r["to"])
            refs.append({**r, "from_asset": fa, "to_asset": fb})
        self.p.ops.audit(p.id, "context.asset", workspace_id=ws, resource=urn)
        return {
            "urn": urn, "name": a.get("name"), "qualified_name": a.get("qualified_name"),
            "asset_type": a.get("asset_type"), "source": a.get("source"), "business_name": a.get("business_name"),
            "description": a.get("description"), "description_provenance": a.get("description_provenance"),
            "row_count": a.get("row_count"), "last_record_at": a.get("last_record_at"),
            "quality_warnings": a.get("quality_warnings") or [],
            "mapping": self._mapping(q.accepted_mapping(g, urn)),
            "fields": [self._field_view(p, ws, f) for f in q.fields_of(g, urn)],
            "references": refs,
            "upstream": [e.dst for e in g.out_edges(urn, "DERIVED_FROM")],
            "downstream": [e.src for e in g.in_edges(urn, "DERIVED_FROM")],
        }

    def lineage(self, p: Principal, ws: str, urn: str, direction: str = "upstream") -> list[dict[str, Any]]:
        require(p, "context:read", ws)
        self._vertex(ws, urn)
        if direction not in {"upstream", "downstream"}:
            raise ValueError("direction must be upstream or downstream")
        return q.lineage(self.p.graph, urn, direction)

    def join_path(self, p: Principal, ws: str, a: str, b: str) -> dict[str, Any]:
        require(p, "context:read", ws)
        self._vertex(ws, a)
        self._vertex(ws, b)
        path = q.join_path(self.p.graph, a, b)
        if path is None:
            return {"found": False, "steps": []}
        steps = []
        for st in path:
            la, lb = q.asset_of(self.p.graph, st["left"]), q.asset_of(self.p.graph, st["right"])
            ta = self.p.graph.get(la).get("qualified_name") if la else "?"  # type: ignore[union-attr]
            tb = self.p.graph.get(lb).get("qualified_name") if lb else "?"  # type: ignore[union-attr]
            fa, fb = self.p.graph.get(st["left"]), self.p.graph.get(st["right"])
            steps.append({"left": st["left"], "right": st["right"],
                          "condition": f"{ta}.{fa.get('name') if fa else '?'} = {tb}.{fb.get('name') if fb else '?'}"})
        return {"found": True, "steps": steps}

    def concept(self, p: Principal, ws: str, concept_id: str) -> dict[str, Any]:
        require(p, "context:read", ws)
        c = next((v for v in self.p.graph.vertices("Concept", ws) if v.get("concept_id") == concept_id), None)
        if c is None:
            raise NotFound(concept_id)
        used_by = [{"urn": e.src, "confidence": e.props.get("confidence"), "status": e.props.get("status")}
                   for e in self.p.graph.in_edges(c.urn, "MAPPED_TO")]
        terms = [self.p.graph.get(e.src) for e in self.p.graph.in_edges(c.urn, "DEFINES")]
        docs = [{"urn": e.src, "score": e.props.get("score")} for e in self.p.graph.in_edges(c.urn, "MENTIONS")]
        return {"concept_id": concept_id, "name": c.get("name"), "description": c.get("description"),
                "kind": c.get("concept_kind"), "pack": c.get("pack"), "used_by": used_by,
                "glossary": [{"term": t.get("name"), "definition": t.get("definition")} for t in terms if t],
                "mentioned_in": docs}

    # -- impact analysis ---------------------------------------------------------------------------
    def impact(self, p: Principal, ws: str, urn: str) -> dict[str, Any]:
        """Everything that would break or change if this table or column were renamed, retyped or dropped."""
        require(p, "context:read", ws)
        v = self._vertex(ws, urn)
        if v.label not in {"Asset", "Field"}:
            raise NotFound(urn)
        g = self.p.graph
        leaf = urn.split(":")[-1]
        targets = [urn] + ([f.urn for f in q.fields_of(g, urn)] if v.label == "Asset" else [])
        downstream = [{"urn": h["to"], "name": h["to"].split(":")[-1], "depth": h["depth"],
                       "transform": h["transform"]} for t in targets for h in q.lineage(g, t, "downstream")]
        downstream = list({d["urn"]: d for d in downstream}.values())
        joins = [{"urn": e.src, "name": e.src.split(":")[-1], "origin": e.props.get("origin")}
                 for t in targets for e in g.in_edges(t, "REFERENCES")]
        concepts, metrics, glossary = [], [], []
        for t in targets:
            for e in g.out_edges(t, "MAPPED_TO"):
                c = g.get(e.dst)
                if c is None:
                    continue
                concepts.append({"urn": c.urn, "concept_id": c.get("concept_id"), "status": e.props.get("status"),
                                 "column": t.split(":")[-1]})
                for m in g.in_edges(c.urn, "RELATED_TO"):
                    mv = g.get(m.src)
                    if mv is not None and mv.get("concept_kind") == "metric" and m.props.get("relation") == "uses":
                        metrics.append({"urn": mv.urn, "metric_id": mv.get("concept_id"), "name": mv.get("name"),
                                        "through": c.get("concept_id")})
                for d in g.in_edges(c.urn, "DEFINES"):
                    term = g.get(d.src)
                    if term is not None:
                        glossary.append({"term": term.get("name"), "concept": c.get("concept_id")})
        metrics = list({m["urn"]: m for m in metrics}.values())
        glossary = list({t["term"]: t for t in glossary}.values())
        pending = [r["id"] for r in self.p.ops.list_reviews(ws, status="pending", limit=10000)
                   if r["subject_urn"] in targets]
        table_name = (v.get("qualified_name") if v.label == "Asset"
                      else (g.get(q.asset_of(g, urn) or "") or v).get("qualified_name", "")) or leaf.split(".")[0]
        recent = self.p.ops.audit_entries(ws, limit=500)
        queries = [a for a in recent if a["action"] == "sql.run" and a["outcome"] == "ok"
                   and table_name and table_name.lower() in str((a.get("details") or {}).get("sql", "")).lower()]
        users = sorted({a["principal"] for a in queries})
        breaking = bool(downstream or joins or metrics or any(c["status"] == "approved" for c in concepts))
        bits = []
        if downstream:
            bits.append(f"{len(downstream)} derived column{'s' if len(downstream) != 1 else ''} or view"
                        f"{'s' if len(downstream) != 1 else ''} ({', '.join(d['name'] for d in downstream[:4])})")
        if metrics:
            bits.append(f"{len(metrics)} metric{'s' if len(metrics) != 1 else ''} "
                        f"({', '.join(m['name'] for m in metrics[:4])})")
        if joins:
            bits.append(f"{len(joins)} join key{'s' if len(joins) != 1 else ''} pointing at it")
        if glossary:
            bits.append(f"{len(glossary)} glossary term{'s' if len(glossary) != 1 else ''}")
        summary = (f"Changing {leaf} would affect {', '.join(bits)}." if bits
                   else f"Nothing in the graph depends on {leaf}.")
        if queries:
            summary += (f" It appeared in {len(queries)} of the last {len(recent)} audited queries"
                        f"{' by ' + ', '.join(users[:3]) if users else ''}.")
        self.p.ops.audit(p.id, "context.impact", workspace_id=ws, resource=urn)
        return {"urn": urn, "label": v.label, "name": leaf, "breaking": breaking, "summary": summary,
                "downstream": downstream, "joins": joins, "concepts": concepts, "metrics": metrics,
                "glossary": glossary, "pending_reviews": pending,
                "recent_queries": {"count": len(queries), "of": len(recent), "users": users}}

    # -- semantic layer: metrics and rules -----------------------------------------------------
    def metrics(self, p: Principal, ws: str, source: str | None = None) -> list[dict[str, Any]]:
        """Every metric of the installed packs, resolved to SQL for a source (or the best source each)."""
        require(p, "context:read", ws)
        g = self.p.graph
        pending = sm.pending_proposals(self.p.ops, ws, g)
        out = [sm.resolve_metric(g, ws, m, source, pending=pending).as_dict() for m in sm.metric_vertices(g, ws)]
        self.p.ops.audit(p.id, "context.metrics", workspace_id=ws, details={"source": source, "metrics": len(out)})
        return out

    def metric(self, p: Principal, ws: str, metric_id: str, source: str | None = None) -> dict[str, Any]:
        require(p, "context:read", ws)
        mid = metric_id if metric_id.startswith("Metric.") else f"Metric.{metric_id}"
        m = next((v for v in sm.metric_vertices(self.p.graph, ws) if v.get("concept_id") == mid), None)
        if m is None:
            raise NotFound(metric_id)
        pending = sm.pending_proposals(self.p.ops, ws, self.p.graph)
        res = sm.resolve_metric(self.p.graph, ws, m, source, pending=pending).as_dict()
        res["synonyms"] = m.get("synonyms") or []
        res["glossary"] = [{"term": t.get("name"), "definition": t.get("definition")}
                           for t in (self.p.graph.get(e.src) for e in self.p.graph.in_edges(m.urn, "DEFINES")) if t]
        self.p.ops.audit(p.id, "context.metric", workspace_id=ws, resource=mid)
        return res

    def rules(self, p: Principal, ws: str, concept_ids: list[str] | None = None,
              query: str | None = None) -> list[dict[str, Any]]:
        """Safety rules that constrain the given concepts, or the concepts a free-text query matches.

        Interactions whose subjects are only partly present come back with ``complete: false`` so an agent can
        ask about the missing part instead of ignoring the rule."""
        require(p, "context:read", ws)
        ids = set(concept_ids or [])
        if query:
            for h in self.search(p, ws, query, k=6, kinds={"concept"}):
                c = self.p.graph.get(h["urn"])
                if c is not None and c.get("concept_id"):
                    ids.add(c.get("concept_id"))
        if not ids:
            return [{"rule_id": r.get("concept_id"), "kind": r.get("rule_kind"), "severity": r.get("severity"),
                     "message": r.get("description"), "subjects": r.get("subjects") or [], "matched": [],
                     "complete": False, "max": r.get("max"), "min": r.get("min"), "unit": r.get("unit"),
                     "population": r.get("population"), "source": r.get("source"), "url": r.get("url")}
                    for r in sm.rule_vertices(self.p.graph, ws)]
        out = sm.rules_for(self.p.graph, ws, ids)
        self.p.ops.audit(p.id, "context.rules", workspace_id=ws, details={"concepts": sorted(ids)[:20],
                                                                           "rules": len(out)})
        return out

    def graph(self, p: Principal, ws: str) -> dict[str, Any]:
        """The whole workspace graph trimmed for visualisation, plus the proposals waiting in the review queue.

        Sample values of personal-data columns are withheld unless the principal may read PII, the same rule as
        `asset()`. Edges are `{s, l, t, p}` (source, label, target, properties)."""
        require(p, "context:read", ws)
        can_pii = p.can("pii:read", ws)
        g = self.p.graph
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        for v in g.vertices(workspace=ws):
            props = {k: v.props[k] for k in GRAPH_NODE_KEYS.get(v.label, ()) if v.props.get(k) not in (None, "", [])}
            if v.label == "Field":
                prof = v.get("profile") or {}
                props.update({k: prof[k] for k in ("pattern", "null_rate", "distinct_ratio", "distinct_count",
                                                   "rows_sampled") if k in prof})
                if prof.get("top_values") and (can_pii or v.get("sensitivity") != "pii"):
                    props["top_values"] = prof["top_values"][:4]
                if v.get("kind") == "chunk" and v.get("text"):
                    props["text"] = str(v.get("text"))[:320]
            nodes.append({"id": v.urn, "label": v.label, "props": props})
            for e in g.out_edges(v.urn):
                ep: dict[str, Any] = {k: e.props[k] for k in GRAPH_EDGE_KEYS if e.props.get(k) is not None}
                if isinstance(ep.get("confidence"), float):
                    ep["confidence"] = round(ep["confidence"], 2)
                ev = e.props.get("evidence")
                if isinstance(ev, dict):
                    if isinstance(ev.get("signals"), dict):
                        ep["signals"] = {k: round(x, 2) if isinstance(x, float) else x
                                         for k, x in ev["signals"].items()}
                    if ev.get("rationale"):
                        ep["rationale"] = str(ev["rationale"])[:160]
                edges.append({"s": e.src, "l": e.label, "t": e.dst, "p": ep})
        for r in self.p.ops.list_reviews(ws, status="pending", limit=10000):
            if r["candidate_urn"]:
                edges.append({"s": r["subject_urn"], "l": "PROPOSED", "t": r["candidate_urn"],
                              "p": {"confidence": round(r["confidence"], 2), "kind": r["kind"],
                                    "status": "pending review"}})
        self.p.ops.audit(p.id, "context.graph", workspace_id=ws, details={"nodes": len(nodes), "edges": len(edges)})
        return {"workspace": ws, "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "nodes": nodes, "edges": edges}

    # -- TextToSQL support -----------------------------------------------------------------------
    def sql_context(self, p: Principal, ws: str, question: str, max_tables: int = 5,
                    source: str | None = None, trace: Callable[[dict[str, Any]], None] | None = None
                    ) -> dict[str, Any]:
        """Pick the tables a question needs and describe them: columns, meanings, joins, metrics, glossary.

        Retrieval combines (1) hybrid search over assets and fields and (2) concept expansion: search
        hits on business concepts follow MAPPED_TO edges back to the physical columns that hold them.
        ``source`` pins the answer to one source (after a clarifying question, for instance). ``trace`` receives
        one event per retrieval stage (the graph nodes touched and why) so a UI can show the reasoning live."""
        require(p, "context:read", ws)
        g = self.p.graph
        scores: dict[str, float] = {}
        emit = trace or (lambda e: None)

        def bump(asset_urn: str | None, s: float) -> None:
            if asset_urn:
                a = g.get(asset_urn)
                if a and a.get("asset_type") in TABULAR and (source is None or a.get("source") == source):
                    scores[asset_urn] = scores.get(asset_urn, 0.0) + s

        abbr = self.p.abbreviations(ws)
        aspects = [t for t in dict.fromkeys(tokens(question, abbr)) if t not in QUESTION_STOPWORDS
                   and not t.isdigit() and len(t) > 2]
        emit({"type": "understand", "question": question, "aspects": aspects})

        asset_hits = self.search(p, ws, question, k=12, kinds={"asset"})
        for h in asset_hits:
            bump(h["urn"], 1.0 * h["score"])
        # exact words anchor the search: a question that says "buyers" means the buyers table even when a dense
        # embedder finds the customers tables just as similar in meaning
        aspect_set = set(aspects)
        for a in g.vertices("Asset", ws):
            if a.get("asset_type") not in TABULAR:
                continue
            name_tokens = set(tokens(a.get("name", ""), abbr)) - {"header", "master", "line", "fact", "dimension",
                                                                   "report"}
            if name_tokens and name_tokens <= aspect_set:
                bump(a.urn, 0.6)
        emit({"type": "retrieve", "stage": "tables", "why": "tables whose names and descriptions match the question",
              "hits": [{"urn": h["urn"], "name": h["name"], "score": h["score"]} for h in asset_hits[:8]]})
        field_hits = self.search(p, ws, question, k=20, kinds={"field"})
        for h in field_hits:
            bump(h.get("asset"), 0.5 * h["score"])
        emit({"type": "retrieve", "stage": "columns", "why": "columns whose names, meanings or samples match",
              "hits": [{"urn": h["urn"], "name": h["name"], "score": h["score"], "asset": h.get("asset")}
                       for h in field_hits[:10]]})
        # exact sample-value matches ("canceled", "CARD") are rare and precise evidence
        value_hits = []
        for f in g.vertices("Field", ws):
            prof = f.get("profile") or {}
            if prof.get("sensitivity") == "pii":
                continue
            values = {singular(str(v).lower()) for v in prof.get("top_values", [])}
            matched = values & set(aspects)
            if matched:
                bump(q.asset_of(g, f.urn), 0.8)
                value_hits.append({"urn": f.urn, "name": f.get("name"), "asset": q.asset_of(g, f.urn),
                                   "values": sorted(matched)})
        if value_hits:
            emit({"type": "retrieve", "stage": "values", "why": "the question quotes values these columns hold",
                  "hits": value_hits[:8]})
        # concept expansion, one aspect at a time so one strong term can't hide another
        concept_scores: dict[str, float] = {}
        for text_ in [question, *aspects]:
            for h in self.search(p, ws, text_, k=4 if text_ != question else 6, kinds={"concept"}):
                concept_scores[h["urn"]] = max(concept_scores.get(h["urn"], 0.0), h["score"])
        glossary: list[dict[str, str]] = []
        expansions = []
        for c_urn, cs in concept_scores.items():
            c = g.get(c_urn)
            if not c:
                continue
            holders = []
            for e in g.in_edges(c.urn, "MAPPED_TO"):
                src = g.get(e.src)
                target = e.src if src and src.label == "Asset" else q.asset_of(g, e.src)
                bump(target, 0.6 * cs)
                holders.append(e.src)
            for e in g.in_edges(c.urn, "DEFINES"):
                t = g.get(e.src)
                if t and cs > 0.8 and set(tokens(t.get("name"), abbr)) & set(aspects):
                    glossary.append({"term": t.get("name"), "definition": t.get("definition"),
                                     "concept": c.get("concept_id"), "urn": t.urn, "concept_urn": c.urn})
            expansions.append({"urn": c_urn, "name": c.get("name"), "concept_id": c.get("concept_id"),
                               "score": round(cs, 3), "holders": holders[:8]})
        expansions.sort(key=lambda x: -x["score"])
        emit({"type": "retrieve", "stage": "concepts", "why": "business concepts the question is about, followed "
              "back to the columns that hold them", "hits": expansions[:8],
              "glossary": [t["term"] for t in glossary],
              "glossary_terms": [{"term": t["term"], "urn": t["urn"], "concept_urn": t["concept_urn"]}
                                 for t in glossary]})
        if not scores:
            return {"source": None, "sources": [], "tables": [], "joins": [], "metrics": [], "glossary": glossary,
                    "restricted": {}, "text": "(no context found)"}
        # tables people actually query get a modest boost (learned from query history, when a source has it),
        # and the tables they query together with the strongest hit join the candidates
        for urn in list(scores):
            qc = (g.get(urn) or Vertex(urn, "Asset")).get("query_count") or 0
            if qc:
                scores[urn] *= 1 + 0.1 * math.log1p(qc)
        if scores:
            lead = max(scores, key=lambda u: scores[u])
            lead_v = g.get(lead)
            co = lead_v.get("co_used_with") or [] if lead_v else []
            most = max((c["count"] for c in co), default=0)
            by_qname = {str(a.get("qualified_name")).lower(): a.urn for a in g.vertices("Asset", ws)
                        if a.get("source") == lead_v.get("source")} if lead_v and co else {}
            for c in co:
                u = by_qname.get(str(c["table"]).lower())
                if u and u != lead:
                    scores[u] = scores.get(u, 0.0) + 0.3 * scores[lead] * (c["count"] / most)

        by_source: dict[str, float] = {}
        best_table: dict[str, str] = {}
        for urn, s in scores.items():
            src = g.get(urn).get("source")  # type: ignore[union-attr]
            if s > by_source.get(src, 0.0):
                by_source[src] = s
                best_table[src] = g.get(urn).get("qualified_name")  # type: ignore[union-attr]
        source = max(by_source, key=lambda k: by_source[k])
        # every source that could answer, strongest first: lets an agent ask which one the user meant
        source_options = [{"source": s, "score": round(v, 3), "table": best_table[s]}
                          for s, v in sorted(by_source.items(), key=lambda kv: -kv[1])]
        src_vertex = next((s for s in g.vertices("Source", ws) if s.get("name") == source), None)
        emit({"type": "source", "source": source, "urn": src_vertex.urn if src_vertex else None,
              "candidates": source_options})
        ranked = sorted((u for u in scores if g.get(u).get("source") == source),  # type: ignore[union-attr]
                        key=lambda u: -scores[u])
        top = scores[ranked[0]]
        # Join-aware selection: a table joins the context if it is strong on its own, or if it is
        # reasonably relevant AND can be joined to what is already chosen (otherwise SQL can't use it).
        chosen = [ranked[0]]
        co_used = {c["table"] for c in (g.get(ranked[0]).get("co_used_with") or [])}  # type: ignore[union-attr]
        for u in ranked[1:]:
            if len(chosen) >= max_tables or scores[u] < 0.12 * top:
                break
            strong = scores[u] >= 0.6 * top
            joinable = any(q.join_path(g, u, c, max_hops=2) is not None for c in chosen)
            together = str(g.get(u).get("qualified_name")).lower() in co_used  # type: ignore[union-attr]
            if strong or ((joinable or together) and scores[u] >= 0.2 * top):
                chosen.append(u)

        # Metrics the question names: their formulas, resolved to the tables we already picked where possible.
        # A metric may need a table the search missed (the returns table for "return rate"): it joins the context.
        metrics: list[dict[str, Any]] = []
        metric_vertices = sm.match_metrics(sm.metric_vertices(g, ws), question, abbr)
        if metric_vertices:
            pending = sm.pending_proposals(self.p.ops, ws, g)
            by_name = {g.get(u).get("qualified_name"): u for u in scores  # type: ignore[union-attr]
                       if g.get(u).get("source") == source}  # type: ignore[union-attr]
            for a in g.vertices("Asset", ws):
                if a.get("source") == source and a.get("asset_type") in TABULAR:
                    by_name.setdefault(a.get("qualified_name"), a.urn)
            prefer = {g.get(u).get("qualified_name") for u in chosen}  # type: ignore[union-attr]
            for m in metric_vertices:
                res = sm.resolve_metric(g, ws, m, source, prefer_tables=prefer, pending=pending)
                metrics.append(res.as_dict())
                for t in res.tables:
                    u = by_name.get(t)
                    if u and u not in chosen:
                        chosen.append(u)
                concept_urns = {}
                for cid in res.column_urns:
                    cv = sm.concept_by_id(g, ws, cid)
                    if cv is not None:
                        concept_urns[cid] = cv.urn
                emit({"type": "metric", "urn": res.metric_urn, "name": res.name, "metric_id": res.metric_id,
                      "resolved": bool(res.expression), "expression": res.expression,
                      "columns": res.column_urns, "concept_urns": concept_urns, "tables": res.table_urns,
                      "tentative": res.tentative, "missing": res.missing})

        joins, seen = [], set()
        join_steps, bridges = [], []
        for i, a in enumerate(chosen):
            for b in chosen[i + 1:]:
                jp = self.join_path(p, ws, a, b)
                for st in jp["steps"]:
                    if st["condition"] not in seen:
                        seen.add(st["condition"])
                        joins.append(st["condition"])
                        join_steps.append(st)
                        for side in (st["left"], st["right"]):
                            mid = q.asset_of(g, side)
                            if mid and mid not in chosen:
                                chosen.append(mid)  # bridge table needed by the join path
                                bridges.append(mid)
        emit({"type": "select", "why": "the tables the question needs, joined through their keys",
              "tables": [{"urn": u, "name": g.get(u).get("qualified_name"), "score": round(scores.get(u, 0), 3)}  # type: ignore[union-attr]
                         for u in chosen], "joins": join_steps, "bridges": bridges})

        can_pii = p.can("pii:read", ws)
        tables, restricted, lines, warnings = [], {}, [], []
        for urn in chosen:
            a = g.get(urn)
            assert a is not None
            cols = []
            lines.append(f"TABLE {a.get('qualified_name')} ({a.get('asset_type')}): "
                         f"{a.get('business_name') or ''} - {a.get('description') or ''}")
            for w in a.get("quality_warnings") or []:
                warnings.append({"table": a.get("qualified_name"), "warning": w})
            for f in q.fields_of(g, urn):
                m = q.accepted_mapping(g, f.urn)
                is_pii = f.get("sensitivity") == "pii"
                if is_pii and not can_pii:
                    restricted.setdefault(a.get("qualified_name"), set()).add(f.get("name"))
                prof = f.get("profile") or {}
                # the actual codes of low-cardinality columns, so a model filters on 'CN', not 'China'
                samples = ([str(v) for v in prof.get("top_values", [])[:6]]
                           if not is_pii and prof.get("pattern") in {"code", "boolean"} else [])
                cols.append({"name": f.get("name"), "type": f.get("data_type"),
                             "meaning": m[0].get("concept_id") if m else None, "restricted": is_pii and not can_pii,
                             "values": samples})
                tag = " [restricted]" if is_pii and not can_pii else ""
                meaning = f" -> {m[0].get('concept_id')}" if m else ""
                vals = f" (values: {', '.join(samples)})" if samples else ""
                lines.append(f"  - {f.get('name')} {f.get('data_type')}: {f.get('business_name') or ''}"
                             f"{meaning}{vals}{tag}")
            tables.append({"urn": urn, "name": a.get("qualified_name"), "score": round(scores.get(urn, 0), 3),
                           "columns": cols, "row_count": a.get("row_count"), "last_record_at": a.get("last_record_at"),
                           "quality_warnings": a.get("quality_warnings") or []})
        if joins:
            lines.append("JOINS:")
            lines.extend(f"  - {j}" for j in joins)
        if warnings:
            lines.append("DATA QUALITY WARNINGS (tell the user when they affect the answer):")
            lines.extend(f"  - {w['table']}: {w['warning']}" for w in warnings)
        if metrics:
            lines.append("METRICS (use these formulas exactly):")
            for m in metrics:
                if m["expression"]:
                    note = ""
                    if m["tentative"]:
                        note = f" [column meaning for {', '.join(m['tentative'])} still awaiting review]"
                    where = f" WHERE {' AND '.join(m['filters'])}" if m["filters"] else ""
                    lines.append(f"  - {m['name']} = {m['expression']}{where}: {m['description']}{note}")
                else:
                    lines.append(f"  - {m['name']}: not computable from this source "
                                 f"(no column holds {', '.join(m['missing'])})")
        if glossary:
            lines.append("GLOSSARY:")
            lines.extend(f"  - {t['term']}: {t['definition']} ({t['concept']})" for t in glossary)
        return {"source": source, "sources": source_options, "tables": tables, "joins": joins, "metrics": metrics,
                "glossary": glossary, "warnings": warnings,
                "restricted": {k: sorted(v) for k, v in restricted.items()}, "text": "\n".join(lines)}

    def run_sql(self, p: Principal, ws: str, source: str, sql: str, allowed_tables: set[str] | None = None,
                max_rows: int = 500, timeout_s: float = 15.0) -> dict[str, Any]:
        require(p, "sql:run", ws)
        conn = self.p.connector(ws, source)
        engine = conn.sql_engine()
        if engine is None:
            raise ValueError(f"source {source!r} cannot be queried")
        src_assets = {self.p.graph.get(e.dst).get("qualified_name")  # type: ignore[union-attr]
                      for e in self.p.graph.out_edges(conn.source_urn, "HAS_ASSET")}
        allowed = (allowed_tables & src_assets) if allowed_tables else src_assets
        restricted: dict[str, set[str]] = {}
        if not p.can("pii:read", ws):
            for e in self.p.graph.out_edges(conn.source_urn, "HAS_ASSET"):
                a = self.p.graph.get(e.dst)
                for f in q.fields_of(self.p.graph, e.dst):
                    if f.get("sensitivity") == "pii" and a:
                        restricted.setdefault(a.get("qualified_name"), set()).add(f.get("name"))
        try:  # one SELECT, approved tables, PII blocked or masked, the key's row filters, a row cap
            guarded = guard_with_policies(sql, conn.sql_dialect, allowed, restricted, max_rows, p.policies)
        except ValueError:
            self.p.ops.audit(p.id, "sql.run", workspace_id=ws, resource=source, outcome="denied",
                             details={"sql": sql[:2000]})
            raise
        safe = guarded.sql
        t0 = time.perf_counter()
        with engine.connect() as c:
            if engine.dialect.name == "postgresql":
                c.execute(text(f"SET LOCAL statement_timeout = {int(timeout_s * 1000)}"))
            res = c.execute(text(safe))
            cols = list(res.keys())
            rows = mask_rows([list(r) for r in res.fetchmany(max_rows)], guarded.masked)
        ms = int((time.perf_counter() - t0) * 1000)
        masked = [cols[i] for i in sorted(guarded.masked) if i < len(cols)]
        self.p.ops.audit(p.id, "sql.run", workspace_id=ws, resource=source,
                         details={"sql": safe[:2000], "rows": len(rows), "ms": ms, "masked": masked})
        return {"sql": safe, "columns": cols, "rows": rows, "row_count": len(rows), "elapsed_ms": ms,
                "masked": masked}
