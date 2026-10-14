"""The semantic layer: resolve a metric's concept formula to real SQL for one source.

A metric such as ``SUM({OrderLine.net_amount}) / COUNT(DISTINCT {Order.order_id})`` is defined once in a pack.
Resolution walks each ``{Entity.attribute}`` reference to the physical columns mapped to it (MAPPED_TO edges),
chooses the smallest set of tables that holds every reference and can be joined, and substitutes
``table.column``. Everything an agent needs to compute the number correctly comes out: the expression, the
tables, the join conditions, the filters that resolved, and the references that could not be resolved."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from kp.common.text import tokens
from kp.graph import queries as q
from kp.graph.base import GraphStore, Vertex
from kp.packs.loader import CONCEPT_REF

ACCEPTED = {"auto_accepted", "approved"}


@dataclass
class ResolvedMetric:
    metric_id: str
    name: str
    description: str
    unit: str
    source: str | None
    expression: str | None  # concept references replaced by table.column, or None when unresolved
    tables: list[str] = field(default_factory=list)
    joins: list[str] = field(default_factory=list)
    filters: list[str] = field(default_factory=list)
    dimensions: list[dict[str, str]] = field(default_factory=list)
    columns: dict[str, str] = field(default_factory=dict)  # concept id -> table.column
    missing: list[str] = field(default_factory=list)  # concept ids with no mapped column in this source
    tentative: list[str] = field(default_factory=list)  # concept ids resolved through a proposal still in review
    from_table: str | None = None  # the table that holds the metric's grain: start FROM here, LEFT JOIN the rest
    sql: str | None = None  # a complete SELECT an agent can start from
    metric_urn: str = ""
    column_urns: dict[str, str] = field(default_factory=dict)  # concept id -> Field URN (for tracing / graphs)
    table_urns: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"metric_id": self.metric_id, "name": self.name, "description": self.description, "unit": self.unit,
                "source": self.source, "expression": self.expression, "tables": self.tables, "joins": self.joins,
                "filters": self.filters, "dimensions": self.dimensions, "columns": self.columns,
                "missing": self.missing, "tentative": self.tentative, "from_table": self.from_table, "sql": self.sql,
                "metric_urn": self.metric_urn, "column_urns": self.column_urns, "table_urns": self.table_urns}


def order_joins(first: str, tables: list[str], joins: list[str]) -> list[tuple[str, str | None]]:
    """Order tables so each LEFT JOIN condition only mentions tables already in the FROM clause.

    Returns [(table, condition-or-None), ...] starting with ``first``; None means no condition was found."""

    def mentions(cond: str, table: str) -> bool:
        return any(part.strip().startswith(f"{table}.") for part in cond.split("="))

    joined, todo, remaining = [first], [t for t in tables if t != first], list(joins)
    out: list[tuple[str, str | None]] = [(first, None)]
    while todo:
        pick = next(((t, c) for t in todo for c in remaining
                     if mentions(c, t) and any(mentions(c, j) for j in joined)), None)
        if pick is None:
            t, cond = todo[0], None
        else:
            t, cond = pick
            remaining.remove(cond)
        out.append((t, cond))
        joined.append(t)
        todo.remove(t)
    return out


def pending_proposals(ops: Any, ws: str, g: GraphStore) -> dict[str, list[str]]:
    """concept id -> field URNs proposed for it in the review queue (used as a flagged fallback)."""
    out: dict[str, list[str]] = {}
    for r in ops.list_reviews(ws, status="pending", kind="mapping", limit=10000):
        c = g.get(r["candidate_urn"] or "")
        if c is not None and c.get("concept_id"):
            out.setdefault(c.get("concept_id"), []).append(r["subject_urn"])
    return out


def metric_vertices(g: GraphStore, ws: str) -> list[Vertex]:
    return sorted((c for c in g.vertices("Concept", ws) if c.get("concept_kind") == "metric"),
                  key=lambda c: c.get("concept_id", ""))


def rule_vertices(g: GraphStore, ws: str) -> list[Vertex]:
    return sorted((c for c in g.vertices("Concept", ws) if c.get("concept_kind") == "rule"),
                  key=lambda c: c.get("concept_id", ""))


def concept_by_id(g: GraphStore, ws: str, concept_id: str) -> Vertex | None:
    return next((c for c in g.vertices("Concept", ws) if c.get("concept_id") == concept_id), None)


GENERIC_WORDS = {"total", "average", "mean", "number", "count", "rate", "value", "amount", "share", "sum"}


def match_metrics(metrics: list[Vertex], question: str, abbr: dict[str, str], limit: int = 3) -> list[Vertex]:
    """Metrics whose name or a synonym is (mostly) contained in the question, best match first.

    At least one specific word (not "total", "average", ...) must match, so "average order value" does not
    drag in "order count" and "number of orders" still finds the order-count metric."""
    qlist = tokens(question, abbr)
    qtok = set(qlist)
    scored = []
    for m in metrics:
        best = 0.0
        for n in [m.get("name", ""), *(m.get("synonyms") or [])]:
            nt = set(tokens(n, abbr))
            hit = nt & qtok
            if not nt or not (hit - GENERIC_WORDS):
                continue
            best = max(best, len(hit) / len(nt) + (0.01 * len(nt) if hit == nt else 0))
        if best >= 0.67:
            matched = set()
            for n in [m.get("name", ""), *(m.get("synonyms") or [])]:
                nt = set(tokens(n, abbr))
                if nt and len(nt & qtok) / len(nt) >= 0.67:
                    matched |= nt & qtok
            first = min(qlist.index(w) for w in matched) if matched else 999  # earlier in the question wins ties
            scored.append((best, first, matched, m))
    # a metric matched only on words that a longer match already covers ("orders" inside "average order value")
    # is subsumed by that longer match
    kept = [(s, f, w, m) for s, f, w, m in scored
            if not any(w < w2 for _, _, w2, m2 in scored if m2 is not m)]
    return [m for _, _, _, m in sorted(kept, key=lambda x: (-x[0], x[1]))[:limit]]


# -- resolution -------------------------------------------------------------------------------------

def _mapped_fields(g: GraphStore, concept: Vertex, source: str | None,
                   pending: dict[str, list[str]] | None = None) -> list[tuple[Vertex, Vertex, bool]]:
    """(asset, field, tentative) triples whose field is mapped to the concept, optionally in one source.

    Accepted mappings win; when there are none, proposals waiting in the review queue are used and flagged."""

    def collect(field_urns: list[str], tentative: bool) -> list[tuple[Vertex, Vertex, bool]]:
        out = []
        for f_urn in field_urns:
            f = g.get(f_urn)
            if f is None or f.label != "Field":
                continue
            a_urn = q.asset_of(g, f.urn)
            a = g.get(a_urn) if a_urn else None
            if a is None or (source and a.get("source") != source):
                continue
            out.append((a, f, tentative))
        return out

    accepted = collect([e.src for e in g.in_edges(concept.urn, "MAPPED_TO") if e.props.get("status") in ACCEPTED],
                       False)
    if not pending:
        return accepted
    seen = {f.urn for _, f, _ in accepted}
    return accepted + [t for t in collect(pending.get(concept.get("concept_id", ""), []), True) if t[1].urn not in seen]


def _joinable(g: GraphStore, assets: list[str], max_hops: int = 3) -> tuple[bool, list[dict[str, str]]]:
    """Are the assets connected through key joins? Returns the join steps of a spanning set of paths."""
    if len(assets) <= 1:
        return True, []
    connected = {assets[0]}
    steps: list[dict[str, str]] = []
    pending = assets[1:]
    progress = True
    while pending and progress:
        progress = False
        for a in list(pending):
            for c in list(connected):
                path = q.join_path(g, a, c, max_hops=max_hops)
                if path is not None:
                    steps.extend(path)
                    connected.add(a)
                    pending.remove(a)
                    progress = True
                    break
    return not pending, steps


def _condition(g: GraphStore, step: dict[str, str]) -> str:
    la, lb = q.asset_of(g, step["left"]), q.asset_of(g, step["right"])
    ta = g.get(la).get("qualified_name") if la and g.get(la) else "?"
    tb = g.get(lb).get("qualified_name") if lb and g.get(lb) else "?"
    fa, fb = g.get(step["left"]), g.get(step["right"])
    return f"{ta}.{fa.get('name') if fa else '?'} = {tb}.{fb.get('name') if fb else '?'}"


def resolve_dimension(g: GraphStore, ws: str, concept_id: str, source: str, tables: list[str],
                      pending: dict[str, list[str]] | None = None, max_hops: int = 2
                      ) -> tuple[str, list[str], list[str]] | None:
    """A column for a dimension concept: in one of ``tables`` if possible, else on a table joinable to them.

    Returns (table.column, extra tables to join, join conditions) or None."""
    c = concept_by_id(g, ws, concept_id)
    if c is None:
        return None
    cands = _mapped_fields(g, c, source, pending)
    for a, f, _ in cands:
        if a.get("qualified_name") in tables:
            return f"{a.get('qualified_name')}.{f.get('name')}", [], []
    by_name = {a.get("qualified_name"): a.urn for a in g.vertices("Asset", ws) if a.get("source") == source}
    for a, f, _ in cands:
        for t in tables:
            t_urn = by_name.get(t)
            path = q.join_path(g, a.urn, t_urn, max_hops=max_hops) if t_urn else None
            if path is not None:
                extra, conds = [], []
                for st in path:
                    conds.append(_condition(g, st))
                    for side in (st["left"], st["right"]):
                        mid = q.asset_of(g, side)
                        name = g.get(mid).get("qualified_name") if mid and g.get(mid) else None
                        if name and name not in tables and name not in extra:
                            extra.append(name)
                return f"{a.get('qualified_name')}.{f.get('name')}", extra, conds
    return None


def resolve_metric(g: GraphStore, ws: str, metric: Vertex, source: str | None = None,
                   prefer_tables: set[str] | None = None,
                   pending: dict[str, list[str]] | None = None) -> ResolvedMetric:
    """Resolve one metric for a source. With ``source=None`` the source where most references resolve wins.

    ``pending`` (from ``pending_proposals``) lets a reference fall back to a mapping that is still in the review
    queue; such references are listed in ``tentative`` so an agent can say so."""
    expr = str(metric.get("expression") or "")
    filters = list(metric.get("filters") or [])
    refs: list[str] = []
    for text in [expr, *filters]:
        refs.extend(r for r in CONCEPT_REF.findall(text) if r not in refs)
    expr_refs = list(dict.fromkeys(CONCEPT_REF.findall(expr)))
    base = ResolvedMetric(metric.get("concept_id", ""), metric.get("name", ""), metric.get("description", ""),
                          metric.get("unit", ""), source, None, metric_urn=metric.urn)

    candidates: dict[str, list[tuple[Vertex, Vertex, bool]]] = {}
    for ref in refs:
        c = concept_by_id(g, ws, ref)
        candidates[ref] = _mapped_fields(g, c, source, pending) if c else []

    if source is None:  # pick the source that can resolve the most expression references
        by_source: dict[str, int] = {}
        for ref in expr_refs:
            for a, _, _ in candidates.get(ref, []):
                by_source[a.get("source")] = by_source.get(a.get("source"), 0) + 1
        if not by_source:
            base.missing = list(expr_refs)
            return base
        source = max(by_source, key=lambda s: by_source[s])
        return resolve_metric(g, ws, metric, source, prefer_tables, pending)

    missing = [r for r in expr_refs if not candidates.get(r)]
    if missing:
        base.missing = missing
        return base

    # Choose one (asset, field) per expression reference. In order of importance: a reference to
    # `Entity.attribute` should live on a table that *is* that entity (a foreign-key copy such as rtn.ord_ln_id
    # only counts the lines that were returned); fewest distinct tables; accepted over tentative mappings; the
    # tables the question already needs; base tables over derived ones. All chosen tables must be joinable.
    prefer = prefer_tables or set()
    options = [candidates[r] for r in expr_refs]

    def asset_entity(a: Vertex) -> str | None:
        m = q.accepted_mapping(g, a.urn)
        return m[0].get("concept_id") if m else None

    grain = str(metric.get("entity") or "")

    def copy_rank(ref: str, a: Vertex) -> int:
        """0: the table IS the referenced entity, or it is the metric's grain table carrying another entity's
        key (an order id on the sales fact); 1: the table's entity is unknown; 2: a foreign-key copy elsewhere
        (the returns table's copy of the order-line key would count only returned lines)."""
        ent, ref_entity = asset_entity(a), ref.split(".")[0]
        if ent == ref_entity or (ent == grain and ref_entity != grain):
            return 0
        return 1 if ent is None else 2

    # keep the search small: per reference, the most plausible 6 candidates (entity match first, accepted first)
    options = [sorted(o, key=lambda c: (copy_rank(ref, c[0]), c[2]))[:6]
               for ref, o in zip(expr_refs, options, strict=True)]
    best: tuple[tuple[int, ...], list[tuple[Vertex, Vertex, bool]], list[dict[str, str]]] | None = None
    for combo in itertools.islice(itertools.product(*options), 600):
        assets = list(dict.fromkeys(a.urn for a, _, _ in combo))
        ok, steps = _joinable(g, assets)
        if not ok:
            continue
        fk_copies = sum(copy_rank(ref, a) for ref, (a, _, _) in zip(expr_refs, combo, strict=True))
        derived = sum(1 for a, _, _ in combo if g.out_edges(a.urn, "DERIVED_FROM"))
        preferred = sum(1 for a, _, _ in combo if a.get("qualified_name") in prefer)
        tentative_n = sum(1 for _, _, t in combo if t)
        bridges = {q.asset_of(g, s) for st in steps for s in (st["left"], st["right"])} - set(assets)
        score = (fk_copies, len(assets) + len(bridges), tentative_n, -preferred, derived)
        if best is None or score < best[0]:
            best = (score, list(combo), steps)
    if best is None:
        base.missing = ["(no join path between the tables holding " + ", ".join(expr_refs) + ")"]
        return base
    _, chosen, steps = best

    columns: dict[str, str] = {}
    tables: list[str] = []
    for ref, (a, f, tentative) in zip(expr_refs, chosen, strict=True):
        columns[ref] = f"{a.get('qualified_name')}.{f.get('name')}"
        base.column_urns[ref] = f.urn
        if tentative:
            base.tentative.append(ref)
        if a.get("qualified_name") not in tables:
            tables.append(a.get("qualified_name"))
            base.table_urns.append(a.urn)
    joins: list[str] = []
    for st in steps:
        cond = _condition(g, st)
        if cond not in joins:
            joins.append(cond)
        for side in (st["left"], st["right"]):
            mid = q.asset_of(g, side)
            name = g.get(mid).get("qualified_name") if mid and g.get(mid) else None
            if name and name not in tables:
                tables.append(name)  # bridge table on the join path
                base.table_urns.append(mid)

    def substitute(text: str) -> str | None:
        out = text
        for ref in CONCEPT_REF.findall(text):
            col = columns.get(ref)
            if col is None:  # filter references something outside the chosen tables: try the chosen tables first
                for a, f, _ in candidates.get(ref, []):
                    if a.get("qualified_name") in tables:
                        col = f"{a.get('qualified_name')}.{f.get('name')}"
                        break
            if col is None:
                return None
            out = out.replace("{" + ref + "}", col)
        return out

    resolved_filters = [s for s in (substitute(f) for f in filters) if s]
    dims = []
    for d in metric.get("dimensions") or []:
        c = concept_by_id(g, ws, d)
        for a, f, _ in (_mapped_fields(g, c, source, pending) if c else []):
            if a.get("qualified_name") in tables:
                dims.append({"concept": d, "column": f"{a.get('qualified_name')}.{f.get('name')}"})
                break
    expression = substitute(expr)
    alias = base.metric_id.split(".", 1)[-1]
    # Start FROM the table that holds the metric's grain entity and LEFT JOIN the rest, so a ratio such as
    # returns / order lines keeps every order line in the denominator.
    grain = str(metric.get("entity") or "")
    first = next((t for t in tables if any(a.get("qualified_name") == t and asset_entity(a) == grain
                                            for a, _, _ in chosen)), tables[0])
    sql = f"SELECT {expression} AS {alias} FROM {first}"
    for t, cond in order_joins(first, tables, joins)[1:]:
        sql += f" LEFT JOIN {t} ON {cond}" if cond else f", {t}"
    if resolved_filters:
        sql += " WHERE " + " AND ".join(resolved_filters)
    base.expression, base.tables, base.joins, base.filters = expression, tables, joins, resolved_filters
    base.dimensions, base.columns, base.from_table, base.sql = dims, columns, first, sql
    return base


def rules_for(g: GraphStore, ws: str, concept_ids: set[str]) -> list[dict[str, Any]]:
    """Rules that constrain any of the given concepts; interactions fire only when all their subjects are present
    unless ``partial`` matches are wanted (they are returned flagged)."""
    out = []
    for r in rule_vertices(g, ws):
        subjects = set(r.get("subjects") or [])
        hit = subjects & concept_ids
        if not hit:
            continue
        out.append({"rule_id": r.get("concept_id"), "kind": r.get("rule_kind"), "severity": r.get("severity"),
                    "message": r.get("description"), "subjects": sorted(subjects), "matched": sorted(hit),
                    "complete": subjects <= concept_ids, "max": r.get("max"), "min": r.get("min"),
                    "unit": r.get("unit"), "population": r.get("population"), "source": r.get("source"),
                    "url": r.get("url")})
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    return sorted(out, key=lambda r: (order.get(r["severity"], 9), r["rule_id"]))


# -- helpers for metrics that are not (yet) installed ------------------------------------------------------------

def mapped_columns(g: GraphStore, concept: Vertex, source: str | None = None,
                   pending: dict[str, list[str]] | None = None) -> list[tuple[Vertex, Vertex, bool]]:
    """(asset, field, tentative) triples whose field holds a concept: accepted mappings, and with ``pending`` the
    proposals still in the review queue (flagged tentative). The public face of ``_mapped_fields``."""
    return _mapped_fields(g, concept, source, pending)


def as_vertex(metric: Any, ws: str = "", pack: str = "") -> Vertex:
    """A transient Concept vertex for a metric that is not installed, so ``resolve_metric`` can check a draft or
    an edit before it is written to a pack. ``metric`` is a ``kp.packs.loader.Metric`` or a dict in its shape."""
    get = metric.get if isinstance(metric, dict) else lambda k, d=None: getattr(metric, k, d)
    mid = str(get("id") or "draft")
    urn = f"urn:kp:{ws or 'draft'}:pack.{pack or 'draft'}:metric.{mid}"
    return Vertex(urn, "Concept", {"concept_id": f"Metric.{mid}", "concept_kind": "metric", "name": get("name", ""),
                                   "description": get("description", ""), "entity": get("entity") or "Metric",
                                   "expression": get("expression", ""), "filters": list(get("filters") or []),
                                   "dimensions": list(get("dimensions") or []), "unit": get("unit", ""),
                                   "synonyms": list(get("synonyms") or []), "pack": pack})
