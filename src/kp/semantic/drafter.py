"""Knowledge drafting: a domain pack from an unknown schema, business metrics from the model (or from rules when
no model is configured), and the edits people make to metrics, glossary and ontology from the application.

Every write goes to the pack's files on disk (metrics.yaml, glossary.csv, ontology.yaml) and then through
``Platform.reload_pack``, so the graph is rebuilt from the same files a person could edit by hand: the files stay
the source of truth and the graph a projection of them. A metric is only ever written after it validated: its
references are concepts of the workspace, its expression parses, and it resolves to real columns on at least one
source through the mappings."""

from __future__ import annotations

import csv
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
import yaml
from pydantic import BaseModel, Field, ValidationError
from sqlglot import exp
from sqlglot.errors import SqlglotError

from kp.common.events import vertex_delete
from kp.common.text import split_identifier
from kp.common.urn import make_urn
from kp.graph.base import Vertex
from kp.packs.builder import draft_pack, write_glossary, write_metrics, write_ontology, write_pack
from kp.packs.loader import CONCEPT_REF, DomainPack, Entity, Metric, Term
from kp.platform import Platform, RunReport
from kp.semantic import metrics as sm

Progress = Callable[[str, float, dict[str, Any]], None]
SLUG = re.compile(r"^[a-z][a-z0-9_]*$")
MAX_DIMENSIONS = 4
# Attribute words that make a numeric column worth summing, and which of them mean money or a count.
MONEY_WORDS = {"amount", "amt", "price", "prc", "revenue", "rev", "cost", "net", "gross", "margin", "mrgn", "fee",
               "freight", "frt", "refund", "rfnd", "discount", "disc", "total", "tot", "sales", "sls"}
COUNT_WORDS = {"qty", "quantity", "units", "cnt"}
SUM_WORDS = MONEY_WORDS | COUNT_WORDS
UNIT_HINTS = {**{w: "currency" for w in MONEY_WORDS - {"total", "tot"}}, **{w: "count" for w in COUNT_WORDS},
              "pct": "ratio", "percent": "ratio", "rate": "ratio", "ratio": "ratio", "score": "score",
              "rating": "score", "day": "days", "days": "days", "hour": "hours", "hours": "hours"}
# Attribute words that make a column a sensible group-by (a code, a name, a status, a region...).
DIMENSION_WORDS = {"code", "cd", "name", "nm", "type", "status", "sts", "category", "cat", "segment", "seg",
                   "channel", "chnl", "country", "cntry", "state", "city", "region", "kind", "class", "group",
                   "method", "mthd", "reason", "rsn", "carrier", "flag", "flg", "department", "dept", "tier",
                   "level", "active", "actv"}
KEY_WORDS = {"id", "uid", "key", "pk", "identifier"}  # never a dimension
ID_WORDS = {"number", "no", "num", "ref", "sku", "tracking", "postal", "zip", "line", "line1", "email", "phone"}
NUMERIC_PATTERNS = {"integer", "decimal"}
NUMERIC_TYPES = ("int", "real", "num", "dec", "float", "double", "money")


class InvalidMetric(ValueError):
    """A metric that failed validation; ``errors`` says why and ``resolutions`` what each source could do."""

    def __init__(self, errors: list[str], resolutions: list[dict[str, Any]] | None = None) -> None:
        super().__init__("; ".join(errors))
        self.errors, self.resolutions = errors, resolutions or []


class MetricDraft(BaseModel):
    """One metric as the model proposes it (every field optional: validation sorts the good from the bad)."""

    id: str = ""
    name: str = ""
    description: str = ""
    expression: str = ""
    entity: str = ""
    dimensions: list[str] = Field(default_factory=list)
    unit: str = ""
    synonyms: list[str] = Field(default_factory=list)


class MetricDrafts(BaseModel):
    metrics: list[MetricDraft] = Field(default_factory=list)


@dataclass
class Validation:
    ok: bool
    errors: list[str] = field(default_factory=list)
    resolutions: list[dict[str, Any]] = field(default_factory=list)
    metric: Metric | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": list(self.errors), "resolutions": list(self.resolutions)}


@dataclass
class DraftResult:
    kept: list[Metric] = field(default_factory=list)
    dropped: list[dict[str, str]] = field(default_factory=list)
    drafted: int = 0
    how: str = "none"  # model | deterministic | none
    packs: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"how": self.how, "metrics_drafted": self.drafted, "metrics_kept": len(self.kept),
                "kept": [m.id for m in self.kept], "dropped": list(self.dropped), "packs": list(self.packs)}


# -- small helpers ------------------------------------------------------------------------------------------------

def slug(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower())).strip("_")


def plural(phrase: str) -> str:
    """'sale order line' -> 'sale order lines', 'category' -> 'categories', 'address' -> 'addresses'."""
    words = phrase.split()
    if not words:
        return phrase
    w = words[-1]
    if w.endswith(("s", "x", "z", "ch", "sh")):
        w += "es"
    elif w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        w = w[:-1] + "ies"
    else:
        w += "s"
    return " ".join([*words[:-1], w])


def _words(*names: str) -> set[str]:
    out: set[str] = set()
    for n in names:
        out |= set(split_identifier(n or ""))
    return out


def _normal(expression: str) -> str:
    return re.sub(r"\s+", "", expression).upper()


def _placeholders(text: str) -> str:
    return CONCEPT_REF.sub(lambda m: "ref_" + re.sub(r"\W", "_", m.group(1)), text)


def _pack_file(pack: DomainPack, key: str, default: str) -> Path:
    assert pack.root is not None, f"pack {pack.name} has no folder on disk"
    manifest = yaml.safe_load((pack.root / "pack.yaml").read_text(encoding="utf-8")) or {}
    return pack.root / str(manifest.get(key) or default)


def _read_metrics(pack: DomainPack) -> list[dict[str, Any]]:
    path = _pack_file(pack, "metrics", "metrics.yaml")
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = data.get("metrics", data) if isinstance(data, dict) else data
    return [dict(r) for r in (rows or []) if isinstance(r, dict)]


def _read_glossary(pack: DomainPack) -> list[dict[str, str]]:
    path = _pack_file(pack, "glossary", "glossary.csv")
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _metric_row(m: Metric) -> dict[str, Any]:
    return {"id": m.id, "name": m.name, "description": m.description, "synonyms": list(m.synonyms),
            "entity": m.entity, "expression": m.expression, "filters": list(m.filters),
            "dimensions": list(m.dimensions), "unit": m.unit}


def _pack_named(p: Platform, ws: str, name: str | None) -> DomainPack | None:
    return next((pk for pk in p.packs_for(ws) if pk.name == name), None)


def _concepts(p: Platform, ws: str) -> dict[str, Vertex]:
    return {str(c.get("concept_id")): c for c in p.graph.vertices("Concept", ws) if c.get("concept_id")}


def _sources(p: Platform, ws: str) -> list[str]:
    return sorted({str(a.get("source")) for a in p.graph.vertices("Asset", ws) if a.get("source")})


# -- validation ---------------------------------------------------------------------------------------------------

def _normalise(metric: dict[str, Any]) -> dict[str, Any]:
    d = {k: v for k, v in dict(metric or {}).items() if v is not None}
    d["id"] = slug(d.get("id") or d.get("name") or "")
    d["name"] = str(d.get("name") or "").strip() or d["id"].replace("_", " ").capitalize()
    d["expression"] = str(d.get("expression") or "").strip()
    d["entity"] = str(d.get("entity") or "").strip()
    d["unit"] = str(d.get("unit") or "").strip()
    d["description"] = str(d.get("description") or "").strip()
    for k in ("synonyms", "dimensions", "filters"):
        v = d.get(k) or []
        if isinstance(v, str):
            v = [s.strip() for s in v.split(",") if s.strip()]
        d[k] = [str(x).strip() for x in v if str(x).strip()]
    return d


def _parse_expression(expression: str) -> str | None:
    """None when the expression (with references replaced by identifiers) is one SQL expression; else why not."""
    ph = _placeholders(expression)
    if "{" in ph or "}" in ph:
        return "malformed concept reference: use {Entity.attribute}"
    try:
        parsed = sqlglot.parse_one(f"SELECT {ph}")
    except SqlglotError as exc:
        return f"expression does not parse: {str(exc).splitlines()[0][:160]}"
    if not isinstance(parsed, exp.Select) or len(parsed.expressions) != 1 or parsed.args.get("from"):
        return "expression must be a single SQL expression (no FROM, WHERE or several columns)"
    if parsed.find(exp.Subquery) is not None:
        return "expression must not contain a subquery"
    return None


def _validate(p: Platform, ws: str, metric: dict[str, Any], concepts: dict[str, Vertex] | None = None,
              pending: dict[str, list[str]] | None = None) -> Validation:
    d = _normalise(metric)
    errors: list[str] = []
    if not d["id"]:
        errors.append("id is required")
    elif not SLUG.match(d["id"]):
        errors.append(f"id {d['id']!r} must be a slug: lowercase letters, digits and underscores")
    if not d["expression"]:
        errors.append("expression is required")
    try:
        m = Metric.model_validate(d)
    except ValidationError as exc:
        errors.extend(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())
        return Validation(False, errors)
    concepts = concepts if concepts is not None else _concepts(p, ws)
    refs = m.refs
    if not refs:
        errors.append("expression references no concept: write attributes as {Entity.attribute}")
    for ref in refs:
        c = concepts.get(ref)
        if c is None:
            errors.append(f"unknown concept {ref!r}")
        elif c.get("concept_kind") != "attribute":
            errors.append(f"{ref!r} is {c.get('concept_kind')}, not an attribute")
    if m.expression:
        why = _parse_expression(m.expression)
        if why:
            errors.append(why)
    for f in m.filters:
        try:
            sqlglot.parse_one(f"SELECT 1 WHERE {_placeholders(f)}")
        except SqlglotError:
            errors.append(f"filter does not parse: {f!r}")
    for dim in m.dimensions:
        c = concepts.get(dim)
        if c is None or c.get("concept_kind") != "attribute":
            errors.append(f"dimension {dim!r} is not an attribute of the workspace")
    if m.entity:
        c = concepts.get(m.entity)
        if c is None or c.get("concept_kind") != "entity":
            errors.append(f"entity {m.entity!r} is not an entity of the workspace")
    elif refs:
        m = m.model_copy(update={"entity": refs[0].split(".")[0]})
    if errors:
        return Validation(False, errors, metric=m)
    pending = pending if pending is not None else sm.pending_proposals(p.ops, ws, p.graph)
    resolutions: list[dict[str, Any]] = []
    first_pack = (concepts.get(refs[0]) or Vertex("", "Concept")).get("pack") or ""
    probe = sm.as_vertex(m, ws, str(first_pack))
    for source in _sources(p, ws):
        r = sm.resolve_metric(p.graph, ws, probe, source, pending=pending)
        resolutions.append({"source": source, "sql_expression": r.expression, "tables": list(r.tables),
                            "missing": list(r.missing), "tentative": list(r.tentative), "sql": r.sql})
    good = [r for r in resolutions if r["sql_expression"] and not r["missing"]]
    if not good:
        missing = min((r["missing"] for r in resolutions), key=len, default=refs)
        errors.append(("does not resolve on any source: no mapped column for " + ", ".join(missing))
                      if resolutions else "the workspace has no sources to resolve the metric on")
    return Validation(not errors, errors, resolutions, m)


def validate_metric(p: Platform, ws: str, metric: dict[str, Any]) -> dict[str, Any]:
    """Check a metric as a person typed it: ``{"ok", "errors": [...], "resolutions": [{"source", "sql_expression",
    "tables", "missing", "tentative", "sql"}]}``. ``ok`` needs every reference to be an attribute concept of the
    workspace, an expression that parses, dimensions that are attributes, and a resolution with nothing missing
    on at least one source (a mapping still in review counts, flagged ``tentative``)."""
    return _validate(p, ws, metric).as_dict()


# -- the model's input: entities, attributes and what their columns hold ------------------------------------------

@dataclass
class _Context:
    p: Platform
    ws: str
    packs: list[DomainPack]
    pending: dict[str, list[str]]
    concepts: dict[str, Vertex] = field(default_factory=dict)
    _fields: dict[str, list[tuple[Vertex, Vertex, bool]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.concepts = _concepts(self.p, self.ws)

    def pack_of_entity(self, entity_id: str) -> DomainPack | None:
        for pk in self.packs:
            if any(e.id == entity_id for e in pk.entities):
                return pk
        return _pack_named(self.p, self.ws, (self.concepts.get(entity_id) or Vertex("", "")).get("pack"))

    def fields(self, concept_id: str) -> list[tuple[Vertex, Vertex, bool]]:
        if concept_id not in self._fields:
            c = self.concepts.get(concept_id)
            self._fields[concept_id] = sm.mapped_columns(self.p.graph, c, None, self.pending) if c else []
        return self._fields[concept_id]

    def profiles(self, concept_id: str) -> list[dict[str, Any]]:
        return [dict(f.get("profile") or {}) | {"data_type": f.get("data_type"), "sensitivity": f.get("sensitivity")}
                for _, f, _ in self.fields(concept_id)]

    def numeric(self, concept_id: str) -> bool:
        for prof in self.profiles(concept_id):
            if prof.get("pattern") in NUMERIC_PATTERNS:
                return True
            if prof.get("pattern") in (None, "empty") and any(t in str(prof.get("data_type") or "").lower()
                                                            for t in NUMERIC_TYPES):
                return True
        return False

    def personal(self, concept_id: str) -> bool:
        return any(prof.get("sensitivity") == "pii" for prof in self.profiles(concept_id))

    def dimension_like(self, entity: Entity, attr: Any) -> bool:
        cid = f"{entity.id}.{attr.id}"
        if attr.key or self.personal(cid):
            return False
        words = _words(attr.id, attr.name, *attr.synonyms)
        if words & KEY_WORDS:
            return False
        if words & ID_WORDS and not (words & DIMENSION_WORDS - {"code", "cd", "name", "nm"}):
            return False
        profs = self.profiles(cid)
        if profs and all(pr.get("pattern") in {"code", "boolean"} for pr in profs):
            return True
        if profs and all(pr.get("pattern") in {"email", "phone", "date", "hex_id"} for pr in profs):
            return False
        if words & DIMENSION_WORDS:
            counts = [pr.get("distinct_count") for pr in profs if pr.get("distinct_count") is not None]
            return not counts or min(counts) <= 500
        return False

    def dimensions_for(self, pack: DomainPack, entity: Entity) -> list[str]:
        """Code- and name-like attributes of the entity, then of the entities one relation away, at most four."""
        out = [f"{entity.id}.{a.id}" for a in entity.attributes if self.dimension_like(entity, a)]
        # the entities this one points at (its parents: the order of a line) before the ones pointing at it
        parents = [r.to for r in pack.relations if r.from_ == entity.id and r.to != entity.id]
        children = [r.from_ for r in pack.relations if r.to == entity.id and r.from_ != entity.id]
        neighbours = list(dict.fromkeys([*parents, *children]))
        by_id = {e.id: e for e in pack.entities}
        for n in neighbours:
            e = by_id.get(n)
            if e is None:
                continue
            out.extend(f"{e.id}.{a.id}" for a in e.attributes
                       if self.dimension_like(e, a) and (_words(a.id) & {"name", "nm", "code", "cd"}))
        return list(dict.fromkeys(d for d in out if d in self.concepts))[:MAX_DIMENSIONS]

    def unit_hint(self, attr: Any) -> str:
        for w in [*attr.id.split("_"), *split_identifier(attr.name)]:
            if w in UNIT_HINTS:
                return UNIT_HINTS[w]
        return ""

    def column_summary(self, asset: Vertex, f: Vertex, tentative: bool) -> str:
        prof = f.get("profile") or {}
        pat = prof.get("pattern") or str(f.get("data_type") or "").lower() or "unknown"
        bits = [f"{asset.get('qualified_name')}.{f.get('name')}" + (" (mapping in review)" if tentative else ""),
                str(pat)]
        if (f.get("sensitivity") or prof.get("sensitivity")) == "pii":
            bits.append("personal data")
        elif pat in {"code", "boolean"} and prof.get("top_values"):
            bits.append("values: " + ", ".join(str(v) for v in prof["top_values"][:6]))
        elif pat in NUMERIC_PATTERNS and prof.get("min") is not None:
            bits.append(f"range {prof.get('min')}..{prof.get('max')}")
        if prof.get("distinct_count") is not None:
            bits.append(f"{prof['distinct_count']} distinct")
        return "; ".join(bits)

    def entities_text(self) -> str:
        lines: list[str] = []
        for pk in self.packs:
            for e in pk.entities:
                tables = sorted({str(a.get("qualified_name")) for at in e.attributes
                                 for a, _, _ in self.fields(f"{e.id}.{at.id}")})
                lines.append(f"## {e.id} ({e.name}): {e.description or ''}"
                             + (f" Tables: {', '.join(tables[:4])}." if tables else " (no mapped table yet)"))
                for a in e.attributes:
                    cid = f"{e.id}.{a.id}"
                    cols = [self.column_summary(asset, f, t) for asset, f, t in self.fields(cid)[:2]]
                    hint = self.unit_hint(a)
                    lines.append(f"- {{{cid}}}: {a.name}" + (" (key)" if a.key else "")
                                 + (f": {a.description}" if a.description else "")
                                 + (f"; unit hint: {hint}" if hint else "")
                                 + ("; columns: " + " | ".join(cols) if cols else "; not mapped to any column"))
        return "\n".join(lines) or "(no entities)"

    def relations_text(self) -> str:
        rows = [f"{r.from_} -{r.relation}-> {r.to}" for pk in self.packs for r in pk.relations]
        return "\n".join(rows) or "(none)"


# -- deterministic drafts (no model, or the model returned nothing) ----------------------------------------------

def deterministic_drafts(ctx: _Context) -> list[dict[str, Any]]:
    """Counts of key entities and sums of amount-like numeric attributes, with code/name-like dimensions."""
    out: list[dict[str, Any]] = []
    for pk in ctx.packs:
        for e in pk.entities:
            dims = ctx.dimensions_for(pk, e)
            key = next((a for a in e.attributes if a.key), None)
            noun = plural(e.name.lower())
            if key is not None:
                name = f"Number of {noun}"
                out.append({"id": slug(name), "name": name, "entity": e.id, "unit": "count", "dimensions": dims,
                            "expression": f"COUNT(DISTINCT {{{e.id}.{key.id}}})",
                            "description": f"Number of distinct {noun}, counted by {key.name.lower()}.",
                            "synonyms": [f"{e.name.lower()} count", f"count of {noun}"], "_entity_name": e.name})
            for a in e.attributes:
                cid = f"{e.id}.{a.id}"
                words = _words(a.id, *a.synonyms)
                if a.key or not (words & SUM_WORDS) or words & {"id", "uid", "key"} or not ctx.numeric(cid):
                    continue
                unit = "currency" if words & (MONEY_WORDS - {"total", "tot"}) else ""
                if not unit and words & COUNT_WORDS:
                    unit = "count"
                name = f"Total {a.name.lower()}"
                out.append({"id": slug(name), "name": name, "entity": e.id, "unit": unit, "dimensions": dims,
                            "expression": f"SUM({{{cid}}})",
                            "description": f"Sum of {a.name.lower()} over all {noun}.",
                            "synonyms": [f"sum of {a.name.lower()}"], "_entity_name": e.name})
    # the same attribute name on two entities (unit price on products and on order lines): say which
    names = Counter(d["name"] for d in out)
    for d in out:
        if names[d["name"]] > 1:
            d["name"] = f"{d['name']} of {plural(d['_entity_name'].lower())}"
            d["id"] = slug(d["name"])
    for d in out:
        d.pop("_entity_name", None)
    return out


# -- drafting metrics ---------------------------------------------------------------------------------------------

def _clean_proposal(d: dict[str, Any], ctx: _Context) -> dict[str, Any]:
    """Model proposals are cheap to tidy: unknown dimensions are dropped rather than failing the whole metric."""
    d = _normalise(d)
    d["dimensions"] = [x for x in d["dimensions"]
                       if (ctx.concepts.get(x) or Vertex("", "")).get("concept_kind") == "attribute"][:MAX_DIMENSIONS]
    d["synonyms"] = [s for s in d["synonyms"] if s.lower() != d["name"].lower()][:4]
    return d


def _draft(p: Platform, ws: str, packs: list[DomainPack], progress: Progress | None = None) -> DraftResult:
    t0 = time.perf_counter()
    res = DraftResult()
    if not packs:
        if progress:
            progress("draft_metrics", round(time.perf_counter() - t0, 3), {"how": "none", "drafted": 0, "kept": 0,
                                                                            "note": "no pack to draft for"})
        return res
    pending = sm.pending_proposals(p.ops, ws, p.graph)
    ctx = _Context(p, ws, packs, pending)
    existing = {m.id: m for pk in p.packs_for(ws) for m in pk.metrics}
    seen_ids = set(existing)
    seen_exprs = {_normal(m.expression): m.id for m in existing.values()}

    proposals: list[dict[str, Any]] = []
    gateway = p.gateway(ws)
    if gateway.provider is not None:
        existing_text = "; ".join(f"{m.name} = {m.expression}" for m in existing.values()) or "(none)"
        answer = gateway.complete("draft_metrics", {
            "workspace": ws, "pack": ", ".join(pk.ref for pk in packs), "entities": ctx.entities_text(),
            "relations": ctx.relations_text(), "existing": existing_text},
            MetricDrafts, fallback=lambda: MetricDrafts())
        proposals = [_clean_proposal(m.model_dump(), ctx) for m in answer.value.metrics]
        res.how = "model" if proposals else "deterministic"
    else:
        res.how = "deterministic"
    if not proposals:
        proposals = deterministic_drafts(ctx)
    res.drafted = len(proposals)

    by_pack: dict[str, list[Metric]] = {}
    for d in proposals:
        v = _validate(p, ws, d, ctx.concepts, pending)
        if not v.ok or v.metric is None:
            res.dropped.append({"id": str(d.get("id") or d.get("name") or "?"), "reason": "; ".join(v.errors)})
            continue
        m = v.metric
        if m.id in seen_ids:
            res.dropped.append({"id": m.id, "reason": "a metric with this id already exists"})
            continue
        key = _normal(m.expression)
        if key in seen_exprs:
            res.dropped.append({"id": m.id, "reason": f"same formula as metric {seen_exprs[key]!r}"})
            continue
        owner = ctx.pack_of_entity(m.refs[0].split(".")[0])
        if owner is None or owner.name not in {pk.name for pk in packs}:
            res.dropped.append({"id": m.id, "reason": f"{m.refs[0]} belongs to a pack that is not being drafted"})
            continue
        seen_ids.add(m.id)
        seen_exprs[key] = m.id
        res.kept.append(m)
        by_pack.setdefault(owner.name, []).append(m)

    for name, ms in by_pack.items():
        pack = next(pk for pk in packs if pk.name == name)
        rows = _read_metrics(pack)
        have = {r.get("id") for r in rows}
        rows.extend(_metric_row(m) for m in ms if m.id not in have)  # never overwrite a person's metric
        write_metrics(rows, _pack_file(pack, "metrics", "metrics.yaml"))
        p.reload_pack(ws, name)
        res.packs.append(name)
    if progress:
        progress("draft_metrics", round(time.perf_counter() - t0, 3),
                 {"how": res.how, "drafted": res.drafted, "kept": len(res.kept), "packs": list(res.packs),
                  "dropped": list(res.dropped)})
    return res


def draft_metrics(p: Platform, ws: str, progress: Progress | None = None) -> list[Metric]:
    """Draft business metrics for every installed pack of the workspace and write the ones that validate to the
    pack's metrics.yaml (existing metrics are kept; an id or a formula that already exists is skipped). With a
    model configured the proposals come from the ``draft_metrics`` prompt; otherwise, or when the model returns
    nothing, from deterministic rules. Returns the metrics that were kept."""
    return _draft(p, ws, p.packs_for(ws), progress).kept


def redraft_metrics(p: Platform, ws: str, by: str, progress: Progress | None = None) -> dict[str, Any]:
    """``draft_metrics`` for a background job: the summary a run row can show."""
    res = _draft(p, ws, p.packs_for(ws), progress)
    p.index(ws, RunReport(ws, on_stage=progress))
    p.graph.save()
    p.ops.audit(by, "knowledge.draft_metrics", workspace_id=ws, details=res.as_dict())
    return res.as_dict()


# -- setup: pack, mapping, metrics in one go ----------------------------------------------------------------------

def setup_knowledge(p: Platform, ws: str, by: str, progress: Progress | None = None) -> dict[str, Any]:
    """Give a workspace its knowledge layer. Without a pack: draft one from the ingested schema (named after the
    workspace, written to the local packs folder), install it, map the columns, draft metrics, index. With packs
    already installed: keep the ontology and only draft metrics for the packs that have none.
    ``progress(stage, seconds, details)`` is called after every step, like the pipeline's."""
    report = RunReport(ws, on_stage=progress)
    packs = p.packs_for(ws)
    pack_name = packs[0].name if packs else ws
    drafted_pack = False
    if not packs:
        t0 = time.perf_counter()
        draft = draft_pack(p.graph, ws, ws, p.abbreviations(ws))
        out = write_pack(draft, p.settings.local_packs_dir() / ws)
        report.add("draft_pack", t0, pack=ws, path=str(out), entities=len(draft["ontology"]["entities"]),
                   relations=len(draft["ontology"]["relations"]), summary=list(draft["report"]["summary"]))
        t0 = time.perf_counter()
        pack = p.install_pack(ws, ws)
        report.add("install_pack", t0, pack=pack.ref, concepts=sum(1 for _ in pack.concepts()))
        p.map(ws, report)
        targets = [pack]
        drafted_pack = True
    else:
        targets = [pk for pk in packs if not pk.metrics]
    res = _draft(p, ws, targets, progress)
    p.index(ws, report)
    p.graph.save()
    packs = p.packs_for(ws)
    out = {"pack": pack_name, "drafted_pack": drafted_pack, "packs": [pk.name for pk in packs],
           "entities": sum(len(pk.entities) for pk in packs), "metrics_drafted": res.drafted,
           "metrics_kept": len(res.kept), "dropped": list(res.dropped),
           "stages": [s.stage for s in report.stages]}
    p.ops.audit(by, "knowledge.setup", workspace_id=ws, details={k: v for k, v in out.items() if k != "dropped"})
    return out


# -- editing metrics ----------------------------------------------------------------------------------------------

def _pack_with_metric(p: Platform, ws: str, metric_id: str) -> tuple[DomainPack, list[dict[str, Any]]] | None:
    for pk in p.packs_for(ws):
        rows = _read_metrics(pk)
        if any(r.get("id") == metric_id for r in rows):
            return pk, rows
    return None


def save_metric(p: Platform, ws: str, metric: dict[str, Any]) -> Metric:
    """Validate a metric and write it to the pack that owns it: the pack where its id already lives, else the
    pack of its first referenced entity. Then the pack is reloaded so the graph shows it. Raises
    ``InvalidMetric`` (with ``errors``) when it does not validate."""
    v = _validate(p, ws, metric)
    if not v.ok or v.metric is None:
        raise InvalidMetric(v.errors, v.resolutions)
    m = v.metric
    found = _pack_with_metric(p, ws, m.id)
    if found is not None:
        pack, rows = found
    else:
        entity = m.refs[0].split(".")[0]
        c = sm.concept_by_id(p.graph, ws, entity)
        pack = _pack_named(p, ws, c.get("pack") if c else None) or next(iter(p.packs_for(ws)), None)
        if pack is None:
            raise InvalidMetric([f"no installed pack owns {entity}"])
        rows = _read_metrics(pack)
    row = _metric_row(m)
    idx = next((i for i, r in enumerate(rows) if r.get("id") == m.id), None)
    if idx is None:
        rows.append(row)
    else:
        rows[idx] = {**rows[idx], **row}
    write_metrics(rows, _pack_file(pack, "metrics", "metrics.yaml"))
    p.reload_pack(ws, pack.name)
    return m


def delete_metric(p: Platform, ws: str, metric_id: str) -> dict[str, Any]:
    """Remove a metric from its pack's metrics.yaml (and glossary terms that pointed at it), delete its Concept
    vertex, and reload the pack. Raises ``KeyError`` when no installed pack has it."""
    mid = metric_id.removeprefix("Metric.")
    found = _pack_with_metric(p, ws, mid)
    if found is None:
        raise KeyError(f"metric {mid!r} not found in the installed packs")
    pack, rows = found
    write_metrics([r for r in rows if r.get("id") != mid], _pack_file(pack, "metrics", "metrics.yaml"))
    glossary = _read_glossary(pack)
    orphaned = [t for t in glossary if t.get("concept") == f"Metric.{mid}"]
    if orphaned:
        write_glossary([t for t in glossary if t not in orphaned], _pack_file(pack, "glossary", "glossary.csv"))
    producer = f"pack.{pack.name}"
    events = [vertex_delete(ws, producer, pack.concept_urn(ws, f"Metric.{mid}"))]
    events += [vertex_delete(ws, producer, make_urn(ws, producer, "term", t["term"])) for t in orphaned]
    p.publish(events)
    p.drain()
    p.reload_pack(ws, pack.name)
    return {"deleted": mid, "pack": pack.name, "terms_removed": [t["term"] for t in orphaned]}


# -- glossary and ontology edits ----------------------------------------------------------------------------------

def _pack_of_concept(p: Platform, ws: str, concept_id: str, kinds: set[str] | None = None
                     ) -> tuple[Vertex, DomainPack]:
    c = sm.concept_by_id(p.graph, ws, concept_id)
    if c is None or (kinds and c.get("concept_kind") not in kinds):
        raise KeyError(f"{concept_id!r} is not a {' or '.join(sorted(kinds)) if kinds else 'concept'} of {ws}")
    pack = _pack_named(p, ws, c.get("pack"))
    if pack is None or pack.root is None:
        raise KeyError(f"the pack of {concept_id!r} is not installed in {ws}")
    return c, pack


def save_term(p: Platform, ws: str, term: str, definition: str, concept: str) -> Term:
    """Add (or redefine) a glossary term pointing at a concept; written to the glossary.csv of the concept's
    pack, then the pack is reloaded."""
    term = term.strip()
    if not term:
        raise ValueError("term is required")
    _, pack = _pack_of_concept(p, ws, concept)
    rows = _read_glossary(pack)
    row = {"term": term, "definition": definition.strip(), "concept": concept}
    idx = next((i for i, r in enumerate(rows) if (r.get("term") or "").lower() == term.lower()), None)
    if idx is None:
        rows.append(row)
    else:
        rows[idx] = row
    write_glossary(rows, _pack_file(pack, "glossary", "glossary.csv"))
    p.reload_pack(ws, pack.name)
    return Term(**row)


def _edit_ontology(p: Platform, ws: str, pack: DomainPack, edit: Callable[[dict[str, Any]], dict[str, Any]]
                   ) -> dict[str, Any]:
    path = _pack_file(pack, "ontology", "ontology.yaml")
    onto = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    changed = edit(onto)
    write_ontology(onto, path)
    p.reload_pack(ws, pack.name)
    return changed


def _apply(row: dict[str, Any], name: str | None, description: str | None, synonyms: list[str] | None) -> None:
    if name is not None and name.strip():
        row["name"] = name.strip()
    if description is not None:
        row["description"] = description.strip()
    if synonyms is not None:
        row["synonyms"] = [s.strip() for s in synonyms if s and s.strip()]


def update_entity(p: Platform, ws: str, entity_id: str, name: str | None = None, description: str | None = None,
                  synonyms: list[str] | None = None) -> dict[str, Any]:
    """Rename or describe an entity in its pack's ontology.yaml (ids never change), then reload the pack."""
    _, pack = _pack_of_concept(p, ws, entity_id, {"entity"})

    def edit(onto: dict[str, Any]) -> dict[str, Any]:
        e = next((x for x in onto.get("entities", []) if x.get("id") == entity_id), None)
        if e is None:
            raise KeyError(f"entity {entity_id!r} not in {pack.name}/ontology.yaml")
        _apply(e, name, description, synonyms)
        return {k: v for k, v in e.items() if k != "attributes"} | {"attributes": len(e.get("attributes") or [])}

    return _edit_ontology(p, ws, pack, edit)


def update_attribute(p: Platform, ws: str, attr_id: str, name: str | None = None, description: str | None = None,
                     synonyms: list[str] | None = None) -> dict[str, Any]:
    """Rename or describe an attribute (``Order.channel``) in its pack's ontology.yaml, then reload the pack."""
    if "." not in attr_id:
        raise KeyError(f"attribute id must look like Entity.attribute, got {attr_id!r}")
    _, pack = _pack_of_concept(p, ws, attr_id, {"attribute"})
    entity_id, aid = attr_id.split(".", 1)

    def edit(onto: dict[str, Any]) -> dict[str, Any]:
        e = next((x for x in onto.get("entities", []) if x.get("id") == entity_id), None)
        a = next((x for x in (e or {}).get("attributes", []) if x.get("id") == aid), None)
        if a is None:
            raise KeyError(f"attribute {attr_id!r} not in {pack.name}/ontology.yaml")
        _apply(a, name, description, synonyms)
        return dict(a) | {"concept_id": attr_id}

    return _edit_ontology(p, ws, pack, edit)


# -- the overview the application shows ---------------------------------------------------------------------------

def knowledge_overview(p: Platform, ws: str) -> dict[str, Any]:
    """Packs, concepts, entities with their mapped columns, metrics with where they resolve, glossary, and the
    draft report of a locally drafted pack."""
    g = p.graph
    packs = p.packs_for(ws)
    local = p.settings.local_packs_dir().resolve()
    pending = sm.pending_proposals(p.ops, ws, g)
    sources = _sources(p, ws)
    concepts = _concepts(p, ws)

    def origin(pk: DomainPack) -> str:
        try:
            return "local" if pk.root and pk.root.resolve().is_relative_to(local) else "shared"
        except (OSError, ValueError):
            return "shared"

    def mapped_to(cid: str) -> list[str]:
        c = concepts.get(cid)
        if c is None:
            return []
        cols = [f"{a.get('qualified_name')}.{f.get('name')}" for a, f, _ in sm.mapped_columns(g, c)]
        return sorted(dict.fromkeys(cols))

    counts: Counter[str] = Counter(str(c.get("concept_kind")) for c in concepts.values())
    mapped_fields = sum(1 for f in g.vertices("Field", ws)
                        if any(e.props.get("status") in sm.ACCEPTED for e in g.out_edges(f.urn, "MAPPED_TO")))
    entities = [{"id": e.id, "name": e.name, "description": e.description, "synonyms": list(e.synonyms),
                 "pack": pk.name,
                 "attributes": [{"id": f"{e.id}.{a.id}", "name": a.name, "description": a.description,
                                 "key": a.key, "synonyms": list(a.synonyms), "mapped_to": mapped_to(f"{e.id}.{a.id}")}
                                for a in e.attributes]}
                for pk in packs for e in pk.entities]
    metrics = []
    for pk in packs:
        for m in pk.metrics:
            v = sm.concept_by_id(g, ws, m.concept_id) or sm.as_vertex(m, ws, pk.name)
            ok_sources = [s for s in sources if (r := sm.resolve_metric(g, ws, v, s, pending=pending)).expression
                          and not r.missing]
            metrics.append({"id": m.id, "name": m.name, "description": m.description, "synonyms": list(m.synonyms),
                            "expression": m.expression, "filters": list(m.filters), "dimensions": list(m.dimensions),
                            "unit": m.unit, "entity": m.entity, "pack": pk.name, "resolves": bool(ok_sources),
                            "sources": ok_sources})
    glossary = [{"term": t.term, "definition": t.definition, "concept": t.concept, "pack": pk.name}
                for pk in packs for t in pk.glossary]
    draft_report = None
    for pk in packs:
        if pk.root and (pk.root / "DRAFT_REPORT.md").exists():
            draft_report = (pk.root / "DRAFT_REPORT.md").read_text(encoding="utf-8")
            break
    return {"workspace": ws,
            "packs": [{"name": pk.name, "version": pk.version, "description": pk.description, "origin": origin(pk),
                       "root": str(pk.root) if pk.root else None, "entities": len(pk.entities),
                       "metrics": len(pk.metrics), "glossary": len(pk.glossary), "rules": len(pk.rules)}
                      for pk in packs],
            "concepts": {k: counts.get(k, 0) for k in ("entity", "attribute", "metric", "rule")},
            "mapped_fields": mapped_fields, "pending_reviews": p.ops.review_counts(ws).get("pending", 0),
            "sources": sources, "entities": entities, "metrics": metrics, "glossary": glossary,
            "draft_report": draft_report}
