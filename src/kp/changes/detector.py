"""Change detection: what a fresh catalog crawl adds, drops or retypes compared with the graph.

The platform re-crawls sources instead of listening to change data capture, so the diff is computed here: the
assets and fields a source had in the graph versus the ones the connector just emitted. Dropped vertices are
removed from the graph (nothing else references a column that no longer exists), and every change is recorded
so it can be listed, alerted on and explained. A change is *breaking* when something depends on what vanished:
a mapping to a business concept, a view or column derived from it, a join key that points at it, or a metric that
is computed from it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kp.common.events import Event, VertexUpsert
from kp.graph import queries as q
from kp.graph.base import GraphStore


@dataclass
class Change:
    kind: str  # added | dropped | retyped
    urn: str
    name: str
    label: str  # Asset | Field
    detail: dict[str, Any] = field(default_factory=dict)
    breaking: bool = False
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "urn": self.urn, "name": self.name, "label": self.label, "detail": self.detail,
                "breaking": self.breaking, "reasons": self.reasons}


def current_catalog(g: GraphStore, source_urn: str) -> dict[str, tuple[str, str, str | None]]:
    """urn -> (label, name, data_type) for every asset and field the source has in the graph now."""
    out: dict[str, tuple[str, str, str | None]] = {}
    for e in g.out_edges(source_urn, "HAS_ASSET"):
        a = g.get(e.dst)
        if a is None:
            continue
        out[a.urn] = ("Asset", a.get("qualified_name") or a.get("name"), None)
        for f in q.fields_of(g, a.urn):
            out[f.urn] = ("Field", f"{a.get('qualified_name') or a.get('name')}.{f.get('name')}", f.get("data_type"))
    return out


def discovered_catalog(events: list[Event]) -> dict[str, tuple[str, str, str | None]]:
    out: dict[str, tuple[str, str, str | None]] = {}
    names: dict[str, str] = {}
    for ev in events:
        p = ev.payload
        if isinstance(p, VertexUpsert) and p.label == "Asset":
            names[p.urn] = p.properties.get("qualified_name") or p.properties.get("name") or p.urn
            out[p.urn] = ("Asset", names[p.urn], None)
    for ev in events:
        p = ev.payload
        if isinstance(p, VertexUpsert) and p.label == "Field":
            asset_urn = p.urn.rsplit(".", 1)[0]
            out[p.urn] = ("Field", f"{names.get(asset_urn, asset_urn.split(':')[-1])}.{p.properties.get('name')}",
                          p.properties.get("data_type"))
    return out


def why_breaking(g: GraphStore, urn: str) -> list[str]:
    """What depends on a vertex that is about to disappear."""
    reasons: list[str] = []
    v = g.get(urn)
    if v is None:
        return reasons
    targets = [urn] + ([f.urn for f in q.fields_of(g, urn)] if v.label == "Asset" else [])
    for t in targets:
        for e in g.out_edges(t, "MAPPED_TO"):
            c = g.get(e.dst)
            if c is not None:
                reasons.append(f"{t.split(':')[-1]} is mapped to {c.get('concept_id')}"
                               + (" (approved by a steward)" if e.props.get("status") == "approved" else ""))
                for m in g.in_edges(c.urn, "RELATED_TO"):
                    mv = g.get(m.src)
                    if mv is not None and mv.get("concept_kind") == "metric" and m.props.get("relation") == "uses":
                        reasons.append(f"metric {mv.get('name')} is computed from {c.get('concept_id')}")
        for e in g.in_edges(t, "DERIVED_FROM"):
            reasons.append(f"{e.src.split(':')[-1]} is derived from {t.split(':')[-1]}")
        for e in g.in_edges(t, "REFERENCES"):
            reasons.append(f"{e.src.split(':')[-1]} joins to {t.split(':')[-1]}")
    return list(dict.fromkeys(reasons))


def diff(g: GraphStore, source_urn: str, events: list[Event]) -> list[Change]:
    before = current_catalog(g, source_urn)
    after = discovered_catalog(events)
    if not before:
        return []  # first crawl of this source: nothing to compare with
    changes: list[Change] = []
    for urn, (label, name, dtype) in after.items():
        if urn not in before:
            changes.append(Change("added", urn, name, label, {"data_type": dtype} if dtype else {}))
        elif label == "Field" and before[urn][2] and dtype and before[urn][2] != dtype:
            changes.append(Change("retyped", urn, name, label, {"from": before[urn][2], "to": dtype},
                                  breaking=bool(g.out_edges(urn, "MAPPED_TO")),
                                  reasons=["the column keeps its mapping but its type changed"]))
    dropped_assets = {u for u, (label, _, _) in before.items() if label == "Asset" and u not in after}
    for urn, (label, name, dtype) in before.items():
        if urn in after:
            continue
        if label == "Field" and urn.rsplit(".", 1)[0] in dropped_assets:
            continue  # reported through its asset
        reasons = why_breaking(g, urn)
        changes.append(Change("dropped", urn, name, label, {"data_type": dtype} if dtype else {},
                              breaking=bool(reasons), reasons=reasons))
    return changes
