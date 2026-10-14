"""Read-side traversals written against the GraphStore protocol, so they work on every backend."""

from __future__ import annotations

from collections import deque
from typing import Any

from kp.graph.base import GraphStore, Vertex


def asset_of(g: GraphStore, field_urn: str) -> str | None:
    e = g.in_edges(field_urn, "HAS_FIELD")
    return e[0].src if e else None


def fields_of(g: GraphStore, asset_urn: str) -> list[Vertex]:
    out = [g.get(e.dst) for e in g.out_edges(asset_urn, "HAS_FIELD")]
    vs = [v for v in out if v is not None]
    return sorted(vs, key=lambda v: (v.get("ordinal", 0), v.get("name", "")))


def accepted_mapping(g: GraphStore, urn: str) -> tuple[Vertex, dict[str, Any]] | None:
    best = None
    for e in g.out_edges(urn, "MAPPED_TO"):
        c = g.get(e.dst)
        if c and (best is None or e.props.get("confidence", 0) > best[1].get("confidence", 0)):
            best = (c, e.props)
    return best


def references(g: GraphStore, asset_urn: str) -> list[dict[str, Any]]:
    """Join keys leaving or entering an asset, as (from_field, to_field) pairs."""
    rows = []
    for f in fields_of(g, asset_urn):
        for e in g.out_edges(f.urn, "REFERENCES"):
            rows.append({"from": f.urn, "to": e.dst, "direction": "out", **_ref_props(e.props)})
        for e in g.in_edges(f.urn, "REFERENCES"):
            rows.append({"from": e.src, "to": f.urn, "direction": "in", **_ref_props(e.props)})
    return rows


def _ref_props(p: dict[str, Any]) -> dict[str, Any]:
    return {"origin": p.get("origin"), "confidence": p.get("confidence")}


def join_path(g: GraphStore, src_asset: str, dst_asset: str, max_hops: int = 5) -> list[dict[str, str]] | None:
    """Shortest chain of key joins between two assets (BFS over REFERENCES in both directions)."""
    if src_asset == dst_asset:
        return []
    prev: dict[str, tuple[str, dict[str, str]]] = {}
    seen = {src_asset}
    q: deque[tuple[str, int]] = deque([(src_asset, 0)])
    while q:
        cur, depth = q.popleft()
        if depth >= max_hops:
            continue
        for ref in references(g, cur):
            other_field = ref["to"] if ref["direction"] == "out" else ref["from"]
            nxt = asset_of(g, other_field)
            if nxt is None or nxt in seen:
                continue
            seen.add(nxt)
            prev[nxt] = (cur, {"left": ref["from"], "right": ref["to"]})
            if nxt == dst_asset:
                path, node = [], nxt
                while node != src_asset:
                    parent, step = prev[node]
                    path.append(step)
                    node = parent
                return list(reversed(path))
            q.append((nxt, depth + 1))
    return None


def lineage(g: GraphStore, urn: str, direction: str = "upstream", max_depth: int = 10) -> list[dict[str, Any]]:
    """Walk DERIVED_FROM edges. upstream = where this came from; downstream = what depends on it."""
    out: list[dict[str, Any]] = []
    seen = {urn}
    frontier = [(urn, 0)]
    while frontier:
        cur, d = frontier.pop()
        if d >= max_depth:
            continue
        edges = g.out_edges(cur, "DERIVED_FROM") if direction == "upstream" else g.in_edges(cur, "DERIVED_FROM")
        for e in edges:
            nxt = e.dst if direction == "upstream" else e.src
            out.append({"from": cur, "to": nxt, "depth": d + 1, "transform": e.props.get("transform")})
            if nxt not in seen:
                seen.add(nxt)
                frontier.append((nxt, d + 1))
    return out
