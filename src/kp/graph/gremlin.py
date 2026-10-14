"""JanusGraph (or any TinkerPop server) adapter.

Vertices are addressed by the `urn` property, which deploy/janusgraph/schema.groovy indexes uniquely.
Nested property values are JSON-encoded because Gremlin properties are scalars."""

from __future__ import annotations

import json
from typing import Any

from kp.graph.base import Edge, Vertex

_JSON_PREFIX = "__json__:"


def _enc(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return _JSON_PREFIX + json.dumps(v, default=str)


def _dec(v: Any) -> Any:
    if isinstance(v, list) and len(v) == 1:
        v = v[0]
    if isinstance(v, str) and v.startswith(_JSON_PREFIX):
        return json.loads(v[len(_JSON_PREFIX):])
    return v


class GremlinGraph:  # pragma: no cover - exercised against docker-compose, not in unit tests
    def __init__(self, url: str) -> None:
        from gremlin_python.driver.driver_remote_connection import DriverRemoteConnection
        from gremlin_python.process.anonymous_traversal import traversal

        self._conn = DriverRemoteConnection(url, "g")
        self.g = traversal().with_remote(self._conn)

    def upsert_vertex(self, urn: str, label: str, props: dict[str, Any]) -> None:
        from gremlin_python.process.graph_traversal import __

        t = self.g.V().has("urn", urn).fold().coalesce(
            __.unfold(), __.add_v(label).property("urn", urn))
        for k, v in props.items():
            if v is not None:
                t = t.property(k, _enc(v))
        t.iterate()

    def upsert_edge(self, src: str, label: str, dst: str, props: dict[str, Any]) -> None:
        from gremlin_python.process.graph_traversal import __

        t = (self.g.V().has("urn", src).as_("a").V().has("urn", dst)
             .coalesce(__.in_e(label).where(__.out_v().as_("a")), __.add_e(label).from_("a")))
        for k, v in props.items():
            if v is not None:
                t = t.property(k, _enc(v))
        t.iterate()

    def delete_vertex(self, urn: str) -> None:
        self.g.V().has("urn", urn).drop().iterate()

    def delete_edge(self, src: str, label: str, dst: str) -> None:
        from gremlin_python.process.graph_traversal import __

        self.g.V().has("urn", src).out_e(label).where(__.in_v().has("urn", dst)).drop().iterate()

    def _vertex(self, vm: dict) -> Vertex:
        props = {str(k): _dec(v) for k, v in vm.items() if str(k) not in ("T.id", "T.label", "id", "label")}
        label = next((v for k, v in vm.items() if str(k) in ("T.label", "label")), "")
        return Vertex(urn=props.pop("urn"), label=str(label), props=props)

    def get(self, urn: str) -> Vertex | None:
        rows = self.g.V().has("urn", urn).value_map(True).to_list()
        return self._vertex(rows[0]) if rows else None

    def vertices(self, label: str | None = None, workspace: str | None = None) -> list[Vertex]:
        t = self.g.V()
        if label:
            t = t.has_label(label)
        if workspace:
            from gremlin_python.process.traversal import TextP
            t = t.has("urn", TextP.starting_with(f"urn:kp:{workspace}:"))
        return [self._vertex(r) for r in t.value_map(True).to_list()]

    def _edges(self, urn: str, label: str | None, direction: str) -> list[Edge]:
        from gremlin_python.process.graph_traversal import __

        t = self.g.V().has("urn", urn)
        t = t.out_e(label) if direction == "out" and label else t.out_e() if direction == "out" else (
            t.in_e(label) if label else t.in_e())
        rows = t.project("label", "src", "dst", "props").by(__.label()).by(__.out_v().values("urn")).by(
            __.in_v().values("urn")).by(__.value_map()).to_list()
        return [Edge(r["src"], r["label"], r["dst"], {k: _dec(v) for k, v in r["props"].items()}) for r in rows]

    def out_edges(self, urn: str, label: str | None = None) -> list[Edge]:
        return self._edges(urn, label, "out")

    def in_edges(self, urn: str, label: str | None = None) -> list[Edge]:
        return self._edges(urn, label, "in")

    def save(self) -> None:
        return None  # durable by design

    def close(self) -> None:
        self._conn.close()
