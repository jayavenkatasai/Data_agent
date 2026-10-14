"""Dict-backed graph with JSON snapshots. Used for local development, tests and small deployments."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from kp.common.urn import workspace_of
from kp.graph.base import Edge, Vertex


class MemoryGraph:
    def __init__(self, snapshot_path: Path | None = None) -> None:
        self._v: dict[str, Vertex] = {}
        self._out: dict[str, dict[tuple[str, str], Edge]] = {}
        self._in: dict[str, dict[tuple[str, str], Edge]] = {}
        self._lock = threading.RLock()
        self._path = snapshot_path
        if snapshot_path and snapshot_path.exists():
            self._load(snapshot_path)

    def upsert_vertex(self, urn: str, label: str, props: dict[str, Any]) -> None:
        with self._lock:
            v = self._v.get(urn)
            if v is None:
                self._v[urn] = Vertex(urn, label, dict(props))
                self._out.setdefault(urn, {})
                self._in.setdefault(urn, {})
            else:
                v.props.update(props)

    def upsert_edge(self, src: str, label: str, dst: str, props: dict[str, Any]) -> None:
        with self._lock:
            key_out, key_in = (label, dst), (label, src)
            e = self._out[src].get(key_out)
            if e is None:
                e = Edge(src, label, dst, dict(props))
                self._out[src][key_out] = e
                self._in[dst][key_in] = e
            else:
                e.props.update(props)

    def delete_edge(self, src: str, label: str, dst: str) -> None:
        with self._lock:
            if src in self._out:
                self._out[src].pop((label, dst), None)
            if dst in self._in:
                self._in[dst].pop((label, src), None)

    def delete_vertex(self, urn: str) -> None:
        with self._lock:
            if urn not in self._v:
                return
            for (label, dst), _ in list(self._out[urn].items()):
                self._in[dst].pop((label, urn), None)
            for (label, src), _ in list(self._in[urn].items()):
                self._out[src].pop((label, urn), None)
            del self._v[urn], self._out[urn], self._in[urn]

    def get(self, urn: str) -> Vertex | None:
        return self._v.get(urn)

    def vertices(self, label: str | None = None, workspace: str | None = None) -> list[Vertex]:
        with self._lock:
            return [v for v in self._v.values()
                    if (label is None or v.label == label)
                    and (workspace is None or workspace_of(v.urn) == workspace)]

    def out_edges(self, urn: str, label: str | None = None) -> list[Edge]:
        return [e for e in self._out.get(urn, {}).values() if label is None or e.label == label]

    def in_edges(self, urn: str, label: str | None = None) -> list[Edge]:
        return [e for e in self._in.get(urn, {}).values() if label is None or e.label == label]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in self._v.values():
            out[v.label] = out.get(v.label, 0) + 1
        for edges in self._out.values():
            for e in edges.values():
                out[e.label] = out.get(e.label, 0) + 1
        return out

    # -- persistence -------------------------------------------------------------------------------
    def save(self) -> None:
        if not self._path:
            return
        with self._lock:
            data = {
                "vertices": [[v.urn, v.label, v.props] for v in self._v.values()],
                "edges": [[e.src, e.label, e.dst, e.props] for d in self._out.values() for e in d.values()],
            }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, default=str))
        tmp.replace(self._path)  # atomic swap: a crash never leaves a half-written snapshot

    def _load(self, path: Path) -> None:
        data = json.loads(path.read_text())
        for urn, label, props in data["vertices"]:
            self.upsert_vertex(urn, label, props)
        for src, label, dst, props in data["edges"]:
            self.upsert_edge(src, label, dst, props)
