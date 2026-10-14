from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Vertex:
    urn: str
    label: str
    props: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.props.get(key, default)


@dataclass
class Edge:
    src: str
    label: str
    dst: str
    props: dict[str, Any] = field(default_factory=dict)


class GraphStore(Protocol):
    def upsert_vertex(self, urn: str, label: str, props: dict[str, Any]) -> None: ...
    def upsert_edge(self, src: str, label: str, dst: str, props: dict[str, Any]) -> None: ...
    def delete_vertex(self, urn: str) -> None: ...
    def delete_edge(self, src: str, label: str, dst: str) -> None: ...
    def get(self, urn: str) -> Vertex | None: ...
    def vertices(self, label: str | None = None, workspace: str | None = None) -> list[Vertex]: ...
    def out_edges(self, urn: str, label: str | None = None) -> list[Edge]: ...
    def in_edges(self, urn: str, label: str | None = None) -> list[Edge]: ...
    def save(self) -> None: ...
