"""Connector SDK. A connector turns any source into graph events. It never writes to the graph.

To add a new source type, subclass Connector, decorate it with @register (or expose it through the
`kp.connectors` entry-point group from a separate package), and pass tests/test_connector_contract.py."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, ClassVar

from sqlalchemy.engine import Engine

from kp.common.events import Event, edge, vertex
from kp.common.urn import make_urn


@dataclass(frozen=True)
class ConnectorContext:
    workspace_id: str
    source_name: str


class Connector(ABC):
    type_name: ClassVar[str]
    tabular: ClassVar[bool] = True  # has rows that can be profiled / queried

    def __init__(self, ctx: ConnectorContext, config: dict[str, Any]) -> None:
        self.ctx = ctx
        self.config = config
        self.producer = f"connector.{self.type_name}"

    # -- required --------------------------------------------------------------------------------
    @abstractmethod
    def test_connection(self) -> None:
        """Raise with a clear message if the source can't be reached."""

    @abstractmethod
    def discover(self) -> Iterator[Event]:
        """Yield Source/Asset/Field vertices, HAS_* edges and any declared REFERENCES."""

    # -- optional --------------------------------------------------------------------------------
    def statements(self) -> Iterator[tuple[str, str]]:
        """(target_asset_name, SQL) pairs whose lineage should be parsed: view definitions, ETL logs."""
        return iter(())

    def query_history(self) -> Iterator[str]:
        """SQL statements people actually ran against this source (query logs). The platform learns which tables
        are used together and which joins are real from them. Default: the file(s) named by ``config["query_log"]``
        (a path or glob; statements separated by semicolons or blank lines)."""
        pattern = self.config.get("query_log")
        if not pattern:
            return
        from glob import glob
        from pathlib import Path

        paths = [Path(pattern)] if Path(pattern).is_file() else [Path(p) for p in sorted(glob(str(pattern)))]
        for path in paths:
            text = path.read_text(encoding="utf-8", errors="replace")
            for chunk in text.replace("\r\n", "\n").split(";"):
                stmt = "\n".join(ln for ln in chunk.split("\n") if not ln.strip().startswith("--")).strip()
                if stmt:
                    yield stmt

    def sample(self, asset: str, n: int = 500) -> list[dict[str, Any]]:
        raise NotImplementedError

    def column_values(self, asset: str, column: str, limit: int = 20000) -> set[Any]:
        raise NotImplementedError

    def row_count(self, asset: str) -> int | None:
        """Total rows in an asset, if the source can say cheaply (used for data-quality signals)."""
        return None

    def sql_engine(self) -> Engine | None:
        """An engine the TextToSQL agent may run read-only queries against, if any."""
        return None

    sql_dialect: str | None = None

    # -- helpers ---------------------------------------------------------------------------------
    @property
    def source_urn(self) -> str:
        return make_urn(self.ctx.workspace_id, self.ctx.source_name)

    def asset_urn(self, asset: str) -> str:
        return make_urn(self.ctx.workspace_id, self.ctx.source_name, asset)

    def field_urn(self, asset: str, field: str) -> str:
        return make_urn(self.ctx.workspace_id, self.ctx.source_name, asset, field)

    def v(self, urn: str, label: str, **props: Any) -> Event:
        return vertex(self.ctx.workspace_id, self.producer, urn, label, **props)

    def e(self, src: str, label: str, dst: str, **props: Any) -> Event:
        return edge(self.ctx.workspace_id, self.producer, src, label, dst, **props)


_REGISTRY: dict[str, type[Connector]] = {}


def register(cls: type[Connector]) -> type[Connector]:
    _REGISTRY[cls.type_name] = cls
    return cls


def connector_class(type_name: str) -> type[Connector]:
    if type_name in _REGISTRY:
        return _REGISTRY[type_name]
    for ep in entry_points(group="kp.connectors"):
        if ep.name == type_name:
            cls = ep.load()
            _REGISTRY[type_name] = cls
            return cls
    raise KeyError(f"unknown connector {type_name!r}; installed: {sorted(available_connectors())}")


def available_connectors() -> list[str]:
    return sorted(set(_REGISTRY) | {ep.name for ep in entry_points(group="kp.connectors")})


def build_connector(type_name: str, ctx: ConnectorContext, config: dict[str, Any]) -> Connector:
    import kp.connectors.builtin  # noqa: F401  - registers built-in connectors

    return connector_class(type_name)(ctx, config)
