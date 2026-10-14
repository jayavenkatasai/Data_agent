"""Any SQLAlchemy-reachable database: SQLite, PostgreSQL, MySQL, Snowflake, BigQuery, Teradata...
Reads the catalog (tables, views, columns, primary keys, declared foreign keys, view SQL)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from kp.common.events import Event
from kp.connectors.base import Connector, register

_DIALECTS = {"sqlite": "sqlite", "postgresql": "postgres", "mysql": "mysql", "snowflake": "snowflake",
             "bigquery": "bigquery", "teradatasql": "teradata", "mssql": "tsql", "oracle": "oracle"}


@register
class SQLConnector(Connector):
    type_name = "sql"

    def __init__(self, ctx, config):  # type: ignore[no-untyped-def]
        super().__init__(ctx, config)
        self._engine: Engine = create_engine(config["url"], future=True)
        self.sql_dialect = _DIALECTS.get(self._engine.dialect.name, self._engine.dialect.name)
        self._default_schema = inspect(self._engine).default_schema_name

    def test_connection(self) -> None:
        with self._engine.connect() as c:
            c.execute(text("SELECT 1"))

    def _schemas(self) -> list[str | None]:
        wanted = self.config.get("schemas")
        return list(wanted) if wanted else [None]

    def _qualified(self, schema: str | None, name: str) -> str:
        return name if schema in (None, self._default_schema) else f"{schema}.{name}"

    def _split(self, asset: str) -> tuple[str | None, str]:
        return (asset.split(".", 1)[0], asset.split(".", 1)[1]) if "." in asset else (None, asset)

    def discover(self) -> Iterator[Event]:
        insp = inspect(self._engine)
        yield self.v(self.source_urn, "Source", name=self.ctx.source_name, source_type="sql",
                     dialect=self.sql_dialect)
        for schema in self._schemas():
            kinds = [("table", insp.get_table_names(schema=schema))]
            if self.config.get("include_views", True):
                kinds.append(("view", insp.get_view_names(schema=schema)))
            for asset_type, names in kinds:
                for name in sorted(names):
                    qn = self._qualified(schema, name)
                    a_urn = self.asset_urn(qn)
                    yield self.v(a_urn, "Asset", name=name, qualified_name=qn, asset_type=asset_type,
                                 schema=schema or self._default_schema, source=self.ctx.source_name)
                    yield self.e(self.source_urn, "HAS_ASSET", a_urn)
                    pk = set((insp.get_pk_constraint(name, schema=schema) or {}).get("constrained_columns") or [])
                    for i, col in enumerate(insp.get_columns(name, schema=schema)):
                        f_urn = self.field_urn(qn, col["name"])
                        yield self.v(f_urn, "Field", name=col["name"], data_type=str(col["type"]),
                                     nullable=bool(col.get("nullable", True)), ordinal=i,
                                     is_primary_key=col["name"] in pk)
                        yield self.e(a_urn, "HAS_FIELD", f_urn)
                    if asset_type == "table":
                        for fk in insp.get_foreign_keys(name, schema=schema):
                            ref_qn = self._qualified(fk.get("referred_schema") or schema, fk["referred_table"])
                            for lc, rc in zip(fk["constrained_columns"], fk["referred_columns"], strict=False):
                                yield self.e(self.field_urn(qn, lc), "REFERENCES", self.field_urn(ref_qn, rc),
                                             origin="declared", confidence=1.0)

    def statements(self) -> Iterator[tuple[str, str]]:
        insp = inspect(self._engine)
        for schema in self._schemas():
            for name in insp.get_view_names(schema=schema):
                sql = insp.get_view_definition(name, schema=schema)
                if sql:
                    yield self._qualified(schema, name), sql

    def query_history(self) -> Iterator[str]:
        """Query-log files (base behaviour) plus, when ``config["query_history_sql"]`` is set, the statements that
        query returns from the warehouse's own history (e.g. Snowflake's QUERY_HISTORY, pg_stat_statements)."""
        yield from super().query_history()
        history_sql = self.config.get("query_history_sql")
        if history_sql:
            with self._engine.connect() as c:
                for row in c.execute(text(history_sql)):
                    if row[0]:
                        yield str(row[0])

    def _quote(self, asset: str) -> str:
        prep = self._engine.dialect.identifier_preparer
        schema, name = self._split(asset)
        return f"{prep.quote(schema)}.{prep.quote(name)}" if schema else prep.quote(name)

    def sample(self, asset: str, n: int = 500) -> list[dict[str, Any]]:
        with self._engine.connect() as c:
            return [dict(r) for r in c.execute(text(f"SELECT * FROM {self._quote(asset)} LIMIT :n"),
                                               {"n": n}).mappings()]

    def column_values(self, asset: str, column: str, limit: int = 20000) -> set[Any]:
        col = self._engine.dialect.identifier_preparer.quote(column)
        with self._engine.connect() as c:
            rows = c.execute(text(f"SELECT DISTINCT {col} FROM {self._quote(asset)} LIMIT :n"), {"n": limit})
            return {r[0] for r in rows if r[0] is not None}

    def row_count(self, asset: str) -> int | None:
        with self._engine.connect() as c:
            return int(c.execute(text(f"SELECT COUNT(*) FROM {self._quote(asset)}")).scalar() or 0)

    def sql_engine(self) -> Engine | None:
        return self._engine
