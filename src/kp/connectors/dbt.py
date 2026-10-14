"""dbt projects, read from a compiled ``manifest.json``.

Models, seeds, snapshots and sources become Assets; documented columns become Fields carrying the human-written
docs (``description_status="human"``, which enrichment never overwrites); dbt tests become key metadata
(``tests``, ``is_primary_key``) and declared REFERENCES; model SQL feeds the lineage parser. With ``url`` (a
SQLAlchemy URL of the warehouse dbt writes to) the models are also completed from the catalog and can be sampled,
profiled and queried like any ``sql`` source.

Asset URNs are built from the bare table name (alias/identifier), not ``schema.name``: the lineage stage looks
sources up with the bare names sqlglot finds in the SQL. ``asset_urn()`` accepts either spelling."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlglot import exp
from sqlglot.errors import SqlglotError

from kp.common.events import Event
from kp.common.urn import make_urn
from kp.connectors.base import Connector, ConnectorContext, register
from kp.connectors.sql import _DIALECTS

_ASSET_NODES = {"model", "seed", "snapshot"}  # node resource types that become Assets (plus every source)
_TESTS = {"unique", "not_null", "relationships", "accepted_values"}
# dbt adapter_type -> sqlglot dialect, used when no warehouse url/dialect is configured
_ADAPTERS = {"postgres": "postgres", "redshift": "redshift", "snowflake": "snowflake", "bigquery": "bigquery",
             "databricks": "databricks", "spark": "spark", "trino": "trino", "presto": "presto", "duckdb": "duckdb",
             "sqlite": "sqlite", "mysql": "mysql", "sqlserver": "tsql", "synapse": "tsql", "fabric": "tsql",
             "oracle": "oracle", "teradata": "teradata", "clickhouse": "clickhouse", "athena": "athena"}

_JINJA_EXPR = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
_JINJA_OTHER = re.compile(r"\{%.*?%\}|\{#.*?#\}", re.DOTALL)
_WHOLE_CALL = re.compile(r"^(ref|source)\s*\(([^()]*)\)$", re.DOTALL)
_ANY_CALL = re.compile(r"\b(ref|source)\s*\(([^()]*)\)")
_KWARG = re.compile(r"\b\w+\s*=\s*[^,)]*")
_STRING = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def _string_args(args: str) -> list[str]:
    """Positional string literals of a ref()/source() call: ref('x'), ref('pkg', 'x'), source('s', 't')."""
    return [a or b for a, b in _STRING.findall(_KWARG.sub("", args))]


def _find_call(s: Any) -> tuple[str, list[str]] | None:
    m = _ANY_CALL.search(str(s or ""))
    return (m.group(1), _string_args(m.group(2))) if m else None


def _select_columns(sql: str, dialect: str | None) -> list[str]:
    """Projection names of a SELECT (alias or column name), skipping stars; [] when it doesn't parse."""
    try:
        stmt = sqlglot.parse_one(sql, read=dialect)
    except (SqlglotError, ValueError):
        return []
    if not isinstance(stmt, exp.Query):
        return []
    out: list[str] = []
    for e in stmt.selects:
        name = e.alias_or_name
        if name and name != "*" and not isinstance(e, exp.Star) and name.lower() not in {o.lower() for o in out}:
            out.append(name)
    return out


def _describe(props: dict[str, Any], description: Any) -> None:
    if isinstance(description, str) and description.strip():
        props["description"] = description.strip()
        props["description_status"] = "human"


@dataclass
class _Column:
    name: str
    ordinal: int
    props: dict[str, Any] = field(default_factory=dict)
    tests: set[str] = field(default_factory=set)
    pk: bool = False


@dataclass
class _Asset:
    key: str  # the string behind asset_urn(): the bare table name, as sqlglot reports it from model SQL
    uid: str
    props: dict[str, Any]
    columns: dict[str, _Column] = field(default_factory=dict)  # lower-case name -> column, in ordinal order

    def column(self, name: str) -> _Column:
        c = self.columns.get(name.lower())
        if c is None:
            c = self.columns[name.lower()] = _Column(name, len(self.columns))
        return c


class _Project:
    """A parsed manifest: the entries that become Assets, and ref()/source() resolution."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.meta: dict[str, Any] = data.get("metadata") or {}
        self.nodes: dict[str, dict[str, Any]] = data.get("nodes") or {}
        self.entries: dict[str, dict[str, Any]] = {uid: n for uid, n in self.nodes.items()
                                                   if n.get("resource_type") in _ASSET_NODES}
        self.entries.update(data.get("sources") or {})

    def resolve(self, kind: str, args: list[str], depends: list[str]) -> str | None:
        """unique_id of ref('[pkg,] model') / source('src', 'table'); the caller's depends_on list wins."""
        def matches(n: dict[str, Any]) -> bool:
            if kind == "source":
                return (n.get("resource_type") == "source" and len(args) == 2
                        and n.get("source_name") == args[0] and n.get("name") == args[1])
            return (n.get("resource_type") != "source" and bool(args) and n.get("name") == args[-1]
                    and (len(args) < 2 or n.get("package_name") == args[0]))
        for uid in [*depends, *sorted(self.entries)]:
            if uid in self.entries and matches(self.entries[uid]):
                return uid
        return None


@dataclass
class _Build:
    assets: dict[str, _Asset]  # unique_id -> asset
    refs: list[tuple[str, str, str, str]]  # (asset key, column, referenced asset key, referenced column)
    keys: dict[str, str]  # lower-case bare name or qualified name -> asset key


@register
class DbtConnector(Connector):
    type_name = "dbt"

    def __init__(self, ctx: ConnectorContext, config: dict[str, Any]) -> None:
        super().__init__(ctx, config)
        self.manifest_path = Path(config["manifest"])
        self._engine: Engine | None = create_engine(config["url"], future=True) if config.get("url") else None
        self.tabular = self._engine is not None  # type: ignore[misc]  # no warehouse: nothing to sample
        self._project_cache: tuple[tuple[int, int], _Project] | None = None
        self._build_cache: tuple[tuple[int, int], _Build] | None = None
        if self._engine is not None:
            self.sql_dialect = _DIALECTS.get(self._engine.dialect.name, self._engine.dialect.name)
        else:
            self.sql_dialect = config.get("dialect") or self._adapter_dialect()

    # -- manifest --------------------------------------------------------------------------------
    def _stamp(self) -> tuple[int, int]:
        st = self.manifest_path.stat()
        return st.st_mtime_ns, st.st_size

    def _project(self) -> _Project:
        stamp = self._stamp()
        if self._project_cache is None or self._project_cache[0] != stamp:
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"dbt manifest is not valid JSON: {self.manifest_path}: {exc}") from exc
            if not isinstance(data, dict) or not ({"nodes", "sources"} & data.keys()):
                raise ValueError(f"not a dbt manifest (no 'nodes'/'sources'): {self.manifest_path}")
            self._project_cache = (stamp, _Project(data))
        return self._project_cache[1]

    def _adapter_dialect(self) -> str | None:
        try:
            adapter = self._project().meta.get("adapter_type")
        except (OSError, ValueError):
            return None  # missing or invalid manifest: test_connection() reports it
        return _ADAPTERS.get(str(adapter or "").lower())

    def test_connection(self) -> None:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"dbt manifest not found: {self.manifest_path}")
        self._project()
        if self._engine is not None:
            with self._engine.connect() as c:
                c.execute(text("SELECT 1"))

    # -- model -----------------------------------------------------------------------------------
    def _build(self) -> _Build:
        stamp = self._stamp()
        if self._build_cache is None or self._build_cache[0] != stamp:
            self._build_cache = (stamp, self._build_from(self._project()))
        return self._build_cache[1]

    def _build_from(self, p: _Project) -> _Build:
        names: dict[str, tuple[str, str]] = {}  # uid -> (bare name, qualified name)
        keys: dict[str, str] = {}
        taken: set[str] = set()
        for uid in sorted(p.entries):
            n = p.entries[uid]
            name = n.get("alias") or n.get("identifier") or n.get("name") or uid.rsplit(".", 1)[-1]
            qn = f"{n['schema']}.{name}" if n.get("schema") else name
            key = name if name.lower() not in taken else qn  # same bare name twice: the later one keeps its schema
            taken.add(key.lower())
            names[uid], keys[uid] = (name, qn), key
        insp = inspect(self._engine) if self._engine is not None else None
        assets: dict[str, _Asset] = {}
        for uid, (name, qn) in names.items():
            n, cfg = p.entries[uid], p.entries[uid].get("config") or {}
            props: dict[str, Any] = {
                "name": name, "qualified_name": qn, "source": self.ctx.source_name,
                "asset_type": "view" if cfg.get("materialized") == "view" else "table",
                "schema": n.get("schema"), "database": n.get("database"), "dbt_unique_id": uid,
                "resource_type": n.get("resource_type"), "materialized": cfg.get("materialized"),
                "tags": sorted(set(n.get("tags") or []) | set(cfg.get("tags") or [])),
                "package_name": n.get("package_name"), "meta": n.get("meta") or None}
            _describe(props, n.get("description"))
            a = assets[uid] = _Asset(keys[uid], uid, {k: v for k, v in props.items() if v is not None})
            for cname, c in (n.get("columns") or {}).items():
                col = a.column((c or {}).get("name") or cname)
                c = c or {}
                if c.get("data_type"):
                    col.props["data_type"] = str(c["data_type"])
                _describe(col.props, c.get("description"))
                if any((k or {}).get("type") == "primary_key" for k in c.get("constraints") or []):
                    col.pk = True
            if n.get("resource_type") == "model":
                sql = self._model_sql(p, keys, uid, n)
                for cname in _select_columns(sql, self.sql_dialect) if sql else []:
                    a.column(cname)
            for wc in self._warehouse_columns(insp, n.get("schema"), name):
                col = a.column(wc["name"])
                col.props.setdefault("data_type", str(wc["type"]))
                col.props.setdefault("nullable", bool(wc.get("nullable", True)))
            for cname in n.get("primary_key") or []:
                a.column(cname).pk = True
        refs = self._apply_tests(p, assets)
        lookup: dict[str, str] = {}
        for uid, (name, qn) in names.items():
            lookup.setdefault(qn.lower(), keys[uid])
            lookup.setdefault(name.lower(), keys[uid])
            lookup[keys[uid].lower()] = keys[uid]
        return _Build(assets, refs, lookup)

    @staticmethod
    def _warehouse_columns(insp: Any, schema: str | None, name: str) -> list[dict[str, Any]]:
        if insp is None:
            return []
        try:
            return insp.get_columns(name, schema=schema)
        except Exception:  # noqa: BLE001 - not materialised (ephemeral, not yet run, other target schema)
            return []

    @staticmethod
    def _model_sql(p: _Project, keys: dict[str, str], uid: str, node: dict[str, Any]) -> str | None:
        """compiled_code when dbt compiled it, else raw_code with ref()/source() resolved and other Jinja removed."""
        compiled = node.get("compiled_code") or node.get("compiled_sql")
        if compiled and str(compiled).strip():
            return str(compiled)
        raw = node.get("raw_code") or node.get("raw_sql")
        if not raw or not str(raw).strip():
            return None
        depends = (node.get("depends_on") or {}).get("nodes") or []

        def render(m: re.Match[str]) -> str:
            inner = m.group(1).strip().strip("-").strip()
            if inner == "this":
                return keys.get(uid, "")
            call = _WHOLE_CALL.match(inner)
            if call:
                target = p.resolve(call.group(1), _string_args(call.group(2)), depends)
                return keys.get(target, "") if target else ""
            return ""  # config(), var(), macros: best effort, drop them
        return _JINJA_OTHER.sub("", _JINJA_EXPR.sub(render, str(raw)))

    @staticmethod
    def _apply_tests(p: _Project, assets: dict[str, _Asset]) -> list[tuple[str, str, str, str]]:
        refs: list[tuple[str, str, str, str]] = []
        for uid in sorted(p.nodes):
            n = p.nodes[uid]
            meta = n.get("test_metadata") or {}
            kind = meta.get("name")
            if n.get("resource_type") != "test" or kind not in _TESTS:
                continue
            kw = meta.get("kwargs") or {}
            col = n.get("column_name") or kw.get("column_name")
            if not col:
                continue
            depends = (n.get("depends_on") or {}).get("nodes") or []
            to_uid = None
            if kind == "relationships":
                call = _find_call(kw.get("to"))
                to_uid = p.resolve(*call, depends) if call else None
            tested = n.get("attached_node")
            if tested not in assets:
                call = _find_call(kw.get("model"))
                tested = p.resolve(*call, depends) if call else None
            if tested not in assets:
                tested = next((d for d in depends if d in assets and d != to_uid), None)
            if tested is None:
                continue
            c = assets[tested].column(str(col))
            c.tests.add(kind)
            if kind == "accepted_values" and isinstance(kw.get("values"), list):
                c.props["accepted_values"] = kw["values"]
            if kind == "relationships" and to_uid in assets and kw.get("field"):
                t = assets[to_uid].column(str(kw["field"]))
                refs.append((assets[tested].key, c.name, assets[to_uid].key, t.name))
        return sorted(set(refs))

    # -- URNs: accept the bare name or schema.name -------------------------------------------------
    def _key(self, asset: str) -> str:
        try:
            return self._build().keys.get(asset.lower(), asset)
        except (OSError, ValueError):
            return asset

    def asset_urn(self, asset: str) -> str:
        return make_urn(self.ctx.workspace_id, self.ctx.source_name, self._key(asset))

    def field_urn(self, asset: str, field: str) -> str:
        return make_urn(self.ctx.workspace_id, self.ctx.source_name, self._key(asset), field)

    # -- connector API ---------------------------------------------------------------------------
    def discover(self) -> Iterator[Event]:
        p, b = self._project(), self._build()
        yield self.v(self.source_urn, "Source", name=self.ctx.source_name, source_type="dbt",
                     project=p.meta.get("project_name") or "", adapter=p.meta.get("adapter_type") or "",
                     dbt_version=p.meta.get("dbt_version") or "", manifest=str(self.manifest_path),
                     dialect=self.sql_dialect)
        for a in b.assets.values():
            a_urn = self.asset_urn(a.key)
            yield self.v(a_urn, "Asset", **a.props)
            yield self.e(self.source_urn, "HAS_ASSET", a_urn)
            for c in a.columns.values():
                f_urn = self.field_urn(a.key, c.name)
                props = dict(c.props)
                if "not_null" in c.tests:
                    props["nullable"] = False
                yield self.v(f_urn, "Field", name=c.name, ordinal=c.ordinal, tests=sorted(c.tests),
                             is_primary_key=c.pk or {"unique", "not_null"} <= c.tests, **props)
                yield self.e(a_urn, "HAS_FIELD", f_urn)
        for src_a, src_c, dst_a, dst_c in b.refs:
            yield self.e(self.field_urn(src_a, src_c), "REFERENCES", self.field_urn(dst_a, dst_c),
                         origin="declared", confidence=1.0, evidence="dbt relationships test")

    def statements(self) -> Iterator[tuple[str, str]]:
        p, b = self._project(), self._build()
        keys = {uid: a.key for uid, a in b.assets.items()}
        for uid, a in b.assets.items():
            node = p.entries[uid]
            if node.get("resource_type") != "model":
                continue
            sql = self._model_sql(p, keys, uid, node)
            if sql:
                yield a.props["qualified_name"], sql

    def _engine_or_raise(self) -> Engine:
        if self._engine is None:
            raise NotImplementedError("dbt source has no warehouse 'url'; sampling and SQL need one")
        return self._engine

    def _quote(self, asset: str) -> str:
        """Fully qualified, quoted name of an asset given as bare name or schema.name."""
        prep = self._engine_or_raise().dialect.identifier_preparer
        for a in self._build().assets.values():
            if asset.lower() in (a.key.lower(), a.props["qualified_name"].lower()):
                asset = a.props["qualified_name"]
                break
        return ".".join(prep.quote(part) for part in asset.split("."))

    def sample(self, asset: str, n: int = 500) -> list[dict[str, Any]]:
        with self._engine_or_raise().connect() as c:
            return [dict(r) for r in c.execute(text(f"SELECT * FROM {self._quote(asset)} LIMIT :n"),
                                               {"n": n}).mappings()]

    def column_values(self, asset: str, column: str, limit: int = 20000) -> set[Any]:
        col = self._engine_or_raise().dialect.identifier_preparer.quote(column)
        with self._engine_or_raise().connect() as c:
            rows = c.execute(text(f"SELECT DISTINCT {col} FROM {self._quote(asset)} LIMIT :n"), {"n": limit})
            return {r[0] for r in rows if r[0] is not None}

    def sql_engine(self) -> Engine | None:
        return self._engine
