"""Column-level lineage from SQL (view definitions, CREATE TABLE AS, INSERT ... SELECT, query logs)."""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.lineage import lineage as column_lineage


@dataclass(frozen=True)
class ColumnLineage:
    target_column: str
    source_table: str
    source_column: str
    transform: str  # the SQL expression that produced the target column


def _target_and_select(stmt: exp.Expression) -> tuple[str | None, exp.Query | None]:
    if isinstance(stmt, exp.Create):
        tgt = stmt.this.this if isinstance(stmt.this, exp.Schema) else stmt.this
        return (tgt.name if isinstance(tgt, exp.Table) else None,
                stmt.expression if isinstance(stmt.expression, exp.Query) else None)
    if isinstance(stmt, exp.Insert):
        tgt = stmt.this.this if isinstance(stmt.this, exp.Schema) else stmt.this
        return (tgt.name if isinstance(tgt, exp.Table) else None,
                stmt.expression if isinstance(stmt.expression, exp.Query) else None)
    if isinstance(stmt, exp.Query):
        return None, stmt
    return None, None


def parse_lineage(sql: str, dialect: str | None, schema: dict[str, dict[str, str]] | None = None,
                  target: str | None = None) -> tuple[str | None, list[ColumnLineage]]:
    """Returns (target_table, column lineage rows). Never raises on unparseable SQL; returns []."""
    try:
        stmt = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return target, []
    tgt, select = _target_and_select(stmt)
    tgt = target or tgt
    if select is None or not isinstance(select, exp.Select):
        # UNIONs etc.: fall back to table-level lineage only
        tables = {t.name for t in stmt.find_all(exp.Table) if t.name != tgt}
        return tgt, [ColumnLineage("*", t, "*", "") for t in sorted(tables)]
    rows: list[ColumnLineage] = []
    for proj in select.expressions:
        name = proj.alias_or_name
        if not name or name == "*":
            continue
        transform = (proj.this if isinstance(proj, exp.Alias) else proj).sql(dialect=dialect)
        try:
            node = column_lineage(name, select, schema=schema, dialect=dialect)
        except (SqlglotError, KeyError, ValueError):
            continue
        for leaf in node.walk():
            if leaf.downstream or not isinstance(leaf.source, exp.Table):
                continue
            rows.append(ColumnLineage(name, leaf.source.name, leaf.name.split(".")[-1], transform))
    return tgt, rows
