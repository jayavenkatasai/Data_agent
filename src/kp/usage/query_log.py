"""Learn from query history: which tables people really use, which ones they use together, and which join
conditions they actually write. Pure parsing (sqlglot); the platform turns the result into graph evidence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

JoinKey = tuple[tuple[str, str], tuple[str, str]]  # ((table, column), (table, column)), sorted


@dataclass
class Usage:
    statements: int = 0
    unparsed: int = 0
    tables: Counter = field(default_factory=Counter)  # table -> statements that used it
    pairs: Counter = field(default_factory=Counter)  # (a, b) sorted -> statements that used both
    joins: Counter = field(default_factory=Counter)  # join key -> statements that joined on it

    def co_used(self, table: str, limit: int = 5) -> list[tuple[str, int]]:
        out = [((b if a == table else a), n) for (a, b), n in self.pairs.items() if table in (a, b)]
        return sorted(out, key=lambda x: -x[1])[:limit]


def _tables_and_aliases(stmt: exp.Expression) -> tuple[set[str], dict[str, str]]:
    ctes = {c.alias_or_name.lower() for c in stmt.find_all(exp.CTE)}
    tables: set[str] = set()
    alias: dict[str, str] = {}
    for t in stmt.find_all(exp.Table):
        name = t.name.lower()
        if not name or name in ctes:
            continue
        tables.add(name)
        alias[(t.alias or t.name).lower()] = name
    return tables, alias


def parse_usage(statements: Iterable[str], dialect: str | None = None) -> Usage:
    u = Usage()
    for sql in statements:
        u.statements += 1
        try:
            stmt = sqlglot.parse_one(sql, read=dialect)
        except SqlglotError:
            u.unparsed += 1
            continue
        if stmt is None:
            u.unparsed += 1
            continue
        tables, alias = _tables_and_aliases(stmt)
        if not tables:
            continue
        for t in tables:
            u.tables[t] += 1
        ts = sorted(tables)
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                u.pairs[(a, b)] += 1
        seen: set[JoinKey] = set()
        for eq in stmt.find_all(exp.EQ):
            left, right = eq.left, eq.right
            if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
                continue
            lt, rt = alias.get(left.table.lower(), left.table.lower()), alias.get(right.table.lower(),
                                                                                  right.table.lower())
            if not lt or not rt or lt == rt or lt not in tables or rt not in tables:
                continue
            key = tuple(sorted([(lt, left.name.lower()), (rt, right.name.lower())]))
            seen.add(key)  # type: ignore[arg-type]
        for key in seen:
            u.joins[key] += 1
    return u


def join_confidence(times: int) -> float:
    """A join written once is a hint; one written in many queries is as good as a declared key."""
    return round(min(0.6 + 0.06 * times, 0.95), 3)
