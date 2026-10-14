"""Read-only SQL guard for agent-generated queries.

Allows exactly one SELECT (CTEs/UNIONs fine), only over approved tables, never over restricted (PII)
columns for principals without pii:read, and enforces a row limit. Defence in depth: also connect
with a read-only database user in production.

The parsing and table-resolution helpers are shared with `kp.governance.policies`, which layers
row-level filters and column masking on top of this guard."""

from __future__ import annotations

from collections.abc import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Merge, exp.Command,
             exp.Commit, exp.Rollback, exp.Grant, exp.Pragma, exp.Attach, exp.Detach, exp.Set)


class UnsafeSQL(ValueError):
    pass


def parse_query(sql: str, dialect: str | None) -> exp.Query:
    """Parse exactly one read-only query; anything else raises UnsafeSQL."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as exc:
        raise UnsafeSQL(f"could not parse SQL: {exc}") from exc
    if len(statements) != 1:
        raise UnsafeSQL("exactly one statement is allowed")
    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise UnsafeSQL(f"only SELECT queries are allowed (got {type(stmt).__name__})")
    for node in stmt.walk():
        if isinstance(node, FORBIDDEN):
            raise UnsafeSQL(f"{type(node).__name__} is not allowed")
    return stmt


def table_keys(t: exp.Table) -> list[str]:
    """Lower-case names a table reference can be matched by, most qualified first: `schema.name`, then `name`.

    Approved tables are keyed the way the SQL connector names assets: bare for the default schema, `schema.table`
    otherwise, so both spellings have to be tried."""
    name = t.name.lower()
    keys = [name]
    if t.db:
        keys.insert(0, f"{t.db.lower()}.{name}")
        if t.catalog:
            keys.insert(0, f"{t.catalog.lower()}.{t.db.lower()}.{name}")
    return keys


def visible_ctes(node: exp.Expression) -> set[str]:
    """Names of the CTEs a table reference at `node` can resolve to.

    Plain SQL scoping: a CTE body sees only the CTEs defined before it in the same WITH (all of them, itself
    included, when the WITH is RECURSIVE); the main body of a query sees every CTE of its WITH. So in
    `WITH t AS (SELECT * FROM t) ...` the inner `t` is the physical table, not the CTE."""
    names: set[str] = set()
    child, parent = node, node.parent
    while parent is not None:
        if isinstance(parent, exp.With):
            ctes = parent.expressions
            if parent.args.get("recursive"):
                visible = ctes
            else:
                own = next((i for i, c in enumerate(ctes) if c is child), len(ctes))
                visible = ctes[:own]
            names.update(c.alias_or_name.lower() for c in visible)
        elif isinstance(parent, exp.Query):
            with_ = parent.args.get("with_")
            if with_ is not None and child is not with_:
                names.update(c.alias_or_name.lower() for c in with_.expressions)
        child, parent = parent, parent.parent
    return names


def physical_tables(stmt: exp.Expression) -> list[exp.Table]:
    """Every table node that names a physical table, i.e. references that resolve to a CTE are left out."""
    return [t for t in stmt.find_all(exp.Table) if t.db or t.name.lower() not in visible_ctes(t)]


def resolve_tables(stmt: exp.Expression, allowed_tables: Iterable[str]) -> tuple[set[str], dict[str, set[str]]]:
    """Check every physical table against the approved set.

    Returns `(referenced, alias_to_tables)`: the approved keys the statement uses and, per alias (or bare table
    name), the keys it may stand for. An alias is a set because the same alias can be reused in different scopes
    (`... FROM t AS x WHERE EXISTS (SELECT 1 FROM u AS x)`); a column qualified with it is then checked against
    every table it could mean, which is the conservative reading."""
    allowed = {t.lower() for t in allowed_tables}
    referenced: set[str] = set()
    alias_to_tables: dict[str, set[str]] = {}
    for t in physical_tables(stmt):
        key = next((k for k in table_keys(t) if k in allowed), None)
        if key is None:
            raise UnsafeSQL(f"table {t.name!r} is not in the approved context")
        referenced.add(key)
        alias_to_tables.setdefault((t.alias or t.name).lower(), set()).add(key)
    return referenced, alias_to_tables


def normalise_restricted(restricted_columns: dict[str, set[str]] | None) -> dict[str, set[str]]:
    return {k.lower(): {c.lower() for c in v} for k, v in (restricted_columns or {}).items() if v}


def column_tables(col: exp.Column, referenced: set[str], alias_to_tables: dict[str, set[str]]) -> set[str]:
    """The tables a column reference may belong to: the ones its qualifier can stand for, or every referenced
    table when it is unqualified."""
    if not col.table:
        return set(referenced)
    keys = [col.table.lower()]
    if col.db:
        keys.insert(0, f"{col.db.lower()}.{col.table.lower()}")
    tables: set[str] = set()
    for k in keys:
        tables |= alias_to_tables.get(k, {k})
    return tables


def check_restricted(stmt: exp.Expression, restricted: dict[str, set[str]], referenced: set[str],
                     alias_to_tables: dict[str, set[str]]) -> None:
    """Raise UnsafeSQL on any reference to a restricted column: named, through `SELECT *`, or as a USING key."""
    if not restricted:
        return
    for star in stmt.find_all(exp.Star):
        parent = star.parent
        if not isinstance(parent, (exp.Select, exp.Column)):
            continue  # COUNT(*) and friends don't expose columns
        tables = column_tables(parent, referenced, alias_to_tables) if isinstance(parent, exp.Column) else referenced
        if any(restricted.get(t) for t in tables):
            raise UnsafeSQL("SELECT * is not allowed on tables with restricted columns; name the columns")
    for col in stmt.find_all(exp.Column):
        cname = col.name.lower()
        for t in column_tables(col, referenced, alias_to_tables):
            if cname in restricted.get(t, set()):
                raise UnsafeSQL(f"column {t}.{cname} is restricted (personal data)")
    for join in stmt.find_all(exp.Join):
        for ident in join.args.get("using") or []:
            cname = ident.name.lower()
            for t in referenced:
                if cname in restricted.get(t, set()):
                    raise UnsafeSQL(f"column {t}.{cname} is restricted (personal data)")


def enforce_limit(stmt: exp.Query, max_rows: int) -> exp.Query:
    if isinstance(stmt, exp.Select) and not stmt.args.get("limit"):
        return stmt.limit(max_rows)
    if isinstance(stmt, exp.Select):
        lim = stmt.args["limit"].expression
        if isinstance(lim, exp.Literal) and lim.is_int and int(lim.this) > max_rows:
            return stmt.limit(max_rows)
    return stmt


def guard(sql: str, dialect: str | None, allowed_tables: set[str],
          restricted_columns: dict[str, set[str]] | None = None, max_rows: int = 500) -> str:
    stmt = parse_query(sql, dialect)
    referenced, alias_to_tables = resolve_tables(stmt, allowed_tables)
    check_restricted(stmt, normalise_restricted(restricted_columns), referenced, alias_to_tables)
    return enforce_limit(stmt, max_rows).sql(dialect=dialect)
