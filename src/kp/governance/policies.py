"""Per-principal data policies on top of the SQL guard: row-level filters and PII masking.

Policies live in the principal's api_keys.yaml entry:

    policies:
      row_filters: {"sls_ord_hdr": "chnl_cd = 'WEB'", "cust_mstr": "seg_cd IN ('CNS','SMB')"}
      pii: mask

Row filters are applied by rewriting every reference to a filtered table into a derived table
`(SELECT * FROM t WHERE <predicate>) AS <alias>`, so the filter cannot be undone by the query. PII masking
("pii: mask") lets a principal without `pii:read` select restricted columns as plain projections; the guard
then reports which output columns must be masked before rows leave the service (`mask_rows`). Every other
use of a restricted column (inside expressions, WHERE/GROUP BY/ORDER BY/JOIN conditions, `SELECT *`) stays
blocked exactly as with "pii: block"."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from kp.governance.sql_guard import (
    FORBIDDEN,
    UnsafeSQL,
    column_tables,
    guard,
    normalise_restricted,
    parse_query,
    physical_tables,
    table_keys,
)

PiiMode = Literal["block", "mask"]
SetOperation = getattr(exp, "SetOperation", exp.Union)

MaskPlan = dict[int, tuple[str, str]]  # output column index -> (table, column) it exposes


@dataclass(frozen=True)
class Policies:
    """`row_filters`: table name (lower-case, `schema.table` for non-default schemas, as the SQL connector names
    assets) -> SQL predicate over that table's own columns. `pii`: what to do with restricted columns a principal
    may not read: "block" the query or "mask" plainly projected values."""

    row_filters: Mapping[str, str] = field(default_factory=dict)
    pii: PiiMode = "block"

    def __hash__(self) -> int:  # row_filters is a dict; keep the (frozen) Principal that carries us hashable
        return hash((tuple(sorted(self.row_filters.items())), self.pii))


def parse_policies(raw: Mapping[str, Any] | None) -> Policies:
    """Build Policies from the api_keys.yaml shape; a missing or empty entry means no policies."""
    if not raw:
        return Policies()
    if not isinstance(raw, Mapping):
        raise ValueError("policies must be a mapping")
    unknown = set(raw) - {"row_filters", "pii"}
    if unknown:
        raise ValueError(f"unknown policy keys: {sorted(unknown)}")
    filters_raw = raw.get("row_filters") or {}
    if not isinstance(filters_raw, Mapping):
        raise ValueError("policies.row_filters must be a mapping of table -> predicate")
    filters: dict[str, str] = {}
    for table, predicate in filters_raw.items():
        if not isinstance(table, str) or not table.strip() or not isinstance(predicate, str) or not predicate.strip():
            raise ValueError(f"row filter for {table!r} must map a table name to a non-empty SQL predicate")
        filters[table.strip().lower()] = predicate.strip()
    pii = str(raw.get("pii") or "block").strip().lower()
    if pii not in ("block", "mask"):
        raise ValueError(f"policies.pii must be 'block' or 'mask' (got {pii!r})")
    return Policies(row_filters=filters, pii="mask" if pii == "mask" else "block")


# -- row-level filters ---------------------------------------------------------------------------------------------

_TABLE_ARGS = {"this", "db", "catalog", "alias"}
_PREDICATE_FORBIDDEN = (exp.Query, exp.DerivedTable, exp.Table, exp.Star, exp.Placeholder, exp.Parameter,
                        exp.SessionParameter, *FORBIDDEN)


def safe_predicate(predicate: str, dialect: str | None, table: str) -> exp.Expression:
    """Parse a row-filter predicate and make sure it can only narrow the table it is attached to.

    Accepts a single boolean expression over the table's own columns (unqualified, or qualified with the table's
    name). Subqueries, other tables, `*`, bind parameters and statements are rejected with UnsafeSQL, so a
    misconfigured filter can never be a way to read other data."""
    try:
        parsed = [p for p in sqlglot.parse(predicate, read=dialect) if p is not None]
    except SqlglotError as exc:
        raise UnsafeSQL(f"row filter for {table!r} does not parse: {exc}") from exc
    if len(parsed) != 1:
        raise UnsafeSQL(f"row filter for {table!r} must be a single expression")
    pred = parsed[0]
    for node in pred.walk():
        if isinstance(node, _PREDICATE_FORBIDDEN):
            raise UnsafeSQL(f"row filter for {table!r} may not contain {type(node).__name__}")
        if isinstance(node, exp.Column) and (node.db or (node.table and node.table.lower() != table.lower())):
            raise UnsafeSQL(f"row filter for {table!r} may only reference that table's own columns "
                            f"(got {node.sql()})")
    return pred


def apply_row_filters(sql: str, dialect: str | None, filters: Mapping[str, str]) -> str:
    """Rewrite a guarded statement so every reference to a filtered table reads through
    `(SELECT * FROM t WHERE <predicate>) AS <alias>`.

    The original alias is kept (the table name serves as alias when there was none), so column references keep
    working. CTE names are never filtered; a physical table referenced inside a CTE is. Filter keys match a
    reference by its `schema.table` or bare `table` spelling, lower-case."""
    if not filters:
        return sql
    norm = {k.strip().lower(): v for k, v in filters.items()}
    stmt = parse_query(sql, dialect)
    for t in physical_tables(stmt):
        key = next((k for k in table_keys(t) if k in norm), None)
        if key is None:
            continue
        extra = sorted(k for k, v in t.args.items() if v and k not in _TABLE_ARGS)
        if extra:  # TABLESAMPLE, PIVOT, hints...: nothing we can carry into the derived table safely
            raise UnsafeSQL(f"table {t.name!r} has a row filter and cannot be used with {', '.join(extra)}")
        predicate = safe_predicate(norm[key], dialect, t.name)
        bare = exp.Table(**{k: t.args[k].copy() for k in ("this", "db", "catalog") if t.args.get(k)})
        inner = exp.Select().select(exp.Star()).from_(bare).where(predicate)
        alias_ident = (t.args["alias"].this if t.args.get("alias") else t.this).copy()
        if not t.alias and t.db:  # `schema.t.col` can no longer resolve once `t` is a derived table named `t`
            for col in stmt.find_all(exp.Column):
                if col.db and col.db.lower() == t.db.lower() and col.table.lower() == t.name.lower():
                    col.set("db", None)
        t.replace(exp.Subquery(this=inner, alias=exp.TableAlias(this=alias_ident)))
    return stmt.sql(dialect=dialect)


# -- column masking ----------------------------------------------------------------------------------------------

_CLAUSES = ("where", "group", "having", "order", "qualify", "distinct", "windows", "sort", "cluster", "distribute")


def _top_selects(query: exp.Expression) -> list[exp.Select]:
    """The SELECTs whose projections are the output of `query`: itself, or every branch of a set operation."""
    if isinstance(query, exp.Select):
        return [query]
    if isinstance(query, (exp.Subquery, exp.Paren)):
        return _top_selects(query.this)
    if isinstance(query, SetOperation):
        return _top_selects(query.this) + _top_selects(query.expression)
    return []


def _is_star(e: exp.Expression) -> bool:
    return isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))


def _depth(node: exp.Expression) -> int:
    d = 0
    while node.parent is not None:
        node, d = node.parent, d + 1
    return d


class _Planner:
    """Finds which output columns of a statement are plain projections of restricted columns and rejects every
    other use. Tables and aliases are resolved globally (as the guard does): an unqualified column is restricted
    if any referenced table restricts that name."""

    def __init__(self, stmt: exp.Query, restricted: dict[str, set[str]]) -> None:
        self.stmt = stmt
        self.restricted = {k: set(v) for k, v in restricted.items()}
        self.origin: dict[str, dict[str, tuple[str, str]]] = {}  # cte -> output name -> physical (table, column)
        self.plain: set[int] = set()  # ids of Column nodes accepted as plain projections
        cte_names = {c.alias_or_name.lower() for c in stmt.find_all(exp.CTE)}
        physical = {id(t) for t in physical_tables(stmt)}
        self.referenced: set[str] = set()
        self.aliases: dict[str, set[str]] = {}
        for t in stmt.find_all(exp.Table):
            if id(t) in physical:
                key = next((k for k in table_keys(t) if k in self.restricted), t.name.lower())
            elif t.name.lower() in cte_names:
                key = t.name.lower()
            else:
                continue
            self.referenced.add(key)
            self.aliases.setdefault((t.alias or t.name).lower(), set()).add(key)

    def source(self, col: exp.Column) -> tuple[str, str] | None:
        cname = col.name.lower()
        for t in sorted(column_tables(col, self.referenced, self.aliases)):
            if cname in self.restricted.get(t, set()):
                return self.origin.get(t, {}).get(cname, (t, cname))
        return None

    def analyse(self, query: exp.Expression) -> MaskPlan:
        plan: MaskPlan = {}
        for sel in _top_selects(query):
            local: MaskPlan = {}
            for i, e in enumerate(sel.expressions):
                col = e.this if isinstance(e, exp.Alias) else e
                if isinstance(col, exp.Column) and not _is_star(col) and (src := self.source(col)):
                    local[i] = src
                    self.plain.add(id(col))
            if local and any(_is_star(e) for e in sel.expressions):
                raise UnsafeSQL("SELECT * cannot be combined with restricted columns; name the columns")
            for i, src in local.items():
                plan.setdefault(i, src)
            self.check_clauses(sel, {sel.expressions[i].alias_or_name.lower() for i in local}, {i + 1 for i in local})
        if isinstance(query, SetOperation) and plan:
            names = {e.alias_or_name.lower() for i, e in enumerate(_top_selects(query)[0].expressions) if i in plan}
            self.check_clauses(query, names, {i + 1 for i in plan})
        return plan

    @staticmethod
    def check_clauses(sel: exp.Expression, names: set[str], ordinals: set[int]) -> None:
        """A masked projection may not be referenced by alias or ordinal from the other clauses either: sorting
        or grouping on it would leak the raw values' order."""
        if not names:
            return
        for key in _CLAUSES:
            clause = sel.args.get(key)
            if not isinstance(clause, exp.Expression):  # e.g. a set operation's `distinct` is a bool
                continue
            for node in clause.walk():
                if isinstance(node, exp.Column) and not node.table and node.name.lower() in names:
                    raise UnsafeSQL(f"column {node.name} is restricted (personal data) and can only be projected")
                if (isinstance(node, exp.Literal) and node.is_int and int(node.this) in ordinals
                        and isinstance(node.parent, (exp.Ordered, exp.Group, exp.Order, exp.Distinct))):
                    raise UnsafeSQL(f"column {int(node.this)} is restricted (personal data) and can only be projected")

    def plan(self) -> MaskPlan:
        # CTEs first (deepest WITH first, definition order within one), so a CTE's restricted outputs are known
        # before whatever selects from it is analysed. Ordering only affects false rejections: the final sweep
        # below runs with the complete picture and rejects every restricted column it has not accepted.
        for with_ in sorted(self.stmt.find_all(exp.With), key=_depth, reverse=True):
            for cte in with_.expressions:
                cte_plan = self.analyse(cte.this)
                if not cte_plan:
                    continue
                name = cte.alias_or_name.lower()
                declared = cte.args["alias"].columns if cte.args.get("alias") else []
                first = _top_selects(cte.this)[0].expressions
                for i, src in cte_plan.items():
                    out = (declared[i].name if i < len(declared) else first[i].alias_or_name).lower()
                    self.restricted.setdefault(name, set()).add(out)
                    self.origin.setdefault(name, {})[out] = src
        plan = self.analyse(self.stmt)

        for star in self.stmt.find_all(exp.Star):
            parent = star.parent
            if not isinstance(parent, (exp.Select, exp.Column)):
                continue
            tables = (column_tables(parent, self.referenced, self.aliases) if isinstance(parent, exp.Column)
                      else self.referenced)
            if any(self.restricted.get(t) for t in tables):
                raise UnsafeSQL("SELECT * is not allowed on tables with restricted columns; name the columns")
        for col in self.stmt.find_all(exp.Column):
            if id(col) in self.plain or _is_star(col):
                continue
            if src := self.source(col):
                raise UnsafeSQL(f"column {src[0]}.{src[1]} is restricted (personal data)")
        for join in self.stmt.find_all(exp.Join):
            for ident in join.args.get("using") or []:
                for t in self.referenced:
                    if ident.name.lower() in self.restricted.get(t, set()):
                        raise UnsafeSQL(f"column {t}.{ident.name.lower()} is restricted (personal data)")
        return plan


def mask_plan(sql: str, dialect: str | None, restricted: dict[str, set[str]]) -> MaskPlan:
    """For a guarded SELECT, which output columns (0-based projection index) are a plain reference to a restricted
    column, possibly aliased or qualified through a table alias, mapped to the physical (table, column).

    Everything else raises UnsafeSQL exactly like `guard` does: a restricted column inside an expression, in
    WHERE/GROUP BY/ORDER BY/HAVING/JOIN conditions or USING, `SELECT *` over a table with restricted columns, and
    a `SELECT *` next to a masked projection (its output index would be unknowable). Masked projections may not
    be referenced by alias or ordinal from other clauses either.

    CTEs are followed: a restricted column projected plainly into a CTE (also through chained CTEs, with set
    operations in the body) and then projected plainly from it is reported with its physical origin; any other
    use of that CTE column is rejected. Derived tables (subqueries in FROM) are not followed: a restricted column
    projected inside one is rejected. For set operations the plan is the union over the branches."""
    norm = normalise_restricted(restricted)
    if not norm:
        return {}
    return _Planner(parse_query(sql, dialect), norm).plan()


_EMAIL = re.compile(r"^[^@\s]+@([^@\s]+\.[^@\s]+)$")
_DATE = re.compile(r"^(\d{4})-\d{2}-\d{2}")
_PHONE = re.compile(r"^\+?[\d\s().-]{7,}$")
_PHONE_COLUMN = re.compile(r"phone|mobile|tel|fax|msisdn", re.IGNORECASE)


def mask_value(column: str, value: Any) -> str | None:
    """Mask one value: None stays None; emails keep the first character and the domain (`a***@example.com`);
    dates (`YYYY-MM-DD...`) keep only the year (`1987-**-**`); phone-like strings keep the last 4 characters;
    everything else keeps its first character followed by `***`. `column` only serves as a hint for numbers
    stored in phone columns."""
    if value is None:
        return None
    s = str(value)
    if (m := _EMAIL.match(s)) is not None:
        return f"{s[0]}***@{m.group(1)}"
    if (m := _DATE.match(s)) is not None:
        return f"{m.group(1)}-**-**"
    digits = sum(ch.isdigit() for ch in s)
    if (_PHONE.match(s) and digits >= 7) or (_PHONE_COLUMN.search(column or "") and digits >= 4):
        return f"***{s[-4:]}"
    return f"{s[:1]}***"


def mask_rows(rows: list[list], plan: MaskPlan) -> list[list]:
    """Apply a mask plan to fetched rows (lists in projection order); rows are copied, never changed in place."""
    if not plan:
        return rows
    out = []
    for row in rows:
        r = list(row)
        for i, (_table, column) in plan.items():
            if i < len(r):
                r[i] = mask_value(column, r[i])
        out.append(r)
    return out


# -- all together -----------------------------------------------------------------------------------------------


@dataclass
class GuardResult:
    sql: str
    masked: MaskPlan = field(default_factory=dict)


def guard_with_policies(sql: str, dialect: str | None, allowed_tables: set[str],
                        restricted_columns: dict[str, set[str]] | None, max_rows: int,
                        policies: Policies) -> GuardResult:
    """`guard` plus the principal's policies. Returns the SQL to execute and the output columns the caller
    must mask (`mask_rows(rows, result.masked)`) before returning rows.

    With `pii: block` this is exactly `guard` followed by the row filters. With `pii: mask` the guard runs with
    no restricted columns and `mask_plan` takes over the restricted-column check. That is safe because the
    guard's other checks (one statement, SELECT only, approved tables, forbidden nodes, LIMIT) still run, and
    `mask_plan` is a strictly stricter version of the check it replaces: every use of a restricted column other
    than a plain top-level projection raises as `guard` would, and the plain projections it lets through are
    reported so their values are masked before they leave the service."""
    restricted = normalise_restricted(restricted_columns)
    if policies.pii == "mask" and restricted:
        safe = guard(sql, dialect, allowed_tables, None, max_rows)
        masked = mask_plan(safe, dialect, restricted)
    else:
        safe = guard(sql, dialect, allowed_tables, restricted, max_rows)
        masked = {}
    return GuardResult(apply_row_filters(safe, dialect, policies.row_filters), masked)
