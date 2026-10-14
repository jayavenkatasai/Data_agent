"""Profiles sampled rows: null rate, distinctness, top values, value pattern, and sensitivity (PII)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)
_PHONE = re.compile(r"^\+?[\d\s().-]{7,}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?")
_HEXID = re.compile(r"^[0-9a-f]{8,}$", re.I)

PII_TOKENS = {"email", "phone", "birth", "ssn", "passport", "tracking", "address", "line1", "first", "last"}
PII_PAIRS = {("first", "name"), ("last", "name"), ("full", "name")}


def _pattern(values: list[Any]) -> str:
    if not values:
        return "empty"
    sample = values[:200]
    if all(isinstance(v, bool) for v in sample):
        return "boolean"
    if all(isinstance(v, int) for v in sample):
        return "integer"
    if all(isinstance(v, (int, float)) for v in sample):
        return "decimal"
    strs = [str(v) for v in sample]
    for name, rx in (("email", _EMAIL), ("date", _DATE), ("hex_id", _HEXID), ("phone", _PHONE)):
        if sum(bool(rx.match(s)) for s in strs) / len(strs) >= 0.9:
            return name
    if max(len(s) for s in strs) <= 12 and len(set(strs)) <= max(10, len(strs) // 20):
        return "code"
    return "text"


def sensitivity(field_tokens: list[str], pattern: str) -> str:
    """Conservative PII tagging. Identifiers *pointing at* personal records (addr_id) are not PII;
    the personal values themselves (email, street line, birth date, names) are."""
    toks = set(field_tokens)
    is_identifier = "id" in toks or pattern in {"integer", "hex_id"}
    if pattern in {"email", "phone"} or toks & {"email", "phone", "ssn", "passport", "birth"}:
        return "pii"
    personal_name = any(a in toks and b in toks for a, b in PII_PAIRS)
    street = bool(toks & {"street", "line1"}) or (pattern == "text" and bool(toks & {"line", "address"}))
    if not is_identifier and (personal_name or street):
        return "pii"
    return "none"


def profile_column(values: list[Any], field_tokens: list[str]) -> dict[str, Any]:
    n = len(values)
    present = [v for v in values if v is not None and v != ""]
    distinct = len({str(v) for v in present})
    top = Counter(str(v)[:40] for v in present).most_common(5)
    pattern = _pattern(present)
    return {
        "rows_sampled": n,
        "null_rate": round(1 - len(present) / n, 4) if n else 0.0,
        "distinct_count": distinct,
        "distinct_ratio": round(distinct / len(present), 4) if present else 0.0,
        "top_values": [v for v, _ in top],
        "pattern": pattern,
        "sensitivity": sensitivity(field_tokens, pattern),
        "min": str(min(present, key=str))[:40] if present else None,
        "max": str(max(present, key=str))[:40] if present else None,
    }
