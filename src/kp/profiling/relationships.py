"""Infer join keys where none are declared (CSV files, warehouses without FK constraints).

Evidence combined into one confidence score:
  * name similarity between the referencing field and the referenced field/asset;
  * the referenced side looks like a key (unique, non-null);
  * value containment: referencing values are (almost) all present on the referenced side;
  * compatible value patterns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kp.common.text import jaccard

GENERIC = {"id", "code", "number", "key"}


@dataclass
class FieldInfo:
    urn: str
    asset_urn: str
    asset_tokens: list[str]
    name_tokens: list[str]
    profile: dict[str, Any]
    is_pk: bool
    has_declared_fk: bool


@dataclass
class InferredRef:
    src: str
    dst: str
    confidence: float
    evidence: dict[str, Any]


def _key_like(f: FieldInfo) -> bool:
    p = f.profile
    return f.is_pk or (p.get("distinct_ratio", 0) >= 0.98 and p.get("null_rate", 1) == 0
                       and p.get("pattern") not in {"decimal", "text", "boolean", "empty"})


def _singular(tokens: list[str]) -> set[str]:
    out = set()
    for t in tokens:
        out.add(t)
        if t.endswith("ies"):
            out.add(t[:-3] + "y")
        elif t.endswith("s") and len(t) > 3:
            out.add(t[:-1])
    return out


def name_score(a: FieldInfo, b: FieldInfo) -> float:
    """How strongly the names say `a` points at key `b`.

    Direct: `buyer_uid` ~ `buyer_uid`. Entity: `cust_id` ~ key of the `customer` asset.
    The referenced key's own specific words must all appear in `a` (`ord_id` must not match `ord_ln_id`)."""
    a_set = _singular(a.name_tokens)
    b_set = _singular(b.name_tokens)
    a_specific, b_specific = a_set - GENERIC, b_set - GENERIC
    direct = jaccard(a_set, b_set)
    b_entity = _singular(b.asset_tokens) | b_specific
    entity = len(a_specific & b_entity) / len(a_specific) if a_specific else 0.0
    score = max(direct, 0.9 * entity)
    if b_specific and not b_specific <= a_specific:
        score *= 0.5
    return score


def infer(fields: list[FieldInfo], values: dict[str, set[Any]], *, min_name: float = 0.5,
          min_containment: float = 0.9) -> list[InferredRef]:
    keys = [f for f in fields if _key_like(f)]
    out: list[InferredRef] = []
    for a in fields:
        if a.has_declared_fk or a.is_pk or a.profile.get("pattern") in {"decimal", "text", "boolean", "empty",
                                                                         "date"}:
            continue
        best: InferredRef | None = None
        for b in keys:
            if b.asset_urn == a.asset_urn or b.profile.get("pattern") != a.profile.get("pattern"):
                continue
            ns = name_score(a, b)
            if ns < min_name:
                continue
            if _key_like(a):
                specific = _singular(a.name_tokens) - GENERIC
                own = len(_singular(a.asset_tokens) & specific)
                other = len(_singular(b.asset_tokens) & specific)
                if own > other:
                    continue  # `a` is the primary key of its own entity, so it is the referenced side
            va, vb = values.get(a.urn, set()), values.get(b.urn, set())
            if not va or not vb:
                continue
            containment = len({str(x) for x in va} & {str(x) for x in vb}) / len(va)
            if containment < min_containment:
                continue
            conf = round(0.45 * ns + 0.45 * containment + (0.1 if b.is_pk else 0.05), 3)
            cand = InferredRef(a.urn, b.urn, min(conf, 0.99), {
                "name_score": round(ns, 3), "containment": round(containment, 3),
                "referenced_is_declared_pk": b.is_pk, "pattern": a.profile.get("pattern")})
            if best is None or cand.confidence > best.confidence:
                best = cand
        if best:
            out.append(best)
    return out
