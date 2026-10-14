"""Learn from human reviews. Every approve/reject decision is labelled data; two things come out of it:

* **Calibration**: how precise the platform's proposals really were at each confidence level, and the lowest
  auto-accept threshold that still meets a target precision. Applied per workspace, so the review queue shrinks
  as stewards decide.
* **Exemplars**: an approved mapping of a field named like `order_ref` to `Order.order_id` is strong evidence for
  the next field named like that; a rejection is evidence against. Exemplars boost or penalise candidates on the
  next mapping run, without any model.

Both read the review queue in the ops store; neither writes to the graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kp.common.text import jaccard
from kp.graph.base import GraphStore

DECIDED = {"approved", "rejected"}


@dataclass
class Calibration:
    workspace: str
    current_threshold: float
    decided: int = 0
    approved_as_proposed: int = 0
    overridden: int = 0  # approved, but the steward picked another concept than the one proposed
    rejected: int = 0
    buckets: list[dict[str, Any]] = field(default_factory=list)  # per confidence band: proposals, correct
    suggested_threshold: float | None = None
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"workspace": self.workspace, "current_threshold": self.current_threshold, "decided": self.decided,
                "approved_as_proposed": self.approved_as_proposed, "overridden": self.overridden,
                "rejected": self.rejected, "buckets": self.buckets, "suggested_threshold": self.suggested_threshold,
                "reason": self.reason}


def calibrate(ops: Any, ws: str, current_threshold: float, floor: float, *, target_precision: float = 0.95,
              min_decisions: int = 20, min_support: int = 8) -> Calibration:
    """Measure proposal precision from decided mapping reviews and suggest a threshold.

    A proposal counts as correct when it was approved as proposed. The suggestion is the lowest band edge at or
    above ``floor`` such that proposals with confidence >= edge were at least ``target_precision`` correct, with
    at least ``min_support`` of them, and never above the current threshold (decided items all sit below it, so
    there is no evidence for raising it)."""
    cal = Calibration(ws, current_threshold)
    rows = [r for r in ops.list_reviews(ws, status=None, kind="mapping", limit=100000) if r["status"] in DECIDED]
    cal.decided = len(rows)
    labelled: list[tuple[float, bool]] = []
    for r in rows:
        if r["status"] == "approved" and r["final_urn"] == r["candidate_urn"]:
            cal.approved_as_proposed += 1
            labelled.append((float(r["confidence"]), True))
        elif r["status"] == "approved":
            cal.overridden += 1
            labelled.append((float(r["confidence"]), False))
        else:
            cal.rejected += 1
            labelled.append((float(r["confidence"]), False))
    edges = [round(floor + 0.05 * i, 2) for i in range(int(round((current_threshold - floor) / 0.05)) + 1)]
    for lo in edges:
        hi = round(lo + 0.05, 2)
        band = [ok for c, ok in labelled if lo <= c < hi]
        cal.buckets.append({"from": lo, "to": hi, "proposals": len(band), "correct": sum(band),
                            "precision": round(sum(band) / len(band), 3) if band else None})
    if cal.decided < min_decisions:
        cal.reason = f"need at least {min_decisions} decided reviews, have {cal.decided}"
        return cal
    best = None
    for lo in edges:
        above = [ok for c, ok in labelled if c >= lo]
        if len(above) >= min_support and sum(above) / len(above) >= target_precision:
            best = lo
            break
    if best is None:
        cal.reason = f"no confidence level at or above {floor} reached {target_precision:.0%} precision"
    elif best >= current_threshold:
        cal.reason = "proposals below the current threshold were not precise enough to lower it"
    else:
        cal.suggested_threshold = best
        cal.reason = (f"proposals with confidence >= {best} were {target_precision:.0%}+ correct in "
                      f"{sum(1 for c, _ in labelled if c >= best)} decisions")
    return cal


@dataclass(frozen=True)
class Exemplar:
    field_tokens: frozenset[str]
    asset_entity: str | None  # entity the field's asset was mapped to when the human decided, if any
    concept_id: str
    positive: bool  # approved (True) or rejected (False)
    by: str


class Exemplars:
    """Human decisions turned into evidence for the mapping engine."""

    def __init__(self, items: list[Exemplar]) -> None:
        self.items = items

    @classmethod
    def from_ops(cls, ops: Any, graph: GraphStore, ws: str, tokenize: Any) -> Exemplars:
        from kp.graph import queries as q

        items: list[Exemplar] = []
        for r in ops.list_reviews(ws, status=None, kind="mapping", limit=100000):
            if r["status"] not in DECIDED:
                continue
            subject = graph.get(r["subject_urn"])
            if subject is None or subject.label != "Field":
                continue
            asset_urn = q.asset_of(graph, subject.urn)
            m = q.accepted_mapping(graph, asset_urn) if asset_urn else None
            entity = m[0].get("concept_id") if m else None
            toks = frozenset(tokenize(subject.get("name")))
            if r["status"] == "approved" and r["final_urn"]:
                # an override ("X, not Y") is evidence for X on fields named alike; it says nothing general
                # about Y, which may still be right for a similarly named field elsewhere
                c = graph.get(r["final_urn"])
                if c is not None and c.get("concept_id"):
                    items.append(Exemplar(toks, entity, c.get("concept_id"), True, r["decided_by"] or "steward"))
            elif r["status"] == "rejected":
                c = graph.get(r["candidate_urn"] or "")
                if c is not None and c.get("concept_id"):
                    items.append(Exemplar(toks, entity, c.get("concept_id"), False, r["decided_by"] or ""))
        return cls(items)

    def __len__(self) -> int:
        return len(self.items)

    def evidence(self, field_tokens: list[str] | set[str], asset_entity: str | None, concept_id: str,
                 min_similarity: float = 0.8) -> tuple[float, str | None]:
        """(score delta, signal name) for one candidate concept on a field: +0.3 when a steward approved this
        concept for a field named alike, -0.3 when one rejected it, doubled when the asset entity matches too."""
        best, signal = 0.0, None
        toks = set(field_tokens)
        for ex in self.items:
            if ex.concept_id != concept_id:
                continue
            sim = jaccard(toks, ex.field_tokens)
            if sim < min_similarity:
                continue
            same_entity = ex.asset_entity is not None and ex.asset_entity == asset_entity
            delta = (0.3 if ex.positive else -0.3) * (1.5 if same_entity else 1.0) * sim
            if abs(delta) > abs(best):
                best, signal = delta, ("human_approved_alike" if ex.positive else "human_rejected_alike")
        return round(best, 3), signal
