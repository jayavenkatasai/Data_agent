"""Data-quality signals: is this table fresh, complete and the size it used to be?

Computed from the profiles the pipeline already takes, compared with the previous run's profile of the same
asset. Warnings are stored on the Asset vertex (``quality_warnings``) so every consumer (REST, MCP, the chat)
can say "the answer may be outdated" instead of silently returning stale numbers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


@dataclass
class AssetQuality:
    row_count: int | None = None
    last_record_at: str | None = None  # ISO date of the newest record across the asset's date columns
    null_rates: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_props(self) -> dict[str, Any]:
        return {"row_count": self.row_count, "last_record_at": self.last_record_at,
                "quality_warnings": self.warnings, "quality_checked_at": datetime.now().isoformat(timespec="seconds")}


def _parse_date(s: Any) -> date | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s)[:19].replace(" ", "T")).date()
    except ValueError:
        return None


def summarise(fields: list[tuple[str, dict[str, Any]]], row_count: int | None) -> AssetQuality:
    """Asset-level facts from the field profiles: newest date seen and the null rate per column."""
    qa = AssetQuality(row_count=row_count)
    newest: date | None = None
    for name, prof in fields:
        qa.null_rates[name] = float(prof.get("null_rate") or 0.0)
        if prof.get("pattern") == "date":
            d = _parse_date(prof.get("max"))
            if d and (newest is None or d > newest):
                newest = d
    qa.last_record_at = newest.isoformat() if newest else None
    return qa


def compare(current: AssetQuality, previous: dict[str, Any] | None, *, source_newest: date | None = None,
            null_jump: float = 0.2, row_drop: float = 0.3, lag_days: int = 60) -> list[str]:
    """Warnings worth telling an agent about. Thresholds are deliberately conservative."""
    out: list[str] = []
    if previous:
        before = previous.get("null_rates") or {}
        for col, rate in current.null_rates.items():
            old = before.get(col)
            if old is not None and rate - float(old) >= null_jump:
                out.append(f"null rate of {col} rose from {float(old):.0%} to {rate:.0%} since the last run")
        old_rows = previous.get("row_count")
        if old_rows and current.row_count is not None and current.row_count < (1 - row_drop) * old_rows:
            out.append(f"row count fell from {old_rows:,} to {current.row_count:,} since the last run")
        old_last = _parse_date(previous.get("last_record_at"))
        new_last = _parse_date(current.last_record_at)
        if old_last and new_last and new_last < old_last:
            out.append(f"newest record went back from {old_last} to {new_last}: data may have been reloaded")
    new_last = _parse_date(current.last_record_at)
    if source_newest and new_last and (source_newest - new_last).days > lag_days:
        out.append(f"newest record is from {new_last}, {(source_newest - new_last).days} days behind the newest "
                   f"table in this source ({source_newest}): the answer may be outdated")
    if current.row_count == 0:
        out.append("the table is empty")
    return out
