"""A folder of CSV files. No declared keys: relationships are inferred later by the profiler.
For querying, files are loaded into an in-memory SQLite database (swap for DuckDB at scale)."""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from kp.common.events import Event
from kp.connectors.base import Connector, register


def _infer(values: list[str]) -> str:
    vals = [v for v in values if v != ""]
    if not vals:
        return "TEXT"
    for typ, fn in (("INTEGER", int), ("REAL", float)):
        try:
            for v in vals:
                fn(v)
            return typ
        except ValueError:
            continue
    try:
        for v in vals[:50]:
            datetime.fromisoformat(v)
        return "TIMESTAMP"
    except ValueError:
        return "TEXT"


@register
class CSVConnector(Connector):
    type_name = "csv"
    sql_dialect = "sqlite"

    def __init__(self, ctx, config):  # type: ignore[no-untyped-def]
        super().__init__(ctx, config)
        self.root = Path(config["path"])
        self._types: dict[str, dict[str, str]] = {}
        self._engine: Engine | None = None

    def test_connection(self) -> None:
        if not self.root.is_dir():
            raise FileNotFoundError(f"CSV folder not found: {self.root}")

    def _files(self) -> list[Path]:
        return sorted(self.root.glob(self.config.get("glob", "*.csv")))

    def _read(self, path: Path, n: int | None = None) -> tuple[list[str], list[dict[str, str]]]:
        with path.open(newline="", encoding=self.config.get("encoding", "utf-8")) as f:
            r = csv.DictReader(f)
            rows = []
            for i, row in enumerate(r):
                if n is not None and i >= n:
                    break
                rows.append(row)
            return list(r.fieldnames or []), rows

    def _column_types(self, path: Path) -> dict[str, str]:
        if path.stem not in self._types:
            cols, rows = self._read(path, 1000)
            self._types[path.stem] = {c: _infer([r.get(c, "") for r in rows]) for c in cols}
        return self._types[path.stem]

    def discover(self) -> Iterator[Event]:
        yield self.v(self.source_urn, "Source", name=self.ctx.source_name, source_type="csv",
                     path=str(self.root))
        for path in self._files():
            a_urn = self.asset_urn(path.stem)
            yield self.v(a_urn, "Asset", name=path.stem, qualified_name=path.stem, asset_type="file",
                         file=path.name, source=self.ctx.source_name)
            yield self.e(self.source_urn, "HAS_ASSET", a_urn)
            for i, (col, typ) in enumerate(self._column_types(path).items()):
                f_urn = self.field_urn(path.stem, col)
                yield self.v(f_urn, "Field", name=col, data_type=typ, ordinal=i, is_primary_key=False)
                yield self.e(a_urn, "HAS_FIELD", f_urn)

    def _typed(self, asset: str, row: dict[str, str]) -> dict[str, Any]:
        types = self._column_types(self.root / f"{asset}.csv")
        out: dict[str, Any] = {}
        for k, v in row.items():
            if v == "" or v is None:
                out[k] = None
            elif types.get(k) == "INTEGER":
                out[k] = int(v)
            elif types.get(k) == "REAL":
                out[k] = float(v)
            else:
                out[k] = v
        return out

    def sample(self, asset: str, n: int = 500) -> list[dict[str, Any]]:
        _, rows = self._read(self.root / f"{asset}.csv", n)
        return [self._typed(asset, r) for r in rows]

    def column_values(self, asset: str, column: str, limit: int = 20000) -> set[Any]:
        _, rows = self._read(self.root / f"{asset}.csv")
        vals = {self._typed(asset, r)[column] for r in rows}
        vals.discard(None)
        return set(list(vals)[:limit])

    def row_count(self, asset: str) -> int | None:
        with (self.root / f"{asset}.csv").open(newline="", encoding=self.config.get("encoding", "utf-8")) as f:
            return max(sum(1 for _ in f) - 1, 0)

    def sql_engine(self) -> Engine | None:
        if self._engine is None:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            for path in self._files():
                types = self._column_types(path)
                cols = ", ".join(f'"{c}" {t}' for c, t in types.items())
                conn.execute(f'CREATE TABLE "{path.stem}" ({cols})')
                _, rows = self._read(path)
                ph = ", ".join("?" for _ in types)
                conn.executemany(f'INSERT INTO "{path.stem}" VALUES ({ph})',
                                 [tuple(self._typed(path.stem, r).values()) for r in rows])
            conn.commit()
            self._engine = create_engine("sqlite://", creator=lambda: conn, poolclass=StaticPool)
        return self._engine
