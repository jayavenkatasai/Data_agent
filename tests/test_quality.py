"""Data-quality signals: freshness, row counts and null-rate jumps between runs, surfaced in context."""

import shutil
import sqlite3
from datetime import date

from conftest import make_platform

from kp.agent.analyst import Analyst
from kp.governance.rbac import Principal
from kp.quality.signals import AssetQuality, compare, summarise
from kp.service.context import ContextService

P = Principal("q", "analyst")


def test_summarise_and_compare_unit():
    cur = summarise([("ord_dt", {"pattern": "date", "max": "2025-06-30", "null_rate": 0.0}),
                     ("amt", {"pattern": "decimal", "null_rate": 0.45})], row_count=600)
    assert cur.last_record_at == "2025-06-30" and cur.null_rates == {"ord_dt": 0.0, "amt": 0.45}
    prev = {"row_count": 1000, "last_record_at": "2025-07-15", "null_rates": {"amt": 0.05}}
    w = compare(cur, prev, source_newest=date(2025, 12, 1))
    assert any("null rate of amt rose from 5% to 45%" in x for x in w)
    assert any("row count fell from 1,000 to 600" in x for x in w)
    assert any("went back from 2025-07-15 to 2025-06-30" in x for x in w)
    assert any("154 days behind" in x for x in w)
    assert compare(summarise([], 0), None) == ["the table is empty"]
    assert compare(AssetQuality(row_count=10, last_record_at="2025-01-01", null_rates={"a": 0.1}),
                   {"row_count": 10, "last_record_at": "2025-01-01", "null_rates": {"a": 0.1}}) == []


def test_pipeline_records_counts_freshness_and_warns_after_data_breaks(data_dir, tmp_path):
    db = tmp_path / "acme.db"
    shutil.copy(data_dir / "acme.db", db)
    p = make_platform(tmp_path / "state")
    p.create_workspace("w")
    p.install_pack("w", "commerce")
    p.add_source("w", "acme", "sql", {"url": f"sqlite:///{db}"})
    p.ingest("w", "acme")
    p.index("w")
    hdr = p.graph.get("urn:kp:w:acme:sls_ord_hdr")
    assert hdr.get("row_count") == 6000 and hdr.get("last_record_at", "").startswith("2025-")
    assert hdr.get("quality_warnings") == []  # first run: nothing to compare with, and it is fresh
    inv = p.graph.get("urn:kp:w:acme:inv_stk")
    assert inv.get("row_count") == 600

    # the next load loses most of the shipments and blanks the delivery dates
    con = sqlite3.connect(db)
    con.execute("DELETE FROM shpmt WHERE shpmt_id > 1000")
    con.execute("UPDATE shpmt SET dlvry_dt = NULL")
    con.commit()
    con.close()
    p.ingest("w", "acme")
    p.index("w")
    shp = p.graph.get("urn:kp:w:acme:shpmt")
    warnings = shp.get("quality_warnings")
    assert any("row count fell from" in w for w in warnings)
    assert any("null rate of dlvry_dt rose" in w for w in warnings)
    assert p.graph.get("urn:kp:w:acme:sls_ord_hdr").get("quality_warnings") == []

    ctx = ContextService(p)
    asset = ctx.asset(P, "w", "urn:kp:w:acme:shpmt")
    assert asset["row_count"] == 1000 and asset["quality_warnings"] == warnings
    context = ctx.sql_context(P, "w", "shipments by carrier")
    assert "DATA QUALITY WARNINGS" in context["text"] and context["warnings"][0]["table"] == "shpmt"
    a = Analyst(ctx, p.gateway("w")).analyze(P, "w", "How many shipments per carrier?")
    assert a["status"] == "ok" and a["warnings"] and a["warnings"][0]["table"] == "shpmt"
