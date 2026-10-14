"""Change detection on re-ingest, breaking-change flags, alerts, and impact analysis."""

import shutil
import sqlite3

import httpx
from conftest import make_platform

from kp.changes import alerts
from kp.governance.rbac import Principal
from kp.semantic import metrics as sm
from kp.service.context import ContextService

P = Principal("c", "analyst")


def _platform_with_acme(data_dir, tmp_path):
    db = tmp_path / "acme.db"
    shutil.copy(data_dir / "acme.db", db)
    p = make_platform(tmp_path / "state")
    p.create_workspace("w")
    p.install_pack("w", "commerce")
    p.add_source("w", "acme", "sql", {"url": f"sqlite:///{db}"})
    p.run("w")
    return p, db


def test_reingest_detects_added_dropped_and_retyped_and_removes_dropped_vertices(data_dir, tmp_path):
    p, db = _platform_with_acme(data_dir, tmp_path)
    assert p.ops.list_changes("w") == []  # first crawl: nothing to compare with
    assert p.graph.get("urn:kp:w:acme:rtn") is not None

    sent = []
    alerts_client = httpx.Client(transport=httpx.MockTransport(
        lambda req: (sent.append(req), httpx.Response(200))[1]))
    p.ops.set_setting("w", "alert_webhook_url", "https://alerts.example/hook")

    con = sqlite3.connect(db)
    con.executescript("""
        DROP TABLE rtn;
        ALTER TABLE shpmt DROP COLUMN trk_no;
        ALTER TABLE prod ADD COLUMN color TEXT;
    """)
    con.close()
    original_send = alerts.send_alert
    alerts.send_alert = lambda url, payload, client=None, timeout=5.0: original_send(url, payload, alerts_client)
    try:
        report = p.ingest("w", "acme")
    finally:
        alerts.send_alert = original_send
    stage = next(s for s in report.stages if s.stage == "acme:discover")
    assert stage.details["added"] == 1 and stage.details["dropped"] == 2 and stage.details["breaking"] >= 1

    rows = p.ops.list_changes("w")
    by_name = {r["name"]: r for r in rows}
    assert by_name["prod.color"]["kind"] == "added" and by_name["prod.color"]["breaking"] == 0
    rtn = by_name["rtn"]
    assert rtn["kind"] == "dropped" and rtn["breaking"] == 1
    assert any("is mapped to" in r for r in rtn["reasons"]) and any("metric" in r for r in rtn["reasons"])
    assert by_name["shpmt.trk_no"]["kind"] == "dropped"
    # the graph no longer carries what the source lost, and nothing dangles
    assert p.graph.get("urn:kp:w:acme:rtn") is None and p.graph.get("urn:kp:w:acme:shpmt.trk_no") is None
    assert all(p.graph.get(e.dst) is not None for v in p.graph.vertices(workspace="w")
               for e in p.graph.out_edges(v.urn))
    assert p.graph.get("urn:kp:w:acme:prod.color") is not None
    # the alert went out with the breaking changes only
    assert len(sent) == 1 and b"rtn" in sent[0].content and b"prod.color" not in sent[0].content
    # a metric that needed the dropped table is now honestly unresolvable
    rr = next(m for m in sm.metric_vertices(p.graph, "w") if m.get("concept_id") == "Metric.return_rate")
    assert sm.resolve_metric(p.graph, "w", rr, "acme").missing == ["Return.return_id"]
    # listing filters and acknowledgement
    assert {r["name"] for r in p.ops.list_changes("w", breaking=True)} >= {"rtn"}
    assert p.ops.acknowledge_changes("w", [rtn["id"]]) == 1


def test_impact_analysis_lists_everything_downstream(demo):
    ctx = ContextService(demo)
    imp = ctx.impact(P, "demo", "urn:kp:demo:acme:sls_ord_ln.qty")
    assert imp["breaking"] and imp["label"] == "Field"
    names = {d["name"] for d in imp["downstream"]}
    assert "dw_fct_sales.qty" in names and "dw_fct_sales.net_amt" in names and "rpt_monthly_rev.tot_net_amt" in names
    assert any(c["concept_id"] == "OrderLine.quantity" for c in imp["concepts"])
    assert any(m["name"] == "Units sold" for m in imp["metrics"])
    assert imp["summary"].startswith("Changing sls_ord_ln.qty would affect")
    table = ctx.impact(P, "demo", "urn:kp:demo:acme:cust_mstr")
    assert table["label"] == "Asset" and any(j["name"].startswith("sls_ord_hdr") for j in table["joins"])
    assert any(d["name"] == "dw_dim_cust" for d in table["downstream"])
    lonely = ctx.impact(P, "demo", "urn:kp:demo:acme:whse.city_nm")
    assert lonely["summary"].startswith(("Nothing in the graph depends on", "Changing"))
