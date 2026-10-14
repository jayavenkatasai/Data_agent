"""The semantic layer: metrics defined once over concepts, resolved to SQL per source through the mappings."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from kp.packs.loader import DomainPack, load_pack
from kp.semantic import metrics as sm

ROOT = Path(__file__).resolve().parents[1]


def test_commerce_metrics_load_and_install():
    pack = load_pack(ROOT / "packs" / "commerce")
    ids = {m.id for m in pack.metrics}
    assert {"revenue", "average_order_value", "return_rate", "order_count"} <= ids
    rev = next(m for m in pack.metrics if m.id == "revenue")
    assert rev.refs == ["OrderLine.net_amount"] and rev.concept_id == "Metric.revenue"
    events = list(pack.install_events("ws"))
    kinds = [e.payload.properties.get("concept_kind") for e in events if e.payload.kind == "vertex_upsert"]
    assert kinds.count("metric") == len(pack.metrics)
    uses = [e for e in events if e.payload.kind == "edge_upsert" and e.payload.properties.get("relation") == "uses"]
    assert len(uses) >= len(pack.metrics)


def test_metric_and_rule_validation():
    entity = {"id": "A", "name": "A", "attributes": [{"id": "x", "name": "X"}]}
    base = {"name": "p", "version": "1", "entities": [entity]}
    DomainPack(**base, metrics=[{"id": "m", "name": "M", "expression": "SUM({A.x})"}])
    with pytest.raises(ValidationError, match="unknown concept"):
        DomainPack(**base, metrics=[{"id": "m", "name": "M", "expression": "SUM({A.nope})"}])
    with pytest.raises(ValidationError, match="references no concept"):
        DomainPack(**base, metrics=[{"id": "m", "name": "M", "expression": "SUM(x)"}])
    with pytest.raises(ValidationError, match="unknown concept"):
        DomainPack(**base, rules=[{"id": "r", "kind": "limit", "subjects": ["A.nope"], "max": 1, "message": "m"}])
    with pytest.raises(ValidationError, match="exactly one subject"):
        DomainPack(**base, rules=[{"id": "r", "kind": "limit", "subjects": ["A.x", "A.x"], "max": 1, "message": "m"}])
    ok = DomainPack(**base, metrics=[{"id": "m", "name": "M", "expression": "SUM({A.x})"}],
                    rules=[{"id": "r", "kind": "limit", "subjects": ["A.x"], "max": 1, "message": "m"}],
                    glossary=[{"term": "M", "definition": "d", "concept": "Metric.m"}])
    assert ok.rules[0].concept_id == "Rule.r"


def test_metrics_resolve_to_sql_on_the_demo(demo):
    g = demo.graph
    ms = {m.get("concept_id"): m for m in sm.metric_vertices(g, "demo")}
    assert "Metric.revenue" in ms

    # net_amt -> OrderLine.net_amount sits in the review queue (0.79 < 0.85): with accepted mappings only, the
    # metric is honestly unresolved; with the queue as a flagged fallback it resolves and says so.
    strict = sm.resolve_metric(g, "demo", ms["Metric.revenue"], "acme")
    assert strict.expression is None and strict.missing == ["OrderLine.net_amount"]
    pending = sm.pending_proposals(demo.ops, "demo", g)
    rev = sm.resolve_metric(g, "demo", ms["Metric.revenue"], "acme", pending=pending)
    assert rev.expression == "SUM(dw_fct_sales.net_amt)" and rev.tables == ["dw_fct_sales"] and not rev.missing
    assert rev.tentative == ["OrderLine.net_amount"]
    assert rev.sql.startswith("SELECT SUM(dw_fct_sales.net_amt) AS revenue FROM dw_fct_sales")
    assert {"concept": "Order.order_date", "column": "dw_fct_sales.ord_dt"} in rev.dimensions

    aov = sm.resolve_metric(g, "demo", ms["Metric.average_order_value"], "acme", pending=pending)
    assert aov.tables == ["dw_fct_sales"]  # one table holds both references: no join needed

    rr = sm.resolve_metric(g, "demo", ms["Metric.return_rate"], "acme", pending=pending)
    assert not rr.missing and "rtn.rtn_id" in rr.expression and "rtn" in rr.tables and rr.joins
    # the denominator must count *order lines* (a table that IS an order line), never the returns table's copy
    # of the line key, and the SQL must start from the grain table with LEFT JOINs so every line stays in it
    line_col = rr.columns["OrderLine.line_id"]
    assert line_col in {"sls_ord_ln.ord_ln_id", "dw_fct_sales.ord_ln_id"}  # never rtn.ord_ln_id
    assert rr.from_table == line_col.split(".")[0] and rr.sql.startswith(
        f"SELECT COUNT(DISTINCT rtn.rtn_id) * 1.0 / COUNT(DISTINCT {line_col}) AS return_rate FROM {rr.from_table}")
    assert " LEFT JOIN rtn ON " in rr.sql and "CROSS" not in rr.sql and ", rtn" not in rr.sql

    engine = demo.connector("demo", "acme").sql_engine()
    with engine.connect() as c:  # the generated SQL actually runs and gives sensible numbers
        assert c.execute(text(rev.sql)).scalar() > 0
        assert 0 < c.execute(text(rr.sql)).scalar() < 1

    mk = sm.resolve_metric(g, "demo", ms["Metric.revenue"], "marketplace", pending=pending)
    assert mk.expression is None and mk.missing == ["OrderLine.net_amount"]  # never guesses

    auto = sm.resolve_metric(g, "demo", ms["Metric.average_review_score"])
    assert auto.source == "marketplace" and auto.expression == "AVG(reviews.score)"


def test_metric_matching(demo):
    ms = sm.metric_vertices(demo.graph, "demo")
    abbr = demo.abbreviations("demo")
    ids = lambda qn: [m.get("concept_id") for m in sm.match_metrics(ms, qn, abbr)]  # noqa: E731
    assert ids("What was total revenue in 2024?")[0] == "Metric.revenue"
    assert ids("average order value by month")[0] == "Metric.average_order_value"
    assert "Metric.order_count" not in ids("average order value by month")
    assert "Metric.order_count" in ids("Number of orders per sales channel")
    assert ids("Which warehouses have the most stock on hand?") == []


def test_metrics_are_searchable_as_their_own_kind(demo):
    from kp.governance.rbac import Principal
    from kp.service.context import ContextService

    hits = ContextService(demo).search(Principal("t", "analyst"), "demo", "revenue", k=3, kinds={"metric"})
    assert hits and hits[0]["kind"] == "metric" and hits[0]["name"] == "Revenue"
