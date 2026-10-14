"""The analyst: metric questions become SQL, a story, a chart and an explanation without a model."""

import pytest
from fastapi.testclient import TestClient

from kp.agent.analyst import Analyst, _grain, _top, feedback_questions
from kp.governance.rbac import Principal
from kp.service.api import create_app
from kp.service.context import ContextService

P = Principal("analyst-test", "analyst")


@pytest.fixture(scope="module")
def analyst(demo):
    return Analyst(ContextService(demo), demo.gateway("demo"))


def test_metric_by_dimension_gives_story_chart_rows_and_provenance(analyst):
    a = analyst.analyze(P, "demo", "Revenue by product category")
    assert a["status"] == "ok" and a["source"] == "acme"
    assert a["chart"]["type"] == "bar" and a["row_count"] == 15 and len(a["chart"]["x"]) == 15
    assert "SUM(dw_fct_sales.net_amt)" in a["sql"] and "prod_cat.cat_nm" in a["sql"]
    assert "LEFT JOIN prod_cat" in a["sql"]
    assert a["narrative"].startswith("Revenue by category") and "Cycling leads" in a["narrative"]
    assert a["metric"]["metric_id"] == "Metric.revenue"
    ex = a["explanation"]
    assert ex["steps"][0].startswith("Revenue is defined") and any("category" in s for s in ex["steps"])
    assert {"dw_fct_sales", "prod", "prod_cat"} <= set(ex["tables"])
    assert any(c["column"] == "dw_fct_sales.net_amt" and c["derived_from"] for c in ex["columns"])
    assert a["elapsed_ms"] < 3000 and a["suggestions"]


def test_year_filter_and_scalar_number(analyst):
    a = analyst.analyze(P, "demo", "What was total revenue in 2024?")
    assert a["status"] == "ok" and a["chart"]["type"] == "number" and a["row_count"] == 1
    assert "dw_fct_sales.ord_dt >= '2024-01-01'" in a["sql"] and "< '2025-01-01'" in a["sql"]
    assert a["narrative"].startswith("Revenue in 2024 is") and a["chart"]["value"] > 0


def test_monthly_trend_is_a_line_with_latest_vs_previous(analyst):
    a = analyst.analyze(P, "demo", "Monthly revenue trend")
    assert a["status"] == "ok" and a["chart"]["type"] == "line"
    assert a["chart"]["x"][0] == "2023-01" and a["chart"]["x"] == sorted(a["chart"]["x"])
    assert "versus" in a["narrative"] and "strongest month" in a["narrative"]


def test_counting_an_entity_by_dimension_needs_no_metric(analyst):
    a = analyst.analyze(P, "demo", "How many customers are in each customer segment?")
    assert a["status"] == "ok" and a["row_count"] == 3 and "COUNT(*)" in a["sql"]
    assert sum(r[-1] for r in a["rows"]) == 1500 and "Consumer leads" in a["narrative"]


def test_top_n_reads_the_dimension_before_by(analyst):
    a = analyst.analyze(P, "demo", "Top 5 products by revenue")
    assert a["status"] == "ok" and a["row_count"] == 5 and "LIMIT 5" in a["sql"] and "prod.prod_nm" in a["sql"]
    assert a["narrative"].startswith("Revenue by product: the 5 highest are")


def test_ratio_by_numerator_dimension_keeps_a_global_denominator(analyst):
    a = analyst.analyze(P, "demo", "Return rate by return reason")
    assert a["status"] == "ok" and a["row_count"] == 4
    assert "(SELECT COUNT(DISTINCT" in a["sql"] and "GROUP BY return_reason" in a["sql"]
    assert all(0 < r[-1] < 0.05 for r in a["rows"])  # each reason's share of all lines, not 100% each
    overall = analyst.analyze(P, "demo", "Return rate")
    assert overall["chart"]["type"] == "number" and 0 < overall["chart"]["value"] < 0.1
    assert abs(sum(r[-1] for r in a["rows"]) - overall["chart"]["value"]) < 0.001


def test_planner_filters_reach_a_ratio_global_denominator(analyst, demo):
    from kp.agent.analyst import StepFilter

    q = "Return rate by return reason"
    c = analyst.ctx.sql_context(P, "demo", q, source="acme")
    plan = analyst._plan("demo", q, c, "acme", demo.connector("demo", "acme").sql_dialect,
                         filters=[StepFilter(concept="Supplier.country", op="=", value="cn")])
    sql = plan["sql"]
    assert sql.count("supp.cntry_cd = 'CN'") == 2  # once in the outer query, once in the global denominator
    den = sql[sql.index("/ (SELECT"):]
    assert "FROM sls_ord_ln LEFT JOIN prod ON" in den and "LEFT JOIN supp ON" in den
    assert "WHERE supp.cntry_cd = 'CN')" in den and plan["filters_applied"] == ["Supplier.country = CN"]
    # an unknown value is not guessed: the builder steps aside so the model can write the SQL
    assert analyst._plan("demo", q, c, "acme", None, filters=[StepFilter(concept="Supplier.country", op="=",
                                                                        value="Atlantis")]) is None


def test_a_single_number_comes_with_its_trend_and_breakdown(analyst):
    a = analyst.analyze(P, "demo", "Revenue")
    assert a["status"] == "ok" and a["chart"]["type"] == "number"
    kinds = {s["id"]: s for s in a["steps"]}
    assert "trend" in kinds and kinds["trend"]["chart"]["type"] == "line" and len(kinds["trend"]["chart"]["x"]) > 6
    assert "GROUP BY period" in kinds["trend"]["sql"] and a["approach"].startswith("Also looked at")
    if "breakdown" in kinds:
        assert kinds["breakdown"]["chart"]["type"] == "bar" and "LIMIT 10" in kinds["breakdown"]["sql"]
    # the offline story already uses the follow-ups instead of stopping at the number
    assert "by month" in a["narrative"]


def test_a_date_asked_as_a_dimension_becomes_a_monthly_trend(analyst):
    a = analyst.analyze(P, "demo", "Revenue by order date")
    assert a["status"] == "ok" and a["chart"]["type"] == "line" and a["plan"]["grain"] == "month"
    assert a["plan"]["time_dimension"]["concept"].endswith("order_date") and a["plan"]["dimension"] is None
    assert "ORDER BY period" in a["sql"] and a["row_count"] < 200
    assert [s["id"] for s in a.get("steps", [])] in ([], ["breakdown"])


def test_top_n_dates_rank_days_by_the_measure_after_by(analyst):
    a = analyst.analyze(P, "demo", "Top 3 order dates by revenue", source="acme")
    assert a["status"] == "ok" and a["metric"]["metric_id"] == "Metric.revenue"
    assert a["row_count"] == 3 and "LIMIT 3" in a["sql"] and ", 1, 10)" in a["sql"]  # grouped by day, not timestamp
    assert all(len(str(r[0])) == 10 for r in a["rows"]) and a["chart"]["type"] == "bar"


def test_a_running_last_period_is_marked_and_not_compared():
    from kp.agent.analyst import Analyst as A

    rows = [["2025-04", 100.0], ["2025-05", 120.0], ["2025-06", 10.0]]
    summary = {"latest": {"label": "2025-06", "value": 10.0}, "previous": {"label": "2025-05", "value": 120.0},
               "change": -0.9167}
    A._apply_partial(summary, rows, {"period": "2025-06", "through": "2025-06-04"})
    assert summary["latest"]["label"] == "2025-05" and summary["change"] == 0.2
    chart = A._mark_chart({"type": "line", "x": ["2025-04", "2025-05", "2025-06"], "y": [1, 2, 3]},
                          {"period": "2025-06", "through": "2025-06-04"})
    assert chart["x"][-1] == "2025-06 (so far)" and chart["partial_last"] is True
    story = A._template_story({"label": "Revenue", "grain": "month", "additive": True, "kind": "metric"},
                              ["period", "revenue"], rows, {**summary, "total": 230.0, "top": None, "bottom": None})
    assert "latest complete month, 2025-05" in story and "only runs to 2025-06-04" in story


def test_non_additive_metrics_are_averaged_in_the_story(analyst):
    a = analyst.analyze(P, "demo", "Average review score by month")
    assert a["status"] == "ok" and a["source"] == "marketplace" and a["chart"]["type"] == "line"
    assert "on average" in a["narrative"] and "in total" not in a["narrative"]
    aov = analyst.analyze(P, "demo", "Average order value by month in 2024")
    assert aov["status"] == "ok" and aov["row_count"] == 12 and "on average" in aov["narrative"]


def test_aggregate_question_without_a_metric_falls_back_instead_of_guessing(analyst):
    a = analyst.analyze(P, "demo", "Average delivery time in days by carrier")
    assert a["status"] == "preview"  # offline: no model to write that SQL, so show the relevant table
    assert a["source"] == "acme" and a["columns"] and a["rows"] and "need a configured model" in a["narrative"]
    assert _grain("Average delivery time in days by carrier") is None and _grain("revenue by month") == "month"
    assert _grain("monthly revenue trend") == "month" and _top("top 5 products") == (5, "DESC")
    assert _top("lowest 3 categories") == (3, "ASC") and _top("revenue") == (None, "DESC")


def test_ambiguity_is_detected_and_a_metric_can_settle_it(analyst):
    assert Analyst._ambiguous([{"score": 1.0}, {"score": 0.9}])
    assert not Analyst._ambiguous([{"score": 1.0}, {"score": 0.5}])
    # pinning a source answers from it even when the other source scored higher
    a = analyst.analyze(P, "demo", "Number of orders per sales channel", source="acme")
    assert a["status"] == "ok" and a["source"] == "acme"
    sources = analyst.ctx.sql_context(P, "demo", "number of orders")["sources"]
    assert {s["source"] for s in sources} >= {"acme", "marketplace"}


def test_chat_and_feedback_endpoints(demo):
    client = TestClient(create_app(demo))
    agent = {"X-API-Key": "kp-dev-agent"}
    r = client.post("/v1/workspaces/demo/chat", json={"question": "Revenue by product category"}, headers=agent)
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["chart"]["type"] == "bar"
    assert client.post("/v1/workspaces/demo/chat", json={"question": "x"}).status_code == 401
    fb = client.post("/v1/workspaces/demo/feedback", headers=agent, json={
        "question": "Revenue by product category", "correct": True, "sql": r.json()["sql"], "source": "acme"})
    assert fb.status_code == 200 and fb.json()["stored"]
    assert client.get("/v1/workspaces/demo/feedback", headers=agent).status_code == 403  # needs review:read
    items = client.get("/v1/workspaces/demo/feedback", headers={"X-API-Key": "kp-dev-steward"}).json()
    assert items and items[0]["correct"] == 1
    qs = feedback_questions(demo.ops, "demo")
    assert qs and {"dw_fct_sales", "prod", "prod_cat"} <= set(qs[0]["gold_tables"]) and qs[0]["source"] == "acme"
    assert "Ask your data" in client.get("/chat").text
