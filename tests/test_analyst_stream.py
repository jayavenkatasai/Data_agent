"""Streaming, tracing and the model-planned deep path of the analyst (the model is a fake: no network)."""

import json

import pytest
from fastapi.testclient import TestClient

from kp.agent.analyst import Analyst
from kp.common.settings import Settings
from kp.governance.rbac import Principal
from kp.llm.gateway import LLMGateway
from kp.llm.providers import ChatReply
from kp.service.api import create_app
from kp.service.context import ContextService

P = Principal("analyst-test", "analyst")


class ScriptedModel:
    """Answers each prompt id with canned JSON, so the deep path can be exercised deterministically."""

    name, model, base_url = "fake", "fake-model", "local"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, messages, temperature, timeout):  # noqa: ANN001
        system, user = messages[0]["content"], messages[1]["content"]
        if "deciding how to answer a business question" in system:  # plan_analysis
            self.calls.append("plan")
            if "vague" in user.lower():
                return ChatReply(json.dumps({"needs_clarification": True, "clarification": {
                    "question": "Which metric do you mean?", "options": ["revenue", "order count"]}, "steps": []}))
            if "second half" in user.lower():
                return ChatReply(json.dumps({"needs_clarification": False, "approach": "Compare the halves", "steps": [
                    {"id": "h1", "question": "Revenue by sales channel", "purpose": "first half",
                     "start": "2024-01-01", "end": "2024-07-01"},
                    {"id": "h2", "question": "Revenue by sales channel", "purpose": "second half",
                     "start": "2024-07-01", "end": "2025-01-01"}]}))
            if "china" in user.lower():
                return ChatReply(json.dumps({"needs_clarification": False, "approach": "Compare the groups", "steps": [
                    {"id": "cn", "question": "Return rate by product", "purpose": "Chinese suppliers",
                     "filters": [{"concept": "Supplier.country", "op": "=", "value": "cn"}]},
                    {"id": "rest", "question": "Return rate by product", "purpose": "everyone else",
                     "filters": [{"concept": "Supplier.country", "op": "!=", "value": "CN"}]},
                    {"id": "web", "question": "Revenue by sales channel", "purpose": "a list filter",
                     "filters": [{"concept": "Order.channel", "op": "in", "value": ["WEB", "app"]}]}]}))
            return ChatReply(json.dumps({"needs_clarification": False, "approach": "Look at revenue by month, then "
                                         "by category", "steps": [
                                             {"id": "s1", "question": "Monthly revenue trend", "purpose": "trend"},
                                             {"id": "s2", "question": "Revenue by product category",
                                              "purpose": "drivers"}]}))
        if "writing the answer to a business question from the results" in system:  # synthesize_analysis
            self.calls.append("synth")
            return ChatReply(json.dumps({"narrative": "Revenue moved month by month; categories explain part of it.",
                                         "insights": ["Cycling is the largest category"], "chart_step": "s2",
                                         "caveats": ["No cost data"]}))
        if "for a business reader" in system:  # narrate_answer
            self.calls.append("narrate")
            return ChatReply(json.dumps({"narrative": "A natural story about the numbers.", "insights": ["one"]}))
        self.calls.append("other")
        return ChatReply('{"sql": "", "tables_used": [], "explanation": ""}')


@pytest.fixture
def scripted(demo):
    model = ScriptedModel()
    gw = LLMGateway(Settings(state_dir=demo.settings.state_dir, llm_model="fake/model", llm_max_retries=0,
                             _env_file=None), demo.ops, provider=model)
    return Analyst(ContextService(demo), gw), model


def test_stream_emits_retrieval_events_then_the_answer_with_a_trace(demo):
    analyst = Analyst(ContextService(demo), demo.gateway("demo"))
    events = list(analyst.stream(P, "demo", "Revenue by product category"))
    types = [e["type"] for e in events]
    assert types[0] == "understand" and types[-1] == "answer"
    assert types.index("select") > types.index("source") > types.index("retrieve")
    stages = [e["stage"] for e in events if e["type"] == "retrieve"]
    assert stages[:3] == ["tables", "columns", "concepts"]
    metric = next(e for e in events if e["type"] == "metric")
    assert metric["resolved"] and metric["columns"] == {"OrderLine.net_amount": "urn:kp:demo:acme:dw_fct_sales.net_amt"}
    select = next(e for e in events if e["type"] == "select")
    assert {t["name"] for t in select["tables"]} >= {"dw_fct_sales", "prod", "prod_cat"} and select["joins"]
    answer = events[-1]
    assert answer["status"] == "ok" and answer["trace"]["nodes"] and answer["trace"]["edges"]
    roles = {n["role"] for n in answer["trace"]["nodes"]}
    assert {"selected", "metric", "used", "join"} <= roles
    assert any(e["label"] == "REFERENCES" for e in answer["trace"]["edges"])
    assert answer["explanation"]["summary"].startswith("This number comes from dw_fct_sales.net_amt")
    assert "computed as l.qty * l.unit_prc - l.disc_amt" in answer["explanation"]["summary"]
    assert "not confirmed that meaning yet" in answer["explanation"]["summary"]


def test_deep_mode_plans_runs_steps_and_synthesises(scripted):
    analyst, model = scripted
    events = []
    a = analyst.analyze(P, "demo", "Why did revenue change by category?", trace=events.append)
    assert a["status"] == "ok" and a["kind"] == "multi" and model.calls[0] == "plan" and "synth" in model.calls
    assert [s["id"] for s in a["steps"]] == ["s1", "s2"] and a["steps"][0]["chart"]["type"] == "line"
    assert a["chart"]["type"] == "bar" and a["sql"].startswith("SELECT prod_cat.cat_nm")  # chart_step s2
    assert a["narrative"].startswith("Revenue moved") and a["caveats"] == ["No cost data"]
    plan = next(e for e in events if e["type"] == "plan" and e["kind"] == "multi")
    assert len(plan["steps"]) == 2
    done = [e for e in events if e["type"] == "step" and e["status"] == "done"]
    assert [e["id"] for e in done] == ["s1", "s2"] and all(e["rows"] for e in done)
    assert {"dw_fct_sales", "prod_cat"} <= set(a["explanation"]["tables"])


def test_planner_steps_can_carry_date_windows(scripted):
    analyst, _ = scripted
    a = analyst.analyze(P, "demo", "Why did revenue drop in the second half of 2024 compared to the first half?")
    assert a["status"] == "ok" and a["kind"] == "multi" and [s["id"] for s in a["steps"]] == ["h1", "h2"]
    h1, h2 = a["steps"]
    assert "dw_fct_sales.ord_dt >= '2024-01-01' AND dw_fct_sales.ord_dt < '2024-07-01'" in h1["sql"]
    assert "dw_fct_sales.ord_dt >= '2024-07-01' AND dw_fct_sales.ord_dt < '2025-01-01'" in h2["sql"]
    assert h1["row_count"] == 3 and h2["row_count"] == 3 and h1["rows"] != h2["rows"]
    assert h1["narrative"].startswith("Revenue by sales channel from 2024-01-01 to 2024-07-01")


def test_planner_steps_can_carry_categorical_filters(scripted):
    analyst, _ = scripted
    events = []
    a = analyst.analyze(P, "demo", "Do products from suppliers in China have higher return rates than products "
                        "from other countries?", trace=events.append)
    assert a["status"] == "ok" and a["kind"] == "multi" and [s["id"] for s in a["steps"]] == ["cn", "rest", "web"]
    cn, rest, web = a["steps"]
    assert "LEFT JOIN supp ON prod.supp_id = supp.supp_id WHERE supp.cntry_cd = 'CN'" in cn["sql"]
    assert "WHERE supp.cntry_cd <> 'CN'" in rest["sql"] and cn["rows"] != rest["rows"]
    assert "WHERE sls_ord_hdr.chnl_cd IN ('WEB', 'APP')" in web["sql"] and web["row_count"] == 2
    assert any("Filtered to Supplier.country = CN" in s for s in a["explanation"]["steps"])
    plan = next(e for e in events if e["type"] == "plan" and e["kind"] == "multi")
    assert plan["steps"][0]["filters"] == [{"concept": "Supplier.country", "op": "=", "value": "cn"}]


def test_words_the_plan_cannot_account_for_go_to_model_written_sql(scripted):
    analyst, model = scripted
    events = []
    a = analyst.analyze(P, "demo", "Return rate for products from suppliers in China", mode="fast",
                        trace=events.append)
    # the fake model cannot write SQL, so the step fails loudly instead of silently dropping the condition
    assert a["status"] != "ok" or "supp" in a.get("sql", "")
    status = [e["text"] for e in events if e["type"] == "status"]
    assert any("does not account for supplier" in t for t in status) and "other" in model.calls
    b = analyst.analyze(P, "demo", "Return rate by product", mode="fast")
    assert b["status"] == "ok" and "other" not in model.calls[-1:] and "supp" not in b["sql"]


def test_a_time_breakdown_without_a_date_column_is_not_silently_dropped(scripted, demo):
    analyst, model = scripted
    events = []
    analyst.analyze(P, "demo", "How many suppliers were added per month in 2024?", mode="fast", trace=events.append)
    status = [e["text"] for e in events if e["type"] == "status"]
    assert any("No date column was found for the time breakdown" in t for t in status) and "other" in model.calls
    # without a model the deterministic total is still returned, but the answer says what it could not do
    plain = Analyst(ContextService(demo), demo.gateway("demo"))
    events.clear()
    a = plain.analyze(P, "demo", "How many suppliers were added per month in 2024?", trace=events.append)
    assert a["status"] == "ok" and "COUNT(*)" in a["sql"] and "supp" in a["sql"]
    assert any("rather than the time breakdown" in e["text"] for e in events if e["type"] == "status")


def test_deep_mode_can_ask_a_clarifying_question_and_fast_mode_never_plans(scripted):
    analyst, model = scripted
    a = analyst.analyze(P, "demo", "Why is the vague revenue thing changing?", mode="deep")
    assert a["status"] == "clarify" and a["message"] == "Which metric do you mean?"
    assert [o["label"] for o in a["options"]] == ["revenue", "order count"] and "question" in a["options"][0]
    model.calls.clear()
    b = analyst.analyze(P, "demo", "Why did revenue change by category?", mode="fast")
    assert b["status"] == "ok" and "plan" not in model.calls and "narrate" in model.calls
    assert b["narrative"] == "A natural story about the numbers." and b["insights"] == ["one"]


def test_stream_endpoint_sends_server_sent_events(demo):
    client = TestClient(create_app(demo))
    with client.stream("POST", "/v1/workspaces/demo/chat/stream", headers={"X-API-Key": "kp-dev-agent"},
                       json={"question": "Number of orders per sales channel", "source": "acme"}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[0]["type"] == "understand" and events[-1]["type"] == "answer" and events[-1]["status"] == "ok"
    assert client.post("/v1/workspaces/demo/chat/stream", json={"question": "x"}).status_code == 401
