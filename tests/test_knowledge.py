"""The knowledge layer: a pack drafted from an unknown schema, metrics drafted and validated, and the edits people
make from the application. Offline: KP_LLM_MODEL is empty, so the drafts are the deterministic ones."""

import shutil
from pathlib import Path

import pytest
import yaml
from conftest import make_platform, sample_acme_db
from fastapi.testclient import TestClient

from kp.agent.analyst import Analyst
from kp.governance.rbac import Principal
from kp.packs.loader import load_pack
from kp.semantic import drafter
from kp.semantic import metrics as sm
from kp.service.context import ContextService
from kp.service.routes_knowledge import build_router

ROOT = Path(__file__).resolve().parents[1]
ACME = sample_acme_db().resolve()  # generated: the local datasets/ copy is not in git
WS = "w"


def _stages():
    seen = []

    def progress(stage, seconds, details):
        assert isinstance(stage, str) and isinstance(seconds, float) and isinstance(details, dict)
        seen.append(stage)

    return seen, progress


@pytest.fixture(scope="module")
def kw(tmp_path_factory):
    """A fresh platform with the acme database ingested and no pack, then set up by setup_knowledge."""
    p = make_platform(tmp_path_factory.mktemp("knowledge"))
    p.create_workspace(WS)
    p.add_source(WS, "db", "sql", {"url": f"sqlite:///{ACME}"})
    p.run(WS)
    assert p.packs_for(WS) == []
    stages, progress = _stages()
    p.setup_result = drafter.setup_knowledge(p, WS, "tester", progress)
    p.setup_stages = stages
    return p


def _metrics_yaml(p, name=WS) -> list[dict]:
    pack = next(pk for pk in p.packs_for(WS) if pk.name == name)
    return (yaml.safe_load((pack.root / "metrics.yaml").read_text(encoding="utf-8")) or {}).get("metrics", [])


# -- setup -----------------------------------------------------------------------------------------------------

def test_setup_drafts_installs_and_maps_a_local_pack(kw):
    res = kw.setup_result
    assert res["pack"] == WS and res["drafted_pack"] is True and res["entities"] >= 10
    assert res["metrics_kept"] >= 6 and res["metrics_drafted"] >= res["metrics_kept"]
    assert all({"id", "reason"} <= set(d) for d in res["dropped"])
    assert {"draft_pack", "install_pack", f"map:{WS}", "draft_metrics", "index"} <= set(kw.setup_stages)
    # the pack lives in the workspace's local packs folder and loads on its own
    root = kw.settings.local_packs_dir() / WS
    assert (root / "pack.yaml").exists() and (root / "DRAFT_REPORT.md").exists() and (root / "metrics.yaml").exists()
    pack = load_pack(root)
    assert pack.name == WS and {"Customer", "Product", "SaleOrder", "SaleOrderLine"} <= {e.id for e in pack.entities}
    assert [pk.name for pk in kw.packs_for(WS)] == [WS]
    # metrics are in the graph and resolve to real columns
    vertices = {v.get("concept_id"): v for v in sm.metric_vertices(kw.graph, WS)}
    assert {f"Metric.{m['id']}" for m in _metrics_yaml(kw)} == set(vertices)
    pending = sm.pending_proposals(kw.ops, WS, kw.graph)
    orders = vertices["Metric.number_of_sale_orders"]
    r = sm.resolve_metric(kw.graph, WS, orders, "db", pending=pending)
    assert r.expression == "COUNT(DISTINCT sls_ord_hdr.ord_id)" and not r.missing
    assert orders.get("unit") == "count" and "SaleOrder.channel_code" in (orders.get("dimensions") or [])
    qty = vertices["Metric.total_quantity"]
    assert sm.resolve_metric(kw.graph, WS, qty, "db", pending=pending).expression == "SUM(sls_ord_ln.qty)"
    assert vertices["Metric.total_payment_amount"].get("unit") == "currency"
    for v in vertices.values():
        res = sm.resolve_metric(kw.graph, WS, v, None, pending=pending)
        assert res.expression and not res.missing, v.get("concept_id")


def test_analyst_answers_a_drafted_metric_without_a_model(kw):
    gw = kw.gateway(WS)
    assert gw.provider is None
    answer = Analyst(ContextService(kw), gw).analyze(Principal("t", "analyst"), WS,
                                                     "Number of sale orders by channel code")
    assert answer["status"] == "ok", answer
    assert answer["metric"]["metric_id"] == "Metric.number_of_sale_orders"
    assert "COUNT(DISTINCT sls_ord_hdr.ord_id)" in answer["sql"] and "GROUP BY" in answer["sql"]
    assert answer["plan"]["dimension"]["concept"] == "SaleOrder.channel_code"
    assert answer["row_count"] >= 2 and answer["columns"][0] == "channel"


def test_rerunning_setup_does_not_duplicate_metrics(kw):
    before = _metrics_yaml(kw)
    n_vertices = len(sm.metric_vertices(kw.graph, WS))
    stages, progress = _stages()
    res = drafter.setup_knowledge(kw, WS, "tester", progress)
    assert res["drafted_pack"] is False and res["metrics_drafted"] == 0 and res["metrics_kept"] == 0
    assert "draft_pack" not in stages and "index" in stages
    assert _metrics_yaml(kw) == before
    assert len(sm.metric_vertices(kw.graph, WS)) == n_vertices
    # drafting again on a pack that already has metrics adds nothing either: every id and formula is known
    assert drafter.draft_metrics(kw, WS) == []
    assert _metrics_yaml(kw) == before


# -- validation --------------------------------------------------------------------------------------------------

def test_validate_metric_rejects_bad_input(kw):
    unknown = drafter.validate_metric(kw, WS, {"id": "x", "name": "X", "expression": "SUM({SaleOrder.nope})"})
    assert unknown["ok"] is False and any("unknown concept 'SaleOrder.nope'" in e for e in unknown["errors"])
    bad = drafter.validate_metric(kw, WS, {"id": "y", "name": "Y", "expression": "SUM({SaleOrderLine.quantity}"})
    assert bad["ok"] is False and any("does not parse" in e for e in bad["errors"])
    no_ref = drafter.validate_metric(kw, WS, {"id": "z", "name": "Z", "expression": "COUNT(*)"})
    assert no_ref["ok"] is False and any("references no concept" in e for e in no_ref["errors"])
    slug = drafter.validate_metric(kw, WS, {"id": "Bad Id", "name": "B", "expression": "SUM({SaleOrderLine.quantity})"})
    assert slug["ok"] is True and slug["resolutions"][0]["source"] == "db"  # the id is slugged, not rejected
    dim = drafter.validate_metric(kw, WS, {"id": "d", "name": "D", "expression": "SUM({SaleOrderLine.quantity})",
                                           "dimensions": ["SaleOrder.nope"]})
    assert dim["ok"] is False and any("dimension 'SaleOrder.nope'" in e for e in dim["errors"])
    good = drafter.validate_metric(kw, WS, {
        "id": "gross_sales", "name": "Gross sales", "entity": "SaleOrderLine",
        "expression": "SUM({SaleOrderLine.quantity} * {SaleOrderLine.unit_price})",
        "dimensions": ["SaleOrder.channel_code"], "unit": "currency"})
    assert good["ok"] is True and good["errors"] == []
    res = good["resolutions"][0]
    assert res["sql_expression"] == "SUM(sls_ord_ln.qty * sls_ord_ln.unit_prc)" and res["tables"] == ["sls_ord_ln"]
    assert res["missing"] == []


# -- editing -----------------------------------------------------------------------------------------------------

def test_save_and_delete_metric_round_trip(kw):
    m = drafter.save_metric(kw, WS, {
        "id": "gross_sales", "name": "Gross sales", "description": "Quantity times unit price.",
        "expression": "SUM({SaleOrderLine.quantity} * {SaleOrderLine.unit_price})",
        "dimensions": ["SaleOrder.channel_code"], "unit": "currency", "synonyms": ["gross revenue"]})
    assert m.id == "gross_sales" and m.entity == "SaleOrderLine"
    row = next(r for r in _metrics_yaml(kw) if r["id"] == "gross_sales")
    assert row["expression"] == m.expression and row["dimensions"] == ["SaleOrder.channel_code"]
    v = sm.concept_by_id(kw.graph, WS, "Metric.gross_sales")
    assert v is not None and v.get("unit") == "currency" and v.get("pack") == WS
    assert sm.resolve_metric(kw.graph, WS, v, "db").expression == "SUM(sls_ord_ln.qty * sls_ord_ln.unit_prc)"
    # the API's read side sees it, and an edit replaces it in place
    assert ContextService(kw).metric(Principal("t", "analyst"), WS, "gross_sales")["unit"] == "currency"
    drafter.save_metric(kw, WS, {"id": "gross_sales", "name": "Gross sales", "expression": m.expression,
                                 "unit": "currency", "description": "Edited."})
    assert [r["id"] for r in _metrics_yaml(kw)].count("gross_sales") == 1
    assert sm.concept_by_id(kw.graph, WS, "Metric.gross_sales").get("description") == "Edited."
    with pytest.raises(drafter.InvalidMetric) as exc:
        drafter.save_metric(kw, WS, {"id": "nope", "name": "Nope", "expression": "SUM({SaleOrder.nope})"})
    assert exc.value.errors
    # a glossary term can point at the metric; deleting the metric takes the term with it
    t = drafter.save_term(kw, WS, "Gross sales", "Quantity times unit price", "Metric.gross_sales")
    assert t.concept == "Metric.gross_sales"
    pack = load_pack(kw.settings.local_packs_dir() / WS)
    assert any(x.term == "Gross sales" for x in pack.glossary)
    out = drafter.delete_metric(kw, WS, "gross_sales")
    assert out == {"deleted": "gross_sales", "pack": WS, "terms_removed": ["Gross sales"]}
    assert "gross_sales" not in {r["id"] for r in _metrics_yaml(kw)}
    assert sm.concept_by_id(kw.graph, WS, "Metric.gross_sales") is None
    assert not any(x.term == "Gross sales" for x in load_pack(kw.settings.local_packs_dir() / WS).glossary)
    with pytest.raises(KeyError):
        drafter.delete_metric(kw, WS, "gross_sales")


def test_glossary_and_ontology_edits(kw):
    t = drafter.save_term(kw, WS, "Channel", "Where the order was placed", "SaleOrder.channel_code")
    assert t.term == "Channel"
    pack = load_pack(kw.settings.local_packs_dir() / WS)
    assert [(x.term, x.concept) for x in pack.glossary if x.term == "Channel"] == [
        ("Channel", "SaleOrder.channel_code")]
    term = next(v for v in kw.graph.vertices("Term", WS) if v.get("name") == "Channel")
    assert term.get("definition") == "Where the order was placed"
    with pytest.raises(KeyError):
        drafter.save_term(kw, WS, "Nothing", "points nowhere", "SaleOrder.nope")

    e = drafter.update_entity(kw, WS, "SaleOrder", name="Order", description="A customer's order.",
                              synonyms=["purchase", "sale"])
    assert e["name"] == "Order" and e["synonyms"] == ["purchase", "sale"]
    pack = load_pack(kw.settings.local_packs_dir() / WS)
    ent = next(x for x in pack.entities if x.id == "SaleOrder")
    assert (ent.name, ent.description, ent.synonyms) == ("Order", "A customer's order.", ["purchase", "sale"])
    assert sm.concept_by_id(kw.graph, WS, "SaleOrder").get("name") == "Order"
    a = drafter.update_attribute(kw, WS, "SaleOrder.channel_code", description="Sales channel: WEB, STORE or APP.")
    assert a["description"].startswith("Sales channel") and a["concept_id"] == "SaleOrder.channel_code"
    assert sm.concept_by_id(kw.graph, WS, "SaleOrder.channel_code").get("description").startswith("Sales channel")
    attr = next(x for x in next(x for x in pack.entities if x.id == "SaleOrder").attributes if x.id == "channel_code")
    assert attr.name == "Channel code"  # untouched fields stay
    with pytest.raises(KeyError):
        drafter.update_entity(kw, WS, "Nope", name="x")
    with pytest.raises(KeyError):
        drafter.update_attribute(kw, WS, "SaleOrder.nope", name="x")


# -- routes ------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client(kw):
    from fastapi import FastAPI

    # a bare app: create_app wires the real knowledge router with the real authenticator, which would shadow
    # this router and its swappable test principal
    app = FastAPI()
    jobs = []

    def start_job(ws, kind, by, fn):
        stages, progress = _stages()
        result = fn(progress)
        jobs.append({"ws": ws, "kind": kind, "by": by, "stages": stages})
        return {"id": "test", "status": "done", "result": result}

    who = {"principal": Principal("tester", "admin")}
    app.include_router(build_router(kw, ContextService(kw), lambda: who["principal"], start_job))
    c = TestClient(app)
    c.who, c.jobs = who, jobs
    return c


def test_knowledge_overview_route(client):
    r = client.get(f"/v1/workspaces/{WS}/knowledge")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["packs"][0]["name"] == WS and body["packs"][0]["origin"] == "local" and body["packs"][0]["metrics"] >= 6
    assert body["concepts"]["entity"] >= 10 and body["concepts"]["attribute"] > 50 and body["concepts"]["metric"] >= 6
    assert body["mapped_fields"] > 50 and body["pending_reviews"] >= 0
    order = next(e for e in body["entities"] if e["id"] == "SaleOrder")
    channel = next(a for a in order["attributes"] if a["id"] == "SaleOrder.channel_code")
    assert channel["mapped_to"] == ["sls_ord_hdr.chnl_cd"]
    m = next(x for x in body["metrics"] if x["id"] == "number_of_sale_orders")
    assert m["resolves"] is True and m["sources"] == ["db"] and m["pack"] == WS
    assert any(t["term"] == "Channel" for t in body["glossary"])
    assert body["draft_report"].startswith("# Draft report")


def test_jobs_and_permissions_through_routes(client):
    r = client.post(f"/v1/workspaces/{WS}/knowledge/setup")
    assert r.status_code == 202 and r.json()["run"]["status"] == "done"
    assert r.json()["run"]["result"]["drafted_pack"] is False
    r = client.post(f"/v1/workspaces/{WS}/knowledge/draft-metrics")
    assert r.status_code == 202 and r.json()["run"]["result"]["metrics_kept"] == 0
    assert client.jobs[-1]["kind"] == "knowledge" and client.jobs[-1]["by"] == "tester"
    assert client.get("/v1/workspaces/nope/knowledge").status_code == 404
    # a viewer may read but not write; an owner membership grants writing to a plain user
    client.who["principal"] = Principal("viewer", "viewer")
    try:
        assert client.get(f"/v1/workspaces/{WS}/knowledge").status_code == 200
        assert client.post(f"/v1/workspaces/{WS}/knowledge/setup").status_code == 403
        assert client.post(f"/v1/workspaces/{WS}/glossary", json={"term": "x", "definition": "y",
                                                                  "concept": "SaleOrder"}).status_code == 403
    finally:
        client.who["principal"] = Principal("tester", "admin")


def test_metric_routes(client, kw):
    metric = {"id": "average_quantity", "name": "Average quantity", "expression": "AVG({SaleOrderLine.quantity})",
              "dimensions": ["SaleOrder.channel_code"], "unit": "count"}
    r = client.post(f"/v1/workspaces/{WS}/metrics/validate", json={"metric": metric})
    assert r.status_code == 200 and r.json()["ok"] is True
    r = client.post(f"/v1/workspaces/{WS}/metrics/validate",
                    json={"metric": {**metric, "expression": "AVG({SaleOrderLine.nope})"}})
    assert r.status_code == 200 and r.json()["ok"] is False and r.json()["errors"]
    r = client.post(f"/v1/workspaces/{WS}/metrics", json={"metric": {**metric, "expression": "AVG({Nope.x})"}})
    assert r.status_code == 422 and r.json()["detail"]["errors"]
    r = client.post(f"/v1/workspaces/{WS}/metrics", json={"metric": metric})
    assert r.status_code == 201, r.text
    assert r.json()["concept_id"] == "Metric.average_quantity" and r.json()["resolution"]["expression"]
    assert client.post(f"/v1/workspaces/{WS}/metrics", json={"metric": metric}).status_code == 409
    r = client.put(f"/v1/workspaces/{WS}/metrics/average_quantity", json={"metric": {**metric, "unit": "units"}})
    assert r.status_code == 200 and r.json()["unit"] == "units"
    assert sm.concept_by_id(kw.graph, WS, "Metric.average_quantity").get("unit") == "units"
    assert client.put(f"/v1/workspaces/{WS}/metrics/nope", json={"metric": metric}).status_code == 404
    # the existing read route of the full application (API-key authenticated) sees the saved metric
    from kp.service.api import create_app

    assert TestClient(create_app(kw)).get(f"/v1/workspaces/{WS}/metrics/average_quantity",
                                          headers={"X-API-Key": "kp-dev-analyst"}).status_code == 200
    r = client.delete(f"/v1/workspaces/{WS}/metrics/average_quantity")
    assert r.status_code == 200 and r.json()["deleted"] == "average_quantity"
    assert client.delete(f"/v1/workspaces/{WS}/metrics/average_quantity").status_code == 404
    assert sm.concept_by_id(kw.graph, WS, "Metric.average_quantity") is None


def test_glossary_and_ontology_routes(client, kw):
    r = client.post(f"/v1/workspaces/{WS}/glossary", json={"term": "Refund", "definition": "Money given back",
                                                           "concept": "Return.refund_amount"})
    assert r.status_code == 201 and r.json()["concept"] == "Return.refund_amount"
    assert client.post(f"/v1/workspaces/{WS}/glossary", json={"term": "Nope", "definition": "",
                                                              "concept": "Nope.x"}).status_code == 404
    r = client.patch(f"/v1/workspaces/{WS}/entities/Return", json={"description": "A returned order line."})
    assert r.status_code == 200 and r.json()["description"] == "A returned order line."
    r = client.patch(f"/v1/workspaces/{WS}/attributes/Return.reason_code", json={"name": "Return reason",
                                                                                 "synonyms": ["reason"]})
    assert r.status_code == 200 and r.json()["name"] == "Return reason"
    assert sm.concept_by_id(kw.graph, WS, "Return.reason_code").get("synonyms") == ["reason"]
    assert client.patch(f"/v1/workspaces/{WS}/attributes/Return.nope", json={"name": "x"}).status_code == 404
    assert client.patch(f"/v1/workspaces/{WS}/entities/Nope", json={"name": "x"}).status_code == 404


# -- a pack that already has metrics (commerce on the demo) -------------------------------------------------------

def test_draft_metrics_on_demo_keeps_the_commerce_metrics(demo, tmp_path, monkeypatch):
    """Deterministic drafts on a workspace whose pack already defines metrics: nothing existing is touched, and
    the repository's packs/commerce/metrics.yaml is never written (the pack is served from a copy)."""
    packs_copy = tmp_path / "packs"
    shutil.copytree(ROOT / "packs", packs_copy)
    original = (ROOT / "packs" / "commerce" / "metrics.yaml").read_bytes()
    before_ids = [m.id for m in load_pack(ROOT / "packs" / "commerce").metrics]
    monkeypatch.setattr(demo.settings, "packs_dir", packs_copy)
    monkeypatch.setattr(demo, "_packs", {})
    assert demo.gateway("demo").provider is None
    drafted = []
    try:
        drafted = drafter.draft_metrics(demo, "demo")
        assert drafted, "deterministic drafts expected"
        ids = [m.id for m in drafted]
        assert len(ids) == len(set(ids)) and not set(ids) & set(before_ids)
        assert "number_of_customers" in ids
        for m in drafted:
            assert m.refs and m.entity and m.id == drafter.slug(m.id)
            assert sm.concept_by_id(demo.graph, "demo", m.concept_id) is not None
        rows = yaml.safe_load((packs_copy / "commerce" / "metrics.yaml").read_text(encoding="utf-8"))["metrics"]
        assert [r["id"] for r in rows][:len(before_ids)] == before_ids  # existing metrics first, unchanged
        revenue = next(r for r in rows if r["id"] == "revenue")
        assert revenue["expression"] == "SUM({OrderLine.net_amount})" and revenue["unit"] == "currency"
        assert {r["id"] for r in rows} == set(before_ids) | set(ids)
        # formulas that already exist under another id are not drafted again (units_sold = SUM(OrderLine.quantity))
        assert "SUM({OrderLine.quantity})" not in {m.expression for m in drafted}
        assert (ROOT / "packs" / "commerce" / "metrics.yaml").read_bytes() == original
    finally:
        for m in drafted:  # the demo platform is shared with other test modules: leave its graph as it was
            drafter.delete_metric(demo, "demo", m.id)
    assert {v.get("concept_id") for v in sm.metric_vertices(demo.graph, "demo")} == {f"Metric.{i}" for i in before_ids}
