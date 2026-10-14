"""Runs the whole platform on the sample data and gates on quality, security and correctness."""

import pytest
from fastapi.testclient import TestClient

from kp.evals.runner import run_evals
from kp.service.api import create_app

H = {r: {"X-API-Key": f"kp-dev-{r}"} for r in ["admin", "steward", "analyst", "viewer", "agent"]}


@pytest.fixture(scope="module")
def client(demo):
    return TestClient(create_app(demo))


def test_quality_gates(demo):
    rep = run_evals(demo, "demo", "commerce", execute=False)
    assert rep["mapping"]["auto_precision"] >= 0.95
    assert rep["mapping"]["auto_coverage"] >= 0.6
    assert rep["mapping"]["top1_accuracy"] >= 0.9
    assert rep["relationships"]["precision"] == 1.0 and rep["relationships"]["recall"] == 1.0
    assert rep["retrieval"]["mean_table_recall"] >= 0.9


def test_graph_shape(demo):
    st = demo.stats("demo")
    assert st["writer"]["dead_lettered"] == 0
    g = st["graph"]
    assert g["Asset"] == 26 and g["DERIVED_FROM"] > 20 and g["MENTIONS"] > 0


def test_multi_hop_lineage(client):
    lin = client.get("/v1/workspaces/demo/lineage/urn:kp:demo:acme:rpt_monthly_rev.tot_net_amt",
                     headers=H["viewer"]).json()
    targets = {hop["to"] for hop in lin}
    assert {"urn:kp:demo:acme:sls_ord_ln.disc_amt", "urn:kp:demo:acme:dw_fct_sales.net_amt"} <= targets


def test_auth_and_permissions(client):
    assert client.get("/v1/workspaces").status_code == 401
    assert client.get("/v1/workspaces", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/workspaces/demo/reviews", headers=H["viewer"]).status_code == 403
    assert client.post("/v1/workspaces/demo/sql", json={"source": "acme", "sql": "SELECT 1 FROM prod"},
                       headers=H["viewer"]).status_code == 403
    assert client.get("/v1/workspaces/demo/assets/urn:kp:other:acme:prod", headers=H["viewer"]).status_code == 404


def test_pii_is_masked_for_viewers_and_blocked_for_agents(client):
    def email(role):
        a = client.get("/v1/workspaces/demo/assets/urn:kp:demo:acme:cust_mstr", headers=H[role]).json()
        return next(f for f in a["fields"] if f["name"] == "email_addr")
    assert "top_values" not in email("viewer")["profile"]
    assert "top_values" in email("steward")["profile"]
    r = client.post("/v1/workspaces/demo/sql", json={"source": "acme", "sql": "SELECT email_addr FROM cust_mstr"},
                    headers=H["agent"])
    assert r.status_code == 422 and "restricted" in r.json()["detail"]
    ok = client.post("/v1/workspaces/demo/sql", json={"source": "acme", "sql": "SELECT email_addr FROM cust_mstr"},
                     headers=H["analyst"])
    assert ok.status_code == 200 and ok.json()["row_count"] == 500  # analyst may, but the row cap applies


def test_queries_run_on_csv_sources_through_inferred_joins(client):
    jp = client.get("/v1/workspaces/demo/join-path", headers=H["agent"], params={
        "from_urn": "urn:kp:demo:marketplace:order_items", "to_urn": "urn:kp:demo:marketplace:sellers"}).json()
    joins = " AND ".join(s["condition"] for s in jp["steps"])
    sql = ("SELECT s.seller_state, COUNT(*) FROM order_items JOIN listings ON "
           + joins.replace("sellers.", "s.") + " GROUP BY s.seller_state").replace(
        "JOIN listings ON order_items.listing_id = listings.listing_id AND",
        "JOIN listings ON order_items.listing_id = listings.listing_id JOIN sellers s ON")
    r = client.post("/v1/workspaces/demo/sql", json={"source": "marketplace", "sql": sql}, headers=H["agent"])
    assert r.status_code == 200, r.json()
    assert r.json()["row_count"] > 0


def test_review_flow_writes_to_graph_is_audited_and_survives_rerun(demo, client):
    items = client.get("/v1/workspaces/demo/reviews", params={"kind": "mapping", "limit": 1},
                       headers=H["steward"]).json()
    it = items[0]
    alt = next(a for a in it["alternatives"] if a["urn"] != it["candidate_urn"])
    r = client.post(f"/v1/workspaces/demo/reviews/{it['id']}/decision",
                    json={"decision": "approve", "final_urn": alt["urn"], "note": "steward override"},
                    headers=H["steward"])
    assert r.status_code == 200
    assert client.post(f"/v1/workspaces/demo/reviews/{it['id']}/decision", json={"decision": "approve"},
                       headers=H["steward"]).status_code == 409
    edges = demo.graph.out_edges(it["subject_urn"], "MAPPED_TO")
    assert [e.props["status"] for e in edges if e.dst == alt["urn"]] == ["approved"]
    audit = client.get("/v1/workspaces/demo/audit", headers=H["steward"]).json()
    assert any(a["action"] == "review.approved" and a["resource"] == it["subject_urn"] for a in audit)

    demo.map("demo")  # re-running the pipeline must respect the human decision and not duplicate work
    pending_after = demo.ops.list_reviews("demo", kind="mapping", limit=1000)
    assert it["subject_urn"] not in {r["subject_urn"] for r in pending_after}  # never asked again
    assert len({r["subject_urn"] for r in pending_after}) == len(pending_after)  # one open item per subject
    assert any(e.dst == alt["urn"] and e.props["status"] == "approved"
               for e in demo.graph.out_edges(it["subject_urn"], "MAPPED_TO"))
    # every field carries at most one accepted meaning: a changed decision retracts the old edge
    for f in demo.graph.vertices("Field", "demo"):
        assert len(demo.graph.out_edges(f.urn, "MAPPED_TO")) <= 1, f.urn


def test_agent_reports_when_no_llm(client):
    r = client.post("/v1/workspaces/demo/ask", json={"question": "Revenue by product category"},
                    headers=H["agent"]).json()
    assert r["status"] == "needs_llm"
    assert {"dw_fct_sales", "prod", "prod_cat"} <= {t["name"] for t in r["context"]["tables"]}


def test_review_ui_served(client):
    assert "Review queue" in client.get("/review").text


def test_graph_export_is_governed(client):
    assert client.get("/v1/workspaces/demo/graph").status_code == 401
    g = client.get("/v1/workspaces/demo/graph", headers=H["viewer"]).json()
    assert {"Source", "Asset", "Field", "Concept", "Term"} <= {n["label"] for n in g["nodes"]}
    labels = {e["l"] for e in g["edges"]}
    assert {"HAS_FIELD", "REFERENCES", "DERIVED_FROM", "MAPPED_TO", "PROPOSED"} <= labels
    assert all(e["s"].startswith("urn:kp:demo:") and e["t"].startswith("urn:kp:demo:") for e in g["edges"])
    email = next(n for n in g["nodes"] if n["id"] == "urn:kp:demo:acme:cust_mstr.email_addr")
    assert email["props"]["sensitivity"] == "pii" and "top_values" not in email["props"]
    g2 = client.get("/v1/workspaces/demo/graph", headers=H["analyst"]).json()
    email2 = next(n for n in g2["nodes"] if n["id"] == "urn:kp:demo:acme:cust_mstr.email_addr")
    assert "top_values" in email2["props"]
    assert "Knowledge graph" in client.get("/graph").text
