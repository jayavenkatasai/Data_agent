"""The data catalog: tables and columns with their enrichment, human corrections that enrichment keeps, re-runs."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kp.governance.rbac import Principal
from kp.service.context import ContextService
from kp.service.routes_catalog import build_router

WS = "demo"


@pytest.fixture(scope="module")
def client(demo):
    app = FastAPI()
    who = {"pr": Principal("steward-test", "steward")}
    jobs = []

    def start_job(ws, kind, by, fn):
        stages = []
        result = fn(lambda stage, seconds, details: stages.append({"stage": stage, "seconds": seconds,
                                                                    "details": details}))
        jobs.append({"ws": ws, "kind": kind, "by": by, "stages": stages, "result": result})
        return {"id": f"job{len(jobs)}", "status": "done", "result": result}

    app.include_router(build_router(demo, ContextService(demo), lambda: who["pr"], start_job))
    c = TestClient(app)
    c.who, c.jobs = who, jobs
    return c


def test_catalog_lists_tables_with_enrichment_and_profiles(client):
    r = client.get(f"/v1/workspaces/{WS}/catalog")
    assert r.status_code == 200
    body = r.json()
    assert "acme" in body["sources"] and body["summary"]["tables"] >= 14 and body["summary"]["columns"] > 50
    orders = next(t for t in body["tables"] if t["name"] == "sls_ord_hdr")
    assert orders["business_name"] and orders["description"] and orders["description_status"] == "generated"
    assert orders["columns"] > 3 and orders["described"] == orders["columns"] and "fields" not in orders
    one = client.get(f"/v1/workspaces/{WS}/catalog/{orders['urn']}").json()
    col = next(f for f in one["fields"] if f["name"] == "chnl_cd")
    assert col["business_name"] and col["description"] and col["profile"]["pattern"] == "code"
    assert col["mapping"]["concept_id"] == "Order.channel" and col["description_status"] == "generated"
    assert client.get(f"/v1/workspaces/{WS}/catalog?source=nope").json()["summary"]["tables"] == 0
    assert client.get(f"/v1/workspaces/{WS}/catalog/urn:kp:demo:acme:nope").status_code == 404


def test_human_edits_are_kept_by_enrichment_and_can_be_released(client, demo):
    orders = next(t for t in client.get(f"/v1/workspaces/{WS}/catalog").json()["tables"] if t["name"] == "sls_ord_hdr")
    col_urn = next(f["urn"] for f in client.get(f"/v1/workspaces/{WS}/catalog/{orders['urn']}").json()["fields"]
                   if f["name"] == "chnl_cd")
    r = client.patch(f"/v1/workspaces/{WS}/fields/{col_urn}", json={"business_name": "Sales channel",
                                                                     "description": "WEB, APP or STR."})
    assert r.status_code == 200 and r.json()["description_status"] == "human"
    assert r.json()["provenance"]["by"] == "steward-test" and r.json()["business_name"] == "Sales channel"
    r = client.patch(f"/v1/workspaces/{WS}/assets/{orders['urn']}", json={"description": "One row per order."})
    assert r.status_code == 200 and r.json()["description_status"] == "human" and r.json()["human_edits"] == 1
    # re-describing the table with the model (offline: heuristics) leaves both human texts alone
    r = client.post(f"/v1/workspaces/{WS}/enrich", json={"urn": orders["urn"]})
    assert r.status_code == 202 and r.json()["run"]["status"] == "done"
    assert client.jobs[-1]["result"]["skipped_human"] == 2 and client.jobs[-1]["stages"][0]["stage"] == "enrich"
    one = client.get(f"/v1/workspaces/{WS}/catalog/{orders['urn']}").json()
    assert one["description"] == "One row per order."
    assert next(f for f in one["fields"] if f["name"] == "chnl_cd")["business_name"] == "Sales channel"
    # releasing hands it back to the model: the next enrichment rewrites it
    assert client.patch(f"/v1/workspaces/{WS}/fields/{col_urn}", json={"status": "generated"}).status_code == 200
    assert client.patch(f"/v1/workspaces/{WS}/assets/{orders['urn']}", json={"status": "generated"}).status_code == 200
    client.post(f"/v1/workspaces/{WS}/enrich", json={"urn": orders["urn"]})
    one = client.get(f"/v1/workspaces/{WS}/catalog/{orders['urn']}").json()
    assert one["description"] != "One row per order." and one["description_status"] == "generated"
    assert client.patch(f"/v1/workspaces/{WS}/fields/{col_urn}", json={}).status_code == 422


def test_whole_workspace_enrichment_runs_as_a_job_and_readers_cannot_edit(client):
    r = client.post(f"/v1/workspaces/{WS}/enrich", json={})
    assert r.status_code == 202
    stages = [s["stage"] for s in client.jobs[-1]["stages"]]
    assert stages == ["enrich", "index"] and client.jobs[-1]["result"]["stages"][0]["details"]["assets"] > 10
    client.who["pr"] = Principal("viewer-test", "viewer")
    try:
        assert client.get(f"/v1/workspaces/{WS}/catalog").status_code == 200
        orders = next(t for t in client.get(f"/v1/workspaces/{WS}/catalog").json()["tables"]
                      if t["name"] == "sls_ord_hdr")
        assert client.patch(f"/v1/workspaces/{WS}/assets/{orders['urn']}", json={"description": "x"}).status_code == 403
        assert client.post(f"/v1/workspaces/{WS}/enrich", json={}).status_code == 403
    finally:
        client.who["pr"] = Principal("steward-test", "steward")
