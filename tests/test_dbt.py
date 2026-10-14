"""The dbt connector: manifest -> assets, human docs, tests as keys, declared references, SQL lineage.

The manifest is generated here (see build_manifest) over the acme sample database; the raw model SQL lives in
tests/fixtures/dbt/models so the Jinja handling is exercised on realistic input."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from kp.common.events import EdgeUpsert, VertexUpsert
from kp.connectors.base import ConnectorContext, build_connector

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "dbt"
PROJECT = "acme_dbt"
MODELS = ("stg_orders", "fct_sales")


# -- manifest builder ------------------------------------------------------------------------------
def _compile(raw: str) -> str:
    """What dbt renders for the sqlite adapter: ref()/source() -> "main"."name", every other Jinja tag dropped."""
    sql = re.sub(r"\{\{\s*(?:ref|source)\(([^)]*)\)\s*\}\}",
                 lambda m: '"main"."{}"'.format(re.findall(r"'([^']*)'", m.group(1))[-1]), raw)
    return re.sub(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", "", sql, flags=re.DOTALL).strip()


def _col(name: str, description: str = "", data_type: str | None = None) -> dict[str, Any]:
    return {"name": name, "description": description, "data_type": data_type, "meta": {}, "constraints": [],
            "tags": []}


def _model(name: str, materialized: str, raw: str, depends: list[str], columns: list[dict[str, Any]],
           description: str = "", compiled: bool = True) -> dict[str, Any]:
    return {"unique_id": f"model.{PROJECT}.{name}", "resource_type": "model", "name": name, "alias": name,
            "schema": "main", "database": "acme", "package_name": PROJECT, "path": f"{name}.sql",
            "original_file_path": f"models/{name}.sql", "config": {"materialized": materialized, "tags": []},
            "tags": ["sales"], "description": description, "columns": {c["name"]: c for c in columns},
            "depends_on": {"nodes": depends, "macros": []}, "raw_code": raw,
            "compiled_code": _compile(raw) if compiled else None}


def _source(table: str, columns: list[dict[str, Any]], description: str = "") -> dict[str, Any]:
    return {"unique_id": f"source.{PROJECT}.acme.{table}", "resource_type": "source", "name": table,
            "identifier": table, "source_name": "acme", "schema": "main", "database": "acme",
            "package_name": PROJECT, "loader": "", "description": description,
            "columns": {c["name"]: c for c in columns}, "tags": [], "meta": {}, "config": {"enabled": True}}


def _test(kind: str, attached: str, column: str, depends: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
    leaf = attached.rsplit(".", 1)[-1]
    name = f"{kind}_{leaf}_{column}"
    uid = f"test.{PROJECT}.{name}.{hashlib.md5(name.encode()).hexdigest()[:10]}"
    model = f"{{{{ get_where_subquery({'source' if attached.startswith('source.') else 'ref'}('{leaf}')) }}}}"
    return {"unique_id": uid, "resource_type": "test", "name": name, "package_name": PROJECT,
            "column_name": column, "attached_node": attached, "config": {"severity": "ERROR"},
            "test_metadata": {"name": kind, "kwargs": {"column_name": column, "model": model, **kwargs}},
            "depends_on": {"nodes": [attached, *(depends or [])], "macros": [f"macro.dbt.test_{kind}"]}}


def build_manifest(compiled: bool = True) -> dict[str, Any]:
    raw = {m: (FIXTURES / "models" / f"{m}.sql").read_text(encoding="utf-8") for m in MODELS}
    hdr, ln = f"source.{PROJECT}.acme.sls_ord_hdr", f"source.{PROJECT}.acme.sls_ord_ln"
    stg, fct = f"model.{PROJECT}.stg_orders", f"model.{PROJECT}.fct_sales"
    nodes = [
        _model("stg_orders", "view", raw["stg_orders"], [hdr], [_col("ord_id", "Order identifier.", "integer")],
               compiled=compiled),
        _model("fct_sales", "table", raw["fct_sales"], [ln, hdr],
               [_col("ord_ln_id", "Order line identifier.", "integer"), _col("ord_id", "Order the line belongs to."),
                _col("qty"), _col("net_amt", "Net line amount after discount.", "real")],
               description="One row per sales order line, with the header denormalised.", compiled=compiled),
        _test("unique", fct, "ord_ln_id"),
        _test("not_null", fct, "ord_ln_id"),
        _test("relationships", fct, "ord_id", [stg], to="ref('stg_orders')", field="ord_id"),
        _test("accepted_values", hdr, "ord_sts_cd", values=["NEW", "PAID", "SHIPPED", "CANCELLED"]),
    ]
    sources = [
        _source("sls_ord_hdr", [_col("ord_id", "Order identifier.", "integer"), _col("cust_id", "Customer."),
                                _col("ord_sts_cd")], description="Sales order headers from the ERP."),
        _source("sls_ord_ln", [_col("ord_ln_id", data_type="integer"), _col("ord_id"), _col("qty")]),
    ]
    return {"metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
                         "dbt_version": "1.8.0", "project_name": PROJECT, "adapter_type": "sqlite"},
            "nodes": {n["unique_id"]: n for n in nodes}, "sources": {s["unique_id"]: s for s in sources},
            "macros": {}, "docs": {}, "exposures": {}, "metrics": {}, "parent_map": {}, "child_map": {}}


@pytest.fixture(scope="session")
def dbt_project(data_dir, tmp_path_factory) -> dict[str, str]:
    """manifest.json for two models over the acme sample data, plus a copy of acme.db where dbt has 'run'."""
    d = tmp_path_factory.mktemp("dbt")
    db = d / "acme_dbt.db"
    shutil.copy(data_dir / "acme.db", db)
    manifest = build_manifest()
    con = sqlite3.connect(db)
    con.execute("CREATE VIEW stg_orders AS " + manifest["nodes"][f"model.{PROJECT}.stg_orders"]["compiled_code"])
    con.execute("CREATE TABLE fct_sales AS " + manifest["nodes"][f"model.{PROJECT}.fct_sales"]["compiled_code"])
    con.commit()
    con.close()
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return {"manifest": str(d / "manifest.json"), "url": f"sqlite:///{db}"}


# -- helpers ---------------------------------------------------------------------------------------
def _connector(cfg: dict[str, Any]):
    return build_connector("dbt", ConnectorContext("ws1", "dbt_src"), cfg)


def _graph(events):
    vertices = {e.payload.urn: e.payload for e in events if isinstance(e.payload, VertexUpsert)}
    edges = [e.payload for e in events if isinstance(e.payload, EdgeUpsert)]
    return vertices, edges


# -- tests -----------------------------------------------------------------------------------------
def test_manifest_only_discovery(dbt_project):
    conn = _connector({"manifest": dbt_project["manifest"]})
    assert conn.tabular is False and conn.sql_dialect == "sqlite"  # dialect from metadata.adapter_type
    conn.test_connection()
    vertices, edges = _graph(list(conn.discover()))
    src = vertices[conn.source_urn]
    assert src.label == "Source" and src.properties["source_type"] == "dbt" and src.properties["project"] == PROJECT

    assets = {v.properties["name"]: v.properties for v in vertices.values() if v.label == "Asset"}
    assert set(assets) == {"stg_orders", "fct_sales", "sls_ord_hdr", "sls_ord_ln"}
    assert assets["stg_orders"]["asset_type"] == "view" and assets["fct_sales"]["asset_type"] == "table"
    assert assets["sls_ord_hdr"]["asset_type"] == "table" and assets["sls_ord_hdr"]["resource_type"] == "source"
    assert assets["fct_sales"]["qualified_name"] == "main.fct_sales"
    assert assets["fct_sales"]["dbt_unique_id"] == f"model.{PROJECT}.fct_sales"
    assert assets["fct_sales"]["materialized"] == "table" and assets["fct_sales"]["package_name"] == PROJECT
    assert assets["fct_sales"]["tags"] == ["sales"]
    assert assets["fct_sales"]["description"].startswith("One row per sales order line")
    assert assets["fct_sales"]["description_status"] == "human"
    assert assets["sls_ord_hdr"]["description_status"] == "human"
    assert "description" not in assets["stg_orders"]  # undocumented: left for enrichment to fill

    def fields(asset):
        return {vertices[e.dst].properties["name"]: vertices[e.dst].properties
                for e in edges if e.label == "HAS_FIELD" and e.src == conn.asset_urn(asset)}

    stg = fields("stg_orders")  # one documented column, the rest derived from the model's SELECT
    assert [(f["name"], f["ordinal"]) for f in sorted(stg.values(), key=lambda f: f["ordinal"])] == [
        ("ord_id", 0), ("cust_id", 1), ("ord_dt", 2)]
    assert stg["ord_id"]["description"] == "Order identifier." and stg["ord_id"]["description_status"] == "human"
    assert stg["ord_id"]["data_type"] == "integer" and "description" not in stg["cust_id"]

    fct = fields("fct_sales")
    assert set(fct) == {"ord_ln_id", "ord_id", "qty", "net_amt", "cust_id", "ord_dt", "prod_id", "unit_prc",
                        "disc_amt"}
    assert fct["ord_ln_id"]["tests"] == ["not_null", "unique"] and fct["ord_ln_id"]["is_primary_key"] is True
    assert fct["ord_ln_id"]["nullable"] is False
    assert fct["ord_id"]["tests"] == ["relationships"] and fct["ord_id"]["is_primary_key"] is False
    assert fct["qty"]["tests"] == [] and "description" not in fct["qty"]
    assert fct["net_amt"]["description_status"] == "human" and fct["net_amt"]["data_type"] == "real"
    hdr = fields("sls_ord_hdr")
    assert hdr["ord_sts_cd"]["tests"] == ["accepted_values"]
    assert hdr["ord_sts_cd"]["accepted_values"] == ["NEW", "PAID", "SHIPPED", "CANCELLED"]

    refs = [e for e in edges if e.label == "REFERENCES"]
    assert len(refs) == 1
    assert refs[0].src == conn.field_urn("fct_sales", "ord_id")
    assert refs[0].dst == conn.field_urn("stg_orders", "ord_id")
    assert refs[0].properties["origin"] == "declared" and refs[0].properties["confidence"] == 1.0

    # URNs accept the bare name or schema.name, so lineage lookups by either spelling land on the same vertex
    assert conn.asset_urn("main.fct_sales") == conn.asset_urn("fct_sales") == "urn:kp:ws1:dbt_src:fct_sales"
    assert conn.field_urn("main.fct_sales", "qty") == conn.field_urn("FCT_SALES", "qty")


def test_statements_prefer_compiled_code(dbt_project):
    conn = _connector({"manifest": dbt_project["manifest"]})
    stmts = dict(conn.statements())
    assert set(stmts) == {"main.stg_orders", "main.fct_sales"}
    assert '"main"."sls_ord_hdr"' in stmts["main.stg_orders"] and "{{" not in stmts["main.stg_orders"]
    assert '"main"."sls_ord_ln"' in stmts["main.fct_sales"] and "{%" not in stmts["main.fct_sales"]


def test_statements_render_raw_jinja_when_not_compiled(tmp_path):
    manifest = build_manifest(compiled=False)
    stg = f"model.{PROJECT}.stg_orders"
    manifest["nodes"][f"model.{PROJECT}.rpt_orders"] = _model(
        "rpt_orders", "incremental",
        "{{ config(materialized='incremental') }}\nselect o.ord_id, o.ord_dt as d from {{ ref('stg_orders') }} o\n"
        "where o.ord_dt >= '{{ var(\"start\") }}'\n{% if is_incremental() %}\n"
        "and o.ord_id not in (select ord_id from {{ this }})\n{% endif %}", [stg], [], compiled=False)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    conn = _connector({"manifest": str(path), "dialect": "sqlite"})
    stmts = dict(conn.statements())
    assert set(stmts) == {"main.stg_orders", "main.fct_sales", "main.rpt_orders"}
    for sql in stmts.values():
        assert not re.search(r"\{\{|\{%|\{#", sql)
    assert re.search(r"from\s+sls_ord_hdr\b", stmts["main.stg_orders"])
    assert re.search(r"from\s+sls_ord_ln\s+as\s+l", stmts["main.fct_sales"])
    assert re.search(r"join\s+sls_ord_hdr\s+as\s+h", stmts["main.fct_sales"])
    assert re.search(r"from\s+stg_orders\s+o", stmts["main.rpt_orders"])
    assert "select ord_id from rpt_orders" in stmts["main.rpt_orders"]  # {{ this }}
    assert "o.ord_dt >= ''" in stmts["main.rpt_orders"]  # var() dropped
    vertices, edges = _graph(list(conn.discover()))
    rpt = {vertices[e.dst].properties["name"] for e in edges
           if e.label == "HAS_FIELD" and e.src == conn.asset_urn("rpt_orders")}
    assert rpt == {"ord_id", "d"}  # columns derived from the rendered SELECT


def test_tabular_mode_samples_the_warehouse(dbt_project):
    conn = _connector(dbt_project)
    assert conn.tabular is True and conn.sql_dialect == "sqlite" and conn.sql_engine() is not None
    conn.test_connection()
    rows = conn.sample("main.fct_sales", 5)
    assert len(rows) == 5 and {"ord_ln_id", "net_amt", "cust_id"} <= set(rows[0])
    assert len(conn.sample("stg_orders", 3)) == 3  # bare name works too
    assert len(conn.column_values("main.stg_orders", "ord_id")) > 10
    # undocumented source columns are completed from the warehouse catalog
    vertices, edges = _graph(list(conn.discover()))
    ln = {vertices[e.dst].properties["name"]: vertices[e.dst].properties
          for e in edges if e.label == "HAS_FIELD" and e.src == conn.asset_urn("sls_ord_ln")}
    assert {"ord_ln_id", "ord_id", "ln_no", "prod_id", "qty", "unit_prc", "disc_amt"} <= set(ln)
    assert ln["unit_prc"]["data_type"] == "REAL" and ln["ord_ln_id"]["data_type"] == "integer"  # docs win


def test_end_to_end_lineage_and_human_docs(fresh, dbt_project):
    p, ws = fresh, "dbtws"
    p.create_workspace(ws)
    p.install_pack(ws, "commerce")
    p.add_source(ws, "dbt_src", "dbt", dict(dbt_project))
    report = p.ingest(ws, "dbt_src")
    assert p.writer.stats.dead_lettered == 0
    assert {s.stage for s in report.stages} >= {"dbt_src:discover", "dbt_src:lineage", "dbt_src:profile"}
    conn = p.connector(ws, "dbt_src")

    def derived_from(urn):
        return {e.dst for e in p.graph.out_edges(urn, "DERIVED_FROM")}

    assert derived_from(conn.asset_urn("fct_sales")) == {conn.asset_urn("sls_ord_ln"), conn.asset_urn("sls_ord_hdr")}
    assert derived_from(conn.asset_urn("stg_orders")) == {conn.asset_urn("sls_ord_hdr")}
    assert derived_from(conn.field_urn("fct_sales", "net_amt")) == {
        conn.field_urn("sls_ord_ln", "qty"), conn.field_urn("sls_ord_ln", "unit_prc"),
        conn.field_urn("sls_ord_ln", "disc_amt")}
    assert derived_from(conn.field_urn("stg_orders", "cust_id")) == {conn.field_urn("sls_ord_hdr", "cust_id")}
    assert p.graph.get(conn.field_urn("fct_sales", "qty")).get("profile")  # tabular: profiled

    p.enrich(ws)  # offline heuristic enrichment must not touch human-written docs
    fct = p.graph.get(conn.asset_urn("fct_sales"))
    assert fct.get("description_status") == "human"
    assert fct.get("description") == "One row per sales order line, with the header denormalised."
    assert p.graph.get(conn.asset_urn("stg_orders")).get("description_status") == "generated"
    assert p.graph.get(conn.field_urn("fct_sales", "net_amt")).get("description") == "Net line amount after discount."
    assert p.graph.get(conn.field_urn("fct_sales", "qty")).get("description_status") == "generated"


def test_connection_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        _connector({"manifest": str(tmp_path / "missing.json")}).test_connection()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        _connector({"manifest": str(bad)}).test_connection()
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not a dbt manifest"):
        _connector({"manifest": str(empty)}).test_connection()
