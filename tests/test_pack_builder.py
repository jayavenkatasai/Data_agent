"""The pack builder drafts an ontology from the demo workspace, and the result loads as a pack."""

from pathlib import Path

import pytest

from kp.common.text import DEFAULT_ABBREVIATIONS
from kp.packs.builder import attribute_id, draft_pack, entity_id, relation_name, render_report, write_pack
from kp.packs.loader import load_pack

ROOT = Path(__file__).resolve().parents[1]
VIEWS = {"dw_fct_sales", "dw_dim_cust", "rpt_monthly_rev"}


@pytest.fixture(scope="module")
def draft(demo):
    return draft_pack(demo.graph, "demo", "retail_draft", demo.abbreviations("demo"))


def _entities(d: dict) -> dict[str, dict]:
    return {e["id"]: e for e in d["ontology"]["entities"]}


def _by_asset(d: dict, raw_name: str) -> dict:
    return next(e for e in d["ontology"]["entities"] if raw_name in e.get("synonyms", []))


def test_naming_rules():
    abbr = DEFAULT_ABBREVIATIONS
    assert entity_id("cust_mstr", abbr) == "Customer"
    assert entity_id("tbl_order_hdr", abbr) == "Order"
    assert entity_id("buyers", abbr) == "Buyer"
    assert entity_id("sls_ord_ln", abbr) == "SaleOrderLine"
    assert attribute_id("fst_nm", abbr) == "first_name"
    assert attribute_id("email_addr", abbr) == "email_address"
    assert attribute_id("cust_id", abbr) == "customer_id"
    assert relation_name("cust_id", "Customer", abbr) == "has_customer"
    assert relation_name("mgr_emp_id", "Employee", abbr) == "manager"
    assert relation_name("ord_id", "SaleOrder", abbr) == "has_sale_order"


def test_draft_entities_from_demo(draft):
    ents = _entities(draft)
    print("drafted entity ids:", sorted(ents))
    assert {"Customer", "Product", "Order"} <= set(ents)
    for eid in ("Customer", "Product", "Order"):
        assert any(a.get("key") for a in ents[eid]["attributes"]), f"{eid} has no key attribute"
    customer = {a["id"]: a for a in ents["Customer"]["attributes"]}
    assert customer["customer_id"]["key"] is True
    assert {"first_name", "last_name", "email_address"} <= set(customer)
    assert "cust_mstr" in ents["Customer"]["synonyms"]
    assert "personal data" in customer["email_address"]["description"]
    # views are derived facts, dimensions and reports: never entities
    skipped = {s["asset"].rsplit(".", 1)[-1] for s in draft["report"]["skipped_assets"]}
    assert skipped >= VIEWS
    drafted_from = {a for e in draft["report"]["entities"] for a in e["assets"]}
    assert not {f"acme.{v}" for v in VIEWS} & drafted_from
    # an order-like entity references a customer-like entity
    pairs = {(r["from"], r["to"]) for r in draft["ontology"]["relations"]}
    assert any("Order" in f and t in {"Customer", "Buyer"} for f, t in pairs), pairs
    # foreign keys live on the entity they point to, like the commerce pack; the report says where they went
    order_hdr = _by_asset(draft, "sls_ord_hdr")
    assert "customer_id" not in {a["id"] for a in order_hdr["attributes"]}
    assert (order_hdr["id"], "Customer") in pairs
    fk = next(k for k in draft["report"]["foreign_keys"] if k["field"] == "acme.sls_ord_hdr.cust_id")
    assert "Customer.customer_id" in fk["action"]
    # self-references keep their attribute and become a relation
    assert ("Employee", "Employee") in pairs
    assert "manager_employee_id" in {a["id"] for a in ents["Employee"]["attributes"]}


def test_source_filter(demo):
    d = draft_pack(demo.graph, "demo", "mkt", demo.abbreviations("demo"), sources=["marketplace"])
    ids = set(_entities(d))
    assert {"Buyer", "Order", "Seller"} <= ids and "Customer" not in ids
    assert all(a.startswith("marketplace.") for e in d["report"]["entities"] for a in e["assets"])
    assert any("outside the selected sources" in n for n in d["report"]["notes"])


def test_write_pack_loads_and_reports(draft, tmp_path):
    out = write_pack(draft, tmp_path / "retail_draft")
    pack = load_pack(out)
    assert pack.name == "retail_draft" and pack.version == "0.1.0-draft"
    assert len(pack.entities) == len(draft["ontology"]["entities"])
    assert len(pack.relations) == len(draft["ontology"]["relations"])
    assert pack.glossary == []
    assert (out / "glossary.csv").read_text().splitlines() == ["term,definition,concept"]
    assert (out / "evals" / "mapping_gold.csv").read_text().strip() == "source,asset,field,concept"
    assert "- {id: customer_id, name: Customer ID, key: true" in (out / "ontology.yaml").read_text()
    md = (out / "DRAFT_REPORT.md").read_text()
    assert md == render_report(draft["report"])
    assert "view" in md and all(v in md for v in VIEWS)


def test_existing_pack_is_only_extended(demo, tmp_path):
    commerce = load_pack(ROOT / "packs" / "commerce")
    d = draft_pack(demo.graph, "demo", "commerce", demo.abbreviations("demo"), existing=commerce)
    pack = load_pack(write_pack(d, tmp_path / "commerce_next"))
    before, after = {c["id"] for c in commerce.concepts()}, {c["id"] for c in pack.concepts()}
    assert before <= after
    assert {(r.from_, r.relation, r.to) for r in commerce.relations} <= {(r.from_, r.relation, r.to)
                                                                           for r in pack.relations}
    assert [(t.term, t.concept) for t in pack.glossary] == [(t.term, t.concept) for t in commerce.glossary]
    assert pack.abbreviations == commerce.abbreviations
    # existing entities are copied verbatim; drafted attributes only follow them
    for e in commerce.entities:
        got = next(x for x in pack.entities if x.id == e.id)
        assert (got.name, got.description, got.synonyms) == (e.name, e.description, e.synonyms)
        assert [a.model_dump() for a in got.attributes[:len(e.attributes)]] == [a.model_dump() for a in e.attributes]
    ex = d["report"]["existing"]
    assert ex["pack"] == commerce.ref and ex["new_attributes"] and ex["fields_already_mapped"] > 0
    assert {a["concept"] for a in ex["new_attributes"]} <= after - before
    assert any(m["asset"] == "acme.inv_stk" and m["entity"] == "Inventory" for m in ex["matched_assets"])
    md = render_report(d["report"])
    assert "### New attributes" in md and all(a["concept"] in md for a in ex["new_attributes"])
    # drafting again on top of the extended pack adds nothing more
    again = draft_pack(demo.graph, "demo", "commerce", demo.abbreviations("demo"), existing=pack)
    assert {c["id"] for c in load_pack(write_pack(again, tmp_path / "commerce_again")).concepts()} == after


def test_empty_workspace_drafts_nothing(demo, tmp_path):
    abbr = demo.abbreviations("demo")
    d = draft_pack(demo.graph, "nowhere", "empty_draft", abbr)
    assert d["ontology"] == {"entities": [], "relations": []} and d["glossary"] == []
    assert any("no tabular assets" in s.lower() for s in d["report"]["summary"])
    pack = load_pack(write_pack(d, tmp_path / "empty_draft"))
    assert pack.entities == [] and pack.version == "0.1.0-draft"
    # a source with only documents drafts nothing either, and says what it skipped
    d2 = draft_pack(demo.graph, "demo", "empty_draft", abbr, sources=["policies"])
    assert d2["ontology"]["entities"] == [] and d2["report"]["skipped_assets"]
