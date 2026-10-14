"""The nutrition pack on its own held-out sample: pack validity, end-to-end quality gates, TextToSQL context.

The thresholds are the offline numbers measured the first time the pack met its data, minus a small margin
(see packs/nutrition/README.md, "Measured offline baseline"). Nothing in the core or the pack was tuned on this
gold set, so they are a regression baseline for the domain, not a claim of accuracy."""

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets"))

import generate_nutrition  # noqa: E402

from kp.agent.text_to_sql import TextToSQLAgent  # noqa: E402
from kp.common.settings import Settings  # noqa: E402
from kp.evals.runner import run_evals  # noqa: E402
from kp.governance.rbac import Principal  # noqa: E402
from kp.packs.loader import load_pack  # noqa: E402
from kp.platform import Platform  # noqa: E402
from kp.service.context import ContextService  # noqa: E402

WS = "nutrition"
ENTITIES = {"Member", "Plan", "Subscription", "Product", "Ingredient", "ProductIngredient", "HealthGoal", "MemberGoal",
            "Assessment", "Order", "OrderLine", "Shipment", "Review", "Practitioner", "SubscriptionSummary",
            "NutrientReference"}
# bridge, summary and reference entities have no identifier of their own
NO_KEY = {"ProductIngredient", "MemberGoal", "SubscriptionSummary", "NutrientReference"}
TABLES = {"pln", "pract", "mbr", "sub_hdr", "sku_mstr", "ingr", "sku_ingr", "hlth_goal", "mbr_goal", "assmt", "ord_hdr",
          "ord_ln", "shp", "rvw"}
VIEWS = {"dw_active_subs", "rpt_mrr_monthly", "dw_sku_dose"}


def test_nutrition_pack_loads():
    pack = load_pack(ROOT / "packs" / "nutrition")
    assert pack.name == "nutrition"
    assert {e.id for e in pack.entities} == ENTITIES
    for e in pack.entities:
        assert len(e.attributes) >= 4, e.id
        assert e.description and e.synonyms, e.id
        assert (e.id in NO_KEY) != any(a.key for a in e.attributes), e.id
    ids = {c["id"] for c in pack.concepts()}
    assert {"Member.member_id", "ProductIngredient.dose", "Ingredient.upper_limit", "NutrientReference.vitamin_a",
            "SubscriptionSummary.mrr"} <= ids
    assert len(pack.glossary) >= 12 and all(t.concept in ids for t in pack.glossary)
    pairs = {(r.from_, r.to) for r in pack.relations}
    assert pairs >= {("Subscription", "Member"), ("ProductIngredient", "Ingredient"), ("Order", "Subscription")}
    assert {"mbr", "ingr", "dse", "ul", "assmt"} <= set(pack.abbreviations)
    events = list(pack.install_events("ws"))
    assert all(e.workspace_id == "ws" for e in events)


@pytest.fixture(scope="session")
def nutrition(tmp_path_factory):
    """The nutrition pack over the generated persona database and policy documents, fully ingested."""
    data = tmp_path_factory.mktemp("nutrition_data")
    generate_nutrition.build_persona(data / "persona_ops.db", random.Random(23))
    generate_nutrition.build_docs(data / "docs")
    p = Platform(Settings(state_dir=tmp_path_factory.mktemp("nutrition_state"), packs_dir=ROOT / "packs",
                          llm_model="", embed_model=""))
    p.create_workspace(WS)
    p.install_pack(WS, "nutrition")
    p.add_source(WS, "persona", "sql", {"url": f"sqlite:///{data / 'persona_ops.db'}"})
    p.add_source(WS, "policies", "documents", {"path": str(data / "docs")})
    p.run(WS)
    return p


def test_graph_shape(nutrition):
    st = nutrition.stats(WS)
    assert st["writer"]["dead_lettered"] == 0
    g = st["graph"]
    assert g["Asset"] == len(TABLES) + len(VIEWS) + 3  # 3 policy documents
    assert g["DERIVED_FROM"] > 20 and g["REFERENCES"] >= 15 and g["MENTIONS"] > 0
    names = {a.get("name") for a in nutrition.graph.vertices("Asset", WS)}
    assert names >= TABLES | VIEWS


def test_held_out_quality_gates(nutrition):
    rep = run_evals(nutrition, WS, "nutrition", execute=False)
    m, r = rep["mapping"], rep["retrieval"]
    print("\nnutrition pack, offline, held-out gold set")
    print(f"  mapping: {m['gold']} labels, auto precision {m['auto_precision']}, auto coverage {m['auto_coverage']}, "
          f"review share {m['review_share']}, review candidate accuracy {m['review_candidate_accuracy']}, "
          f"top-1 {m['top1_accuracy']}")
    for e in m["errors"]:
        print(f"    {e['where']:8s} {e['subject']}: expected {e['expected']}, got {e['got']}")
    print(f"  retrieval: {r['questions']} questions, mean table recall {r['mean_table_recall']}, "
          f"full context rate {r['full_context_rate']}, extra tables per question {r['mean_extra_tables']}")
    assert m["gold"] >= 150
    assert m["auto_precision"] >= 0.97  # measured 0.991
    assert m["auto_coverage"] >= 0.72  # measured 0.753
    assert m["top1_accuracy"] >= 0.93  # measured 0.955
    assert r["mean_table_recall"] >= 0.94  # measured 0.972
    assert r["full_context_rate"] >= 0.90  # measured 0.944


def test_sql_context_for_upper_limit_question(nutrition):
    ctx = ContextService(nutrition)
    question = "Which products deliver more than the upper limit of an ingredient in one serving?"
    c = ctx.sql_context(Principal("analyst-1", "analyst"), WS, question)
    assert c["source"] == "persona"
    names = {t["name"] for t in c["tables"]}
    assert "dw_sku_dose" in names and names <= TABLES | VIEWS
    assert "Ingredient.upper_limit" in c["text"] and c["joins"]
    assert any(t["term"] == "Upper limit" for t in c["glossary"])
    r = TextToSQLAgent(ctx, nutrition.gateway(WS)).ask(Principal("agent-1", "agent"), WS, question)
    assert r["status"] == "needs_llm" and "dw_sku_dose" in {t["name"] for t in r["context"]["tables"]}
