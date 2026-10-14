"""Learning from human reviews: threshold calibration and exemplar evidence on the next mapping run."""

from conftest import make_platform

from kp.learning.reviews import Exemplar, Exemplars, calibrate
from kp.store.ops import OpsStore


def _ops(tmp_path):
    return OpsStore(f"sqlite:///{tmp_path / 'ops.db'}")


def _decide(ops, ws, conf, outcome, i):
    rid = ops.create_review(ws, "mapping", f"urn:kp:{ws}:s:t.f{i}", f"urn:kp:{ws}:pack.p:c{i}", conf, {}, [])
    if outcome == "approved":
        ops.decide_review(rid, "approved", "alice", f"urn:kp:{ws}:pack.p:c{i}", None)
    elif outcome == "overridden":
        ops.decide_review(rid, "approved", "alice", f"urn:kp:{ws}:pack.p:other", None)
    else:
        ops.decide_review(rid, "rejected", "alice", None, None)


def test_calibration_needs_enough_decisions_then_suggests_the_lowest_precise_threshold(tmp_path):
    ops = _ops(tmp_path)
    ops.ensure_workspace("w")
    for i in range(5):
        _decide(ops, "w", 0.8, "approved", i)
    cal = calibrate(ops, "w", 0.85, 0.35)
    assert cal.decided == 5 and cal.suggested_threshold is None and "need at least" in cal.reason

    # 0.70-0.85: all approved as proposed; 0.55-0.70: half rejected; below: mostly wrong
    decisions = [(c, "approved") for c in [0.70, 0.72, 0.75, 0.78, 0.80, 0.82, 0.84, 0.71, 0.76, 0.79]]
    decisions += [(0.6, "approved"), (0.62, "rejected"), (0.65, "overridden"), (0.68, "approved"),
                  (0.5, "rejected"), (0.52, "rejected"), (0.45, "rejected"), (0.4, "approved")]
    for i, (conf, out) in enumerate(decisions, start=10):
        _decide(ops, "w", conf, out, i)
    cal = calibrate(ops, "w", 0.85, 0.35)
    assert cal.decided == 23 and cal.approved_as_proposed == 18 and cal.overridden == 1 and cal.rejected == 4
    assert cal.suggested_threshold == 0.7, cal.reason
    band = next(b for b in cal.buckets if b["from"] == 0.7)
    assert band["proposals"] == 3 and band["precision"] == 1.0  # 0.70, 0.71, 0.72
    assert calibrate(ops, "w", 0.85, 0.35, target_precision=1.0).suggested_threshold == 0.7
    # nothing precise enough at any level -> no suggestion, with a reason
    strict = calibrate(ops, "w", 0.85, 0.35, target_precision=1.0, min_support=100)
    assert strict.suggested_threshold is None and strict.reason


def test_exemplar_evidence_rewards_and_penalises_similar_fields():
    ex = Exemplars([Exemplar(frozenset({"order", "id"}), "OrderLine", "Order.order_id", True, "alice"),
                    Exemplar(frozenset({"status"}), None, "Order.order_status", False, "bob")])
    assert ex.evidence(["order", "id"], "OrderLine", "Order.order_id") == (0.45, "human_approved_alike")
    assert ex.evidence(["order", "id"], None, "Order.order_id") == (0.3, "human_approved_alike")
    assert ex.evidence(["order", "id"], None, "Customer.customer_id") == (0.0, None)  # other concept: no opinion
    assert ex.evidence(["order", "line", "id"], None, "Order.order_id") == (0.0, None)  # not similar enough
    assert ex.evidence(["status"], None, "Order.order_status") == (-0.3, "human_rejected_alike")


def test_an_approval_makes_the_sibling_field_auto_accept_on_the_next_run(data_dir, tmp_path):
    p = make_platform(tmp_path)
    p.create_workspace("w")
    p.install_pack("w", "commerce")
    p.add_source("w", "marketplace", "csv", {"path": str(data_dir / "marketplace")})
    p.run("w")
    pending = {r["subject_urn"]: r for r in p.ops.list_reviews("w", kind="mapping", limit=500)}
    item = pending["urn:kp:w:marketplace:order_items.order_ref"]
    sibling = "urn:kp:w:marketplace:orders.order_ref"
    assert sibling in pending and not p.graph.out_edges(sibling, "MAPPED_TO")
    assert p.graph.get(item["candidate_urn"]).get("concept_id") == "Order.order_id"

    p.decide_review("w", item["id"], "approve", "alice")
    rep = p.map("w")
    stage = next(s for s in rep.stages if s.stage == "map:commerce")
    assert stage.details["exemplars"] >= 1 and stage.details["threshold"] == 0.85
    edges = p.graph.out_edges(sibling, "MAPPED_TO")
    assert edges and edges[0].props["status"] == "auto_accepted"
    assert p.graph.get(edges[0].dst).get("concept_id") == "Order.order_id"
    assert edges[0].props["evidence"]["signals"].get("human_approved_alike") == 1
    # its stale proposal left the queue as "superseded" instead of lingering
    assert sibling not in {r["subject_urn"] for r in p.ops.list_reviews("w", kind="mapping", limit=500)}
    closed = p.ops.list_reviews("w", status="superseded", kind="mapping", limit=500)
    assert [r["subject_urn"] for r in closed] == [sibling] and closed[0]["decided_by"] == "mapping-engine"

    # a calibrated threshold stored for the workspace is what the next run uses
    p.ops.set_setting("w", "auto_accept_threshold", 0.7, "alice")
    rep2 = p.map("w")
    assert next(s for s in rep2.stages if s.stage == "map:commerce").details["threshold"] == 0.7
    assert p.calibrate("w").decided == 1  # one human decision so far: too few to suggest anything
