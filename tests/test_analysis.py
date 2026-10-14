import pytest

from kp.governance.sql_guard import UnsafeSQL, guard
from kp.lineage.sql_lineage import parse_lineage
from kp.profiling.profiler import profile_column, sensitivity
from kp.profiling.relationships import FieldInfo, infer


def test_column_lineage_through_expressions():
    sql = ("CREATE VIEW f AS SELECT l.id, l.qty * l.price - l.disc AS net FROM lines l "
           "JOIN hdr h ON h.id = l.hid")
    tgt, rows = parse_lineage(sql, "sqlite", {"lines": {"id": "i", "qty": "i", "price": "r", "disc": "r", "hid": "i"},
                                               "hdr": {"id": "i"}})
    assert tgt == "f"
    net = {(r.source_table, r.source_column) for r in rows if r.target_column == "net"}
    assert net == {("lines", "qty"), ("lines", "price"), ("lines", "disc")}
    assert parse_lineage("this is not sql at all", "sqlite") == (None, [])


def test_profile_and_pii():
    p = profile_column(["a@x.com", "b@y.org", None], ["contact"])
    assert p["pattern"] == "email" and p["sensitivity"] == "pii" and p["null_rate"] == pytest.approx(0.3333, 0.01)
    assert sensitivity(["address", "id"], "integer") == "none"  # a pointer to an address is not PII
    assert sensitivity(["line", "1"], "text") == "pii"


def _fi(asset, name, vals_profile, pk=False):
    return FieldInfo(f"{asset}.{name}", asset, asset.split("_"), name.split("_"), vals_profile, pk, False)


def test_relationship_inference_finds_keys_and_rejects_coincidences():
    key = {"distinct_ratio": 1.0, "null_rate": 0, "pattern": "hex_id"}
    fk = {"distinct_ratio": 0.4, "null_rate": 0, "pattern": "hex_id"}
    ints_key = {"distinct_ratio": 1.0, "null_rate": 0, "pattern": "integer"}
    fields = [
        _fi("buyer", "buyer_uid", key), _fi("order", "buyer_uid", fk),
        _fi("address", "address_id", ints_key, pk=True), _fi("customer", "customer_id", ints_key, pk=True),
    ]
    values = {"buyer.buyer_uid": {"a1", "b2", "c3"}, "order.buyer_uid": {"a1", "b2"},
              "address.address_id": set(range(1, 2000)), "customer.customer_id": set(range(1, 1500))}
    refs = infer(fields, values)
    assert [(r.src, r.dst) for r in refs] == [("order.buyer_uid", "buyer.buyer_uid")]


@pytest.mark.parametrize("sql,why", [
    ("DELETE FROM t", "only SELECT"),
    ("SELECT 1; DROP TABLE t", "exactly one"),
    ("SELECT * FROM secret", "not in the approved"),
    ("SELECT email FROM t", "restricted"),
    ("SELECT x.email FROM t AS x", "restricted"),
    ("SELECT * FROM t", "SELECT *"),
    ("WITH c AS (SELECT email FROM t) SELECT * FROM c", "restricted"),
])
def test_sql_guard_rejects(sql, why):
    with pytest.raises(UnsafeSQL, match=why):
        guard(sql, "sqlite", {"t"}, {"t": {"email"}})


def test_sql_guard_allows_and_limits():
    out = guard("SELECT seg, COUNT(*) FROM t GROUP BY seg", "sqlite", {"t"}, {"t": {"email"}}, max_rows=50)
    assert "LIMIT 50" in out
    assert "LIMIT 50" in guard("SELECT a FROM t LIMIT 100000", "sqlite", {"t"}, None, max_rows=50)
