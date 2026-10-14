import pytest

from kp.common.events import Event, edge, vertex
from kp.common.text import humanize, tokens
from kp.common.urn import make_urn, parse_urn
from kp.graph.schema import SchemaError, validate_edge, validate_vertex


def test_urn_is_deterministic_and_normalised():
    a = make_urn("Demo", "acme", "Sales.Orders", "Cust ID")
    assert a == make_urn("demo", "ACME", "sales.orders", "cust id")
    u = parse_urn(a)
    assert (u.workspace, u.namespace, u.leaf) == ("demo", "acme", "cust_id")


def test_identifier_normalisation_expands_abbreviations_and_plurals():
    assert tokens("cust_mstr.fst_nm") == ["customer", "master", "first", "name"]
    assert tokens("OrderItems") == ["order", "item"]
    assert humanize("rfnd_amt") == "refund amount"
    assert tokens("status") == ["status"]  # not "statu"


def test_event_roundtrip_and_partition_key():
    ev = edge("ws", "t", "urn:kp:ws:s:a.x", "REFERENCES", "urn:kp:ws:s:b.y", origin="declared", confidence=1.0)
    back = Event.model_validate_json(ev.to_bytes())
    assert back.payload.label == "REFERENCES" and back.key == "urn:kp:ws:s:a.x"


def test_schema_rejects_bad_shapes():
    validate_vertex("Asset", {"name": "t", "asset_type": "table"})
    with pytest.raises(SchemaError):
        validate_vertex("Asset", {"name": "t", "asset_type": "spreadsheet"})
    with pytest.raises(SchemaError):
        validate_edge("HAS_FIELD", "Field", "Asset", {})
    with pytest.raises(SchemaError):
        validate_edge("DERIVED_FROM", "Asset", "Field", {})
    with pytest.raises(SchemaError):
        validate_edge("MAPPED_TO", "Field", "Concept", {"confidence": 0.5, "status": "maybe", "method": "x"})


def test_vertex_helper():
    ev = vertex("ws", "t", "urn:kp:ws:s:a", "Asset", name="a", asset_type="table")
    assert ev.payload.properties["asset_type"] == "table"
