import json

from kp.bus.memory import MemoryBus
from kp.common.events import TOPIC_GRAPH_DLQ, TOPIC_GRAPH_EVENTS, edge, vertex
from kp.graph.memory import MemoryGraph
from kp.graph.writer import GraphWriter

WS = "ws"


def _setup():
    bus, g = MemoryBus(), MemoryGraph()
    return bus, g, GraphWriter(bus, g)


def _pub(bus, *events):
    for e in events:
        bus.publish(TOPIC_GRAPH_EVENTS, e.key, e.to_bytes())


def _asset(name):
    return vertex(WS, "t", f"urn:kp:{WS}:s:{name}", "Asset", name=name, asset_type="table")


def _field(asset, name):
    return vertex(WS, "t", f"urn:kp:{WS}:s:{asset}.{name}", "Field", name=name)


def test_replay_is_idempotent():
    bus, g, w = _setup()
    events = [_asset("a"), _field("a", "x"), edge(WS, "t", "urn:kp:ws:s:a", "HAS_FIELD", "urn:kp:ws:s:a.x")]
    _pub(bus, *events)
    w.drain()
    first = g.counts()
    _pub(bus, *events)  # redelivery / replay
    w.drain()
    assert g.counts() == first == {"Asset": 1, "Field": 1, "HAS_FIELD": 1}


def test_edges_arriving_before_their_vertices_are_retried():
    bus, g, w = _setup()
    _pub(bus, edge(WS, "t", "urn:kp:ws:s:a", "HAS_FIELD", "urn:kp:ws:s:a.x"))
    _pub(bus, _asset("a"), _field("a", "x"))
    stats = w.drain()
    assert g.out_edges("urn:kp:ws:s:a", "HAS_FIELD") and stats.dead_lettered == 0


def test_invalid_events_go_to_dlq_without_stopping_the_pipeline():
    bus, g, w = _setup()
    bus.publish(TOPIC_GRAPH_EVENTS, "k", b"{not json")
    _pub(bus, vertex(WS, "t", "urn:kp:ws:s:b", "Asset", name="b"))  # missing asset_type
    _pub(bus, _asset("ok"))
    _pub(bus, edge(WS, "t", "urn:kp:ws:s:ok", "HAS_FIELD", "urn:kp:ws:s:never.there"))
    stats = w.drain()
    assert g.get("urn:kp:ws:s:ok") is not None
    reasons = sorted(json.loads(m)["reason"] for m in bus.messages(TOPIC_GRAPH_DLQ))
    assert reasons == ["invalid_envelope", "missing_endpoint", "schema_violation"]
    assert stats.dead_lettered == 3


def test_tenant_isolation():
    bus, g, w = _setup()
    _pub(bus, vertex("ws", "t", "urn:kp:other:s:a", "Asset", name="a", asset_type="table"))
    w.drain()
    assert g.get("urn:kp:other:s:a") is None and w.stats.errors == {"schema_violation": 1}


def test_consumer_groups_are_independent():
    bus = MemoryBus()
    for i in range(10):
        bus.publish("t", f"k{i}", b"x")
    seen_a, seen_b = [], []
    assert bus.consume("t", "a", seen_a.append) == 10
    assert bus.consume("t", "a", seen_a.append) == 0  # offsets committed
    assert bus.consume("t", "b", seen_b.append) == 10
    assert bus.lag("t", "a") == 0
