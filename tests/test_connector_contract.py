"""Every connector (built-in or plugin) must pass this contract."""

import pytest
from test_dbt import dbt_project  # noqa: F401  - session fixture: manifest + warehouse copy for "dbt"

from kp.common.events import EdgeUpsert, VertexUpsert
from kp.common.urn import parse_urn
from kp.connectors.base import ConnectorContext, build_connector
from kp.graph.schema import validate_vertex


@pytest.fixture(params=["sql", "csv", "documents", "dbt"])
def connector(request, data_dir, dbt_project):  # noqa: F811
    cfg = {"sql": {"url": f"sqlite:///{data_dir / 'acme.db'}"},
           "csv": {"path": str(data_dir / "marketplace")},
           "documents": {"path": str(data_dir / "docs")},
           "dbt": {"manifest": dbt_project["manifest"], "url": dbt_project["url"]}}[request.param]
    return build_connector(request.param, ConnectorContext("ws1", "src"), cfg)


def test_connection(connector):
    connector.test_connection()


def test_discover_emits_valid_events_inside_its_workspace(connector):
    events = list(connector.discover())
    labels = {}
    for ev in events:
        assert ev.workspace_id == "ws1"
        p = ev.payload
        if isinstance(p, VertexUpsert):
            validate_vertex(p.label, p.properties)
            assert parse_urn(p.urn).workspace == "ws1"
            labels[p.urn] = p.label
    for ev in events:
        if isinstance(ev.payload, EdgeUpsert):
            assert ev.payload.src in labels and ev.payload.dst in labels, "edges must point at emitted vertices"
    assert "Source" in labels.values() and "Asset" in labels.values()


def test_discovery_is_deterministic(connector):
    def urns():
        return sorted(e.payload.urn for e in connector.discover() if isinstance(e.payload, VertexUpsert))
    assert urns() == urns()


def test_tabular_connectors_sample_and_query(connector):
    if not connector.tabular:
        pytest.skip("not tabular")
    asset = next(e.payload for e in connector.discover()
                 if isinstance(e.payload, VertexUpsert) and e.payload.label == "Asset")
    rows = connector.sample(asset.properties["qualified_name"], 5)
    assert 0 < len(rows) <= 5
    assert connector.sql_engine() is not None
