import pytest
from pydantic import ValidationError

from kp.packs.loader import DomainPack, load_pack


def test_commerce_pack_loads(tmp_path):
    from pathlib import Path
    pack = load_pack(Path(__file__).resolve().parents[1] / "packs" / "commerce")
    ids = {c["id"] for c in pack.concepts()}
    assert {"Customer", "Customer.email", "OrderLine.net_amount"} <= ids
    events = list(pack.install_events("ws"))
    assert all(e.workspace_id == "ws" for e in events)


def test_pack_validation_catches_broken_references():
    entity = {"id": "A", "name": "A", "attributes": [{"id": "k", "name": "K"}]}
    base = {"name": "x", "version": "1", "entities": [entity]}
    DomainPack(**base)
    with pytest.raises(ValidationError, match="unknown entity"):
        DomainPack(**base, relations=[{"from": "A", "relation": "r", "to": "Nope"}])
    with pytest.raises(ValidationError, match="unknown"):
        DomainPack(**base, glossary=[{"term": "t", "definition": "d", "concept": "A.missing"}])
