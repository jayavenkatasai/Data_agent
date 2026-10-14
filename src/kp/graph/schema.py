"""The generic meta-model. Nothing here knows about any industry.

    Source --HAS_ASSET--> Asset --HAS_FIELD--> Field
    Field --REFERENCES--> Field            (declared or inferred keys)
    Asset|Field --DERIVED_FROM--> Asset|Field   (lineage)
    Asset|Field --MAPPED_TO--> Concept     (meaning, from a domain pack)
    Concept --HAS_ATTRIBUTE--> Concept, Concept --RELATED_TO--> Concept
    Term --DEFINES--> Concept, Field(chunk) --MENTIONS--> Concept

Domain-specific concepts are *data* loaded from packs at runtime, not schema."""

from __future__ import annotations

SCHEMA_VERSION = "1.0.0"

VERTEX_REQUIRED: dict[str, set[str]] = {
    "Source": {"name", "source_type"},
    "Asset": {"name", "asset_type"},
    "Field": {"name"},
    "Concept": {"name", "concept_kind", "pack"},
    "Term": {"name", "pack"},
}

EDGE_ENDPOINTS: dict[str, tuple[set[str], set[str]]] = {
    "HAS_ASSET": ({"Source"}, {"Asset"}),
    "HAS_FIELD": ({"Asset"}, {"Field"}),
    "REFERENCES": ({"Field"}, {"Field"}),
    "DERIVED_FROM": ({"Asset", "Field"}, {"Asset", "Field"}),
    "MAPPED_TO": ({"Asset", "Field"}, {"Concept"}),
    "HAS_ATTRIBUTE": ({"Concept"}, {"Concept"}),
    "RELATED_TO": ({"Concept"}, {"Concept"}),
    "DEFINES": ({"Term"}, {"Concept"}),
    "MENTIONS": ({"Field"}, {"Concept"}),
}

EDGE_REQUIRED: dict[str, set[str]] = {
    "REFERENCES": {"origin", "confidence"},
    "MAPPED_TO": {"confidence", "status", "method"},
    "RELATED_TO": {"relation"},
    "MENTIONS": {"score"},
}

ASSET_TYPES = {"table", "view", "file", "document", "endpoint"}
REF_ORIGINS = {"declared", "inferred", "reviewed"}
MAPPING_STATUSES = {"auto_accepted", "approved"}


class SchemaError(ValueError):
    pass


def validate_vertex(label: str, props: dict) -> None:
    if label not in VERTEX_REQUIRED:
        raise SchemaError(f"unknown vertex label {label!r}")
    missing = VERTEX_REQUIRED[label] - props.keys()
    if missing:
        raise SchemaError(f"{label} missing required properties {sorted(missing)}")
    if label == "Asset" and props["asset_type"] not in ASSET_TYPES:
        raise SchemaError(f"invalid asset_type {props['asset_type']!r}")


def validate_vertex_patch(label: str, props: dict, existing_label: str | None) -> None:
    """Partial updates (e.g. enrichment adding a description) are allowed on existing vertices."""
    if existing_label is None:
        validate_vertex(label, props)
    elif existing_label != label:
        raise SchemaError(f"label change {existing_label}->{label} is not allowed")


def validate_edge(label: str, src_label: str, dst_label: str, props: dict) -> None:
    if label not in EDGE_ENDPOINTS:
        raise SchemaError(f"unknown edge label {label!r}")
    srcs, dsts = EDGE_ENDPOINTS[label]
    if src_label not in srcs or dst_label not in dsts:
        raise SchemaError(f"{label} cannot connect {src_label} -> {dst_label}")
    if label == "DERIVED_FROM" and src_label != dst_label:
        raise SchemaError("DERIVED_FROM must connect Asset->Asset or Field->Field")
    missing = EDGE_REQUIRED.get(label, set()) - props.keys()
    if missing:
        raise SchemaError(f"{label} missing required properties {sorted(missing)}")
    if label == "REFERENCES" and props["origin"] not in REF_ORIGINS:
        raise SchemaError(f"invalid REFERENCES origin {props['origin']!r}")
    if label == "MAPPED_TO" and props["status"] not in MAPPING_STATUSES:
        raise SchemaError(f"invalid MAPPED_TO status {props['status']!r}")
