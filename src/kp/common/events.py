"""The event envelope. Every change to the knowledge graph travels as one of these.

Producers never write to the graph directly; they publish events and the Graph Writer applies them.
`schema_version` lets the envelope evolve without breaking old consumers."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

TOPIC_GRAPH_EVENTS = "kp.graph_events"
TOPIC_GRAPH_DLQ = "kp.graph_events.dlq"


class VertexUpsert(BaseModel):
    kind: Literal["vertex_upsert"] = "vertex_upsert"
    urn: str
    label: str
    properties: dict[str, Any] = Field(default_factory=dict)


class EdgeUpsert(BaseModel):
    kind: Literal["edge_upsert"] = "edge_upsert"
    src: str
    label: str
    dst: str
    properties: dict[str, Any] = Field(default_factory=dict)


class VertexDelete(BaseModel):
    kind: Literal["vertex_delete"] = "vertex_delete"
    urn: str


class EdgeDelete(BaseModel):
    kind: Literal["edge_delete"] = "edge_delete"
    src: str
    label: str
    dst: str


Payload = Annotated[VertexUpsert | EdgeUpsert | VertexDelete | EdgeDelete, Field(discriminator="kind")]


class Event(BaseModel):
    schema_version: Literal[1] = 1
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    workspace_id: str
    producer: str
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    payload: Payload

    @property
    def key(self) -> str:
        """Partition key: all changes to one entity stay ordered on one partition."""
        p = self.payload
        return p.src if isinstance(p, (EdgeUpsert, EdgeDelete)) else p.urn

    def to_bytes(self) -> bytes:
        return self.model_dump_json().encode()


def vertex(workspace: str, producer: str, urn: str, label: str, **properties: Any) -> Event:
    return Event(workspace_id=workspace, producer=producer,
                 payload=VertexUpsert(urn=urn, label=label, properties=properties))


def edge(workspace: str, producer: str, src: str, label: str, dst: str, **properties: Any) -> Event:
    return Event(workspace_id=workspace, producer=producer,
                 payload=EdgeUpsert(src=src, label=label, dst=dst, properties=properties))


def edge_delete(workspace: str, producer: str, src: str, label: str, dst: str) -> Event:
    return Event(workspace_id=workspace, producer=producer, payload=EdgeDelete(src=src, label=label, dst=dst))


def vertex_delete(workspace: str, producer: str, urn: str) -> Event:
    return Event(workspace_id=workspace, producer=producer, payload=VertexDelete(urn=urn))
