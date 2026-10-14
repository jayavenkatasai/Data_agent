"""The Graph Writer: the ONLY component allowed to mutate the graph.

Guarantees:
* every event is schema-validated before it touches the graph;
* tenant isolation: an event may only touch URNs inside its own workspace;
* idempotent upserts, so redelivered or replayed events are harmless;
* edges whose endpoints haven't arrived yet are retried, then dead-lettered;
* invalid events go to a dead-letter topic instead of stopping the pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import ValidationError

from kp.bus.base import EventBus
from kp.common.events import (
    TOPIC_GRAPH_DLQ,
    TOPIC_GRAPH_EVENTS,
    EdgeDelete,
    EdgeUpsert,
    Event,
    VertexDelete,
    VertexUpsert,
)
from kp.common.observability import get_logger, log
from kp.common.urn import workspace_of
from kp.graph.base import GraphStore
from kp.graph.schema import SchemaError, validate_edge, validate_vertex_patch

logger = get_logger(__name__)


class MissingEndpoint(Exception):
    pass


@dataclass
class WriterStats:
    applied: int = 0
    dead_lettered: int = 0
    deferred_retried: int = 0
    errors: dict[str, int] = field(default_factory=dict)


class GraphWriter:
    def __init__(self, bus: EventBus, graph: GraphStore, *, group: str = "graph-writer",
                 topic: str = TOPIC_GRAPH_EVENTS, dlq_topic: str = TOPIC_GRAPH_DLQ) -> None:
        self.bus, self.graph, self.group, self.topic, self.dlq = bus, graph, group, topic, dlq_topic
        self.stats = WriterStats()
        self._deferred: list[Event] = []

    def handle(self, raw: bytes) -> None:
        try:
            ev = Event.model_validate_json(raw)
        except ValidationError as exc:
            self._dead_letter(raw, "invalid_envelope", str(exc))
            return
        try:
            self.apply(ev)
        except MissingEndpoint:
            self._deferred.append(ev)
        except SchemaError as exc:
            self._dead_letter(raw, "schema_violation", str(exc))

    def apply(self, ev: Event) -> None:
        p = ev.payload
        now = datetime.now(UTC).isoformat()
        if isinstance(p, VertexUpsert):
            self._check_tenant(ev, p.urn)
            existing = self.graph.get(p.urn)
            validate_vertex_patch(p.label, p.properties, existing.label if existing else None)
            self.graph.upsert_vertex(p.urn, p.label, {**p.properties, "_updated_at": now,
                                                      "_producer": ev.producer})
        elif isinstance(p, EdgeUpsert):
            self._check_tenant(ev, p.src)
            self._check_tenant(ev, p.dst)
            src, dst = self.graph.get(p.src), self.graph.get(p.dst)
            if src is None or dst is None:
                raise MissingEndpoint(p.src if src is None else p.dst)
            validate_edge(p.label, src.label, dst.label, p.properties)
            self.graph.upsert_edge(p.src, p.label, p.dst, {**p.properties, "_updated_at": now,
                                                           "_producer": ev.producer})
        elif isinstance(p, VertexDelete):
            self._check_tenant(ev, p.urn)
            self.graph.delete_vertex(p.urn)
        elif isinstance(p, EdgeDelete):
            self._check_tenant(ev, p.src)
            self._check_tenant(ev, p.dst)
            self.graph.delete_edge(p.src, p.label, p.dst)  # deleting what is already gone is a no-op (replay-safe)
        self.stats.applied += 1

    @staticmethod
    def _check_tenant(ev: Event, urn: str) -> None:
        try:
            ws = workspace_of(urn)
        except ValueError as exc:
            raise SchemaError(str(exc)) from exc
        if ws != ev.workspace_id:
            raise SchemaError(f"tenant violation: event for {ev.workspace_id!r} touches {urn!r}")

    def _dead_letter(self, raw: bytes, reason: str, detail: str) -> None:
        self.stats.dead_lettered += 1
        self.stats.errors[reason] = self.stats.errors.get(reason, 0) + 1
        log(logger, logging.WARNING, "event dead-lettered", reason=reason, detail=detail[:300])
        self.bus.publish(self.dlq, reason, json.dumps(
            {"reason": reason, "detail": detail[:2000], "event": raw.decode(errors="replace")}).encode())

    def drain(self, max_rounds: int = 5) -> WriterStats:
        """Consume until the topic is empty, retrying deferred edges between rounds."""
        while self.bus.consume(self.topic, self.group, self.handle, idle_timeout_s=0.5):
            pass
        for _ in range(max_rounds):
            if not self._deferred:
                break
            pending, self._deferred = self._deferred, []
            for ev in pending:
                self.stats.deferred_retried += 1
                try:
                    self.apply(ev)
                except MissingEndpoint:
                    self._deferred.append(ev)
                except SchemaError as exc:
                    self._dead_letter(ev.to_bytes(), "schema_violation", str(exc))
        for ev in self._deferred:
            self._dead_letter(ev.to_bytes(), "missing_endpoint", ev.key)
        self._deferred = []
        self.graph.save()
        return self.stats
