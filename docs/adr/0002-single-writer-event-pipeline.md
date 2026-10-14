# ADR 0002: Every change is an event; one Graph Writer applies them

**Decision.** Producers (connectors, profiler, enrichment, mapping, human review) publish events. Only the Graph
Writer validates and applies them, with idempotent upserts keyed by deterministic URNs.

**Why.** One place for schema validation and tenant isolation; replayable history; producers scale independently;
a bad producer can't corrupt the graph (its events are dead-lettered).

**Trade-off.** Reads after writes need the writer to catch up. Pipeline runs join the writer consumer group and
drain before the next stage (read-your-writes within a run).
