# Production checklist

## Before the first real deployment
- [ ] Run `docker compose up` and fix any adapter issues (Kafka, JanusGraph, OpenSearch were not tested live).
- [ ] JanusGraph on Cassandra/ScyllaDB (`cql-es` template) instead of BerkeleyDB; apply `deploy/janusgraph/schema.groovy` as a migration job.
- [ ] Managed Kafka (e.g. MSK) with `kp.graph_events` partitioned by key (6+ partitions) and a DLQ alert.
- [ ] PostgreSQL for the ops DB with Alembic migrations (replace `md.create_all`).
- [ ] Push join-path and lineage traversals down into Gremlin queries for large graphs.

## Security
- [ ] `KP_API_KEYS_FILE` set (dev keys disabled), or an OIDC provider in front mapping groups to roles.
- [ ] Each source connected with a **read-only** database user; the SQL guard is a second line of defence.
- [ ] TLS everywhere; OpenSearch security plugin enabled; secrets from a secrets manager, never env files.
- [ ] Review PII rules for your data (`profiling/profiler.py`) with your privacy/compliance team.
- [ ] Decide what may be sent to an external LLM. Sample values of PII columns are already withheld from prompts.
- [ ] If nothing may leave the network, run an open model on your own hardware: `KP_LLM_MODEL=ollama/<model>`, or a
      vLLM/LM Studio server through `KP_LLM_PROVIDER=openai KP_LLM_API_BASE=...`. Prompts, cache and ledger stay local.

## Reliability
- [ ] Graph Writer: alert on DLQ growth and consumer lag; replay DLQ after fixes.
- [ ] Backups for Postgres and the graph store, with a tested restore.
- [ ] SLOs (e.g. p95 context lookup < 500 ms), dashboards for latency, errors, Kafka lag, LLM cost per day.
- [ ] Load test the API and the `sql-context` endpoint.

## Quality
- [ ] Held-out gold set per domain pack; eval gate in CI with thresholds.
- [ ] Track LLM cost and cache hit rate from the `llm_calls` ledger (`kp stats`).
- [ ] Review queue SLAs: someone owns clearing low-confidence items each week.
