# mini-kp: a pluggable knowledge platform for AI agents

Connect any data source, plug in any industry's vocabulary, and get **governed context** that people and AI
agents can use: what each table and column means, how tables join, where numbers come from, and who may see what.

```
  any source                  generic core                                  any consumer
 ┌───────────┐   events   ┌───────────────────────────────────────────┐   ┌──────────────────┐
 │ SQL DBs   │──┐         │ Graph Writer ─► knowledge graph           │   │ REST API         │
 │ CSV files │──┼─► Kafka ─► lineage · profiling · join inference     ├──►│ MCP (any agent)  │
 │ Documents │──┘         │ enrichment (LLM) · mapping (GraphRAG)     │   │ TextToSQL agent  │
 └───────────┘            │ human review · RBAC · PII · audit · evals │   │ Review UI        │
                          └─────────────────▲─────────────────────────┘   └──────────────────┘
                                  domain pack (commerce, healthcare, ...)
```

The core never knows about any industry. Industries arrive as **domain packs** (ontology + glossary as YAML/CSV),
data arrives through **connectors** (one small interface), and agents connect through **MCP**.

## Quick start

```bash
pip install -e ".[dev]"
kp demo                  # generate sample data, ingest 3 sources, enrich, map, evaluate (~2 s, fully offline)
kp serve                 # API docs: http://localhost:8000/docs   Review UI: http://localhost:8000/review
                         # Ask your data (story + chart + provenance; the "Agent view" panel lights up the graph
                         # nodes the agent touches while it works): http://localhost:8000/chat
                         # Graph explorer (live, from the running platform): http://localhost:8000/graph
kp analyze demo "Revenue by product category"   # the same answer in the terminal, no model needed
kp analyze demo "Why did revenue drop in H2 2024?" --mode deep --trace   # model-planned multi-step analysis
pytest -q                # 66 tests: unit, connector contract, end-to-end quality and security gates
```

### The application: sign in, connect a database, get analytics

`kp serve` also serves a complete web application at http://localhost:8000/ for people who never touch the CLI:

1. **Create an account** at `/login`. The first account becomes the administrator; later accounts are analysts until
   an administrator changes their role on the Settings page. Set `KP_SIGNUP_OPEN=false` to stop open sign-ups.
2. **New workspace** on the home page, then on the workspace page **Add source**: a SQL URL (SQLite, PostgreSQL,
   MySQL, Snowflake, BigQuery, SQL Server through their SQLAlchemy drivers), a folder of CSV files, a folder of
   documents, or a dbt manifest. "Test connection" uses the driver's own message. Credentials are encrypted at rest
   with a key generated into `<state_dir>/secret.key` (or `KP_SECRET_KEY`), and pages only ever see them masked.
3. **Run pipeline**: discover, profile, relationships, enrichment, mapping and indexing run as a background job
   with live stage-by-stage progress. The **Data** page then shows every table and column with the business name
   and description the model wrote from the schema, sample values and join keys, plus the profile, PII flags and the
   meaning each column was mapped to. Correct anything inline: a description a person saves is never overwritten by
   the model again (it can be released back), and single tables or the whole workspace can be re-described.
4. **Set up knowledge**: for a database with no domain pack, the platform drafts a pack from the schema (entities,
   attributes, relations, glossary), maps it, and asks the model for business metrics (counts, sums, averages,
   ratios with sensible dimensions). Every draft is validated against the real schema before it is kept; without a
   model, deterministic drafts are used. The Knowledge page lets people edit entities, metrics (with a validator that
   shows the SQL per source) and glossary terms. A shared pack (commerce, nutrition) can be installed instead.
5. **Ask questions** in Chat: stories, charts, rows, provenance and the live graph panel, now per workspace.

Workspaces have owners and members; API keys for integrations are created on the Settings page with a role no higher
than the person's own. Sessions live in an HttpOnly cookie (`KP_SESSION_DAYS`, `KP_COOKIE_SECURE=true` behind HTTPS);
`KP_API_KEYS_FILE` keys and the insecure development keys keep working for scripts and MCP.

### Use a real model: local Ollama, Groq, or anything else

The core is provider-agnostic. Set `KP_LLM_MODEL` and the gateway picks the provider from the prefix; prompts,
cache, cost ledger, retries and the offline fallback are the same for all of them.

| Model string | Provider | Needs |
|---|---|---|
| `ollama/llama3.1` | local [Ollama](https://ollama.com): open models on your own machine | `ollama pull llama3.1`; no key, no extra package, nothing leaves the machine |
| `groq/llama-3.3-70b-versatile` | [Groq](https://console.groq.com): hosted open models | `GROQ_API_KEY` |
| `openai/<model>` + `KP_LLM_API_BASE=http://localhost:8000/v1` | any OpenAI-compatible server: vLLM, LM Studio, llama.cpp, LocalAI, Together, OpenRouter, ... | the server's key in `KP_LLM_API_KEY`, if it wants one |
| `anthropic/claude-sonnet-4-6`, `openai/gpt-4o-mini`, `bedrock/...` | [LiteLLM](https://docs.litellm.ai/) | `pip install -e ".[llm]"` and the provider's key |
| `KP_EMBED_MODEL=hf/BAAI/bge-small-en-v1.5` | open **embedding** model in this process via [sentence-transformers](https://sbert.net); weights download once (~130 MB), then nothing leaves the machine | `pip install -e ".[local-embeddings]"` (brings CPU torch, ~700 MB on disk); no key, no server |
| `KP_EMBED_MODEL=google/gemini-embedding-001` | Google's hosted **embedding** model (Gemini API); 768 dimensions by default (`KP_EMBED_DIM=1536` or `3072` for more), batched 100 texts per call, nothing to install | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in `.env`; after switching run `kp map <ws>` and `kp index <ws>` (vector sizes change) and restart |
| `KP_LLM_MODEL=hf/Qwen/Qwen2.5-1.5B-Instruct` | open **chat** model in this process via [transformers](https://huggingface.co/docs/transformers); no server, no key | `pip install -e ".[local-llm]"`. Honest note: CPU generation is slow (seconds to minutes per call, and every mapping decision is a call); a 7B+ model needs a GPU (`KP_LLM_DEVICE=cuda`) to be comfortable. `KP_LLM_MAX_TOKENS` caps each answer |

```bash
# fully open source, fully local
ollama pull llama3.1 && ollama pull nomic-embed-text
export KP_LLM_MODEL=ollama/llama3.1 KP_EMBED_MODEL=ollama/nomic-embed-text
kp llm-check             # prints provider, URL and model, then makes one small call
kp demo && kp ask demo "Revenue by product category"

# open models hosted on Groq
export KP_LLM_MODEL=groq/llama-3.3-70b-versatile GROQ_API_KEY=gsk_...
kp llm-check && kp demo

# Anthropic, OpenAI, Bedrock, ... through LiteLLM
pip install -e ".[llm]"
export KP_LLM_MODEL=anthropic/claude-sonnet-4-6 ANTHROPIC_API_KEY=...
kp eval demo --execute   # adds SQL execution accuracy against reference queries

# open-source embeddings in this process, no server (sentence-transformers; also st/ or transformers/ prefix)
pip install -e ".[local-embeddings]"
export KP_EMBED_MODEL=hf/BAAI/bge-small-en-v1.5   # first use downloads the weights into the Hugging Face cache
kp demo

# an open chat model in this process too (slow on CPU; GPU + KP_LLM_DEVICE=cuda for anything 7B+)
pip install -e ".[local-llm]"
export KP_LLM_MODEL=hf/Qwen/Qwen2.5-1.5B-Instruct KP_LLM_MAX_TOKENS=400
kp llm-check
```

`KP_LLM_PROVIDER` forces a provider when the name has no prefix (`KP_LLM_PROVIDER=ollama KP_LLM_MODEL=qwen2.5:7b`),
`KP_LLM_API_BASE` points at another host (`http://gpu-box:11434`; `OLLAMA_HOST` is honoured too), and
`KP_LLM_TIMEOUT_S` should go up for large local models on small machines. Embeddings follow the same rules through
`KP_EMBED_MODEL`, `KP_EMBED_PROVIDER` and `KP_EMBED_API_BASE`. Groq serves no embeddings, so pair it with
`ollama/nomic-embed-text`, `hf/BAAI/bge-small-en-v1.5`, or keep the offline hashing embedder. Changing the embedder
changes the vector size: run `kp index <workspace>` (or `kp demo`) to rebuild the search index; a stale index is
refused with a message saying exactly that. Measured on the demo, `hf/BAAI/bge-small-en-v1.5` keeps mapping
precision and top-1 at 1.00 but auto-coverage drops from 0.70 to 0.55 and retrieval pulls ~2.8 instead of ~1.5
extra tables per question: the mapping and search weights were tuned on the hashing embedder, whose cosines are
near zero for unrelated text, while transformer cosines sit in a narrow 0.5-0.8 band. Treat a real embedder as a
measured starting point for re-tuning, not as a free upgrade.

Development API keys (printed with a warning when no key file is configured): `kp-dev-admin`, `kp-dev-steward`,
`kp-dev-analyst`, `kp-dev-viewer`, `kp-dev-agent`. Create real ones with `kp key-create alice steward`.

## What the demo contains

| Source | Connector | What it tests |
|---|---|---|
| `acme`: 15-table legacy OLTP database with cryptic names (`cust_mstr.fst_nm`), declared foreign keys, and three warehouse views on top | `sql` | catalog crawling, column-level lineage across views, mapping cryptic names |
| `marketplace`: 6 CSV files exported with **no keys** | `csv` | relationship inference from names and values, querying files with SQL |
| `policies`: 3 Markdown documents | `documents` | chunking, linking prose to business concepts |

All three map onto one `commerce` pack, with zero source-specific code in the core.

## Results (offline mode, deterministic)

| Measure | Result |
|---|---|
| Mapping: precision of auto-accepted mappings | 1.00 at 70% coverage (140 gold labels); the other 30% go to human review |
| Mapping: top-1 accuracy including review suggestions | 1.00 |
| Join keys inferred from CSV files with no declared keys | 5/5 found, 0 false positives |
| TextToSQL retrieval: share of needed tables in the context | 1.00 over 17 questions, ~1.4 extra tables per question |

**Read these honestly.** The heuristics were tuned on these gold sets, so treat them as a regression baseline, not
a measure of accuracy on new data. Measure a new domain with its own held-out gold set (see `docs/extending.md`).
Three gold labels accept two answers because the ground truth is genuinely ambiguous (in a customer dimension,
`city_nm` can fairly mean the customer's city or the address's city).

## How it works

1. **Discover**: connectors read catalogs (tables, columns, keys, view SQL) and publish events.
2. **Lineage**: view and ETL SQL is parsed with sqlglot into column-level `DERIVED_FROM` edges.
3. **Profile**: sampled rows give null rates, distinctness, value patterns, and PII tags.
4. **Infer joins**: where keys aren't declared, name evidence + value containment propose `REFERENCES` edges.
5. **Enrich**: an LLM writes business names and descriptions from graph evidence (deterministic fallback offline).
6. **Map** (two-stage, graph-aware): candidates are scored by similarity, then boosted by graph evidence: the
   asset's own entity, the entity whose key a column references, and the meaning of the column it was copied from.
   An LLM picks one with calibrated confidence. High confidence goes straight in; the rest goes to review.
7. **Index**: hybrid keyword + vector search, enriched with each column's mapped business meaning.
8. **Serve**: REST, MCP and the TextToSQL agent share one `ContextService`, so RBAC, PII masking and audit happen
   in one place. Agent SQL passes a guard: one SELECT, approved tables only, no restricted columns, row limit.

Only the **Graph Writer** mutates the graph. It validates every event against the meta-model, enforces tenant
isolation, makes replays harmless, retries edges that arrive before their vertices, and dead-letters bad events.

## Repository map

```
src/kp/
  common/       settings, URNs, identifier normalisation, event envelope, logging/tracing
  bus/          in-memory bus (Kafka semantics) and Kafka/Redpanda adapter
  graph/        meta-model schema, memory + JanusGraph stores, the Graph Writer, traversals
  connectors/   connector SDK + sql, csv, documents, dbt
  lineage/      SQL column lineage
  profiling/    profiler (PII) and join-key inference
  llm/          gateway (versioned prompts, cache, cost ledger, retries, fallback), embeddings, prompts/
  enrichment/   business names and descriptions
  mapping/      two-stage graph-aware mapping + document linking
  packs/        domain pack loader and validation
  search/       hybrid search, OpenSearch adapter, indexer
  governance/   roles, API keys, SQL guard
  store/        operational DB: workspaces, review queue, audit log, LLM ledger and cache
  service/      ContextService, REST API, review UI
  mcp_server/   Context MCP server
  agent/        TextToSQL agent
  evals/        evaluation runner
packs/commerce/ ontology, glossary, abbreviations, gold sets
datasets/       deterministic sample data generator
deploy/         JanusGraph schema
docs/           extending, production checklist, ADRs
```

## Connect an agent over MCP

```json
{ "mcpServers": { "knowledge-platform": {
    "command": "kp", "args": ["mcp"],
    "env": { "KP_MCP_API_KEY": "kp-dev-agent", "KP_MCP_WORKSPACE": "demo" } } } }
```

Tools: `search_assets`, `get_asset`, `get_lineage`, `find_join_path`, `get_concept`, `get_sql_context`, `run_sql`,
`ask_data`. They run as the key's principal, so an agent key can't read personal data.

## Running the production-like stack

`docker compose up -d --build && docker compose run --rm pipeline` starts PostgreSQL, Redpanda (Kafka),
JanusGraph, OpenSearch, the Graph Writer worker, the API and the MCP server. Add `--profile ollama` to also run a
local Ollama container: `docker compose --profile ollama up -d --build`, then
`docker compose exec ollama ollama pull llama3.1` and put `KP_LLM_MODEL=ollama/llama3.1` and
`KP_LLM_API_BASE=http://ollama:11434` in `.env`. An Ollama or vLLM already running on the host is reachable from
the containers at `http://host.docker.internal:11434`.

**Status of these adapters:** the Kafka, JanusGraph, OpenSearch and LiteLLM adapters are written against their
official clients but were not run against live services while building this repository (the test suite uses the
in-memory backends, a fake LiteLLM module, and mocked HTTP for the Ollama, Groq and OpenAI-compatible providers).
Expect to fix small issues the first time you run the stack; see
`docs/production.md` for the full checklist.

## Known limitations

- The offline enrichment and mapping are heuristics; quality on new domains comes from a real LLM plus review.
- CSV files are loaded into in-memory SQLite for querying; use DuckDB or a warehouse for large files.
- The in-memory graph snapshots to one JSON file: fine for one process, not for concurrent API workers. Use
  JanusGraph (or another `GraphStore`) for multi-process deployments.
- `md.create_all` creates operational tables; add Alembic migrations before your first schema change in production.
- Traversals (join paths, lineage) run over the `GraphStore` interface; on JanusGraph they should be pushed down
  into Gremlin for large graphs.
- Small local models (under ~8B parameters) return malformed JSON more often than frontier models. The gateway
  re-prompts with the validation error and finally falls back to the heuristics, so expect lower auto-mapping
  coverage and more items in review; raise `KP_LLM_MAX_RETRIES` or use a larger model if that matters.
