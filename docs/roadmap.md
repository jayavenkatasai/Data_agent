# Roadmap and status

Status legend: `[x]` built and tested offline · `[~]` built, needs a live service or model to verify · `[ ]` not started ·
`[-]` not code (business decision) or needs an external account, left out on purpose.

## 0. Analytics chat (built first, at the user's request)
- [x] `/chat`: a question comes back as a story, a chart, the rows and "how this was computed" (columns, meanings,
      glossary, lineage, SQL). Metric questions with a dimension, month/year grain, a year filter and top-N are planned
      from the semantic layer and answered in ~50-200 ms with no model. Free-form questions use the TextToSQL agent when a
      model is configured. `POST /v1/workspaces/{ws}/chat`, MCP `analyze`, `kp analyze`.
- [x] Clarifying questions when two sources score alike; a metric only one source can compute settles it.
- [x] Chart specs (number, bar, line, table) chosen from the result shape; non-additive metrics are never summed.
- [x] Feedback: right/wrong per answer; `kp feedback-export` turns confirmed answers into eval questions that
      `kp eval` picks up automatically.
- [~] Model narration (`narrate_answer` prompt): used when a model is configured; template story otherwise.
- [x] Live reasoning stream: `POST /v1/workspaces/{ws}/chat/stream` sends every retrieval and planning event
      (tables, columns, values and concepts matched, source chosen, metric resolved to columns, tables selected with
      joins and bridges, plan, each step's SQL and timing) as server-sent events; the answer carries the full trace
      (nodes with roles, edges) and a one-sentence provenance ("This number comes from ... computed as ... from ...;
      it means ...; defined as ... in the glossary").
- [x] Model-planned deep analysis (`mode: deep`, or `auto` on "why / compare / drivers / change" questions and on
      anything the deterministic planner does not recognise): `plan_analysis` breaks the question into
      sub-questions with explicit date windows (one step per period for comparisons), or asks ONE clarifying
      question with options; each step runs through the deterministic builder, or model-written SQL when the
      phrasing needs it; `synthesize_analysis` writes the story with insights and caveats. Verified live on Groq:
      "why did revenue drop in H2 2024" ran five windowed steps in under six seconds and corrected the premise.
- [x] Conditions are never dropped silently: planner steps carry `filters` (`Entity.attribute`, operator, value)
      that the builder resolves to real columns, joins and the values the column actually holds (`cn` -> `CN`);
      ratio denominators are filtered the same way. A question whose words name an entity, table or value the plan
      never used ("suppliers in China", "WEB channel") goes to model-written SQL instead of the deterministic
      builder, and the context lists the codes of low-cardinality columns so the model filters on `CN`, not
      `China`. Verified live: "Do products from suppliers in China have higher return rates than other countries?"
      now groups the return rate by supplier country (China 2.7% vs Germany 3.8%) instead of running the same
      unfiltered query twice.
- [x] Provider keys in `.env` now reach the providers (they were only read from the process environment before, so
      a key that sat in `.env` was sent as empty and Groq answered 401). Enrichment through the model rewrote all
      demo tables and columns in 25 s.
- [x] Split-view "Agent view" in `/chat`: a resizable half-page graph panel draws only the nodes the agent touched,
      pulsing each as its event arrives (search hits faint, chosen tables strong, join keys thick blue, metrics as
      glowing hexagons, used columns green, lineage dashed), with a plain-words reasoning trail (click a line to
      focus its nodes); multi-step answers show one sub-card per step. Falls back to the plain endpoint if the
      stream fails; rebuilds from the answer's trace on reload. Verified live on a five-step Groq analysis.
      Theme toggle (system / light / dark) on the chat and graph pages, animation speed control, and a Fit button;
      the panel stops re-fitting and keeps physics off as soon as the viewer touches the graph.
- [x] Local open-source embeddings: `KP_EMBED_MODEL=hf/BAAI/bge-small-en-v1.5` (sentence-transformers, CPU,
      133 MB, `pip install -e ".[local-embeddings]"`). Dense models put every text in a narrow cone (mean pairwise
      cosine 0.60 vs 0.08 for the hashing embedder), which collapsed mapping confidence and lifted unrelated tables in
      search; the mapping engine now centres similarities on the concept catalogue and search centres cosines on
      their median, embeddings are batched once per run, and retrieval anchors on exact table names (a dense model
      finds "buyers" and "customers" equally similar). Measured on the demo gold sets with the model offline:
      hashing 1.00 precision / 0.70 coverage / 1.53 extra tables; bge-small 1.00 / 0.67 / 1.24 with table recall
      1.00, mapping stage 13 s on CPU. With bge-small AND the Groq model deciding mappings, the live workspace maps
      all 140 gold labels automatically at precision 1.00 (nothing left for review), table recall 1.00, and SQL
      execution accuracy 0.765 over the 17 reference questions. The hashing embedder stays the code default; `.env`
      in this checkout uses bge-small.
- [~] Google embeddings (`KP_EMBED_MODEL=google/gemini-embedding-001`, key in `GOOGLE_API_KEY`): Gemini
      `batchEmbedContents` provider with 100-text batches, header-borne key, retries on 429/5xx, configurable
      output dimensionality (`KP_EMBED_DIM`, 768 default) and task type. Unit-tested against a fake endpoint;
      not run live here because no Google key is configured in this checkout.
- [~] Local chat model through transformers (`KP_LLM_MODEL=hf/Qwen/Qwen2.5-1.5B-Instruct`, `pip install -e
      ".[local-llm]"`): provider written and unit-tested with a fake pipeline; not run with real weights here (CPU
      generation is slow; Groq is configured instead).

## 1. Make the core smarter
- [x] Metrics semantic layer: `packs/<name>/metrics.yaml` defines metrics as formulas over concepts; resolved to SQL per
      source through the mappings (grain-aware joins, global denominators for ratios, tentative mappings flagged);
      exposed in `sql-context`, REST (`/metrics`), MCP (`get_metric`) and `kp metrics`.
- [x] Learn from human reviews: `kp calibrate` measures proposal precision per confidence band and can store a
      per-workspace auto-accept threshold; approvals and rejections act as exemplars on the next run; auto-accepting a
      field supersedes its stale review; a changed decision retracts the old edge (new `edge_delete` event).
- [x] Learn from query history: a source's `query_log` file(s) (or `query_history_sql` against the warehouse's own
      history) are parsed with sqlglot; tables get `query_count` and `co_used_with`, join conditions people actually
      wrote become inferred REFERENCES edges (confidence grows with how often they appear), and TextToSQL retrieval
      boosts frequently queried tables and brings in the tables usually queried together.
- [x] Data quality signals: each profiling run records row count, newest record date and null rates per table
      (`profile_history`); the next run warns on row-count drops, null-rate jumps, reloaded data and tables lagging
      the freshest table in their source. Warnings sit on the Asset, in `sql-context` ("DATA QUALITY WARNINGS"),
      in the asset API and on chat answers (`warnings`).

## 2. Keep it up to date automatically
- [x] Change detection: every re-ingest diffs the crawled catalog against the graph (added, dropped, retyped);
      dropped tables and columns leave the graph with their edges; the `changes` log keeps history with
      breaking-change reasons (mapped to a concept, used by a metric, derived from, joined to). `kp changes`,
      `GET /changes`, acknowledge endpoint.
- [x] Impact analysis: `GET /impact/{urn}`, MCP `get_impact`, `kp impact`: derived views and columns, metrics,
      join keys, glossary terms, pending reviews and how often the table appeared in recent audited queries, with a
      one-sentence summary.
- [x] Drift alerts: breaking changes are logged as warnings and POSTed to a webhook (`kp alert-webhook <ws> <url>`
      or `KP_ALERT_WEBHOOK_URL`), best effort, never blocking the pipeline.

## 3. More connectors and data types
- [x] dbt projects (manifest.json): models, columns, human descriptions (never overwritten), tests, relationships,
      lineage from compiled or raw SQL; optional warehouse URL for sampling.
- [ ] CSV over HTTP (Google Sheets "publish to web", any URL).
- [-] Salesforce, HubSpot, Tableau, Power BI, Looker, Confluence, Notion, SharePoint: need accounts and API keys; adapters
      would be untestable here. Snowflake, BigQuery, Databricks already work through the `sql` connector with their drivers.

## 4. Smarter agents on top
- [x] Answer explanations, clarifying questions, charts and the feedback loop: see section 0.
- [~] Multi-step analyst ("why did revenue drop in March?"): compare segments and explain. Needs a model; the chat's
      planner is the single-step base for it.

## 5. Enterprise-grade features
- [x] Row-level security and column masking per API key (`policies` block in `api_keys.yaml`, `kp key-create
      --row-filter --pii mask`); the SQL guard got stricter CTE/alias handling on the way.
- [ ] OIDC bearer tokens (JWT with JWKS) next to API keys.
- [ ] Compliance report: where personal data lives and who queried it.
- [ ] Per-workspace LLM budgets.
- [x] Bring your own model (Ollama, vLLM, Groq, LiteLLM) was already in place.
- [-] SCIM provisioning: needs an identity provider to test against.

## 6. Industry packs as a product
- [x] Nutrition pack (16 entities, 22 glossary terms, 8 metrics, 14 safety rules with NIH sources) with its own
      14-table sample database and a held-out gold set. Measured offline, untuned: mapping auto precision 0.99 at 75%
      coverage, top-1 0.96, table recall 0.97. Findings about the core heuristics are in `packs/nutrition/README.md`.
- [ ] Healthcare (FHIR-flavoured) and banking (FIBO-flavoured) starter packs.
- [x] Pack builder: `kp pack-draft <ws> <name> [--extend <pack>]` drafts entities, attributes and relations from the
      graph and writes a report of what to review; re-runs never remove human edits.
- [-] Pack marketplace: product/business work.

## 7. Turn it into a business
- [~] Beta readiness, measured 2026-10-14 by connecting an unknown 17-table SQLite database to a fresh state dir
      with no domain pack: `workspace-create` + `source-add` + `run` took 58 s (17 model calls for enrichment,
      bge indexing), questions were answered by model-written SQL in 20-30 s from the CLI (about 10 s of that is
      the embedding model loading per process; the server keeps it loaded), data-quality warnings and provenance
      worked, and `kp pack-draft` produced a 14-entity ontology for review. Fixed on the way: a monthly/yearly
      question on tables with no date column silently returned a bare total (now routed to model SQL, or flagged
      when no model is configured), and `kp analyze` crashed on Windows consoles when the narrative contained
      typographic characters (stdout is now UTF-8). Still missing for a self-serve beta: onboarding over the API or
      a page (today only the CLI creates workspaces and sources), encryption of source credentials (stored as
      plain JSON in `ops.db`), metric drafting without a pack (no pack means no deterministic metrics: every
      question costs a model call), per-workspace model budgets, and a read-only connection check.
- [x] The web application (2026-10-14): accounts and sessions (scrypt password hashes, HttpOnly session cookie,
      login throttling, first account is admin, open sign-up switch), per-user API keys with a role ceiling, workspace
      ownership and membership, workspace and connector management pages (connector-driven forms, connection test,
      masked and encrypted credentials), background jobs with live stage progress (pipeline, knowledge setup),
      one-click knowledge setup for an unknown database (drafted pack + model-drafted validated metrics, deterministic
      fallback), knowledge editing (entities, metrics with validator, glossary), settings (profile, password, keys,
      model status, user administration), and the chat, graph and review pages inside one shell. No pricing or
      plans by design. The Data page (`/workspaces/{ws}/data`) is the catalog: every table and column with the
      model-written business name and description, provenance, profile, PII flags and mapped meaning; inline
      corrections are marked human and never overwritten by enrichment (they can be released back); one table or
      the whole workspace can be re-described as a background job.
- [ ] One-command onboarding: `kp connect <url>` (the application's pages cover this for people; the CLI shortcut is
      still open).
- [ ] Eval baseline: TextToSQL with context vs. plain schema dump (needs a model to produce numbers).
- [-] Niche, pricing: decisions, not code.

## 8. For Persona
- [x] Safety rules layer: `rules.yaml` in a pack (limits, interactions, contraindications) loaded as Concept vertices
      linked to the concepts they constrain; `GET /v1/workspaces/{ws}/rules` and MCP `check_rules`.
- [x] Reference links: `references:` in `pack.yaml` and NIH/USDA URLs on the nutrition rules and concepts.
