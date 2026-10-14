# Extending the platform

## Add a data source type (connector)

1. Subclass `kp.connectors.base.Connector`, set `type_name`, and implement `test_connection()` and `discover()`.
   Implement `sample()`, `column_values()` and `sql_engine()` for tabular sources, and `statements()` if the source
   exposes SQL (views, query logs) for lineage.
2. Emit events with `self.v(...)` and `self.e(...)` using `self.asset_urn()` / `self.field_urn()`. Never write to the
   graph directly.
3. Register it: decorate with `@register` inside this repo, or ship it as its own package:

   ```toml
   [project.entry-points."kp.connectors"]
   snowflake = "kp_connector_snowflake:SnowflakeConnector"
   ```
4. Add it to the parametrised fixture in `tests/test_connector_contract.py`. It must pass that contract
   (valid events, URNs inside its workspace, edges only between emitted vertices, deterministic discovery).

Most SQL warehouses need no new connector at all: the `sql` connector accepts any SQLAlchemy URL
(Postgres, MySQL, Snowflake, BigQuery, Teradata, SQL Server) once the dialect package is installed.

dbt projects use the `dbt` connector: `{"manifest": "target/manifest.json", "url": "<warehouse URL, optional>"}`.
It reads models, seeds, snapshots and sources from the compiled manifest, keeps the human-written descriptions
(`description_status: human`, which enrichment never overwrites), turns `unique`/`not_null` tests into primary
keys and `relationships` tests into declared REFERENCES, and feeds each model's compiled SQL to the lineage
parser. With `url` the models are also profiled and queryable; without it the source is metadata-only.

## Add an industry (domain pack)

A pack is data, not code:

```
packs/<name>/pack.yaml       name, version, abbreviations used in that industry's column names
packs/<name>/ontology.yaml   entities, attributes (mark keys with key: true), relations between entities
packs/<name>/glossary.csv    term, definition, concept
packs/<name>/prompts/*.yaml  optional: override a prompt by id with domain-specific instructions
packs/<name>/evals/          mapping_gold.csv, relationships_gold.csv, questions.yaml
```

Then `kp pack-install <workspace> <name>` and `kp run <workspace>`. Start from public standards where they exist
(FIBO for finance, FHIR for healthcare, schema.org for general business).

### Draft a pack from your data

You do not have to start from a blank ontology. `kp.packs.builder.draft_pack(graph, workspace, name,
abbreviations)` reads an ingested workspace and drafts one: every base table or file becomes an entity
(`cust_mstr` -> `Customer`), its fields become attributes (`fst_nm` -> `first_name`; keys from primary keys or a
unique id-like first column), and `REFERENCES` edges become relations (`sls_ord_hdr.cust_id` ->
`SaleOrder has_customer Customer`). Views and other derived assets are skipped, assets that name the same thing are
merged, and foreign-key columns are left to mapping rather than duplicated, as in the commerce pack.
`write_pack(draft, out_dir)` writes `pack.yaml`, `ontology.yaml`, `glossary.csv`, an empty `evals/mapping_gold.csv`
and a `DRAFT_REPORT.md` listing what was drafted, skipped and merged, so you know where to look first. Pass
`existing=load_pack(...)` to extend an installed pack: nothing is removed and only missing entities, attributes
and relations are added, so re-running never destroys your edits. `kp pack-draft <workspace> <name>` is the
intended command-line entry point. The result is a draft: rename, describe and prune it, fill the glossary, then
drop `-draft` from the version.

### Build an honest gold set

- Label 100+ columns from a source the heuristics and prompts were **not** tuned on, and keep them held out.
- Write 15+ questions with reference SQL. Include ambiguous ones; mark equivalent answers with `also_correct`.
- Track `auto_precision` (what users see without review) separately from coverage. Raise the auto-accept
  threshold until auto precision meets your bar; everything else goes to stewards.
- Add the eval to CI with thresholds so a prompt, model or code change that lowers quality fails the build.

## Swap a backend

`EventBus`, `GraphStore`, `SearchIndex` and `Embedder` are protocols. Implement one, add a branch in
`Platform._make_*`, and run the end-to-end tests against it.

## Add an LLM provider

`kp.llm.providers.ChatProvider` is one method: `complete(messages, temperature, timeout) -> ChatReply`. Local
Ollama, Groq and OpenAI-compatible servers are implemented there over plain HTTP; everything else goes through
LiteLLM. Add a class and a branch in `resolve_chat_provider`, then test it with `httpx.MockTransport` as in
`tests/test_providers.py`. The gateway supplies caching, retries, the cost ledger and the offline fallback.
