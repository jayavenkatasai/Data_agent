# ADR 0004: One ContextService behind REST, MCP and agents

**Decision.** All reads go through `ContextService`, which checks roles, masks PII, guards SQL and writes audit
entries. REST, MCP and the TextToSQL agent are thin adapters.

**Why.** Agents are just another client. Governance must not depend on which interface was used.

**Trade-off.** Interface-specific optimisations (streaming, batching) must be added in the service, not the adapter.
