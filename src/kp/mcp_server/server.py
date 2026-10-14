"""Context MCP server: exposes governed context to any MCP-capable agent (Claude, IDE agents, custom).

Every tool runs as the principal behind KP_MCP_API_KEY, so the same RBAC, PII masking and audit
logging apply as for the REST API. Works with the MCP Python SDK v1 (FastMCP) and v2 (MCPServer)."""

from __future__ import annotations

import os
from typing import Any

from kp.agent.text_to_sql import TextToSQLAgent
from kp.governance.rbac import ApiKeyAuth, Principal
from kp.platform import Platform
from kp.service.context import ContextService

INSTRUCTIONS = """Use these tools to understand a company's data before answering questions about it.
Typical flow: search_assets -> get_asset (columns, meanings, keys) -> find_join_path -> get_sql_context
-> run_sql. When a question names a business metric (revenue, churn, ...), get_metric gives the exact formula;
use it instead of inventing one. Columns marked restricted contain personal data and cannot be queried with this
identity. check_rules returns safety rules (limits, interactions) the pack defines for a concept."""


def _server_class():  # type: ignore[no-untyped-def]
    try:
        from mcp.server import MCPServer  # SDK v2
        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # SDK v1
        return FastMCP


def build_server(platform: Platform | None = None, principal: Principal | None = None,
                 workspace: str | None = None):  # type: ignore[no-untyped-def]
    p = platform or Platform()
    ctx = ContextService(p)
    if principal is None:
        principal = ApiKeyAuth(p.settings.api_keys_file).authenticate(os.environ.get("KP_MCP_API_KEY"))
        if principal is None:
            raise SystemExit("KP_MCP_API_KEY is missing or invalid")
    ws = workspace or os.environ.get("KP_MCP_WORKSPACE", "demo")
    server = _server_class()("knowledge-platform", instructions=INSTRUCTIONS)

    @server.tool()
    def search_assets(query: str, k: int = 8) -> list[dict[str, Any]]:
        """Find tables, files, columns, documents or business concepts matching a natural-language query."""
        return ctx.search(principal, ws, query, min(k, 25))

    @server.tool()
    def get_asset(urn: str) -> dict[str, Any]:
        """Full description of one table or file: columns with business meaning, keys, joins, lineage."""
        return ctx.asset(principal, ws, urn)

    @server.tool()
    def get_lineage(urn: str, direction: str = "upstream") -> list[dict[str, Any]]:
        """Where an asset or column comes from (upstream) or what depends on it (downstream)."""
        return ctx.lineage(principal, ws, urn, direction)

    @server.tool()
    def find_join_path(from_urn: str, to_urn: str) -> dict[str, Any]:
        """The chain of key joins that connects two tables, as SQL join conditions."""
        return ctx.join_path(principal, ws, from_urn, to_urn)

    @server.tool()
    def get_impact(urn: str) -> dict[str, Any]:
        """What depends on a table or column: derived views, metrics, join keys, glossary terms, recent queries."""
        return ctx.impact(principal, ws, urn)

    @server.tool()
    def get_concept(concept_id: str) -> dict[str, Any]:
        """A business concept (e.g. 'OrderLine.net_amount'): definition, glossary terms, which columns hold it."""
        return ctx.concept(principal, ws, concept_id)

    @server.tool()
    def get_sql_context(question: str) -> dict[str, Any]:
        """Everything needed to write SQL for a question: the right tables, columns, meanings and joins."""
        return ctx.sql_context(principal, ws, question)

    @server.tool()
    def list_metrics(source: str | None = None) -> list[dict[str, Any]]:
        """Business metrics defined in the domain pack, each resolved to a SQL formula for a source."""
        return ctx.metrics(principal, ws, source)

    @server.tool()
    def get_metric(metric_id: str, source: str | None = None) -> dict[str, Any]:
        """One metric (e.g. 'revenue'): its exact SQL expression, tables, joins and filters for a source."""
        return ctx.metric(principal, ws, metric_id, source)

    @server.tool()
    def check_rules(concept_ids: list[str] | None = None, query: str | None = None) -> list[dict[str, Any]]:
        """Safety rules (limits, interactions, contraindications) that apply to the given concepts or query.
        Call this before recommending anything the pack has rules about."""
        return ctx.rules(principal, ws, concept_ids, query)

    @server.tool()
    def run_sql(source: str, sql: str) -> dict[str, Any]:
        """Run ONE read-only SELECT against a source. Restricted columns and non-SELECT statements are rejected."""
        return ctx.run_sql(principal, ws, source, sql)

    @server.tool()
    def ask_data(question: str) -> dict[str, Any]:
        """Answer a data question end to end (needs an LLM configured on the platform)."""
        return TextToSQLAgent(ctx, p.gateway(ws)).ask(principal, ws, question)

    @server.tool()
    def analyze(question: str, source: str | None = None) -> dict[str, Any]:
        """Analyse a question: a short story, a chart spec, the rows, and how the number was computed.
        Metric questions ('revenue by product category', 'monthly order count in 2024') need no model."""
        from kp.agent.analyst import Analyst

        return Analyst(ctx, p.gateway(ws)).analyze(principal, ws, question, source)

    return server


def main() -> None:
    transport = os.environ.get("KP_MCP_TRANSPORT", "stdio")
    build_server().run(transport=transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
