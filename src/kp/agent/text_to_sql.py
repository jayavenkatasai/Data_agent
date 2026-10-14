"""TextToSQL agent: question -> governed context -> SQL draft (LLM) -> guarded execution -> answer.
One self-correction round if the SQL fails validation or execution."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from kp.governance.rbac import Principal
from kp.llm.gateway import LLMGateway
from kp.service.context import ContextService


class SQLDraft(BaseModel):
    sql: str = ""
    tables_used: list[str] = Field(default_factory=list)
    explanation: str = ""


class TextToSQLAgent:
    def __init__(self, ctx: ContextService, gateway: LLMGateway) -> None:
        self.ctx, self.gateway = ctx, gateway

    def ask(self, p: Principal, ws: str, question: str) -> dict[str, Any]:
        context = self.ctx.sql_context(p, ws, question)
        if not context["source"]:
            return {"status": "no_context", "context": context}
        if not self.gateway.online:
            return {"status": "needs_llm", "message": "Set KP_LLM_MODEL to let the agent write SQL. "
                    "The governed context it would use is included.", "context": context}
        conn = self.ctx.p.connector(ws, context["source"])
        allowed = {t["name"] for t in context["tables"]}
        feedback = ""
        last_error = None
        for attempt in range(2):
            draft = self.gateway.complete("text_to_sql", {
                "question": question + (f"\n\nPrevious attempt failed: {feedback}" if feedback else ""),
                "context": context["text"], "dialect": conn.sql_dialect or "ANSI"},
                SQLDraft, fallback=SQLDraft).value
            if not draft.sql:
                return {"status": "llm_failed", "context": context}
            try:
                result = self.ctx.run_sql(p, ws, context["source"], draft.sql, allowed_tables=allowed)
                return {"status": "ok", "attempts": attempt + 1, "explanation": draft.explanation,
                        **result, "context_tables": sorted(allowed)}
            except Exception as exc:  # noqa: BLE001 - feed the error back once
                last_error = f"{type(exc).__name__}: {exc}"
                feedback = f"SQL: {draft.sql}\nError: {last_error}"
        return {"status": "sql_failed", "error": last_error, "context": context}
