"""The analyst: question -> governed context -> analysis plan -> SQL -> result -> story, chart, explanation.

Fast path (no model needed): the question names a metric from the semantic layer and, optionally, a dimension
("by product category"), a time grain ("monthly"), a year ("in 2024") and a top-N ("top 5"). The plan is built
from the graph alone and runs in milliseconds. Entity questions ("how many customers per segment") count rows
of the best table by a dimension. Everything else needs a model: the TextToSQL agent writes the SQL and the same
narration, chart and explanation machinery runs on its result. With a model, the story is written by it from the
computed summary; without one, a template tells it.

Ambiguity is surfaced, not guessed: when two sources could answer equally well, the answer is a clarifying
question with the options."""

from __future__ import annotations

import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.errors import SqlglotError

from kp.common.text import singular, tokens
from kp.governance.rbac import Principal
from kp.graph import queries as q
from kp.llm.gateway import LLMGateway
from kp.semantic import metrics as sm
from kp.service.context import ContextService

DIM_WORDS = {"by", "per", "each", "across", "for"}
COUNT_WORDS = {"how many", "number of", "count of", "count"}
AGG_WORDS = {"average", "avg", "mean", "median", "sum", "total", "maximum", "minimum", "max", "min", "time",
             "duration", "ratio", "rate", "percentage", "percent", "share"}
TABLE_REF = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z_][A-Za-z0-9_]*")
TOP_RE = re.compile(r"\b(top|best|highest|largest|biggest|most|lowest|smallest|least|worst|bottom)\b", re.I)
N_RE = re.compile(r"\b(?:top|first|best|bottom|lowest|highest)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:top|best|largest)\b",
                  re.I)
YEAR_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")
GRAIN_WORDS = {"month": "month", "monthly": "month", "months": "month", "year": "year", "yearly": "year",
               "annual": "year", "annually": "year", "day": "day", "daily": "day", "days": "day", "week": "week",
               "weekly": "week", "quarter": "quarter", "quarterly": "quarter", "trend": "month",
               "over time": "month"}
STOP_DIM = {"the", "a", "an", "of", "in", "and", "with", "to", "our", "their", "its", "total", "all"}
QUESTION_STOPWORDS_EXT = {"what", "which", "who", "how", "many", "much", "was", "were", "show", "list", "give", "per",
                          "each", "total", "number", "most", "top", "highest", "lowest", "average", "did", "does",
                          "have", "has", "from", "all", "get", "find", "trend", "count", "sum", "day", "month", "year",
                          "place", "placed", "the", "and", "for", "with", "than", "other", "compare", "compared",
                          "versus", "between", "rate", "rates", "product", "products", "those", "these", "that",
                          "this", "are", "there", "any", "more", "less", "higher", "lower", "over", "time", "first",
                          "second", "half", "quarter", "last", "best", "worst", "biggest", "smallest", "share",
                          "change", "changed", "grow", "grew", "growth", "drop", "dropped", "value", "values",
                          "amount", "its", "their", "our", "they", "them", "about", "only", "just", "also",
                          # time grains are handled by the builder, never a filter value
                          "daily", "weekly", "week", "weeks", "months", "monthly", "years", "yearly", "annual",
                          "annually", "quarterly", "quarters", "days", "date", "dates", "period", "periods"}


class Narration(BaseModel):
    narrative: str = ""
    insights: list[str] = Field(default_factory=list)


class Clarification(BaseModel):
    question: str = ""
    options: list[str] = Field(default_factory=list)


class StepFilter(BaseModel):
    concept: str  # Entity.attribute the condition is on
    op: str = "="  # = != < <= > >= in
    value: str | int | float | list[str | int | float]


class PlanStep(BaseModel):
    id: str = ""
    question: str
    purpose: str = ""
    start: str | None = None  # ISO date window the step is restricted to (inclusive start)
    end: str | None = None  # exclusive end
    filters: list[StepFilter] = Field(default_factory=list)  # categorical conditions ("suppliers in China")


class AnalysisPlan(BaseModel):
    needs_clarification: bool = False
    clarification: Clarification | None = None
    approach: str = ""
    steps: list[PlanStep] = Field(default_factory=list)


class Synthesis(BaseModel):
    narrative: str = ""
    insights: list[str] = Field(default_factory=list)
    chart_step: str = ""
    caveats: list[str] = Field(default_factory=list)


MONTHS = (r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(tember)?|oct(ober)?|nov(ember)?|"
          r"dec(ember)?")
# time phrasings the deterministic builder cannot express; "from" only counts when a date-like word follows it
# ("revenue from March to May"), not "products from suppliers"
PERIOD_RE = re.compile(rf"\b(h[12]|q[1-4]|first half|second half|half|quarter|{MONTHS}|between \S+ and|"
                       rf"from(?=\s+(\d|{MONTHS}|last|the start|the beginning))|versus|vs|compared?|last \d+|"
                       r"previous|week)\b", re.I)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# 2024, 2024-03, 2024-03-30, 2024-03-30 12:00
DATE_LIKE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?([ T]\d{2}:\d{2}(:\d{2})?)?")
FOLLOWUP_PURPOSE = {"trend": "How it moved month by month", "breakdown": "Where it comes from"}
COMPLEX_WORDS = {"why", "compare", "comparison", "versus", "vs", "difference", "differ", "change", "changed", "drop",
                 "dropped", "fell", "decline", "declined", "grow", "growth", "increase", "increased", "drive", "driver",
                 "drivers", "cause", "caused", "explain", "breakdown", "contribute", "contributed", "impact",
                 "correlate", "relationship", "between", "because", "behind", "than", "higher", "lower", "better",
                 "worse", "whether", "outperform", "outperforms"}

Emit = Callable[[dict[str, Any]], None]


# -- small helpers --------------------------------------------------------------------------------

def fmt_num(v: Any, unit: str = "") -> str:
    if v is None:
        return "n/a"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if unit == "ratio":
        return f"{x:.1%}"
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:,.2f}M"
    if abs(x) >= 10_000:
        return f"{x / 1_000:,.1f}K"
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.2f}"


def _plural(word: str) -> str:
    if word.endswith("y") and not word.endswith(("ay", "ey", "oy")):
        return word[:-1] + "ies"
    return word if word.endswith("s") else word + "s"


def date_bucket(column: str, grain: str, dialect: str | None) -> str:
    """A dialect-aware expression that truncates a date column to a grain."""
    d = (dialect or "").lower()
    if d in {"postgres", "postgresql", "snowflake", "bigquery", "redshift"}:
        return f"DATE_TRUNC('{grain}', {column})"
    if d in {"mysql"}:
        fmt = {"month": "%Y-%m", "year": "%Y", "day": "%Y-%m-%d", "week": "%x-W%v", "quarter": "%Y-%m"}[grain]
        return f"DATE_FORMAT({column}, '{fmt}')"
    # sqlite / duckdb / generic: ISO strings sort correctly
    length = {"year": 4, "month": 7, "day": 10, "week": 10, "quarter": 7}[grain]
    return f"SUBSTR({column}, 1, {length})"


# -- planning ---------------------------------------------------------------------------------------

def _dimension_phrase(question: str) -> list[str]:
    """Words after 'by', 'per', 'each', ... : the dimension the user wants."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9_]*", question.lower())
    out: list[str] = []
    for i, w in enumerate(words):
        if w in DIM_WORDS and i + 1 < len(words):
            phrase = []
            for nxt in words[i + 1:i + 4]:
                if nxt in STOP_DIM or nxt in DIM_WORDS or nxt in GRAIN_WORDS:
                    if nxt in GRAIN_WORDS:
                        phrase.append(nxt)
                    break
                phrase.append(nxt)
            out.extend(phrase)
    return out


ADVERB_GRAINS = {"monthly", "yearly", "annual", "annually", "daily", "weekly", "quarterly", "trend"}


def _grain(question: str) -> str | None:
    """A time bucket is meant when the question says 'monthly', 'trend', 'over time' or 'by/per month';
    a bare 'days' (as in 'delivery time in days') is a unit, not a grain."""
    ql = question.lower()
    if "over time" in ql:
        return "month"
    words = re.findall(r"[a-z]+", ql)
    for i, w in enumerate(words):
        if w in ADVERB_GRAINS:
            return GRAIN_WORDS[w]
        if w in GRAIN_WORDS and i > 0 and words[i - 1] in DIM_WORDS:
            return GRAIN_WORDS[w]
    return None


def _top_phrase(question: str) -> list[str]:
    """Words right after 'top N' / 'best N' ('top 5 products by revenue' -> ['products'])."""
    m = re.search(r"\b(?:top|best|bottom|lowest|highest|largest|biggest)\s+(?:\d{1,3}\s+)?([a-z]+(?:\s+[a-z]+)?)",
                  question.lower())
    if not m:
        return []
    return [w for w in m.group(1).split() if w not in STOP_DIM and w not in DIM_WORDS]


def _top(question: str) -> tuple[int | None, str]:
    m = N_RE.search(question)
    n = int(m.group(1) or m.group(2)) if m else None
    t = TOP_RE.search(question)
    direction = "DESC"
    if t and t.group(1).lower() in {"lowest", "smallest", "least", "worst", "bottom"}:
        direction = "ASC"
    if n is None and t:
        n = 10
    return n, direction


class Analyst:
    def __init__(self, ctx: ContextService, gateway: LLMGateway) -> None:
        self.ctx, self.gateway = ctx, gateway
        self.g = ctx.p.graph

    # -- public ------------------------------------------------------------------------------------
    @property
    def model_ready(self) -> bool:
        return self.gateway.online and not self.gateway.disabled_reason

    def analyze(self, p: Principal, ws: str, question: str, source: str | None = None,
                max_rows: int = 200, trace: Emit | None = None, mode: str = "auto") -> dict[str, Any]:
        """Answer a question. ``trace`` receives every retrieval and planning event as it happens; the final
        answer also carries ``trace`` (nodes and edges touched) for clients that did not stream.

        ``mode``: "fast" never plans multi-step; "deep" always asks the model to plan; "auto" plans when the
        question reads like an analysis (why, compare, drivers, ...) and a model is available."""
        events: list[dict[str, Any]] = []

        def emit(e: dict[str, Any]) -> None:
            events.append(e)
            if trace:
                trace(e)

        t0 = time.perf_counter()
        context = self.ctx.sql_context(p, ws, question, source=source, trace=emit)
        if not context["source"]:
            return self._finish({"status": "no_context", "question": question, "message":
                                 "I could not find any table related to that question. Try naming a table, column "
                                 "or metric."}, events, t0)
        if source is None and self._ambiguous(context["sources"]):
            settled = self._settle_by_metric(ws, question, context["sources"])
            if settled:
                emit({"type": "status", "text": f"Both sources match; only {settled} can compute the metric"})
                context = self.ctx.sql_context(p, ws, question, source=settled, trace=emit)
            else:
                opts = context["sources"][:3]
                return self._finish({"status": "clarify", "question": question,
                                     "message": "That could be answered from more than one source. Which one do "
                                                "you mean?",
                                     "options": [{"source": o["source"], "table": o["table"],
                                                  "label": f"{o['source']} (for example {o['table']})"}
                                                 for o in opts]}, events, t0)
        src = context["source"]
        deep = self.model_ready and (mode == "deep" or (mode == "auto" and self._looks_complex(question)))
        if not deep and self.model_ready and mode != "fast":
            # nothing the deterministic planner recognises (no metric, dimension or count): let the model plan,
            # which may also mean asking what the user meant instead of guessing at SQL
            dialect = self.ctx.p.connector(ws, src).sql_dialect
            deep = self._plan(ws, question, context, src, dialect) is None
        if deep:
            answer = self._deep(p, ws, question, context, src, emit, max_rows)
            if answer is not None:
                return self._finish(answer, events, t0)
        answer = self._single(p, ws, question, context, src, emit, max_rows)
        return self._finish(answer, events, t0)

    def stream(self, p: Principal, ws: str, question: str, source: str | None = None,
               mode: str = "auto") -> Iterator[dict[str, Any]]:
        """``analyze`` as a live event stream: retrieval and planning events as they happen, then the answer."""
        box: queue.Queue = queue.Queue()

        def run() -> None:
            try:
                answer = self.analyze(p, ws, question, source, trace=box.put, mode=mode)
                box.put({"type": "answer", **answer})
            except Exception as exc:  # noqa: BLE001 - surface to the client instead of a broken stream
                box.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                box.put(None)

        threading.Thread(target=run, daemon=True).start()
        while True:
            ev = box.get()
            if ev is None:
                return
            yield ev

    # -- one question, one query ------------------------------------------------------------------
    def _single(self, p: Principal, ws: str, question: str, context: dict[str, Any], src: str, emit: Emit,
                max_rows: int, narrate: bool = True, step_id: str = "s1",
                period: tuple[str, str] | None = None, filters: list[StepFilter] | None = None) -> dict[str, Any]:
        conn = self.ctx.p.connector(ws, src)
        plan = self._plan(ws, question, context, src, conn.sql_dialect, period=period, filters=filters)
        why_model = None
        if plan is not None and self.model_ready:
            # The deterministic builder knows metrics, dimensions, time windows and the planner's filters. Anything
            # else the question says (a time phrasing it cannot express, an entity or a value it never used) must
            # not be dropped silently: the model writes the SQL instead, with the metric formulas in its context.
            if period is None and PERIOD_RE.search(question):
                why_model = "time window needs model-written SQL"
            elif self._time_dropped(question, plan, period):
                why_model = "no date column was found for the time breakdown: asking the model for SQL"
            else:
                left = self._unexplained(ws, question, plan, context, src)
                if left:
                    why_model = f"the plan does not account for {', '.join(left[:4])}: asking the model for SQL"
        elif plan is not None and self._time_dropped(question, plan, period):
            emit({"type": "status", "text": "No date column was found on the tables used, so the answer is a total "
                                            "rather than the time breakdown asked for"})
        if why_model:
            emit({"type": "status", "text": why_model[:1].upper() + why_model[1:]})
            plan = None
        if plan is None:
            if not self.model_ready:
                emit({"type": "status", "text": "No metric or dimension recognised and no model available: "
                                                "showing the most relevant table"})
                return self._preview(p, ws, question, context)
            emit({"type": "plan", "kind": "freeform", "step": step_id,
                  "text": "Asking the model to write SQL from the context"})
            from kp.agent.text_to_sql import TextToSQLAgent
            asked = question
            if period:
                asked += f" (only rows dated from {period[0]} up to but excluding {period[1]})"
            for f in filters or []:
                asked += f" (where {f.concept} {f.op} {f.value})"
            res = TextToSQLAgent(self.ctx, self.gateway).ask(p, ws, asked)
            if res.get("status") != "ok":
                res.setdefault("question", question)
                emit({"type": "step", "id": step_id, "status": "failed", "question": question,
                      "error": res.get("error") or res.get("status")})
                return res
            plan = {"kind": "freeform", "sql": res["sql"], "metric": None, "dimension": None, "grain": None,
                    "explanation": res.get("explanation", ""), "unit": "", "label": "result", "additive": True}
            result = {k: res[k] for k in ("sql", "columns", "rows", "row_count", "elapsed_ms", "masked") if k in res}
            emit({"type": "step", "id": step_id, "status": "done", "question": question, "sql": result["sql"],
                  "rows": result.get("row_count", 0), "ms": result.get("elapsed_ms")})
        else:
            emit({"type": "plan", "kind": plan["kind"], "step": step_id, "text": self._plan_text(plan),
                  "sql": plan["sql"]})
            allowed = {t["name"] for t in context["tables"]} | set(plan.get("tables", []))
            try:
                result = self.ctx.run_sql(p, ws, src, plan["sql"], allowed_tables=allowed, max_rows=max_rows)
            except Exception as exc:  # noqa: BLE001 - the plan was wrong for this source: say so, keep the context
                emit({"type": "step", "id": step_id, "status": "failed", "question": question, "sql": plan["sql"],
                      "error": str(exc)})
                return {"status": "sql_failed", "question": question, "error": f"{type(exc).__name__}: {exc}",
                        "sql": plan["sql"], "context": context}
            emit({"type": "step", "id": step_id, "status": "done", "question": question, "sql": result["sql"],
                  "rows": result["row_count"], "ms": result["elapsed_ms"]})
            result["truncated"] = result["row_count"] >= max_rows
            result["partial_last"] = self._partial_last(p, ws, src, plan, result["rows"], context)
            # a bare number or a list without its trend leaves the story guessing: run the obvious next queries
            # (trend, breakdown) now instead of telling the reader what the data "cannot show"
            if narrate and result["rows"]:
                followups = self._followups(p, ws, context, src, plan, emit)
                return self._compose(p, ws, question, context, plan, result, src, narrate=narrate,
                                     followups=followups)
        return self._compose(p, ws, question, context, plan, result, src, narrate=narrate)

    @staticmethod
    def _plan_text(plan: dict[str, Any]) -> str:
        bits = [plan.get("label") or "value"]
        if plan.get("dimension"):
            bits.append(f"by {plan['dimension']['label']}")
        if plan.get("grain"):
            bits.append(f"per {plan['grain']}")
        if plan.get("years"):
            bits.append(f"in {plan['years'][0]}")
        if plan.get("top"):
            bits.append(f"top {plan['top']}")
        return " ".join(bits)

    # -- several questions, synthesised -----------------------------------------------------------
    @staticmethod
    def _looks_complex(question: str) -> bool:
        words = set(re.findall(r"[a-z]+", question.lower()))
        return bool(words & COMPLEX_WORDS)

    def _deep(self, p: Principal, ws: str, question: str, context: dict[str, Any], src: str, emit: Emit,
              max_rows: int) -> dict[str, Any] | None:
        """Model-planned analysis: sub-questions answered one by one, then a synthesised story. Returns None to
        fall back to the single-step path when the model cannot plan."""
        metric_lines = "\n".join(f"- {m.get('name')}: {m.get('description')} (dimensions: "
                                 f"{', '.join(m.get('dimensions') or []) or 'none'})"
                                 for m in sm.metric_vertices(self.g, ws))
        emit({"type": "status", "text": "Asking the model how to approach this"})
        plan = self.gateway.complete("plan_analysis", {
            "question": question, "metrics": metric_lines or "(none)", "context": context["text"]},
            AnalysisPlan, fallback=lambda: AnalysisPlan(steps=[])).value
        if plan.needs_clarification and plan.clarification and plan.clarification.question:
            return {"status": "clarify", "question": question, "message": plan.clarification.question,
                    "options": [{"label": o, "question": f"{question} ({o})"} for o in plan.clarification.options[:4]]}
        steps = plan.steps[:5]
        if not steps:
            return None
        for i, st in enumerate(steps, start=1):
            st.id = st.id or f"s{i}"
        emit({"type": "plan", "kind": "multi", "text": plan.approach,
              "steps": [{"id": s.id, "question": s.question, "purpose": s.purpose, "start": s.start, "end": s.end,
                         "filters": [f.model_dump() for f in s.filters]} for s in steps]})
        results: list[dict[str, Any]] = []
        for st in steps:
            emit({"type": "step", "id": st.id, "status": "running", "question": st.question, "purpose": st.purpose})
            sub_ctx = self.ctx.sql_context(p, ws, st.question, source=src, trace=emit)
            if not sub_ctx["source"]:
                emit({"type": "step", "id": st.id, "status": "failed", "question": st.question,
                      "error": "no context"})
                continue
            window = ((st.start, st.end) if st.start and st.end and ISO_DATE_RE.match(st.start)
                      and ISO_DATE_RE.match(st.end) else None)
            sub = self._single(p, ws, st.question, sub_ctx, src, emit, min(max_rows, 60), narrate=False,
                               step_id=st.id, period=window, filters=st.filters)
            if sub.get("status") in {"ok", "preview"}:
                results.append({"step": st, "answer": sub})
        if not results:
            return None
        if all(len(r["answer"]["columns"]) == 1 and len(r["answer"]["rows"]) == 1 for r in results):
            # every step came back as one number: add the trend and the breakdown of the first one, so the story
            # can explain the number instead of listing what it cannot say
            first = results[0]["answer"]
            fplan = {**(first.get("plan") or {}), "metric": first.get("metric")}
            if fplan.get("sql") and fplan.get("kind") in {"metric", "count"}:
                self._filters, self._period = [], (tuple(fplan["period"]) if fplan.get("period") else None)
                for f in self._followups(p, ws, context, src, fplan, emit):
                    results.append({"step": PlanStep(id=f["id"], question=f["question"], purpose=f["purpose"]),
                                    "answer": f})
        emit({"type": "status", "text": "Writing the story from the results"})
        step_text = "\n\n".join(self._result_text(r["step"].id, r["step"].question, r["answer"]) for r in results)
        fallback_story = " ".join(r["answer"]["narrative"] for r in results)
        synth = self.gateway.complete("synthesize_analysis", {
            "question": question, "approach": plan.approach, "steps": step_text},
            Synthesis, fallback=lambda: Synthesis(narrative=fallback_story)).value
        chosen = next((r for r in results if r["step"].id == synth.chart_step), results[0])
        base = chosen["answer"]
        tables: list[str] = []
        for r in results:
            for t in r["answer"]["explanation"].get("tables", []):
                if t not in tables:
                    tables.append(t)
        explanation = dict(base["explanation"])
        explanation["tables"] = tables
        explanation["steps"] = [f"{r['step'].id}: {r['step'].question}" + (f" ({r['step'].purpose})"
                                if r["step"].purpose else "") for r in results] + base["explanation"].get("steps", [])
        return {"status": "ok", "question": question, "source": src, "kind": "multi", "approach": plan.approach,
                "narrative": synth.narrative.strip() or fallback_story, "insights": synth.insights[:5],
                "caveats": synth.caveats[:4], "chart": base["chart"], "sql": base["sql"], "columns": base["columns"],
                "rows": base["rows"], "row_count": base["row_count"], "masked": base.get("masked", []),
                "summary": base.get("summary"), "explanation": explanation, "suggestions": base.get("suggestions", []),
                "plan": base.get("plan"), "metric": base.get("metric"),
                "steps": [{"id": r["step"].id, "question": r["step"].question, "purpose": r["step"].purpose,
                           "start": r["step"].start, "end": r["step"].end,
                           "filters": [f.model_dump() for f in r["step"].filters],
                           "sql": r["answer"]["sql"], "columns": r["answer"]["columns"],
                           "rows": r["answer"]["rows"][:60], "row_count": r["answer"]["row_count"],
                           "chart": r["answer"]["chart"], "narrative": r["answer"]["narrative"]} for r in results]}

    @staticmethod
    def _result_text(step_id: str, question: str, answer: dict[str, Any], limit: int = 15) -> str:
        """One query result as evidence for a model: what was asked, the rows, and plain facts about completeness
        (LIMIT only caps how many rows are listed; each aggregate value covers all matching data)."""
        rows, n = answer.get("rows") or [], answer.get("row_count", len(answer.get("rows") or []))
        cut = (answer.get("summary") or {}).get("truncated")
        lines = [f"[{step_id}] {question}", f"columns: {', '.join(answer.get('columns') or [])}"]
        lines += [" | ".join(str(c) for c in row) for row in rows[:limit]]
        if n > limit:
            lines.append(f"... {n - limit} more rows not shown here")
        lines.append(f"facts: {n} row{'s' if n != 1 else ''}; "
                     + ("the list was cut at the row limit, so it is the first part only" if cut
                        else "complete result; every value is computed over all matching data"))
        pl = (answer.get("summary") or {}).get("partial_last")
        if pl:
            lines.append(f"the last period {pl['period']} only has data up to {pl['through']}: it is incomplete, so "
                         "its lower value is not a decline; compare complete periods")
        if answer.get("summary"):
            lines.append(f"summary: {answer['summary']}")
        return "\n".join(lines)

    # -- finishing ----------------------------------------------------------------------------------
    def _finish(self, answer: dict[str, Any], events: list[dict[str, Any]], t0: float) -> dict[str, Any]:
        answer["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        answer["trace"] = self._trace_summary(events, answer)
        return answer

    def _trace_summary(self, events: list[dict[str, Any]], answer: dict[str, Any]) -> dict[str, Any]:
        """Everything the answer touched, as graph nodes and edges, in the order it was touched."""
        nodes: list[str] = []
        edges: list[dict[str, str]] = []
        roles: dict[str, str] = {}

        def add(urn: str | None, role: str) -> None:
            if urn and urn not in roles:
                nodes.append(urn)
                roles[urn] = role
            elif urn and role in {"used", "selected", "metric"}:
                roles[urn] = role

        def link(src: str | None, label: str, dst: str | None) -> None:
            if src and dst:
                e = {"src": src, "label": label, "dst": dst}
                if e not in edges:
                    edges.append(e)

        for ev in events:
            if ev.get("type") == "retrieve":
                for h in ev.get("hits", []):
                    add(h.get("urn"), "concept" if ev.get("stage") == "concepts" else ev.get("stage", "hit"))
                    if h.get("asset"):
                        add(h["asset"], "tables")
                        link(h["asset"], "HAS_FIELD", h["urn"])
                    for holder in h.get("holders", []) or []:
                        add(holder, "holder")
                        link(holder, "MAPPED_TO", h["urn"])
            elif ev.get("type") == "select":
                for t in ev.get("tables", []):
                    add(t["urn"], "selected")
                for st in ev.get("joins", []):
                    add(st.get("left"), "join")
                    add(st.get("right"), "join")
                    link(st.get("left"), "REFERENCES", st.get("right"))
                    la, lb = q.asset_of(self.g, st["left"]), q.asset_of(self.g, st["right"])
                    link(la, "HAS_FIELD", st.get("left"))
                    link(lb, "HAS_FIELD", st.get("right"))
                for b in ev.get("bridges", []):
                    add(b, "bridge")
            elif ev.get("type") == "metric" and ev.get("resolved"):
                add(ev.get("urn"), "metric")
                for cid, col in (ev.get("columns") or {}).items():
                    add(col, "used")
                    concept = sm.concept_by_id(self.g, ev.get("urn", "").split(":")[2], cid)
                    if concept is not None:
                        add(concept.urn, "concept")
                        link(ev.get("urn"), "RELATED_TO", concept.urn)
                        link(col, "MAPPED_TO", concept.urn)
                    a = q.asset_of(self.g, col)
                    add(a, "selected")
                    link(a, "HAS_FIELD", col)
        for c in (answer.get("explanation") or {}).get("columns", []):
            add(c.get("urn"), "used")
            for d in c.get("derived_from", []):
                add(d.get("urn"), "lineage")
                link(c.get("urn"), "DERIVED_FROM", d.get("urn"))
        return {"nodes": [{"urn": u, "role": roles[u]} for u in nodes], "edges": edges}

    # -- ambiguity ---------------------------------------------------------------------------------
    @staticmethod
    def _ambiguous(sources: list[dict[str, Any]], margin: float = 0.85) -> bool:
        return len(sources) >= 2 and sources[1]["score"] >= margin * sources[0]["score"]

    def _settle_by_metric(self, ws: str, question: str, sources: list[dict[str, Any]]) -> str | None:
        """If the question names a metric that only one of the candidate sources can compute, that source wins."""
        abbr = self.ctx.p.abbreviations(ws)
        matched = sm.match_metrics(sm.metric_vertices(self.g, ws), question, abbr)
        if not matched:
            return None
        pending = sm.pending_proposals(self.ctx.p.ops, ws, self.g)
        able = [s["source"] for s in sources
                if sm.resolve_metric(self.g, ws, matched[0], s["source"], pending=pending).expression]
        return able[0] if len(able) == 1 else None

    # -- plan ----------------------------------------------------------------------------------------
    @staticmethod
    def _time_dropped(question: str, plan: dict[str, Any], period: tuple[str, str] | None) -> bool:
        """True when the question (or the planner's window) asks for a time breakdown or window the builder could
        not express because the tables it chose have no date column."""
        wants_time = bool(period or _grain(question) or YEAR_RE.findall(question))
        return wants_time and not plan.get("date_column")

    # -- what a deterministic plan leaves unexplained -----------------------------------------------
    def _unexplained(self, ws: str, question: str, plan: dict[str, Any], context: dict[str, Any],
                     source: str) -> list[str]:
        """Words of the question that point at something the plan never used: another entity or table, or a
        value a column holds ("China", "WEB", "enterprise"). Those are filters or joins the builder cannot see."""
        abbr = self.ctx.p.abbreviations(ws)
        words = [w for w in tokens(question, abbr) if len(w) > 2 and w not in QUESTION_STOPWORDS_EXT]
        covered: set[str] = set()
        metric = plan.get("metric") or {}
        for name in [metric.get("name", ""), *(metric.get("synonyms") or []), plan.get("label", "")]:
            covered |= set(tokens(name, abbr))
        if plan.get("dimension"):
            c = sm.concept_by_id(self.g, ws, plan["dimension"]["concept"])
            covered |= set(tokens(plan["dimension"]["label"], abbr))
            if c is not None:
                covered |= set(tokens(c.get("name", ""), abbr)) | set(tokens(c.get("entity", ""), abbr))
                for s in c.get("synonyms") or []:
                    covered |= set(tokens(s, abbr))
        for t in plan.get("tables") or []:
            covered |= set(tokens(t, abbr))
            a = next((v for v in self.g.vertices("Asset", ws) if v.get("qualified_name") == t), None)
            if a is not None:
                m = q.accepted_mapping(self.g, a.urn)
                if m:
                    covered |= set(tokens(m[0].get("name", ""), abbr))
                    for s in m[0].get("synonyms") or []:
                        covered |= set(tokens(s, abbr))
        for f in plan.get("filters_applied") or []:
            covered |= set(tokens(f, abbr))
        td = plan.get("time_dimension")
        if td:  # "by order date" was answered as a trend over that date
            covered |= set(tokens(td["label"], abbr))
            c = sm.concept_by_id(self.g, ws, td["concept"])
            if c is not None:
                covered |= set(tokens(c.get("name", ""), abbr)) | set(tokens(c.get("entity", ""), abbr))
        leftovers = [w for w in words if w not in covered]
        if not leftovers:
            return []
        # does a leftover name an entity, a table/column, or a value a column holds? then it matters
        entity_words: set[str] = set()
        for c in self.g.vertices("Concept", ws):
            if c.get("concept_kind") == "entity":
                entity_words |= set(tokens(c.get("name", ""), abbr))
                for s in c.get("synonyms") or []:
                    entity_words |= set(tokens(s, abbr))
        table_words: set[str] = set()
        value_words: set[str] = set()
        for a in self.g.vertices("Asset", ws):
            if a.get("source") != source:
                continue
            table_words |= set(tokens(a.get("name", ""), abbr))
            for fld in q.fields_of(self.g, a.urn):
                prof = fld.get("profile") or {}
                if prof.get("sensitivity") != "pii":
                    value_words |= {singular(str(v).lower()) for v in prof.get("top_values", [])}
        return [w for w in leftovers if w in entity_words or w in table_words or w in value_words]

    def _match_value(self, ws: str, source: str, column: str, value: Any) -> Any | None:
        """The stored form of a filter value: exact, case-insensitive, or by prefix among the column's values."""
        if isinstance(value, (int, float)):
            return value
        table, col = column.split(".", 1)
        try:
            values = self.ctx.p.connector(ws, source).column_values(table, col, limit=5000)
        except Exception:  # noqa: BLE001 - a source that cannot list values: trust the planner
            return value
        if not values:
            return value
        sval = str(value)
        if sval in {str(v) for v in values}:
            return next(v for v in values if str(v) == sval)
        lowered = {str(v).lower(): v for v in values}
        if sval.lower() in lowered:
            return lowered[sval.lower()]
        starts = [v for k, v in lowered.items() if k.startswith(sval.lower()) or sval.lower().startswith(k)]
        return starts[0] if len(starts) == 1 else None

    def _plan(self, ws: str, question: str, context: dict[str, Any], source: str,
              dialect: str | None, period: tuple[str, str] | None = None,
              filters: list[StepFilter] | None = None) -> dict[str, Any] | None:
        abbr = self.ctx.p.abbreviations(ws)
        metrics = [m for m in context.get("metrics", []) if m.get("expression")]
        grain = _grain(question)
        phrase = _dimension_phrase(question)
        n, direction = _top(question)
        years = [] if period else YEAR_RE.findall(question)
        pending = sm.pending_proposals(self.ctx.p.ops, ws, self.g)
        self._period = period
        self._filters = filters or []
        self._ws, self._source, self._pending = ws, source, pending

        if metrics and len(metrics) > 1 and (n or TOP_RE.search(question)):
            # "top 5 order dates by refunds": what follows "by" is the measure, what precedes it is ranked
            by = re.search(r"\bby\s+(.+)$", question.lower())
            if by:
                bw = set(tokens(by.group(1), abbr))
                best = max(metrics, key=lambda mm: len(bw & set(tokens(mm["name"], abbr))))
                if bw & set(tokens(best["name"], abbr)):
                    metrics = [best] + [mm for mm in metrics if mm is not best]
        if metrics:
            m = metrics[0]
            tables, joins = list(m["tables"]), list(m["joins"])
            metric_words = set(tokens(m["name"], abbr))
            if phrase and set(tokens(" ".join(phrase), abbr)) <= metric_words:
                phrase = _top_phrase(question)  # "top 5 products by revenue": the dimension sits before "by"
            grain_entity = (m.get("metric_id") and next((v.get("entity") for v in sm.metric_vertices(self.g, ws)
                                                         if v.get("concept_id") == m["metric_id"]), None))
            dim = self._pick_dimension(ws, source, phrase, tables, pending, abbr, preferred=m.get("dimensions"),
                                       grain=grain_entity)
            date_col = self._date_column(ws, source, tables, m, pending)
            time_dim = None
            if dim and n and self._is_temporal(ws, source, dim["column"]):
                dim = {**dim, "expr": date_bucket(dim["column"], "day", dialect)}  # top dates, not top timestamps
            elif dim and self._is_temporal(ws, source, dim["column"]):
                # "by order date": a date is a time axis, not a list of thousands of days cut at the row limit
                time_dim, date_col, grain = dim, dim["column"], grain or "month"
                tables = tables + [t for t in dim["extra"] if t not in tables]
                joins = joins + [j for j in dim["joins"] if j not in joins]
                dim = None
            expression, first = m["expression"], m.get("from_table") or tables[0]
            globalised, self._den = False, None
            if dim:
                rewritten = self._ratio_by_dimension(m, dim, tables, joins, first)
                expression, tables, joins, first, globalised, self._den = rewritten
                tables, joins = tables + [t for t in dim["extra"] if t not in tables], joins + dim["joins"]
            built = self._build(question, m["name"], expression, m["filters"], tables, joins, dim, date_col,
                                grain, years, n, direction, dialect, unit=m.get("unit", ""), metric=m, first=first,
                                additive=self._additive(m["expression"]) or globalised)
            if built is not None and time_dim:
                built["time_dimension"] = {"concept": time_dim["concept"], "label": time_dim["label"]}
            return built

        top = context["tables"][0]
        table = top["name"]
        ql = question.lower()
        counting = any(w in ql for w in COUNT_WORDS)
        dim = self._pick_dimension(ws, source, phrase or _top_phrase(question), [table], pending, abbr,
                                   preferred=None)
        wants_aggregate = bool(set(re.findall(r"[a-z]+", ql)) & AGG_WORDS) and not counting
        if wants_aggregate or not (counting or dim or grain):
            return None  # "average delivery time by carrier" with no such metric: counting rows would be wrong
        entity = self._entity_name(ws, top["urn"])
        label = f"Number of {_plural(entity.lower())}" if entity else "Row count"
        date_col = self._date_column(ws, source, [table], None, pending)
        tables, joins = [table], []
        time_dim = None
        if dim and n and self._is_temporal(ws, source, dim["column"]):
            dim = {**dim, "expr": date_bucket(dim["column"], "day", dialect)}
        elif dim and self._is_temporal(ws, source, dim["column"]):
            time_dim, date_col, grain = dim, dim["column"], grain or "month"
        if dim:
            tables, joins = tables + [t for t in dim["extra"] if t not in tables], dim["joins"]
        if time_dim:
            dim = None
        self._den = None
        built = self._build(question, label, "COUNT(*)", [], tables, joins, dim, date_col, grain, years, n,
                            direction, dialect, unit="count", metric=None)
        if built is not None and time_dim:
            built["time_dimension"] = {"concept": time_dim["concept"], "label": time_dim["label"]}
        return built

    def _is_temporal(self, ws: str, source: str, column: str) -> bool:
        """Whether a table.column holds dates or timestamps (profiled pattern or declared type)."""
        table, _, name = column.rpartition(".")
        a = next((v for v in self.g.vertices("Asset", ws)
                  if v.get("source") == source and v.get("qualified_name") == table), None)
        if a is None:
            return False
        f = next((x for x in q.fields_of(self.g, a.urn) if x.get("name") == name), None)
        if f is None:
            return False
        dt = str(f.get("data_type", "")).lower()
        return (f.get("profile") or {}).get("pattern") == "date" or "date" in dt or "time" in dt

    # -- an incomplete latest period must not read as a collapse ----------------------------------------
    def _partial_last(self, p: Principal, ws: str, source: str, plan: dict[str, Any], rows: list[list[Any]],
                      context: dict[str, Any]) -> dict[str, Any] | None:
        """For a monthly or yearly series, whether its last period is still running (the newest record falls
        before the period's end). Returns {"period", "through"} or None."""
        grain, col = plan.get("grain"), plan.get("date_column")
        if grain not in {"month", "year"} or plan.get("dimension") or not col or len(rows) < 2:
            return None
        table = col.rpartition(".")[0]
        try:
            res = self.ctx.run_sql(p, ws, source, f"SELECT MAX({col}) AS latest FROM {table}",
                                   allowed_tables={table} | {t["name"] for t in context["tables"]}, max_rows=1)
        except Exception:  # noqa: BLE001 - without the newest date the series is shown as it is
            return None
        latest = str((res.get("rows") or [[None]])[0][0] or "")
        last = str(rows[-1][0])
        if not ISO_DATE_RE.match(latest[:10]) or not latest.startswith(last[:7] if grain == "month" else last[:4]):
            return None
        day, month = int(latest[8:10]), int(latest[5:7])
        if (grain == "month" and day >= 28) or (grain == "year" and month == 12 and day >= 28):
            return None
        return {"period": last, "through": latest[:10]}

    @staticmethod
    def _apply_partial(summary: dict[str, Any], rows: list[list[Any]], partial: dict[str, Any]) -> None:
        """Compare the last two complete periods instead of a running one against a full one."""
        summary["partial_last"] = partial
        if len(rows) >= 3 and isinstance(rows[-2][-1], (int, float)) and isinstance(rows[-3][-1], (int, float)):
            last, prev = rows[-2], rows[-3]
            summary["latest"] = {"label": last[0], "value": last[-1]}
            summary["previous"] = {"label": prev[0], "value": prev[-1]}
            summary["change"] = round((last[-1] - prev[-1]) / abs(prev[-1]), 4) if prev[-1] else None
            if summary["change"] is None:
                summary.pop("change")
        else:
            for k in ("latest", "previous", "change"):
                summary.pop(k, None)

    @staticmethod
    def _mark_chart(chart: dict[str, Any], partial: dict[str, Any] | None) -> dict[str, Any]:
        if partial and chart.get("type") == "line" and chart.get("x"):
            chart = {**chart, "x": [*chart["x"][:-1], f"{chart['x'][-1]} (so far)"], "partial_last": True}
        return chart

    # -- follow-up queries: the context a single result needs --------------------------------------------
    def _followup_plan(self, ws: str, source: str, dialect: str | None, plan: dict[str, Any], kind: str,
                       pending: dict[str, list[str]]) -> dict[str, Any] | None:
        """The same metric (or row count) over time, or split by its most useful dimension."""
        m = plan.get("metric")
        years = plan.get("years") or []
        self._den = None
        if m:
            tables, joins = list(m["tables"]), list(m["joins"])
            expression, first = m["expression"], m.get("from_table") or tables[0]
            unit, additive, label, filters = m.get("unit", ""), self._additive(m["expression"]), m["name"], m["filters"]
        else:
            if not plan.get("tables"):
                return None
            tables, joins, expression = [plan["tables"][0]], [], "COUNT(*)"
            first, unit, additive, label, filters = tables[0], "count", True, plan.get("label") or "Row count", []
        if kind == "trend":
            date_col = plan.get("date_column") or self._date_column(ws, source, tables, m, pending)
            if not date_col or date_col.rpartition(".")[0] not in tables:
                return None
            return self._build(f"{label} by month", label, expression, filters, tables, joins, None, date_col,
                               "month", years, None, "DESC", dialect, unit=unit, metric=m, first=first,
                               additive=additive)
        if not m:
            return None
        for d in m.get("dimensions") or []:
            cid = d["concept"] if isinstance(d, dict) else d
            r = sm.resolve_dimension(self.g, ws, cid, source, tables, pending)
            if not r or self._is_temporal(ws, source, r[0]):
                continue
            column, extra, djoins = r
            c = sm.concept_by_id(self.g, ws, cid)
            dl = re.sub(r"\s+(name|code)$", "", (c.get("name") if c else cid).lower())
            dim = {"concept": cid, "column": column, "extra": extra, "joins": djoins,
                   "alias": re.sub(r"[^a-z0-9]+", "_", dl).strip("_") or "dimension", "label": dl}
            e2, t2, j2, f2, glob, self._den = self._ratio_by_dimension(m, dim, tables, joins, first)
            t2, j2 = t2 + [t for t in extra if t not in t2], j2 + djoins
            date_col = plan.get("date_column") if (years or plan.get("period")) else None
            return self._build(f"{label} by {dl}", label, e2, filters, t2, j2, dim, date_col, None, years, 10,
                               "DESC", dialect, unit=unit, metric=m, first=f2, additive=additive or glob)
        return None

    def _followups(self, p: Principal, ws: str, context: dict[str, Any], source: str, plan: dict[str, Any],
                   emit: Emit) -> list[dict[str, Any]]:
        """Run the obvious next queries for a deterministic answer: its trend when it has no time axis, its
        breakdown when it has no dimension. Cheap (no model), and each comes back with its own chart."""
        if plan.get("kind") not in {"metric", "count"} or plan.get("filters_applied") or plan.get("top"):
            return []
        wanted = ([] if plan.get("grain") else ["trend"]) + ([] if plan.get("dimension") else ["breakdown"])
        if not wanted:
            return []
        dialect = self.ctx.p.connector(ws, source).sql_dialect
        pending = sm.pending_proposals(self.ctx.p.ops, ws, self.g)
        out: list[dict[str, Any]] = []
        for kind in wanted:
            fp = self._followup_plan(ws, source, dialect, plan, kind, pending)
            if not fp:
                continue
            question = f"{fp['label']} by month" if kind == "trend" else f"{fp['label']} by {fp['dimension_label']}"
            emit({"type": "plan", "kind": "metric", "step": kind, "text": f"Also: {question}", "sql": fp["sql"]})
            allowed = {t["name"] for t in context["tables"]} | set(fp.get("tables", []))
            try:
                res = self.ctx.run_sql(p, ws, source, fp["sql"], allowed_tables=allowed, max_rows=60)
            except Exception as exc:  # noqa: BLE001 - a follow-up is a bonus: skip it, keep the answer
                emit({"type": "status", "text": f"Skipped the {kind}: {type(exc).__name__}"})
                continue
            emit({"type": "step", "id": kind, "status": "done", "question": question, "sql": res["sql"],
                  "rows": res["row_count"], "ms": res["elapsed_ms"]})
            if not res["rows"] or (kind == "trend" and len(res["rows"]) < 2):
                continue
            summary = self._summarise(fp, res["columns"], res["rows"])
            summary["truncated"] = res["row_count"] >= 60
            partial = self._partial_last(p, ws, source, fp, res["rows"], context)
            if partial:
                self._apply_partial(summary, res["rows"], partial)
            out.append({"id": kind, "question": question, "purpose": FOLLOWUP_PURPOSE[kind], "sql": res["sql"],
                        "columns": res["columns"], "rows": res["rows"], "row_count": res["row_count"],
                        "chart": self._mark_chart(self._chart(fp, res["columns"], res["rows"]), partial),
                        "narrative": self._template_story(fp, res["columns"], res["rows"], summary),
                        "summary": summary, "start": None, "end": None, "filters": [],
                        "explanation": {"tables": fp.get("tables", []), "steps": []}})
        return out

    @staticmethod
    def _additive(expression: str) -> bool:
        """SUM/COUNT metrics add up across groups; averages and ratios do not (the story must not total them)."""
        e = expression.strip().upper()
        return (e.startswith(("SUM(", "COUNT(")) and "/" not in e) or e.startswith("COUNT(*)")

    @staticmethod
    def _ratio_by_dimension(m: dict[str, Any], dim: dict[str, Any], tables: list[str], joins: list[str],
                            first: str) -> tuple[str, list[str], list[str], str, bool, dict[str, Any] | None]:
        """A ratio grouped by a dimension of its numerator ("return rate by return reason") must keep the
        denominator global, otherwise every group divides by itself. Rewrite ``num / den`` as
        ``num / __DEN__`` (the builder turns the placeholder into ``(SELECT den FROM <grain table> ...)`` with
        the same WHERE conditions as the outer query) and drop the denominator's tables from the FROM clause."""
        expr = m["expression"]
        depth, split = 0, None
        for i, ch in enumerate(expr):
            depth += (ch == "(") - (ch == ")")
            if ch == "/" and depth == 0:
                split = i
                break
        if split is None:
            return expr, tables, joins, first, False, None
        num, den = expr[:split].strip(), expr[split + 1:].strip()
        num_tables, den_tables = set(TABLE_REF.findall(num)), set(TABLE_REF.findall(den))
        dim_table = dim["column"].split(".")[0]
        if dim_table not in num_tables or dim_table in den_tables or not den_tables:
            return expr, tables, joins, first, False, None
        den_from = m.get("from_table") if m.get("from_table") in den_tables else sorted(den_tables)[0]
        keep = [t for t in tables if t in num_tables]
        spec = {"expression": den, "tables": sorted(den_tables), "from": den_from, "joins": list(joins)}
        return f"{num} / __DEN__", keep, [j for j in joins if all(t in keep for t in TABLE_REF.findall(j))], \
            keep[0] if keep else first, True, spec

    @staticmethod
    def _join_path(start: str, target: str, joins: list[str]) -> list[str] | None:
        """Tables on the shortest join path from ``start`` to ``target`` (both included), None when unconnected."""
        adj: dict[str, set[str]] = {}
        for j in joins:
            ts = sorted(set(TABLE_REF.findall(j)))
            for a in ts:
                for b in ts:
                    if a != b:
                        adj.setdefault(a, set()).add(b)
        prev: dict[str, str | None] = {start: None}
        todo = [start]
        while todo:
            cur = todo.pop(0)
            if cur == target:
                path: list[str] = []
                node: str | None = cur
                while node is not None:
                    path.append(node)
                    node = prev[node]
                return path[::-1]
            for nxt in sorted(adj.get(cur, ())):
                if nxt not in prev:
                    prev[nxt] = cur
                    todo.append(nxt)
        return None

    def _denominator(self, spec: dict[str, Any], where: list[str], joins: list[str]) -> str:
        """The global denominator of a ratio as a subquery that honours the outer query's WHERE conditions:
        every condition whose tables the denominator can reach through the known joins is applied, with the
        tables on the way joined in; a condition it cannot reach is left out rather than guessed."""
        all_joins = list(spec["joins"]) + [j for j in joins if j not in spec["joins"]]
        need, keep = list(spec["tables"]), []
        for cond in where:
            paths = [self._join_path(spec["from"], t, all_joins) for t in sorted(set(TABLE_REF.findall(cond)))]
            if any(pth is None for pth in paths):
                continue
            keep.append(cond)
            for pth in paths:
                need += [t for t in pth if t not in need]
        sub = f"(SELECT {spec['expression']} FROM {spec['from']}"
        for t, cond in sm.order_joins(spec["from"], need, all_joins)[1:]:
            sub += f" LEFT JOIN {t} ON {cond}" if cond else f", {t}"
        if keep:
            sub += " WHERE " + " AND ".join(keep)
        return sub + ")"

    def _build(self, question: str, label: str, expression: str, filters: list[str], tables: list[str],
               joins: list[str], dim: dict[str, Any] | None, date_col: str | None, grain: str | None,
               years: list[str], n: int | None, direction: str, dialect: str | None, *, unit: str,
               metric: dict[str, Any] | None, first: str | None = None, additive: bool = True) -> dict[str, Any]:
        alias = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "value"
        select, group = [], []
        dim_label = None
        # the planner's categorical filters: each concept becomes a column (joined in if needed) and each value is
        # matched against what the column actually holds; an unresolvable filter means "not this builder"
        self._filter_sql, applied = [], []
        ws_, src_ = getattr(self, "_ws", None), getattr(self, "_source", None)
        den = getattr(self, "_den", None) or {}
        for f in getattr(self, "_filters", []) or []:
            # a ratio's global denominator may have taken its tables out of the FROM clause; they are still part
            # of the metric's grain, so a filter may reach its column through them
            scope = tables + [t for t in den.get("tables", []) if t not in tables]
            r = sm.resolve_dimension(self.g, ws_, f.concept, src_, scope, getattr(self, "_pending", None)) \
                if ws_ and src_ else None
            if not r:
                return None
            column, extra, fjoins = r
            touched = [t for j in fjoins for t in TABLE_REF.findall(j)]
            tables = list(dict.fromkeys(tables + extra + touched))
            joins = list(dict.fromkeys(joins + fjoins + den.get("joins", [])))
            vals = f.value if isinstance(f.value, list) else [f.value]
            matched = [self._match_value(ws_, src_, column, v) for v in vals]
            if any(m is None for m in matched):
                return None
            lit = ", ".join(str(m) if isinstance(m, (int, float)) else "'" + str(m).replace("'", "''") + "'"
                            for m in matched)
            op = f.op.lower().strip()
            if op == "in" or (len(matched) > 1 and op == "="):
                self._filter_sql.append(f"{column} IN ({lit})")
            elif op in {"=", "!=", "<>", "<", "<=", ">", ">="}:
                self._filter_sql.append(f"{column} {'<>' if op == '!=' else op} {lit}")
            else:
                return None
            applied.append(f"{f.concept} {op} {', '.join(str(m) for m in matched)}")
        if date_col and date_col.split(".")[0] not in tables:
            date_col = None
        if grain and date_col:
            select.append(f"{date_bucket(date_col, grain, dialect)} AS period")
            group.append("period")
            dim_label = grain
        if dim:
            select.append(f"{dim.get('expr') or dim['column']} AS {dim['alias']}")
            group.append(dim["alias"])
            dim_label = dim["label"]
        select.append(f"{expression} AS {alias}")
        start = first if first in tables else tables[0]
        sql = f"SELECT {', '.join(select)} FROM {start}"
        for t, cond in sm.order_joins(start, tables, joins)[1:]:
            sql += f" LEFT JOIN {t} ON {cond}" if cond else f", {t}"
        where = list(filters)
        period = getattr(self, "_period", None)
        if period and date_col:
            where.append(f"{date_col} >= '{period[0]}' AND {date_col} < '{period[1]}'")
        elif years and date_col:
            y = years[0]
            where.append(f"{date_col} >= '{y}-01-01' AND {date_col} < '{int(y) + 1}-01-01'")
        where.extend(getattr(self, "_filter_sql", []))
        if where:
            sql += " WHERE " + " AND ".join(where)
        if "__DEN__" in sql:
            den = getattr(self, "_den", None)
            sql = sql.replace("__DEN__", self._denominator(den, where, joins) if den else "NULL")
        if group:
            sql += " GROUP BY " + ", ".join(group)
            if grain and not dim:
                sql += " ORDER BY period"
            else:
                sql += f" ORDER BY {alias} {direction}"
            if n:
                sql += f" LIMIT {n}"
        return {"kind": "metric" if metric else "count", "sql": sql, "metric": metric, "label": label,
                "alias": alias, "dimension": dim, "dimension_label": dim_label, "grain": grain,
                "date_column": date_col, "years": years, "period": list(period) if period and date_col else None,
                "top": n, "direction": direction, "tables": tables, "unit": unit, "additive": additive,
                "filters_applied": applied}

    # -- dimension / date resolution --------------------------------------------------------------
    def _candidate_dimensions(self, ws: str, source: str, phrase: list[str], abbr: dict[str, str],
                              preferred: list[Any] | None) -> list[tuple[float, str]]:
        """Attribute concepts whose words match the dimension phrase, best first."""
        ptok = set(tokens(" ".join(phrase), abbr)) - {"name", "code"}
        if not ptok:
            return []
        pref = {d["concept"] if isinstance(d, dict) else d for d in (preferred or [])}
        scored: list[tuple[float, str]] = []
        for c in self.g.vertices("Concept", ws):
            if c.get("concept_kind") != "attribute":
                continue
            cid = c.get("concept_id", "")
            words = set(tokens(c.get("name", ""), abbr)) | set(tokens(cid.split(".")[0], abbr))
            for s in c.get("synonyms") or []:
                words |= set(tokens(s, abbr))
            name_words = set(tokens(c.get("name", ""), abbr)) - {"name", "code", "id"}
            hit = ptok & words
            if not hit:
                continue
            score = len(hit) / len(ptok) + (0.3 if name_words and name_words <= ptok else 0)
            if c.get("is_key"):
                score -= 0.4  # grouping by an id is rarely what people mean
            if cid in pref:
                score += 0.2
            if cid.endswith(("_date", "_ts", "timestamp")):
                score -= 0.5  # dates are handled as a grain, not a group-by
            scored.append((score, cid))
        return sorted(scored, key=lambda x: -x[0])

    def _pick_dimension(self, ws: str, source: str, phrase: list[str], tables: list[str],
                        pending: dict[str, list[str]], abbr: dict[str, str],
                        preferred: list[Any] | None, grain: str | None = None) -> dict[str, Any] | None:
        """The dimension the phrase means, among the concepts that have a column here. Ties ("status" could be
        an order status or a product status flag) go to the column that sits on the tables already in play, then to
        the attribute of the metric's own entity, then to the one needing the shortest join."""
        best: tuple[float, dict[str, Any]] | None = None
        for score, cid in self._candidate_dimensions(ws, source, phrase, abbr, preferred)[:8]:
            if score < 0.5:
                break
            r = sm.resolve_dimension(self.g, ws, cid, source, tables, pending)
            if not r:
                continue
            column, extra, joins = r
            fit = score + (0.3 if not extra else -0.05 * len(extra)) + (0.2 if grain and cid.startswith(grain + ".")
                                                                        else 0.0)
            if best is None or fit > best[0]:
                c = sm.concept_by_id(self.g, ws, cid)
                label = re.sub(r"\s+(name|code)$", "", (c.get("name") if c else cid).lower())
                best = (fit, {"concept": cid, "column": column, "extra": extra, "joins": joins,
                              "alias": re.sub(r"[^a-z0-9]+", "_", label).strip("_") or "dimension", "label": label})
        return best[1] if best else None

    def _date_column(self, ws: str, source: str, tables: list[str], metric: dict[str, Any] | None,
                     pending: dict[str, list[str]]) -> str | None:
        for d in (metric or {}).get("dimensions", []):
            if "date" in d["concept"].lower() and d["column"].split(".")[0] in tables:
                return d["column"]
        by_name = {a.get("qualified_name"): a for a in self.g.vertices("Asset", ws) if a.get("source") == source}
        for t in tables:
            a = by_name.get(t)
            if not a:
                continue
            for f in q.fields_of(self.g, a.urn):
                prof = f.get("profile") or {}
                if prof.get("pattern") == "date" or "date" in str(f.get("data_type", "")).lower():
                    return f"{t}.{f.get('name')}"
        return None

    def _entity_name(self, ws: str, asset_urn: str) -> str | None:
        m = q.accepted_mapping(self.g, asset_urn)
        if m:
            return m[0].get("name")
        a = self.g.get(asset_urn)
        return a.get("business_name") if a else None

    # -- compose the answer ------------------------------------------------------------------------
    def _compose(self, p: Principal, ws: str, question: str, context: dict[str, Any], plan: dict[str, Any],
                 result: dict[str, Any], source: str, narrate: bool = True,
                 followups: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        cols, rows = result["columns"], result["rows"]
        followups = followups or []
        summary = self._summarise(plan, cols, rows)
        if result.get("truncated"):
            summary["truncated"] = True
        if result.get("partial_last"):
            self._apply_partial(summary, rows, result["partial_last"])
        explanation = self._explain(ws, plan, result["sql"], context, source)
        if narrate:
            narrative, insights = self._narrate(question, plan, cols, rows, summary, explanation.get("summary", ""),
                                                followups)
        else:
            narrative, insights = self._template_story(plan, cols, rows, summary), []
        chart = self._mark_chart(self._chart(plan, cols, rows), result.get("partial_last"))
        suggestions = self._suggest(ws, plan, context, source)
        used = set(plan.get("tables") or []) | {t["name"] for t in context["tables"]}
        warnings = [w for w in context.get("warnings", []) if w["table"] in used]
        answer = {"status": "ok", "question": question, "source": source, "narrative": narrative,
                  "insights": insights, "chart": chart, "sql": result["sql"], "columns": cols, "rows": rows,
                  "row_count": result.get("row_count", len(rows)), "masked": result.get("masked", []),
                  "summary": summary, "explanation": explanation, "suggestions": suggestions, "warnings": warnings,
                  "plan": {k: v for k, v in plan.items() if k not in {"metric"}},
                  "metric": plan.get("metric")}
        if followups:
            answer["steps"] = [{k: v for k, v in f.items() if k not in {"explanation", "summary"}} for f in followups]
            answer["approach"] = "Also looked at " + " and ".join(
                {"trend": "how it moved month by month", "breakdown": "where it comes from"}[f["id"]]
                for f in followups) + "."
            for f in followups:
                for t in f["explanation"]["tables"]:
                    if t not in explanation.get("tables", []):
                        explanation.setdefault("tables", []).append(t)
        return answer

    @staticmethod
    def _summarise(plan: dict[str, Any], cols: list[str], rows: list[list[Any]]) -> dict[str, Any]:
        if not rows:
            return {"rows": 0}
        value_idx = len(cols) - 1
        label_idx = 0 if len(cols) > 1 else None
        values = [(r[value_idx] if isinstance(r[value_idx], (int, float)) else None) for r in rows]
        nums = [v for v in values if v is not None]
        s: dict[str, Any] = {"rows": len(rows), "value_column": cols[value_idx]}
        if nums:
            s["total"] = round(sum(nums), 4) if plan.get("additive", True) else None
            s["mean"] = round(sum(nums) / len(nums), 4)
            if label_idx is not None:
                labelled = [(r[label_idx], v) for r, v in zip(rows, values, strict=True) if v is not None]
                if labelled:
                    hi = max(labelled, key=lambda x: x[1])
                    lo = min(labelled, key=lambda x: x[1])
                    s["top"] = {"label": hi[0], "value": hi[1]}
                    s["bottom"] = {"label": lo[0], "value": lo[1]}
                    if s["total"]:
                        s["top"]["share"] = round(hi[1] / s["total"], 4) if plan.get("unit") != "ratio" else None
                    if len(labelled) >= 2 and plan.get("grain") and not plan.get("dimension"):
                        last, prev = labelled[-1], labelled[-2]
                        s["latest"] = {"label": last[0], "value": last[1]}
                        s["previous"] = {"label": prev[0], "value": prev[1]}
                        if prev[1]:
                            s["change"] = round((last[1] - prev[1]) / abs(prev[1]), 4)
        return s

    def _narrate(self, question: str, plan: dict[str, Any], cols: list[str], rows: list[list[Any]],
                 summary: dict[str, Any], provenance: str = "",
                 followups: list[dict[str, Any]] | None = None) -> tuple[str, list[str]]:
        followups = followups or []
        template = self._template_story(plan, cols, rows, summary)
        if followups:  # without a model the follow-ups still say how it moved and where it comes from
            template = " ".join([template] + [f["narrative"] for f in followups])
        if not self.model_ready or not rows:
            return template, []
        metric = plan.get("metric") or {}
        n = len(rows)
        facts = (f"{n} row{'s' if n != 1 else ''}; "
                 + ("the list was cut at the row limit: describe it as the first part, not the whole"
                    if summary.get("truncated") else "complete result; every value covers all matching data"))
        if summary.get("partial_last"):
            pl = summary["partial_last"]
            facts += (f"; the last period {pl['period']} only has data up to {pl['through']}: it is incomplete, so do "
                      "not call its lower value a drop; compare the complete periods")
        res = self.gateway.complete("narrate_answer", {
            "question": question,
            "metric": (f"{metric.get('name')}: {metric.get('description')}" if metric else plan.get("label", ""))
            + (f"\nProvenance: {provenance}" if provenance else ""),
            "sql": plan.get("sql", ""), "columns": ", ".join(cols),
            "rows": "\n".join(" | ".join(str(c) for c in r) for r in rows[:25]), "summary": summary,
            "facts": facts,
            "followups": "\n\n".join(self._result_text(f["id"], f["question"], f, limit=24) for f in followups)
            or "(none)",
        }, Narration, fallback=lambda: Narration(narrative=template))
        text = res.value.narrative.strip() or template
        return text, res.value.insights[:4]

    @staticmethod
    def _template_story(plan: dict[str, Any], cols: list[str], rows: list[list[Any]],
                        summary: dict[str, Any]) -> str:
        label, unit = plan.get("label") or plan.get("alias", "value"), plan.get("unit", "")
        label_cap = label[:1].upper() + label[1:]
        period = f" in {plan['years'][0]}" if plan.get("years") else ""
        if plan.get("period"):
            period = f" from {plan['period'][0]} to {plan['period'][1]}"
        if not rows:
            return f"{label_cap}{period}: the query ran but returned no rows."
        if plan.get("kind") == "freeform":
            return (f"The query returned {len(rows)} row{'s' if len(rows) != 1 else ''} with columns "
                    f"{', '.join(cols)}.")
        if len(cols) == 1:
            return f"{label_cap}{period} is {fmt_num(rows[0][0], unit)}."
        top, bottom = summary.get("top"), summary.get("bottom")
        additive = plan.get("additive", True)
        headline = (f"{fmt_num(summary.get('total'), unit)} in total" if additive
                    else f"{fmt_num(summary.get('mean'), unit)} on average")
        if plan.get("grain") and not plan.get("dimension"):
            first, last = rows[0][0], rows[-1][0]
            s = (f"{label_cap} by {plan['grain']}{period}, from {first} to {last}: "
                 f"{headline} across {len(rows)} {_plural(plan['grain'])}.")
            if top and bottom:
                s += (f" The strongest {plan['grain']} was {top['label']} ({fmt_num(top['value'], unit)}) and the "
                      f"weakest {bottom['label']} ({fmt_num(bottom['value'], unit)}).")
            if "change" in summary:
                ch = summary["change"]
                word = "up" if ch > 0 else "down" if ch < 0 else "flat"
                which = "latest complete" if summary.get("partial_last") else "latest"
                s += (f" The {which} {plan['grain']}, {summary['latest']['label']}, came in at "
                      f"{fmt_num(summary['latest']['value'], unit)}, {word}"
                      f"{f' {abs(ch):.0%}' if ch else ''} versus {summary['previous']['label']}.")
            if summary.get("partial_last"):
                pl = summary["partial_last"]
                s += f" {pl['period']} only runs to {pl['through']}, so it is not complete yet."
            return s
        dim = plan.get("dimension_label") or cols[0]
        n = len(rows)
        s = f"{label_cap} by {dim}{period}"
        if plan.get("top"):
            order = "highest" if plan.get("direction") == "DESC" else "lowest"
            items = ", ".join(f"{r[0]} ({fmt_num(r[-1], unit)})" for r in rows[:5])
            return f"{s}: the {n} {order} are {items}."
        s += (f": {headline} across the first {n} {_plural(dim)} listed." if summary.get("truncated")
              else f": {headline} across {n} {_plural(dim)}.")
        if top:
            share = f", {top['share']:.0%} of the total" if top.get("share") and additive else ""
            s += f" {top['label']} leads with {fmt_num(top['value'], unit)}{share}"
            others = [r for r in rows if r[0] != top["label"]]
            others.sort(key=lambda r: -(r[-1] or 0))
            if others:
                s += ", followed by " + " and ".join(f"{r[0]} ({fmt_num(r[-1], unit)})" for r in others[:2])
            s += "."
        if bottom and n > 3 and bottom["label"] != (top or {}).get("label"):
            s += f" {bottom['label']} is the smallest at {fmt_num(bottom['value'], unit)}."
        return s

    @staticmethod
    def _chart(plan: dict[str, Any], cols: list[str], rows: list[list[Any]]) -> dict[str, Any]:
        """A chart for every result that has one: a number, a line over time, bars (the top 20 of a long list), or
        one series per category when a result has a time or category column, a small category column and a value."""
        freeform = plan.get("kind") == "freeform"
        pretty = lambda c: str(c).replace("_", " ")  # noqa: E731
        label = (pretty(cols[-1]) if freeform and cols else None) or plan.get("label") or (cols[-1] if cols else "")
        unit = plan.get("unit", "")
        if not rows:
            return {"type": "table", "title": label}
        if len(cols) == 1 and len(rows) == 1:
            return {"type": "number", "title": label, "value": rows[0][0], "unit": unit}
        numeric_last = all(isinstance(r[-1], (int, float)) or r[-1] is None for r in rows)
        if len(cols) < 2 or not numeric_last:
            return {"type": "table", "title": label}
        x = [str(r[0]) for r in rows]
        temporal = bool(plan.get("grain") and not plan.get("dimension")) or (
            freeform and all(DATE_LIKE_RE.match(v) for v in x[:30]))
        x_label = plan.get("grain") if plan.get("grain") and not plan.get("dimension") else (
            plan.get("dimension_label") or pretty(cols[0]))
        if freeform and len(cols) == 3:
            cats = list(dict.fromkeys(str(r[1]) for r in rows))
            if 1 < len(cats) <= 6:
                xs = list(dict.fromkeys(x))
                if temporal:
                    xs.sort()
                cell = {(str(r[0]), str(r[1])): r[-1] for r in rows}
                series = [{"name": c, "y": [cell.get((xv, c)) for xv in xs]} for c in cats]
                title = f"{label} by {pretty(cols[0])} and {pretty(cols[1])}"
                return {"type": "line" if temporal else "bar", "title": title,
                        "x": xs, "y": series[0]["y"], "series": series, "x_label": pretty(cols[0]), "y_label": label,
                        "unit": unit, "horizontal": False}
        if temporal:
            pairs = list(zip(x, [r[-1] for r in rows], strict=True))
            if freeform:
                pairs.sort()
            return {"type": "line", "title": f"{label} by {x_label}", "x": [a for a, _ in pairs],
                    "y": [b for _, b in pairs],
                    "x_label": x_label, "y_label": label, "unit": unit}
        shown = rows if len(rows) <= 40 else rows[:20]
        xs = [str(r[0]) for r in shown]
        title = f"{label} by {x_label}" + ("" if len(rows) <= 40 else f", top {len(shown)} of {len(rows)}")
        horizontal = max(len(v) for v in xs) > 12 or len(shown) > 12
        return {"type": "bar", "title": title, "x": xs, "y": [r[-1] for r in shown], "x_label": x_label,
                "y_label": label, "horizontal": horizontal, "unit": unit}

    def _explain(self, ws: str, plan: dict[str, Any], sql: str, context: dict[str, Any],
                 source: str) -> dict[str, Any]:
        """Where the number comes from: columns and their meanings, metric definition, lineage, filters."""
        g = self.g
        by_name = {a.get("qualified_name"): a for a in g.vertices("Asset", ws) if a.get("source") == source}
        columns: list[dict[str, Any]] = []
        try:
            stmt = sqlglot.parse_one(sql, read=None)
            refs = {(c.table.lower(), c.name) for c in stmt.find_all(exp.Column) if c.name}
        except SqlglotError:
            refs = set()
        seen = set()
        metric_cols = {v: k for k, v in ((plan.get("metric") or {}).get("column_urns") or {}).items()}
        for table, col in sorted(refs):
            a = by_name.get(table)
            if a is None:
                continue
            f = next((x for x in q.fields_of(g, a.urn) if x.get("name") == col), None)
            if f is None or f.urn in seen:
                continue
            seen.add(f.urn)
            m = q.accepted_mapping(g, f.urn)
            concept = m[0] if m else None
            tentative = False
            if concept is None and f.urn in metric_cols:  # the metric resolved it through a proposal in review
                concept, tentative = sm.concept_by_id(g, ws, metric_cols[f.urn]), True
            terms = ([t.get("name") for t in (g.get(e.src) for e in g.in_edges(concept.urn, "DEFINES")) if t]
                     if concept else [])
            lineage = [{"from": e.dst.split(":")[-1], "urn": e.dst, "transform": e.props.get("transform")}
                       for e in g.out_edges(f.urn, "DERIVED_FROM")]
            columns.append({"column": f"{table}.{col}", "urn": f.urn, "business_name": f.get("business_name"),
                            "description": f.get("description"), "meaning": concept.get("concept_id") if concept
                            else None, "meaning_status": "awaiting review" if tentative else "accepted" if concept
                            else None, "glossary": terms, "derived_from": lineage,
                            "sensitivity": f.get("sensitivity", "none"),
                            "term_definitions": [t.get("definition") for t in
                                                 (g.get(e.src) for e in g.in_edges(concept.urn, "DEFINES")) if t]
                            if concept else []})
        metric = plan.get("metric") or {}
        # One plain sentence a reader can trust: where the number comes from, how it was derived, what it means.
        value_col = next((c for c in columns if metric and c["column"] in set(metric.get("columns", {}).values())),
                         columns[-1] if columns else None)
        summary = ""
        if value_col:
            summary = f"This number comes from {value_col['column']}"
            if value_col.get("business_name"):
                summary += f" ({value_col['business_name']})"
            if value_col["derived_from"]:
                d = value_col["derived_from"][0]
                summary += (f", computed as {d['transform']} from {d['from'].split('.')[0]}" if d.get("transform")
                            else f", derived from {d['from']}")
            if value_col.get("meaning"):
                summary += f"; it means {value_col['meaning']}"
                if value_col.get("meaning_status") == "awaiting review":
                    summary += " (a steward has not confirmed that meaning yet)"
            if value_col.get("glossary"):
                summary += (f", defined as {value_col['glossary'][0]} in the glossary"
                            + (f" ('{value_col['term_definitions'][0]}')" if value_col.get("term_definitions")
                               else ""))
            summary += "."
        steps = []
        if metric:
            steps.append(f"{metric['name']} is defined in the {metric.get('metric_id', '').split('.')[0].lower()} "
                         f"layer as {metric.get('expression')}: {metric.get('description')}")
            if metric.get("tentative"):
                steps.append("The meaning of " + ", ".join(metric["tentative"]) + " is still awaiting a steward's "
                             "review, so this figure is provisional.")
        if plan.get("dimension"):
            steps.append(f"Grouped by {plan['dimension']['label']} ({plan['dimension']['column']}, which means "
                         f"{plan['dimension']['concept']}).")
        if plan.get("grain"):
            steps.append(f"Bucketed by {plan['grain']} on {plan.get('date_column')}.")
        if plan.get("period"):
            steps.append(f"Restricted to {plan['period'][0]} up to {plan['period'][1]} on {plan.get('date_column')}.")
        elif plan.get("years"):
            steps.append(f"Filtered to {plan['years'][0]} on {plan.get('date_column')}.")
        if metric.get("filters"):
            steps.append("Filters from the metric definition: " + "; ".join(metric["filters"]))
        if plan.get("filters_applied"):
            steps.append("Filtered to " + "; ".join(plan["filters_applied"]) + ".")
        if plan.get("top"):
            steps.append(f"Limited to the {plan['top']} {'highest' if plan.get('direction') == 'DESC' else 'lowest'}.")
        return {"source": source, "tables": plan.get("tables") or [t["name"] for t in context["tables"]],
                "joins": context.get("joins", []), "columns": columns, "steps": steps, "summary": summary,
                "glossary": context.get("glossary", []), "sql": sql,
                "computed_at": datetime.now(UTC).isoformat(timespec="seconds")}

    def _suggest(self, ws: str, plan: dict[str, Any], context: dict[str, Any], source: str) -> list[str]:
        out: list[str] = []
        metric = plan.get("metric") or {}
        label = metric.get("name") or plan.get("label") or ""
        if metric:
            for d in metric.get("dimensions", []):
                c = sm.concept_by_id(self.g, ws, d["concept"])
                if c and plan.get("dimension", {}) and plan["dimension"].get("concept") == d["concept"]:
                    continue
                if c and "date" in d["concept"].lower():
                    out.append(f"{label} by month")
                elif c:
                    out.append(f"{label} by {c.get('name', '').lower()}")
            if not plan.get("top") and plan.get("dimension"):
                out.append(f"Top 5 {_plural(plan['dimension']['label'])} by {label.lower()}")
        else:
            out.append(f"{label} by month")
        for m in sm.metric_vertices(self.g, ws):
            if m.get("name") != label and len(out) < 6:
                out.append(f"{m.get('name')}" + (f" by {plan['dimension']['label']}" if plan.get("dimension") else ""))
        return list(dict.fromkeys(out))[:6]

    def _preview(self, p: Principal, ws: str, question: str, context: dict[str, Any]) -> dict[str, Any]:
        """No model and no recognisable metric or dimension: show the most relevant table instead of guessing."""
        top = context["tables"][0]
        src = context["source"]
        cols = [c["name"] for c in top["columns"] if not c.get("restricted")]
        sql = f"SELECT {', '.join(cols) if cols else '*'} FROM {top['name']} LIMIT 20"
        try:
            result = self.ctx.run_sql(p, ws, src, sql, allowed_tables={top["name"]}, max_rows=20)
        except Exception as exc:  # noqa: BLE001
            return {"status": "needs_llm", "question": question, "context": context,
                    "message": f"I can describe the data but need a model to write SQL for this question ({exc})."}
        a = self.g.get(top["urn"])
        narrative = (f"I need a configured model to write SQL for this exact question. The most relevant table is "
                     f"{top['name']} ({a.get('business_name') if a else ''}: {a.get('description') if a else ''}). "
                     f"Here are its first {len(result['rows'])} rows. Set KP_LLM_MODEL to get a full answer, or ask "
                     f"about a metric such as revenue, order count or average order value.")
        return {"status": "preview", "question": question, "source": src, "narrative": narrative, "insights": [],
                "chart": {"type": "table", "title": top["name"]}, "sql": result["sql"], "columns": result["columns"],
                "rows": result["rows"], "row_count": result["row_count"], "masked": result.get("masked", []),
                "explanation": {"source": src, "tables": [top["name"]], "joins": [], "columns": [], "steps": [],
                                "summary": "", "glossary": context.get("glossary", []), "sql": result["sql"]},
                "suggestions": [f"{m.get('name')}" for m in sm.metric_vertices(self.g, ws)[:4]],
                "context": context}


def feedback_questions(ops: Any, ws: str, limit: int = 500) -> list[dict[str, Any]]:
    """Confirmed-correct answers as eval questions (gold tables parsed from the SQL)."""
    out = []
    for fb in ops.list_feedback(ws, correct=True, limit=limit):
        if not fb.get("sql"):
            continue
        try:
            tables = sorted({t.name for t in sqlglot.parse_one(fb["sql"]).find_all(exp.Table)})
        except SqlglotError:
            continue
        out.append({"id": f"fb_{fb['id'][:8]}", "question": fb["question"], "source": fb.get("source"),
                    "gold_tables": tables, "gold_sql": fb["sql"], "confirmed_by": fb["principal"],
                    "feedback_id": fb["id"]})
    return out
