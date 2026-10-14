"""Measures the platform against a pack's gold sets.

mapping        precision of auto-accepted mappings (the ones users see without review), coverage, and
               top-1 accuracy including candidates waiting in the review queue
relationships  precision / recall of inferred join keys on sources without declared keys
retrieval      does the TextToSQL context contain every table the reference SQL needs?
execution      (LLM only) does the agent's SQL return the same result as the reference SQL?"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import text

from kp.common.urn import make_urn
from kp.governance.rbac import Principal
from kp.graph import queries as q
from kp.platform import Platform
from kp.service.context import ContextService

EVAL_PRINCIPAL = Principal("eval-runner", "analyst")


def _mapping(p: Platform, ws: str, gold_file: Path) -> dict[str, Any]:
    pending = {r["subject_urn"]: r for r in p.ops.list_reviews(ws, status="pending", kind="mapping", limit=10000)}
    concept_of = {c.urn: c.get("concept_id") for c in p.graph.vertices("Concept", ws)}
    rows = list(csv.DictReader(line for line in gold_file.open() if not line.startswith("#")))
    auto_correct = auto_total = review_correct = review_total = top1 = missing = 0
    errors = []
    for r in rows:
        parts = [r["asset"]] + ([r["field"]] if r["field"] else [])
        urn = make_urn(ws, r["source"], *parts)
        if p.graph.get(urn) is None:
            missing += 1
            continue
        m = q.accepted_mapping(p.graph, urn)
        if m:
            auto_total += 1
            ok = m[0].get("concept_id") in r["concept"].split("|")
            auto_correct += ok
            top1 += ok
            if not ok:
                errors.append({"subject": ".".join(parts), "expected": r["concept"], "got": m[0].get("concept_id"),
                               "where": "auto"})
        elif urn in pending:
            review_total += 1
            ok = concept_of.get(pending[urn]["candidate_urn"]) in r["concept"].split("|")
            review_correct += ok
            top1 += ok
            if not ok:
                errors.append({"subject": ".".join(parts), "expected": r["concept"],
                               "got": concept_of.get(pending[urn]["candidate_urn"]), "where": "review"})
        else:
            errors.append({"subject": ".".join(parts), "expected": r["concept"], "got": None, "where": "unmapped"})
    n = len(rows) - missing
    return {
        "gold": n,
        "auto_precision": round(auto_correct / auto_total, 3) if auto_total else None,
        "auto_coverage": round(auto_total / n, 3) if n else 0.0,
        "review_share": round(review_total / n, 3) if n else 0.0,
        "review_candidate_accuracy": round(review_correct / review_total, 3) if review_total else None,
        "top1_accuracy": round(top1 / n, 3) if n else 0.0,
        "errors": errors,
    }


def _relationships(p: Platform, ws: str, gold_file: Path) -> dict[str, Any]:
    gold = {(make_urn(ws, r["source"], r["from_asset"], r["from_field"]),
             make_urn(ws, r["source"], r["to_asset"], r["to_field"])) for r in csv.DictReader(gold_file.open())}
    sources = {u.split(":")[3] for u, _ in gold}
    found = set()
    for f in p.graph.vertices("Field", ws):
        if f.urn.split(":")[3] not in sources:
            continue
        for e in p.graph.out_edges(f.urn, "REFERENCES"):
            if e.props.get("origin") in {"inferred", "reviewed"}:
                found.add((e.src, e.dst))
    for r in p.ops.list_reviews(ws, status="pending", kind="relationship", limit=10000):
        if r["subject_urn"].split(":")[3] in sources:
            found.add((r["subject_urn"], r["candidate_urn"]))
    tp = len(found & gold)
    return {"gold": len(gold), "found": len(found), "precision": round(tp / len(found), 3) if found else None,
            "recall": round(tp / len(gold), 3) if gold else None,
            "false_positives": sorted(f"{a} -> {b}" for a, b in found - gold),
            "missed": sorted(f"{a} -> {b}" for a, b in gold - found)}


def _norm_rows(rows: list[Any]) -> list[tuple]:
    def cell(v: Any) -> Any:
        if isinstance(v, float):
            return round(v, 2) if math.isfinite(v) else str(v)
        return v
    return sorted(tuple(cell(c) for c in r) for r in rows)


def _retrieval_and_execution(p: Platform, ws: str, qfile: Path, execute: bool) -> dict[str, Any]:
    ctx = ContextService(p)
    questions = yaml.safe_load(qfile.read_text(encoding="utf-8"))
    extra = qfile.with_name("feedback_questions.yaml")  # answers users confirmed in the chat (kp feedback-export)
    if extra.exists():
        questions = list(questions) + list(yaml.safe_load(extra.read_text(encoding="utf-8")) or [])
    recall_sum = all_hit = 0
    exec_ok = exec_total = 0
    details = []
    agent = None
    if execute:
        from kp.agent.text_to_sql import TextToSQLAgent
        agent = TextToSQLAgent(ctx, p.gateway(ws))
    for item in questions:
        c = ctx.sql_context(EVAL_PRINCIPAL, ws, item["question"])
        got = {t["name"] for t in c["tables"]}
        options = [set(item["gold_tables"])] + [set(x) for x in item.get("also_correct", [])]
        gold = max(options, key=lambda g: len(got & g) / len(g))
        rec = len(got & gold) / len(gold)
        recall_sum += rec
        all_hit += rec == 1.0 and c["source"] == item["source"]
        row: dict[str, Any] = {"id": item["id"], "recall": round(rec, 2), "source_ok": c["source"] == item["source"],
                               "missing_tables": sorted(gold - got), "extra_tables": sorted(got - gold)}
        if agent is not None:
            exec_total += 1
            res = agent.ask(EVAL_PRINCIPAL, ws, item["question"])
            engine = p.connector(ws, item["source"]).sql_engine()
            with engine.connect() as conn:  # type: ignore[union-attr]
                expected = _norm_rows([list(r) for r in conn.execute(text(item["gold_sql"]))])
            ok = res.get("status") == "ok" and _norm_rows(res["rows"]) == expected
            exec_ok += ok
            row.update({"exec_ok": ok, "agent_status": res.get("status"), "sql": res.get("sql")})
        details.append(row)
    n = len(questions)
    out: dict[str, Any] = {"questions": n, "mean_table_recall": round(recall_sum / n, 3),
                           "full_context_rate": round(all_hit / n, 3),
                           "mean_extra_tables": round(sum(len(d["extra_tables"]) for d in details) / n, 2),
                           "details": details}
    if agent is not None:
        out["execution_accuracy"] = round(exec_ok / exec_total, 3) if exec_total else None
    return out


def run_evals(p: Platform, ws: str, pack_name: str, execute: bool | None = None) -> dict[str, Any]:
    root = Path(p.settings.packs_dir) / pack_name / "evals"
    gw = p.gateway(ws)
    report: dict[str, Any] = {"workspace": ws, "pack": pack_name, "llm_model": gw.model_name,
                              "llm_provider": gw.provider_name}
    if (root / "mapping_gold.csv").exists():
        report["mapping"] = _mapping(p, ws, root / "mapping_gold.csv")
    if (root / "relationships_gold.csv").exists():
        report["relationships"] = _relationships(p, ws, root / "relationships_gold.csv")
    if (root / "questions.yaml").exists():
        do_exec = gw.online if execute is None else execute
        report["retrieval"] = _retrieval_and_execution(p, ws, root / "questions.yaml", do_exec)
    return report
