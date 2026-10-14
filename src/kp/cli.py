"""Command line: set up workspaces, run the pipeline, serve the API/MCP, run evals."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from kp.common.observability import configure_logging

app = typer.Typer(help="Knowledge Platform", no_args_is_help=True, add_completion=False)

if sys.platform == "win32":  # Windows consoles default to cp1252 and choke on the typographic characters models write
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path.cwd()


def _platform():  # type: ignore[no-untyped-def]
    from kp.platform import Platform
    return Platform()


def _print(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
         json_logs: Annotated[bool, typer.Option(help="Structured JSON logs")] = True) -> None:
    configure_logging("INFO" if verbose else "WARNING", json_logs)


@app.command()
def datasets() -> None:
    """Generate the sample datasets (OLTP database, CSV marketplace, documents)."""
    sys.path.insert(0, str(ROOT / "datasets"))
    import generate  # type: ignore[import-not-found]

    generate.main()


@app.command("workspace-create")
def workspace_create(ws: str, name: str | None = None) -> None:
    _platform().create_workspace(ws, name)
    typer.echo(f"workspace {ws} ready")


@app.command("pack-install")
def pack_install(ws: str, pack: str) -> None:
    """Install a domain pack (its ontology and glossary) into a workspace."""
    p = _platform().install_pack(ws, pack)
    typer.echo(f"installed {p.ref} into {ws}")


@app.command("source-add")
def source_add(ws: str, name: str, connector: str,
               config: Annotated[str, typer.Option(help="JSON connector config")]) -> None:
    """Register a source, e.g. --config '{"url": "postgresql+psycopg://..."}'."""
    _platform().add_source(ws, name, connector, json.loads(config))
    typer.echo(f"source {name} ({connector}) added to {ws}")


@app.command()
def connectors() -> None:
    """List installed connector types (built-in and plugins)."""
    import kp.connectors.builtin  # noqa: F401
    from kp.connectors.base import available_connectors

    typer.echo("\n".join(available_connectors()))


@app.command()
def run(ws: str) -> None:
    """Run the whole pipeline: discover, lineage, profile, relationships, enrich, map, index."""
    _print(_platform().run(ws).as_dict())


@app.command()
def ingest(ws: str, source: str) -> None:
    p = _platform()
    _print(p.ingest(ws, source).as_dict())


@app.command()
def enrich(ws: str) -> None:
    _print(_platform().enrich(ws).as_dict())


@app.command("map")
def map_(ws: str) -> None:
    p = _platform()
    r = p.map(ws)
    p.index(ws, r)
    _print(r.as_dict())


@app.command()
def index(ws: str) -> None:
    """Rebuild the search index (needed after changing the embedding model)."""
    _print(_platform().index(ws).as_dict())


@app.command()
def changes(ws: str, breaking: bool = False, source: str | None = None, limit: int = 50) -> None:
    """Schema changes detected on re-ingest (added, dropped, retyped), newest first; --breaking filters."""
    rows = _platform().ops.list_changes(ws, True if breaking else None, source, limit)
    if not rows:
        typer.echo("no changes recorded")
    for r in rows:
        flag = "BREAKING " if r["breaking"] else ""
        typer.echo(f"{str(r['at'])[:16]}  {r['source']:<12} {flag}{r['kind']:<8} {r['label']:<6} {r['name']}")
        for reason in r.get("reasons") or []:
            typer.echo(f"      - {reason}")


@app.command()
def impact(ws: str, urn: str, key: str = "kp-dev-analyst") -> None:
    """What would break if a table or column were renamed, retyped or dropped."""
    from kp.governance.rbac import ApiKeyAuth
    from kp.service.context import ContextService

    p = _platform()
    principal = ApiKeyAuth(p.settings.api_keys_file).authenticate(key)
    if principal is None:
        raise typer.BadParameter("invalid key")
    _print(ContextService(p).impact(principal, ws, urn))


@app.command("alert-webhook")
def alert_webhook(ws: str, url: str) -> None:
    """Send breaking schema changes of a workspace to a webhook (POST JSON). Use "" to clear."""
    _platform().ops.set_setting(ws, "alert_webhook_url", url, "cli")
    typer.echo(f"alert webhook for {ws}: {url or '(cleared)'}")


@app.command()
def stats(ws: str) -> None:
    _print(_platform().stats(ws))


@app.command()
def reviews(ws: str, kind: str | None = None, limit: int = 20) -> None:
    for r in _platform().ops.list_reviews(ws, kind=kind, limit=limit):
        typer.echo(f"{r['id']}  {r['kind']:<12} {r['confidence']:.2f}  {r['subject_urn']}  ->  {r['candidate_urn']}")


@app.command()
def decide(ws: str, review_id: str, decision: str, by: str = "cli", final_urn: str | None = None) -> None:
    _print(_platform().decide_review(ws, review_id, decision, by, final_urn))


@app.command()
def calibrate(ws: str, apply: bool = False, target_precision: float = 0.95, by: str = "cli") -> None:
    """Measure how precise proposals were per confidence band from stewards' decisions; --apply stores the
    suggested auto-accept threshold for the workspace."""
    cal = _platform().calibrate(ws, apply=apply, by=by, target_precision=target_precision)
    for b in cal.buckets:
        prec = f"{b['precision']:.0%}" if b["precision"] is not None else "-"
        typer.echo(f"  {b['from']:.2f}-{b['to']:.2f}  proposals {b['proposals']:>4}  correct {b['correct']:>4}  {prec}")
    typer.echo(f"decided {cal.decided}: {cal.approved_as_proposed} approved as proposed, {cal.overridden} overridden, "
               f"{cal.rejected} rejected")
    typer.echo(f"current threshold {cal.current_threshold}; suggested "
               f"{cal.suggested_threshold if cal.suggested_threshold is not None else 'none'}: {cal.reason}")
    if apply and cal.suggested_threshold is not None:
        typer.echo(f"applied: {ws} now auto-accepts at {cal.suggested_threshold}")


@app.command()
def metrics(ws: str, source: str | None = None, key: str = "kp-dev-analyst") -> None:
    """List the pack's metrics resolved to SQL for a source (the semantic layer)."""
    from kp.governance.rbac import ApiKeyAuth
    from kp.service.context import ContextService

    p = _platform()
    principal = ApiKeyAuth(p.settings.api_keys_file).authenticate(key)
    if principal is None:
        raise typer.BadParameter("invalid key")
    for m in ContextService(p).metrics(principal, ws, source):
        if m["expression"]:
            note = f"  [tentative: {', '.join(m['tentative'])}]" if m["tentative"] else ""
            typer.echo(f"{m['metric_id']:<32} {m['source']:<12} {m['expression']}{note}")
        else:
            typer.echo(f"{m['metric_id']:<32} {m['source'] or '-':<12} not computable: missing {m['missing']}")


@app.command()
def ask(ws: str, question: str, key: str = "kp-dev-analyst") -> None:
    """Ask a data question (needs KP_LLM_MODEL; otherwise prints the governed context it would use)."""
    from kp.agent.text_to_sql import TextToSQLAgent
    from kp.governance.rbac import ApiKeyAuth
    from kp.service.context import ContextService

    p = _platform()
    principal = ApiKeyAuth(p.settings.api_keys_file).authenticate(key)
    if principal is None:
        raise typer.BadParameter("invalid key")
    res = TextToSQLAgent(ContextService(p), p.gateway(ws)).ask(principal, ws, question)
    if res.get("context"):
        typer.echo(res["context"]["text"])
        res = {k: v for k, v in res.items() if k != "context"}
    _print(res)


@app.command()
def analyze(ws: str, question: str, source: str | None = None, key: str = "kp-dev-analyst",
            mode: Annotated[str, typer.Option(help="auto | fast | deep (deep = model-planned multi-step)")] = "auto",
            trace: Annotated[bool, typer.Option(help="print each retrieval/planning event as it happens")] = False
            ) -> None:
    """Answer a question with a story, the SQL and the rows (metric questions need no model)."""
    from kp.agent.analyst import Analyst
    from kp.governance.rbac import ApiKeyAuth
    from kp.service.context import ContextService

    p = _platform()
    principal = ApiKeyAuth(p.settings.api_keys_file).authenticate(key)
    if principal is None:
        raise typer.BadParameter("invalid key")

    def show(ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind == "retrieve":
            names = ", ".join(h.get("name") or h.get("concept_id") or "" for h in ev.get("hits", [])[:6])
            typer.echo(f"  · {ev.get('stage')}: {names}")
        elif kind == "select":
            typer.echo(f"  · tables: {', '.join(t['name'] for t in ev['tables'])} ({len(ev.get('joins', []))} joins)")
        elif kind == "metric":
            typer.echo(f"  · metric {ev.get('name')}: {ev.get('expression') or 'not computable'}")
        elif kind in {"plan", "status"}:
            typer.echo(f"  · {ev.get('text')}")
        elif kind == "step":
            typer.echo(f"  · step {ev.get('id')} {ev.get('status')}: {ev.get('question')}")

    a = Analyst(ContextService(p), p.gateway(ws)).analyze(principal, ws, question, source, mode=mode,
                                                           trace=show if trace else None)
    typer.echo(f"[{a['status']} in {a.get('elapsed_ms', '?')} ms]")
    if a["status"] in {"ok", "preview"}:
        if a.get("approach"):
            typer.echo(f"Approach: {a['approach']}")
        typer.echo(a["narrative"])
        for i in a.get("insights", []):
            typer.echo(f"  - {i}")
        for c in a.get("caveats", []) or []:
            typer.echo(f"  ! {c}")
        for w in a.get("warnings", []) or []:
            typer.echo(f"  ! data quality, {w['table']}: {w['warning']}")
        typer.echo(f"\nSQL: {a['sql']}\n")
        widths = [max(len(str(c)), *(len(str(r[i])) for r in a["rows"][:30])) for i, c in enumerate(a["columns"])]
        typer.echo("  ".join(str(c).ljust(w) for c, w in zip(a["columns"], widths, strict=True)))
        for r in a["rows"][:30]:
            typer.echo("  ".join(str(v).ljust(w) for v, w in zip(r, widths, strict=True)))
        if a["row_count"] > 30:
            typer.echo(f"... {a['row_count']} rows")
        if a.get("suggestions"):
            typer.echo("\nTry: " + " | ".join(a["suggestions"]))
    elif a["status"] == "clarify":
        typer.echo(a["message"])
        for o in a["options"]:
            typer.echo(f"  --source {o['source']}   ({o['label']})")
    else:
        typer.echo(a.get("message") or a.get("error") or "")


@app.command("feedback-export")
def feedback_export(ws: str, pack: str = "commerce") -> None:
    """Turn answers users confirmed as correct into eval questions (packs/<pack>/evals/feedback_questions.yaml)."""
    from kp.agent.analyst import feedback_questions
    from kp.common.settings import get_settings

    p = _platform()
    qs = feedback_questions(p.ops, ws)
    if not qs:
        typer.echo("no confirmed answers to export")
        return
    out = Path(get_settings().packs_dir) / pack / "evals" / "feedback_questions.yaml"
    existing = yaml.safe_load(out.read_text(encoding="utf-8")) if out.exists() else []
    known = {q["feedback_id"] for q in existing or [] if "feedback_id" in q}
    new = [q for q in qs if q["feedback_id"] not in known]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump((existing or []) + new, sort_keys=False, allow_unicode=True), encoding="utf-8")
    p.ops.mark_feedback_exported([q["feedback_id"] for q in new])
    typer.echo(f"exported {len(new)} new question(s) to {out} ({len(existing or []) + len(new)} total)")


@app.command("llm-check")
def llm_check() -> None:
    """Show which LLM provider is configured and make one small call to prove it answers (exit 1 if not)."""
    import time

    from pydantic import BaseModel

    from kp.common.settings import get_settings
    from kp.llm.gateway import LLMGateway
    from kp.store.ops import OpsStore

    s = get_settings()
    try:
        gw = LLMGateway(s, OpsStore(s.ops_url()))
    except ValueError as exc:  # misconfigured provider
        typer.echo(f"FAILED: {exc}")
        raise typer.Exit(code=1) from exc
    _print(gw.describe())
    if not gw.online:
        typer.echo("KP_LLM_MODEL is empty: the platform runs offline with deterministic heuristics.")
        return

    class Pong(BaseModel):
        ok: bool

    t0 = time.perf_counter()
    r = gw.complete("ping", {"nonce": str(time.time_ns())}, Pong, fallback=lambda: Pong(ok=False))
    if r.model == "fallback-after-error" or not r.value.ok:
        typer.echo(f"FAILED: {gw.last_error or 'the model did not answer with ok=true'}")
        raise typer.Exit(code=1)
    typer.echo(f"OK: {gw.provider_name} / {gw.model_name} answered in {time.perf_counter() - t0:.1f}s")


@app.command("eval")
def eval_(ws: str, pack: str = "commerce", execute: bool | None = None,
          min_auto_precision: float = 0.0, min_table_recall: float = 0.0,
          output: Path | None = None) -> None:
    """Score the workspace against the pack's gold sets. Non-zero exit if below thresholds (for CI)."""
    from kp.evals.runner import run_evals

    rep = run_evals(_platform(), ws, pack, execute)
    if output:
        output.write_text(json.dumps(rep, indent=2, default=str))
    m, rl, rt = rep.get("mapping", {}), rep.get("relationships", {}), rep.get("retrieval", {})
    typer.echo(f"model: {rep['llm_model']} via {rep['llm_provider']}")
    typer.echo(f"mapping       auto precision {m.get('auto_precision')}  auto coverage {m.get('auto_coverage')}  "
               f"top-1 incl. review {m.get('top1_accuracy')}  (gold {m.get('gold')})")
    typer.echo(f"relationships precision {rl.get('precision')}  recall {rl.get('recall')}")
    typer.echo(f"retrieval     table recall {rt.get('mean_table_recall')}  full context {rt.get('full_context_rate')}"
               f"  extra tables/question {rt.get('mean_extra_tables')}"
               + (f"  execution accuracy {rt['execution_accuracy']}" if "execution_accuracy" in rt else ""))
    failed = []
    if (m.get("auto_precision") or 0) < min_auto_precision:
        failed.append(f"auto precision {m.get('auto_precision')} < {min_auto_precision}")
    if (rt.get("mean_table_recall") or 0) < min_table_recall:
        failed.append(f"table recall {rt.get('mean_table_recall')} < {min_table_recall}")
    if failed:
        typer.echo("EVAL GATE FAILED: " + "; ".join(failed), err=True)
        raise typer.Exit(1)


@app.command()
def demo(ws: str = "demo", fresh: bool = True) -> None:
    """One command: generate data, create a workspace with 3 very different sources, run everything, evaluate."""
    import shutil

    from kp.common.settings import get_settings

    s = get_settings()
    if fresh and s.state_dir.exists():
        shutil.rmtree(s.state_dir)
    if not (ROOT / "datasets" / "acme" / "acme_oltp.db").exists():
        datasets()
    p = _platform()
    p.create_workspace(ws, "Demo workspace")
    p.install_pack(ws, "commerce")
    p.add_source(ws, "acme", "sql", {"url": f"sqlite:///{(ROOT / 'datasets/acme/acme_oltp.db').resolve()}"})
    p.add_source(ws, "marketplace", "csv", {"path": str((ROOT / "datasets/marketplace").resolve())})
    p.add_source(ws, "policies", "documents", {"path": str((ROOT / "datasets/docs").resolve())})
    report = p.run(ws)
    for st in report.stages:
        typer.echo(f"  {st.stage:<28} {st.seconds:>7.2f}s  {st.details}")
    typer.echo("")
    eval_(ws)
    typer.echo("\nNext: `kp serve` then open http://localhost:8000/review (key: kp-dev-steward)")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000, workers: int = 1) -> None:
    """Run the REST API and review UI."""
    import uvicorn

    uvicorn.run("kp.service.app:app", host=host, port=port, workers=workers)


@app.command()
def mcp() -> None:
    """Run the Context MCP server (stdio by default; KP_MCP_TRANSPORT=streamable-http for remote)."""
    from kp.mcp_server.server import main as mcp_main

    mcp_main()


@app.command()
def worker(name: str = "graph-writer") -> None:
    """Long-running consumer for Kafka mode: `kp worker graph-writer`."""
    import time

    p = _platform()
    if name != "graph-writer":
        raise typer.BadParameter("only graph-writer is a standalone worker today")
    typer.echo("graph-writer consuming kp.graph_events (Ctrl+C to stop)")
    while True:
        n = p.bus.consume("kp.graph_events", "graph-writer", p.writer.handle, idle_timeout_s=2.0)
        if n == 0:
            time.sleep(1)


@app.command("pack-draft")
def pack_draft(ws: str, name: str, sources: str | None = None, extend: str | None = None,
               out: Path | None = None) -> None:
    """Draft a domain pack (ontology + glossary skeleton) from a workspace's graph for a human to refine.
    --extend <pack> keeps an installed pack and only adds what is new."""
    from kp.packs.builder import draft_pack, render_report, write_pack
    from kp.packs.loader import find_pack

    p = _platform()
    existing = find_pack(p.settings.packs_dir, extend) if extend else None
    draft = draft_pack(p.graph, ws, name, p.abbreviations(ws), sources=sources.split(",") if sources else None,
                       existing=existing)
    target = write_pack(draft, out or (Path(p.settings.packs_dir) / name))
    typer.echo(render_report(draft["report"]))
    typer.echo(f"\nwritten to {target}; review DRAFT_REPORT.md there, then `kp pack-install {ws} {name}`")


@app.command("key-create")
def key_create(principal_id: str, role: str, workspaces: str = "*",
               keys_file: Path = Path("api_keys.yaml"),
               row_filter: Annotated[list[str] | None, typer.Option(
                   help="table=predicate, repeatable, e.g. sls_ord_hdr=\"chnl_cd = 'WEB'\"")] = None,
               pii: Annotated[str, typer.Option(help="block (default) or mask personal data for this key")] = "block"
               ) -> None:
    """Create an API key. Only its hash is stored; the key is shown once. Row filters and masking are
    policies attached to the key."""
    from kp.governance.rbac import new_key_entry

    policies: dict[str, Any] = {"pii": pii}
    if row_filter:
        policies["row_filters"] = dict(rf.split("=", 1) for rf in row_filter)
    key, entry = new_key_entry(principal_id, role, workspaces.split(","), policies)
    data = yaml.safe_load(keys_file.read_text()) if keys_file.exists() else {}
    data.update(entry)
    keys_file.write_text(yaml.safe_dump(data))
    typer.echo(f"key for {principal_id} ({role}): {key}\nstored hash in {keys_file}; set KP_API_KEYS_FILE={keys_file}")


if __name__ == "__main__":
    app()
