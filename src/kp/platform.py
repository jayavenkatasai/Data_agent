"""Wires the platform together from Settings and runs the pipeline stages.

Every stage communicates through the event bus; only the Graph Writer mutates the graph. In memory
mode the writer is drained between stages; in Kafka mode `kp worker graph-writer` runs continuously."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from kp.bus.base import EventBus
from kp.changes import alerts
from kp.changes.detector import diff as detect_changes
from kp.common.events import TOPIC_GRAPH_EVENTS, Event, edge, vertex, vertex_delete
from kp.common.observability import get_logger, log, span
from kp.common.secrets import SecretBox, load_key
from kp.common.settings import Settings, get_settings
from kp.common.text import DEFAULT_ABBREVIATIONS, tokens
from kp.common.urn import make_urn, parse_urn
from kp.connectors.base import Connector, ConnectorContext, build_connector
from kp.enrichment.service import EnrichmentService
from kp.graph import queries as q
from kp.graph.base import GraphStore
from kp.graph.writer import GraphWriter
from kp.learning.reviews import Calibration, Exemplars, calibrate
from kp.lineage.sql_lineage import parse_lineage
from kp.llm.embeddings import Embedder, build_embedder
from kp.llm.gateway import LLMGateway, PromptRegistry
from kp.mapping.engine import MappingEngine
from kp.packs.loader import DomainPack, find_pack
from kp.profiling.profiler import profile_column
from kp.profiling.relationships import FieldInfo, infer
from kp.quality import signals as quality
from kp.search.base import SearchIndex
from kp.search.indexer import index_workspace
from kp.store.ops import OpsStore
from kp.usage.query_log import join_confidence, parse_usage

logger = get_logger(__name__)


@dataclass
class StageResult:
    stage: str
    seconds: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunReport:
    workspace: str
    stages: list[StageResult] = field(default_factory=list)
    on_stage: Callable[[str, float, dict[str, Any]], None] | None = None  # progress hook (the app's job status)

    def add(self, stage: str, t0: float, **details: Any) -> None:
        self.stages.append(StageResult(stage, round(time.perf_counter() - t0, 3), details))
        if self.on_stage is not None:
            self.on_stage(stage, self.stages[-1].seconds, details)

    def as_dict(self) -> dict[str, Any]:
        return {"workspace": self.workspace, "stages": [asdict(s) for s in self.stages]}


class Platform:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = s = settings or get_settings()
        s.state_dir.mkdir(parents=True, exist_ok=True)
        self.ops = OpsStore(s.ops_url())
        self.secrets = SecretBox(load_key(s.state_dir, s.secret_key))  # source credentials at rest
        self.bus: EventBus = self._make_bus()
        self.graph: GraphStore = self._make_graph()
        self.embedder: Embedder = build_embedder(s)
        self.search: SearchIndex = self._make_search()
        self.writer = GraphWriter(self.bus, self.graph)
        self._connectors: dict[tuple[str, str], Connector] = {}
        self._packs: dict[str, DomainPack] = {}

    # -- backends --------------------------------------------------------------------------------
    def _make_bus(self) -> EventBus:
        if self.settings.bus_backend == "kafka":
            from kp.bus.kafka import KafkaBus
            return KafkaBus(self.settings.kafka_bootstrap)
        from kp.bus.memory import MemoryBus
        return MemoryBus()

    def _make_graph(self) -> GraphStore:
        if self.settings.graph_backend == "gremlin":
            from kp.graph.gremlin import GremlinGraph
            return GremlinGraph(self.settings.gremlin_url)
        from kp.graph.memory import MemoryGraph
        return MemoryGraph(self.settings.state_dir / "graph.json")

    def _make_search(self) -> SearchIndex:
        if self.settings.search_backend == "opensearch":
            from kp.search.opensearch import OpenSearchIndex
            dim = getattr(self.embedder, "dim", 0) or len(self.embedder.embed(["probe"])[0])
            return OpenSearchIndex(self.settings.opensearch_url, dim)
        from kp.search.memory import MemorySearch
        return MemorySearch(self.settings.state_dir / "search")

    # -- plumbing --------------------------------------------------------------------------------
    def publish(self, events: list[Event]) -> None:
        for ev in events:
            self.bus.publish(TOPIC_GRAPH_EVENTS, ev.key, ev.to_bytes())
        self.bus.flush()

    def drain(self) -> None:
        """Apply everything published so far before the next stage reads the graph.

        In Kafka mode the pipeline process joins the `graph-writer` consumer group and consumes until idle,
        so stages always read their predecessors' writes (read-your-writes). Still exactly one logical
        writer: every instance in the group runs the same validated GraphWriter."""
        self.writer.drain()

    def packs_for(self, ws: str) -> list[DomainPack]:
        w = self.ops.workspace(ws)
        out = []
        for ref in (w or {}).get("packs", []):
            name = ref.split("@")[0]
            if name not in self._packs:
                self._packs[name] = self.find_pack(name)
            out.append(self._packs[name])
        return out

    def find_pack(self, name: str) -> DomainPack:
        """A pack by name: one drafted for a workspace (in the state directory) wins over the shared packs."""
        local = self.settings.local_packs_dir()
        if (local / name / "pack.yaml").exists():
            return find_pack(local, name)
        return find_pack(self.settings.packs_dir, name)

    def available_packs(self) -> list[dict[str, Any]]:
        """Every pack a workspace could install, shared and local, with a short description."""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for folder, origin in ((self.settings.local_packs_dir(), "local"), (self.settings.packs_dir, "shared")):
            if not folder.exists():
                continue
            for d in sorted(folder.iterdir()):
                if (d / "pack.yaml").exists() and d.name not in seen:
                    try:
                        pack = find_pack(folder, d.name)
                    except Exception as e:  # noqa: BLE001 - a broken draft must not hide the others
                        out.append({"name": d.name, "origin": origin, "error": str(e)})
                        continue
                    seen.add(d.name)
                    out.append({"name": pack.name, "version": pack.version, "description": pack.description,
                                "origin": origin, "entities": len(pack.entities), "metrics": len(pack.metrics),
                                "glossary": len(pack.glossary), "rules": len(pack.rules)})
        return out

    def abbreviations(self, ws: str) -> dict[str, str]:
        abbr = dict(DEFAULT_ABBREVIATIONS)
        for p in self.packs_for(ws):
            abbr.update(p.abbreviations)
        return abbr

    def gateway(self, ws: str | None = None) -> LLMGateway:
        dirs = []
        for p in self.packs_for(ws) if ws else []:
            if p.root and (p.root / "prompts").is_dir():
                dirs.append(p.root / "prompts")
        return LLMGateway(self.settings, self.ops, PromptRegistry(dirs))

    # -- workspace setup -------------------------------------------------------------------------
    def create_workspace(self, ws: str, name: str | None = None) -> None:
        self.ops.ensure_workspace(ws, name)

    def install_pack(self, ws: str, pack_name: str) -> DomainPack:
        pack = self.find_pack(pack_name)
        self.publish(list(pack.install_events(ws)))
        self.drain()
        self.ops.add_pack(ws, pack.ref)
        self._packs[pack.name] = pack
        return pack

    def reload_pack(self, ws: str, pack_name: str) -> DomainPack:
        """Re-read a pack from disk after its files changed (a metric added from the application) and upsert
        its concepts into the workspace; vertices keep their URNs, so mappings and reviews are untouched."""
        self._packs.pop(pack_name, None)
        pack = self.find_pack(pack_name)
        self.publish(list(pack.install_events(ws)))
        self.drain()
        self.ops.add_pack(ws, pack.ref)
        self._packs[pack.name] = pack
        self.graph.save()
        return pack

    def add_source(self, ws: str, name: str, connector_type: str, config: dict[str, Any]) -> None:
        conn = build_connector(connector_type, ConnectorContext(ws, name), config)
        conn.test_connection()
        self.ops.upsert_source(ws, name, connector_type, self.secrets.seal(config))
        self._connectors[(ws, name)] = conn

    def test_source(self, ws: str, name: str, connector_type: str, config: dict[str, Any]) -> None:
        """Connect once and raise with the driver's message when it fails; nothing is stored."""
        build_connector(connector_type, ConnectorContext(ws, name), config).test_connection()

    def sources(self, ws: str) -> list[dict[str, Any]]:
        """The workspace's sources with their plaintext configs (callers mask before showing them)."""
        out = []
        for src in self.ops.list_sources(ws):
            row = dict(src)
            row["config"] = self.secrets.open(src["config"])
            out.append(row)
        return out

    def remove_source(self, ws: str, name: str) -> int:
        """Forget a source: its vertices and edges leave the graph, its row leaves the ops database.
        Returns the number of vertices deleted."""
        src_urn = make_urn(ws, name)
        doomed = [v.urn for v in self.graph.vertices(None, ws)
                  if v.urn == src_urn or v.get("source") == name or v.urn.startswith(src_urn + ":")]
        if doomed:
            self.publish([vertex_delete(ws, f"source.{name}", u) for u in doomed])
            self.drain()
            self.graph.save()
        self.ops.delete_source(ws, name)
        self._connectors.pop((ws, name), None)
        return len(doomed)

    def connector(self, ws: str, name: str) -> Connector:
        if (ws, name) not in self._connectors:
            src = next((s for s in self.ops.list_sources(ws) if s["name"] == name), None)
            if src is None:
                raise KeyError(f"source {name!r} not found in workspace {ws!r}")
            self._connectors[(ws, name)] = build_connector(src["connector"], ConnectorContext(ws, name),
                                                           self.secrets.open(src["config"]))
        return self._connectors[(ws, name)]

    # -- pipeline --------------------------------------------------------------------------------
    def ingest(self, ws: str, source: str, report: RunReport | None = None) -> RunReport:
        report = report or RunReport(ws)
        conn = self.connector(ws, source)
        abbr = self.abbreviations(ws)

        t0 = time.perf_counter()
        with span("stage.discover", source=source):
            events = list(conn.discover())
            changes = detect_changes(self.graph, conn.source_urn, events)
            self.publish(events)
            # what the source no longer has leaves the graph (edges go with it); the change log keeps the history
            dropped = [c for c in changes if c.kind == "dropped"]
            self.publish([vertex_delete(ws, f"connector.{conn.type_name}", c.urn) for c in dropped])
            self.drain()
            if changes:
                self.ops.record_changes(ws, source, [c.as_dict() for c in changes])
                breaking = [c for c in changes if c.breaking]
                for c in breaking:
                    log(logger, logging.WARNING, "breaking schema change", source=source, change=c.as_dict())
                url = alerts.webhook_url(self.ops, ws)
                if breaking and url:
                    alerts.send_alert(url, {"workspace": ws, "source": source,
                                            "breaking": [c.as_dict() for c in breaking]})
        report.add(f"{source}:discover", t0, events=len(events), added=sum(c.kind == "added" for c in changes),
                   dropped=len([c for c in changes if c.kind == "dropped"]),
                   retyped=sum(c.kind == "retyped" for c in changes), breaking=sum(c.breaking for c in changes))

        t0 = time.perf_counter()
        n_lin = self._lineage(ws, conn)
        report.add(f"{source}:lineage", t0, edges=n_lin)

        if conn.tabular:
            t0 = time.perf_counter()
            n_prof = self._profile(ws, conn, abbr)
            report.add(f"{source}:profile", t0, fields=n_prof)
            t0 = time.perf_counter()
            auto, review = self._relationships(ws, conn, abbr)
            report.add(f"{source}:relationships", t0, inferred_auto=auto, sent_to_review=review)
            t0 = time.perf_counter()
            usage = self._usage(ws, conn)
            if usage:
                report.add(f"{source}:usage", t0, **usage)
        self.ops.upsert_source(ws, source, conn.type_name, conn.config)
        return report

    def _usage(self, ws: str, conn: Connector) -> dict[str, int] | None:
        """Query history -> how often each table is used, which tables go together, and observed join keys."""
        statements = list(conn.query_history())
        if not statements:
            return None
        usage = parse_usage(statements, conn.sql_dialect)
        by_name = {}
        for a in self._assets_of_source(conn):
            if a is not None:
                by_name[str(a.get("qualified_name")).lower()] = a
                by_name[str(a.get("name")).lower()] = a
        events: list[Event] = []
        for table, n in usage.tables.items():
            a = by_name.get(table)
            if a is None:
                continue
            co = [{"table": t, "count": c} for t, c in usage.co_used(table) if t in by_name]
            events.append(vertex(ws, "usage.query-log", a.urn, "Asset", query_count=n, co_used_with=co))
        new_refs = 0
        for (left, right), n in usage.joins.items():
            la, ra = by_name.get(left[0]), by_name.get(right[0])
            if la is None or ra is None:
                continue
            lf = next((f for f in q.fields_of(self.graph, la.urn) if f.get("name", "").lower() == left[1]), None)
            rf = next((f for f in q.fields_of(self.graph, ra.urn) if f.get("name", "").lower() == right[1]), None)
            if lf is None or rf is None:
                continue
            known = any(e.dst == rf.urn for e in self.graph.out_edges(lf.urn, "REFERENCES")) or any(
                e.dst == lf.urn for e in self.graph.out_edges(rf.urn, "REFERENCES"))
            if known:
                continue
            # direction: the side that looks like a key (unique) is the referenced one
            lp, rp = lf.get("profile") or {}, rf.get("profile") or {}
            src, dst = (lf, rf) if (rp.get("distinct_ratio", 0) >= lp.get("distinct_ratio", 0)) else (rf, lf)
            events.append(edge(ws, "usage.query-log", src.urn, "REFERENCES", dst.urn, origin="inferred",
                               confidence=join_confidence(n),
                               evidence={"source": "query_log", "observed_in_queries": n}))
            new_refs += 1
        self.publish(events)
        self.drain()
        return {"statements": usage.statements, "unparsed": usage.unparsed, "tables_seen": len(usage.tables),
                "observed_joins": len(usage.joins), "new_join_keys": new_refs}

    def _assets_of_source(self, conn: Connector) -> list:
        return [self.graph.get(e.dst) for e in self.graph.out_edges(conn.source_urn, "HAS_ASSET")]

    def _lineage(self, ws: str, conn: Connector) -> int:
        schema: dict[str, dict[str, str]] = {}
        for a in self._assets_of_source(conn):
            if a:
                schema[a.get("qualified_name")] = {f.get("name"): str(f.get("data_type", "TEXT"))
                                                    for f in q.fields_of(self.graph, a.urn)}
        events, producer = [], "lineage.sql-parser"
        for target, sql in conn.statements():
            tgt, rows = parse_lineage(sql, conn.sql_dialect, schema, target=target)
            if not tgt:
                continue
            t_urn = conn.asset_urn(tgt)
            sources = set()
            for r in rows:
                s_asset = conn.asset_urn(r.source_table)
                if self.graph.get(s_asset) is None:
                    continue
                sources.add(s_asset)
                if r.target_column != "*":
                    events.append(edge(ws, producer, conn.field_urn(tgt, r.target_column), "DERIVED_FROM",
                                       conn.field_urn(r.source_table, r.source_column), transform=r.transform))
            for s_asset in sources:
                if s_asset != t_urn:
                    events.append(edge(ws, producer, t_urn, "DERIVED_FROM", s_asset))
        self.publish(events)
        self.drain()
        return len(events)

    def _profile(self, ws: str, conn: Connector, abbr: dict[str, str]) -> int:
        n = 0
        per_asset: list[tuple[Any, quality.AssetQuality]] = []
        for a in self._assets_of_source(conn):
            if a is None:
                continue
            try:
                rows = conn.sample(a.get("qualified_name"), 2000)
            except Exception as exc:  # noqa: BLE001 - one bad asset must not stop the run
                log(logger, logging.WARNING, "profiling failed", asset=a.urn, error=str(exc))
                continue
            events = []
            profiles = []
            for f in q.fields_of(self.graph, a.urn):
                prof = profile_column([r.get(f.get("name")) for r in rows], tokens(f.get("name"), abbr))
                events.append(vertex(ws, "profiler", f.urn, "Field", profile=prof,
                                     sensitivity=prof["sensitivity"]))
                profiles.append((f.get("name"), prof))
                n += 1
            self.publish(events)
            try:
                count = conn.row_count(a.get("qualified_name"))
            except Exception:  # noqa: BLE001 - a count is a nicety
                count = len(rows) if len(rows) < 2000 else None
            per_asset.append((a, quality.summarise(profiles, count)))
        # data-quality signals: compare with the previous run, and with the freshest table of this source
        newest = max((quality._parse_date(qa.last_record_at) for _, qa in per_asset if qa.last_record_at),
                     default=None)
        events = []
        for a, qa in per_asset:
            previous = self.ops.previous_profile(ws, a.urn)
            qa.warnings = quality.compare(qa, previous, source_newest=newest)
            self.ops.record_profile(ws, a.urn, qa.row_count, qa.last_record_at, qa.null_rates)
            events.append(vertex(ws, "profiler", a.urn, "Asset", **qa.as_props()))
            if qa.warnings:
                log(logger, logging.WARNING, "data quality", asset=a.urn, warnings=qa.warnings)
        self.publish(events)
        self.drain()
        return n

    def _relationships(self, ws: str, conn: Connector, abbr: dict[str, str]) -> tuple[int, int]:
        infos: list[FieldInfo] = []
        for a in self._assets_of_source(conn):
            if a is None:
                continue
            for f in q.fields_of(self.graph, a.urn):
                infos.append(FieldInfo(
                    urn=f.urn, asset_urn=a.urn, asset_tokens=tokens(a.get("name"), abbr),
                    name_tokens=tokens(f.get("name"), abbr), profile=f.get("profile") or {},
                    is_pk=bool(f.get("is_primary_key")),
                    has_declared_fk=any(e.props.get("origin") == "declared"
                                        for e in self.graph.out_edges(f.urn, "REFERENCES"))))
        values: dict[str, set] = {}
        for fi in infos:
            if fi.profile.get("pattern") in {"integer", "hex_id", "code"}:
                asset_name = self.graph.get(fi.asset_urn).get("qualified_name")  # type: ignore[union-attr]
                try:
                    values[fi.urn] = conn.column_values(asset_name, self.graph.get(fi.urn).get("name"))  # type: ignore[union-attr]
                except Exception:  # noqa: BLE001
                    continue
        refs = infer(infos, values)
        auto = review = 0
        events = []
        for r in refs:
            if r.confidence >= self.settings.auto_accept_threshold:
                events.append(edge(ws, "relationship-inference", r.src, "REFERENCES", r.dst, origin="inferred",
                                   confidence=r.confidence, evidence=r.evidence))
                auto += 1
            elif r.confidence >= self.settings.review_floor:
                self.ops.create_review(ws, "relationship", r.src, r.dst, r.confidence, r.evidence, [])
                review += 1
        self.publish(events)
        self.drain()
        return auto, review

    def enrich(self, ws: str, report: RunReport | None = None) -> RunReport:
        report = report or RunReport(ws)
        t0 = time.perf_counter()
        svc = EnrichmentService(self.graph, self.gateway(ws), self.publish)
        stats = svc.enrich_workspace(ws, self.abbreviations(ws))
        self.drain()
        report.add("enrich", t0, **stats)
        return report

    def index(self, ws: str, report: RunReport | None = None) -> RunReport:
        report = report or RunReport(ws)
        t0 = time.perf_counter()
        n = index_workspace(ws, self.graph, self.search, self.embedder, self.abbreviations(ws))
        report.add("index", t0, documents=n)
        return report

    def auto_threshold(self, ws: str) -> float:
        """The auto-accept threshold for a workspace: calibrated from reviews when stewards have decided enough."""
        return float(self.ops.get_setting(ws, "auto_accept_threshold", self.settings.auto_accept_threshold))

    def map(self, ws: str, report: RunReport | None = None) -> RunReport:
        report = report or RunReport(ws)
        abbr = self.abbreviations(ws)
        threshold = self.auto_threshold(ws)
        exemplars = Exemplars.from_ops(self.ops, self.graph, ws, lambda s: tokens(s, abbr))
        for pack in self.packs_for(ws):
            t0 = time.perf_counter()
            eng = MappingEngine(self.graph, self.gateway(ws), self.embedder, self.ops, self.publish, self.drain,
                                threshold, self.settings.review_floor, exemplars=exemplars)
            r = eng.run(ws, pack, abbr)
            report.add(f"map:{pack.name}", t0, **asdict(r), threshold=threshold, exemplars=len(exemplars))
        return report

    def calibrate(self, ws: str, *, apply: bool = False, by: str = "calibration",
                  target_precision: float = 0.95) -> Calibration:
        """Measure proposal precision from decided reviews; optionally store the suggested threshold."""
        cal = calibrate(self.ops, ws, self.auto_threshold(ws), self.settings.review_floor,
                        target_precision=target_precision)
        if apply and cal.suggested_threshold is not None:
            self.ops.set_setting(ws, "auto_accept_threshold", cal.suggested_threshold, by)
            self.ops.audit(by, "calibration.applied", workspace_id=ws,
                           details={"threshold": cal.suggested_threshold, "decided": cal.decided})
        return cal

    def run(self, ws: str, progress: Callable[[str, float, dict[str, Any]], None] | None = None) -> RunReport:
        report = RunReport(ws, on_stage=progress)
        for src in self.ops.list_sources(ws):
            self.ingest(ws, src["name"], report)
        self.enrich(ws, report)
        self.map(ws, report)
        self.index(ws, report)  # after mapping so concept usage is searchable
        self.graph.save()
        return report

    # -- human decisions -------------------------------------------------------------------------
    def decide_review(self, ws: str, review_id: str, decision: str, by: str, final_urn: str | None = None,
                      note: str | None = None) -> dict[str, Any]:
        r = self.ops.get_review(review_id)
        if r is None or r["workspace_id"] != ws:
            raise KeyError("review not found")
        if r["status"] != "pending":
            raise ValueError(f"review already {r['status']}")
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be approve or reject")
        target = final_urn or r["candidate_urn"]
        if decision == "approve":
            if target is None or self.graph.get(target) is None:
                raise ValueError("approved target does not exist")
            if parse_urn(target).workspace != ws:
                raise ValueError("target belongs to another workspace")
            if r["kind"] == "mapping":
                ev = edge(ws, f"hitl:{by}", r["subject_urn"], "MAPPED_TO", target, confidence=1.0,
                          status="approved", method="human", reviewer=by, evidence=r["evidence"])
            else:
                ev = edge(ws, f"hitl:{by}", r["subject_urn"], "REFERENCES", target, confidence=1.0,
                          origin="reviewed", reviewer=by, evidence=r["evidence"])
            self.publish([ev])
            self.drain()
        status = "approved" if decision == "approve" else "rejected"
        self.ops.decide_review(review_id, status, by, target if decision == "approve" else None, note)
        self.ops.audit(by, f"review.{status}", workspace_id=ws, resource=r["subject_urn"],
                       details={"review_id": review_id, "target": target, "kind": r["kind"]})
        return {**r, "status": status, "final_urn": target if decision == "approve" else None}

    def stats(self, ws: str) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for v in self.graph.vertices(workspace=ws):
            counts[v.label] = counts.get(v.label, 0) + 1
            for e in self.graph.out_edges(v.urn):
                counts[e.label] = counts.get(e.label, 0) + 1
        return {"graph": counts, "reviews": self.ops.review_counts(ws), "llm": self.ops.llm_usage(),
                "writer": asdict(self.writer.stats)}
