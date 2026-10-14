"""Two-stage, graph-aware mapping of physical assets/fields to a domain pack's ontology.

Stage 1 (retrieve): score every candidate concept with embedding similarity + vocabulary overlap, then
         add graph evidence ("GraphRAG"):
           * the field's asset is mapped to entity E          -> boost E's attributes
           * the field REFERENCES a key whose asset maps to E -> boost E's key attribute
           * the field is a pure pass-through of a mapped field (lineage) -> boost that concept
Stage 2 (decide): an LLM picks one candidate with a calibrated confidence (deterministic fallback offline).
Routing:  confidence >= auto threshold -> MAPPED_TO edge (auto_accepted)
          review floor <= confidence    -> human review queue
          below floor                    -> left unmapped"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel

from kp.common.events import Event, edge, edge_delete
from kp.common.text import humanize, tokens
from kp.common.urn import parse_urn
from kp.graph import queries as q
from kp.graph.base import GraphStore, Vertex
from kp.learning.reviews import Exemplars
from kp.llm.embeddings import Embedder
from kp.llm.gateway import LLMGateway
from kp.packs.loader import DomainPack
from kp.store.ops import OpsStore

PRODUCER = "mapping-engine"
_PLAIN_COLUMN = re.compile(r'^[A-Za-z0-9_."]+$')
GENERIC = {"id", "code", "number", "flag", "date", "name", "amount"}


class MappingDecision(BaseModel):
    concept_id: str | None
    confidence: float
    rationale: str = ""


@dataclass
class Candidate:
    concept_id: str
    urn: str
    score: float
    signals: dict[str, float] = field(default_factory=dict)


@dataclass
class MappingReport:
    auto_accepted: int = 0
    sent_to_review: int = 0
    unmapped: int = 0
    kept_human: int = 0
    mentions: int = 0


class MappingEngine:
    def __init__(self, graph: GraphStore, gateway: LLMGateway, embedder: Embedder, ops: OpsStore,
                 publish: Callable[[list[Event]], None], drain: Callable[[], None],
                 auto_threshold: float, review_floor: float, exemplars: Exemplars | None = None) -> None:
        self.graph, self.gateway, self.embedder, self.ops = graph, gateway, embedder, ops
        self.publish, self.drain = publish, drain
        self.auto, self.floor = auto_threshold, review_floor
        self.exemplars = exemplars or Exemplars([])  # human decisions from earlier runs, used as evidence
        # Dense embedders (sentence-transformers) put every text in a narrow cone: cosines of ~0.55-0.65 for
        # everything, so the gap between the right concept and the rest shrinks and confidence collapses. Centring
        # on the mean of the pack's concept catalogue restores the contrast; the hashing embedder's mean is ~0, so
        # it is a no-op there. Embeddings are batched and cached by text: one encode per run, not one per field.
        self._centre: np.ndarray | None = None
        self._cache: dict[str, np.ndarray] = {}

    def _embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.embedder.embed(missing)
            if self._centre is not None:
                vecs = vecs - self._centre
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.clip(norms, 1e-9, None)
            for t, v in zip(missing, vecs, strict=True):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts])

    # -- concept catalogue -------------------------------------------------------------------------
    def _catalogue(self, ws: str, pack: DomainPack) -> tuple[list[dict[str, Any]], np.ndarray]:
        concepts = []
        for c in pack.concepts():
            words = " ".join([c["name"], *c["synonyms"]])
            ent = c["entity"]
            text = f"{ent} {words} {c['description']}" if c["kind"] == "attribute" else f"{words} {c['description']}"
            concepts.append({**c, "urn": pack.concept_urn(ws, c["id"]), "text": humanize(text),
                             "vocab": set(tokens(words + (" " + ent if c["kind"] == "attribute" else "")))})
        raw = self.embedder.embed([c["text"] for c in concepts])
        centre = raw.mean(axis=0)
        # measured on the commerce catalogue: hashing 0.28, bge-small 0.77; anything in a narrow cone gets centred
        self._centre = centre if float(np.linalg.norm(centre)) > 0.5 else None
        self._cache = {}
        return concepts, self._embed([c["text"] for c in concepts])

    # -- public --------------------------------------------------------------------------------
    def run(self, ws: str, pack: DomainPack, abbr: dict[str, str]) -> MappingReport:
        report = MappingReport()
        concepts, cvecs = self._catalogue(ws, pack)
        entities = [i for i, c in enumerate(concepts) if c["kind"] == "entity"]
        attrs = [i for i, c in enumerate(concepts) if c["kind"] == "attribute"]
        by_id = {c["id"]: c for c in concepts}

        assets = [a for a in self.graph.vertices("Asset", ws) if a.get("asset_type") != "document"]
        self._asset_entity: dict[str, tuple[str, float]] = {}
        self._field_concept: dict[str, tuple[str, float]] = {}
        # one batched encode for every asset and field text of the run (the per-field lookups then hit the cache)
        texts = []
        for a in assets:
            texts.append(self._asset_text(a, abbr)[0])
            texts.extend(self._field_text(a, f, abbr) for f in q.fields_of(self.graph, a.urn))
        if texts:
            self._embed(texts)
        # Stage A: assets -> entities. Drain so asset mappings become graph evidence for fields.
        for a in assets:
            cands = self._asset_candidates(a, abbr, concepts, cvecs, entities, attrs)
            decision = self._map_one(ws, a, cands, by_id, report, abbr)
            if decision:
                self._asset_entity[a.urn] = decision
        self.drain()
        # Stage B: fields of base assets first, then derived assets (so lineage evidence exists).
        ordered = sorted(assets, key=lambda a: bool(self.graph.out_edges(a.urn, "DERIVED_FROM")))
        for derived in (False, True):
            for a in ordered:
                if bool(self.graph.out_edges(a.urn, "DERIVED_FROM")) != derived:
                    continue
                for f in q.fields_of(self.graph, a.urn):
                    cands = self._field_candidates(a, f, abbr, concepts, cvecs, attrs, by_id)
                    decision = self._map_one(ws, f, cands, by_id, report, abbr, asset=a)
                    if decision:
                        self._field_concept[f.urn] = decision
            self.drain()
        report.mentions = self._link_documents(ws, concepts, cvecs)
        self.drain()
        return report

    # -- stage 1 -------------------------------------------------------------------------------
    def _asset_text(self, a: Vertex, abbr: dict[str, str]) -> tuple[str, set[str]]:
        names = humanize(a.get("name"), abbr)
        text = f"{names} {a.get('business_name', '')} {a.get('description', '')}"
        return humanize(text, abbr), set(tokens(a.get("name"), abbr))

    @staticmethod
    def _field_text(a: Vertex, f: Vertex, abbr: dict[str, str]) -> str:
        return humanize(f"{a.get('name')} {f.get('name')} {f.get('business_name', '')} {f.get('description', '')}",
                        abbr)

    def _intrinsic(self, a: Vertex, f: Vertex, abbr: dict[str, str], concepts: list[dict], cvecs: np.ndarray,
                   idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Name/description evidence only (no graph): similarity and vocabulary overlap per attribute."""
        fset = set(tokens(f.get("name"), abbr))
        specific = fset - GENERIC
        sims = cvecs[idx] @ self._embed([self._field_text(a, f, abbr)])[0]
        overlap = np.array([(len(fset & concepts[i]["vocab"]) / max(len(fset), 1)
                             + (len(specific & concepts[i]["vocab"]) / len(specific) if specific else 0)) / 2
                            for i in idx], dtype=np.float32)
        return sims, overlap

    def _asset_candidates(self, a: Vertex, abbr: dict[str, str], concepts: list[dict], cvecs: np.ndarray,
                          idx: list[int], attr_idx: list[int]) -> list[Candidate]:
        text, vocab = self._asset_text(a, abbr)
        vec = self._embed([text])[0]
        sims = cvecs[idx] @ vec
        # Field evidence: which entity's attributes do this asset's fields look like?
        fields = q.fields_of(self.graph, a.urn)
        ent_of_attr = [concepts[i]["entity"] for i in attr_idx]
        coverage: dict[str, float] = {}
        pk_hits: dict[str, float] = {}
        for f in fields:
            fs, fo = self._intrinsic(a, f, abbr, concepts, cvecs, attr_idx)
            fscore = 0.5 * fs + 0.5 * fo
            best_per_entity: dict[str, float] = {}
            for k, ent in enumerate(ent_of_attr):
                best_per_entity[ent] = max(best_per_entity.get(ent, 0.0), float(fscore[k]))
            for ent, v in best_per_entity.items():
                coverage[ent] = coverage.get(ent, 0.0) + max(v, 0.0) / max(len(fields), 1)
            prof = f.get("profile") or {}
            if f.get("is_primary_key") or (f.get("ordinal") == 0 and prof.get("distinct_ratio", 0) >= 0.99):
                top = int(np.argmax(fscore))
                if concepts[attr_idx[top]]["key"]:
                    pk_hits[ent_of_attr[top]] = 1.0
        max_cov = max(coverage.values(), default=0.0) or 1.0
        out = []
        for j, i in enumerate(idx):
            c = concepts[i]
            overlap = min(len(vocab & c["vocab"]) / max(len(vocab - GENERIC), 1), 1.0)
            name = 0.6 * float(sims[j]) + 0.4 * overlap
            cov = coverage.get(c["id"], 0.0) / max_cov
            pk = pk_hits.get(c["id"], 0.0)
            score = 0.45 * name + 0.4 * cov + 0.25 * pk
            out.append(Candidate(c["id"], c["urn"], score, {"similarity": float(sims[j]), "vocabulary": overlap,
                                                             "field_coverage": round(cov, 3), "key_match": pk}))
        return sorted(out, key=lambda c: -c.score)[:6]

    def _field_candidates(self, a: Vertex, f: Vertex, abbr: dict[str, str], concepts: list[dict],
                          cvecs: np.ndarray, idx: list[int], by_id: dict[str, dict]) -> list[Candidate]:
        prof = f.get("profile") or {}
        sims, overlaps = self._intrinsic(a, f, abbr, concepts, cvecs, idx)

        asset_map = q.accepted_mapping(self.graph, a.urn)
        if asset_map:
            asset_entity, asset_weight = asset_map[0].get("concept_id"), 1.0
        elif a.urn in self._asset_entity:  # proposed but awaiting review: weaker evidence
            asset_entity, asset_weight = self._asset_entity[a.urn][0], self._asset_entity[a.urn][1]
        else:
            asset_entity, asset_weight = None, 0.0
        related = set()
        if asset_entity:
            ent_urn = next((c["urn"] for c in concepts if c["id"] == asset_entity), None)
            for e in self.graph.out_edges(ent_urn, "RELATED_TO") if ent_urn else []:
                related.add(parse_urn(e.dst).path)
        fk_entity = None
        for e in self.graph.out_edges(f.urn, "REFERENCES"):
            tgt_asset = q.asset_of(self.graph, e.dst)
            if tgt_asset == a.urn:
                continue  # self-reference (parent_id, manager_id): a hierarchy pointer, not this row's key
            m = q.accepted_mapping(self.graph, tgt_asset) if tgt_asset else None
            if m:
                fk_entity = m[0].get("concept_id")
            elif tgt_asset in self._asset_entity:
                fk_entity = self._asset_entity[tgt_asset][0]
        lineage_concept, lineage_weight = None, 0.0
        src = self.graph.out_edges(f.urn, "DERIVED_FROM")
        # only a plain column copy keeps its meaning; SUM(x), x * y, CASE ... produce something new
        if len(src) == 1 and _PLAIN_COLUMN.match(str(src[0].props.get("transform") or "")):
            m = q.accepted_mapping(self.graph, src[0].dst)
            if m:
                lineage_concept, lineage_weight = m[0].get("concept_id"), 1.0
            elif src[0].dst in self._field_concept:
                lineage_concept, lineage_weight = self._field_concept[src[0].dst]
        # derived assets (facts, dimensions, reports) mix several entities: asset-level evidence is weaker
        if self.graph.out_edges(a.urn, "DERIVED_FROM"):
            asset_weight *= 0.5
        ftoks = tokens(f.get("name"), abbr)

        out = []
        for j, i in enumerate(idx):
            c = concepts[i]
            overlap = float(overlaps[j])
            signals = {"similarity": float(sims[j]), "vocabulary": overlap}
            score = 0.45 * float(sims[j]) + 0.35 * overlap
            if len(self.exemplars):  # what stewards decided for fields named like this one
                delta, sig = self.exemplars.evidence(ftoks, asset_entity, c["id"])
                if sig:
                    score += delta
                    signals[sig] = 1
            if asset_entity and c["entity"] == asset_entity:
                score += 0.35 * asset_weight
                signals["same_entity_as_asset"] = 1
            elif asset_entity and c["entity"] in related:
                score += 0.04
            elif asset_entity and c["entity"] != fk_entity and c["id"] != lineage_concept:
                score -= 0.08 * asset_weight
            if fk_entity and c["entity"] == fk_entity and c["key"]:
                score += 0.6
                signals["references_key_of"] = 1
            if lineage_concept and c["id"] == lineage_concept:
                score += 0.6 * max(lineage_weight, 0.6)
                signals["lineage_passthrough"] = 1
            if c["key"] and not (f.get("is_primary_key") or prof.get("distinct_ratio", 0) > 0.95 or fk_entity):
                score -= 0.1
            if prof.get("pattern") == "date" and not ({"date", "timestamp"} & c["vocab"] or "date" in c["id"]):
                score -= 0.2
            out.append(Candidate(c["id"], c["urn"], score, signals))
        return sorted(out, key=lambda c: -c.score)[:6]

    # -- stage 2 + routing ---------------------------------------------------------------------
    @staticmethod
    def _calibrate(cands: list[Candidate]) -> float:
        if not cands:
            return 0.0
        top = cands[0].score
        second = cands[1].score if len(cands) > 1 else 0.0
        margin = (top - second) / max(abs(top), 1e-6)
        strength = min(max(top, 0.0) / 1.0, 1.0)
        return round(min(0.99, max(0.0, 0.15 + 0.45 * strength + 0.9 * margin)), 3)

    def _map_one(self, ws: str, subject: Vertex, cands: list[Candidate], by_id: dict[str, dict],
                 report: MappingReport, abbr: dict[str, str], asset: Vertex | None = None
                 ) -> tuple[str, float] | None:
        approved = [e for e in self.graph.out_edges(subject.urn, "MAPPED_TO") if e.props.get("status") == "approved"]
        if approved:
            report.kept_human += 1
            c = self.graph.get(approved[0].dst)
            return (c.get("concept_id"), 1.0) if c else None
        if not cands:
            report.unmapped += 1
            return None

        def fallback() -> MappingDecision:
            return MappingDecision(concept_id=cands[0].concept_id, confidence=self._calibrate(cands),
                                   rationale="offline: highest combined similarity + graph evidence")

        prof = subject.get("profile") or {}
        variables = {
            "field_name": subject.get("name"), "field_type": subject.get("data_type", subject.label),
            "asset_name": asset.get("name") if asset else subject.get("name"),
            "field_human": humanize(subject.get("name"), abbr),
            "field_description": subject.get("description", ""),
            "samples": "(hidden)" if prof.get("sensitivity") == "pii" else ", ".join(prof.get("top_values", [])[:5]),
            "asset_concept": (q.accepted_mapping(self.graph, asset.urn) or (None, {}))[0].get("concept_id")
            if asset and q.accepted_mapping(self.graph, asset.urn) else "(unknown)",
            "graph_evidence": "; ".join(f"{c.concept_id}: {sorted(k for k in c.signals if c.signals[k] == 1)}"
                                        for c in cands if any(v == 1 for v in c.signals.values())) or "(none)",
            "candidates": "\n".join(f"- {c.concept_id} | {by_id[c.concept_id]['name']} | "
                                    f"{by_id[c.concept_id]['description']}" for c in cands),
        }
        res = self.gateway.complete("choose_mapping", variables, MappingDecision, fallback=fallback)
        d = res.value
        chosen = next((c for c in cands if c.concept_id == d.concept_id), None)
        # an earlier run's auto-accepted edges are ours to revise; a steward's approval never is (handled above)
        previous = [e for e in self.graph.out_edges(subject.urn, "MAPPED_TO")
                    if e.props.get("status") == "auto_accepted"]
        if chosen is None or d.confidence < self.floor:
            self._retract(ws, subject.urn, previous, keep=None)
            report.unmapped += 1
            return None
        evidence = {"signals": chosen.signals, "rationale": d.rationale, **res.provenance}
        if d.confidence >= self.auto:
            self._retract(ws, subject.urn, previous, keep=chosen.urn)
            self.publish([edge(ws, PRODUCER, subject.urn, "MAPPED_TO", chosen.urn, confidence=d.confidence,
                               status="auto_accepted", method=f"two_stage:{res.model}", evidence=evidence)])
            # a proposal left in the queue by an earlier, less confident run is now settled
            self.ops.close_pending(ws, "mapping", subject.urn, by=PRODUCER, final_urn=chosen.urn,
                                   note=f"auto-accepted at {d.confidence}")
            report.auto_accepted += 1
        else:
            if any(e.dst == chosen.urn for e in previous):
                # the same answer as before, just less sure this time: keep what is in the graph, don't flip-flop
                report.auto_accepted += 1
                return chosen.concept_id, d.confidence
            self._retract(ws, subject.urn, previous, keep=None)
            alts = [{"concept_id": c.concept_id, "urn": c.urn, "score": round(c.score, 3)} for c in cands[:4]]
            self.ops.create_review(ws, "mapping", subject.urn, chosen.urn, d.confidence, evidence, alts)
            report.sent_to_review += 1
        return chosen.concept_id, d.confidence

    def _retract(self, ws: str, subject_urn: str, previous: list, keep: str | None) -> None:
        """Remove auto-accepted MAPPED_TO edges that this run no longer stands behind."""
        stale = [e for e in previous if e.dst != keep]
        if stale:
            self.publish([edge_delete(ws, PRODUCER, subject_urn, "MAPPED_TO", e.dst) for e in stale])

    # -- documents -----------------------------------------------------------------------------
    def _link_documents(self, ws: str, concepts: list[dict], cvecs: np.ndarray, threshold: float = 0.22) -> int:
        n = 0
        for a in self.graph.vertices("Asset", ws):
            if a.get("asset_type") != "document":
                continue
            chunks = q.fields_of(self.graph, a.urn)
            if not chunks:
                continue
            vecs = self._embed([f"{c.get('heading', '')} {c.get('text', '')}" for c in chunks])
            sims = vecs @ cvecs.T
            events = []
            for ci, c in enumerate(chunks):
                for j in np.argsort(-sims[ci])[:3]:
                    if sims[ci, j] >= threshold:
                        events.append(edge(ws, PRODUCER, c.urn, "MENTIONS", concepts[j]["urn"],
                                           score=round(float(sims[ci, j]), 3)))
            self.publish(events)
            n += len(events)
        return n
