"""Domain packs: an industry's vocabulary as versioned *data*, not code.

    packs/<name>/pack.yaml        name, version, abbreviations, file references
    packs/<name>/ontology.yaml    entities, their attributes, and relations between entities
    packs/<name>/glossary.csv     business terms -> concepts
    packs/<name>/metrics.yaml     optional: metrics as formulas over concepts (the semantic layer)
    packs/<name>/rules.yaml       optional: safety rules (limits, interactions) agents must check
    packs/<name>/prompts/*.yaml   optional prompt overrides tuned for the domain
    packs/<name>/evals/*          gold sets that CI runs for this domain"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from kp.common.events import Event, edge, vertex
from kp.common.urn import make_urn

CONCEPT_REF = re.compile(r"\{([A-Za-z0-9_]+\.[A-Za-z0-9_]+)\}")


class Attribute(BaseModel):
    id: str
    name: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    key: bool = False


class Entity(BaseModel):
    id: str
    name: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    attributes: list[Attribute] = Field(default_factory=list)


class Relation(BaseModel):
    from_: str = Field(alias="from")
    relation: str
    to: str


class Term(BaseModel):
    term: str
    definition: str
    concept: str


class Metric(BaseModel):
    """A business metric defined once as a formula over concepts, e.g. ``SUM({OrderLine.net_amount})``.

    Concept references in braces are resolved to physical columns per source through the mappings, so every
    agent computes the metric the same way. ``filters`` are optional conditions (concept references allowed;
    literal values are hints and may need a source-specific override)."""

    id: str
    name: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    entity: str = ""
    expression: str
    filters: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    unit: str = ""

    @property
    def concept_id(self) -> str:
        return f"Metric.{self.id}"

    @property
    def refs(self) -> list[str]:
        out: list[str] = []
        for text in [self.expression, *self.filters]:
            out.extend(r for r in CONCEPT_REF.findall(text) if r not in out)
        return out


class Rule(BaseModel):
    """A safety rule agents must check before recommending: an upper limit, an interaction or a contraindication."""

    id: str
    kind: Literal["limit", "interaction", "contraindication"]
    subjects: list[str]
    message: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    max: float | None = None
    min: float | None = None
    unit: str = ""
    population: str = ""
    source: str = ""
    url: str = ""

    @property
    def concept_id(self) -> str:
        return f"Rule.{self.id}"


class DomainPack(BaseModel):
    name: str
    version: str
    description: str = ""
    abbreviations: dict[str, str] = Field(default_factory=dict)
    entities: list[Entity]
    relations: list[Relation] = Field(default_factory=list)
    glossary: list[Term] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    references: list[dict] = Field(default_factory=list)
    root: Path | None = None

    @model_validator(mode="after")
    def _check(self) -> DomainPack:
        ids = [e.id for e in self.entities]
        if len(ids) != len(set(ids)):
            raise ValueError(f"pack {self.name}: duplicate entity ids")
        concept_ids = set(ids)
        for e in self.entities:
            attr_ids = [a.id for a in e.attributes]
            if len(attr_ids) != len(set(attr_ids)):
                raise ValueError(f"pack {self.name}: duplicate attributes in {e.id}")
            concept_ids |= {f"{e.id}.{a}" for a in attr_ids}
        for r in self.relations:
            if r.from_ not in ids or r.to not in ids:
                raise ValueError(f"pack {self.name}: relation {r.from_}-{r.relation}->{r.to} has unknown entity")
        metric_ids = [m.id for m in self.metrics]
        if len(metric_ids) != len(set(metric_ids)):
            raise ValueError(f"pack {self.name}: duplicate metric ids")
        for m in self.metrics:
            if not m.refs:
                raise ValueError(f"pack {self.name}: metric {m.id!r} references no concept (use {{Entity.attribute}})")
            for ref in [*m.refs, *m.dimensions]:
                if ref not in concept_ids:
                    raise ValueError(f"pack {self.name}: metric {m.id!r} references unknown concept {ref!r}")
            if m.entity and m.entity not in ids:
                raise ValueError(f"pack {self.name}: metric {m.id!r} has unknown entity {m.entity!r}")
        rule_ids = [r.id for r in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError(f"pack {self.name}: duplicate rule ids")
        for rule in self.rules:
            if not rule.subjects:
                raise ValueError(f"pack {self.name}: rule {rule.id!r} has no subjects")
            if rule.kind == "limit" and (len(rule.subjects) != 1 or (rule.max is None and rule.min is None)):
                raise ValueError(f"pack {self.name}: limit rule {rule.id!r} needs exactly one subject and max or min")
            for s in rule.subjects:
                if s not in concept_ids:
                    raise ValueError(f"pack {self.name}: rule {rule.id!r} references unknown concept {s!r}")
        known = concept_ids | {m.concept_id for m in self.metrics}
        for t in self.glossary:
            if t.concept not in known:
                raise ValueError(f"pack {self.name}: glossary term {t.term!r} points to unknown {t.concept!r}")
        return self

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    def concept_urn(self, workspace: str, concept_id: str) -> str:
        return make_urn(workspace, f"pack.{self.name}", concept_id)

    def concepts(self) -> Iterator[dict]:
        for e in self.entities:
            yield {"id": e.id, "name": e.name, "description": e.description, "synonyms": e.synonyms,
                   "kind": "entity", "entity": e.id, "key": False}
            for a in e.attributes:
                yield {"id": f"{e.id}.{a.id}", "name": a.name, "description": a.description,
                       "synonyms": a.synonyms, "kind": "attribute", "entity": e.id, "key": a.key}

    def install_events(self, workspace: str) -> Iterator[Event]:
        prod = f"pack.{self.name}"
        for c in self.concepts():
            yield vertex(workspace, prod, self.concept_urn(workspace, c["id"]), "Concept",
                         name=c["name"], concept_id=c["id"], concept_kind=c["kind"], entity=c["entity"],
                         description=c["description"], synonyms=c["synonyms"], is_key=c["key"],
                         pack=self.name, pack_version=self.version)
            if c["kind"] == "attribute":
                yield edge(workspace, prod, self.concept_urn(workspace, c["entity"]), "HAS_ATTRIBUTE",
                           self.concept_urn(workspace, c["id"]))
        for r in self.relations:
            yield edge(workspace, prod, self.concept_urn(workspace, r.from_), "RELATED_TO",
                       self.concept_urn(workspace, r.to), relation=r.relation)
        # Metrics and rules are Concept vertices too (kinds "metric" and "rule"), linked to the concepts they use,
        # so "which metrics depend on this column" is one graph hop away from the column's mapping.
        for m in self.metrics:
            m_urn = self.concept_urn(workspace, m.concept_id)
            yield vertex(workspace, prod, m_urn, "Concept", name=m.name, concept_id=m.concept_id,
                         concept_kind="metric", entity=m.entity or "Metric", description=m.description,
                         synonyms=m.synonyms, is_key=False, pack=self.name, pack_version=self.version,
                         expression=m.expression, filters=m.filters, dimensions=m.dimensions, unit=m.unit)
            for ref in m.refs:
                yield edge(workspace, prod, m_urn, "RELATED_TO", self.concept_urn(workspace, ref), relation="uses")
            for dim in m.dimensions:
                yield edge(workspace, prod, m_urn, "RELATED_TO", self.concept_urn(workspace, dim),
                           relation="dimension")
        for rule in self.rules:
            r_urn = self.concept_urn(workspace, rule.concept_id)
            yield vertex(workspace, prod, r_urn, "Concept", name=rule.id.replace("_", " "),
                         concept_id=rule.concept_id, concept_kind="rule", entity="Rule", description=rule.message,
                         synonyms=[], is_key=False, pack=self.name, pack_version=self.version, rule_kind=rule.kind,
                         severity=rule.severity, max=rule.max, min=rule.min, unit=rule.unit,
                         population=rule.population, source=rule.source, url=rule.url, subjects=rule.subjects)
            for s in rule.subjects:
                yield edge(workspace, prod, r_urn, "RELATED_TO", self.concept_urn(workspace, s),
                           relation="constrains")
        for t in self.glossary:
            t_urn = make_urn(workspace, f"pack.{self.name}", "term", t.term)
            yield vertex(workspace, prod, t_urn, "Term", name=t.term, definition=t.definition, pack=self.name)
            yield edge(workspace, prod, t_urn, "DEFINES", self.concept_urn(workspace, t.concept))


def _optional_yaml(path: Path, key: str) -> list[dict]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = data.get(key, data) if isinstance(data, dict) else data
    return list(rows or [])


def load_pack(path: Path) -> DomainPack:
    path = Path(path)
    manifest = yaml.safe_load((path / "pack.yaml").read_text(encoding="utf-8"))
    onto = yaml.safe_load((path / manifest.get("ontology", "ontology.yaml")).read_text(encoding="utf-8"))
    glossary: list[dict] = []
    gfile = path / manifest.get("glossary", "glossary.csv")
    if gfile.exists():
        with gfile.open(newline="", encoding="utf-8") as f:
            glossary = list(csv.DictReader(f))
    return DomainPack(name=manifest["name"], version=str(manifest["version"]),
                      description=manifest.get("description", ""),
                      abbreviations=manifest.get("abbreviations", {}), entities=onto["entities"],
                      relations=onto.get("relations", []), glossary=glossary,
                      metrics=_optional_yaml(path / manifest.get("metrics", "metrics.yaml"), "metrics"),
                      rules=_optional_yaml(path / manifest.get("rules", "rules.yaml"), "rules"),
                      references=list(manifest.get("references", []) or []), root=path)


def find_pack(packs_dir: Path, name: str) -> DomainPack:
    p = Path(packs_dir) / name
    if not (p / "pack.yaml").exists():
        available = sorted(d.name for d in Path(packs_dir).iterdir() if (d / "pack.yaml").exists())
        raise FileNotFoundError(f"pack {name!r} not found in {packs_dir}; available: {available}")
    return load_pack(p)
