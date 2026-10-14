"""Pack builder: drafts a domain pack (ontology + glossary skeleton) from a workspace's graph.

The draft is a starting point for a person, never a finished pack. Entities come from base tables and files,
attributes from their fields, keys from declared primary keys (or a unique first column that looks like an id),
relations from REFERENCES edges. Views and other derived assets are skipped: they are facts, dimensions and reports
*over* the entities. Given an installed pack as `existing`, nothing is removed; the builder only adds entities,
attributes and relations whose ids are missing, so a re-run never destroys human edits.

Intended entry point: `kp pack-draft <workspace> <name>` = draft_pack() followed by write_pack()."""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from kp.common.text import split_identifier, tokens
from kp.common.urn import parse_urn
from kp.graph import queries as q
from kp.graph.base import Edge, GraphStore, Vertex
from kp.packs.loader import DomainPack, Entity

DRAFT_VERSION = "0.1.0-draft"
ENTITY_ASSET_TYPES = {"table", "file"}
# Words that name the container rather than the thing: cust_mstr -> Customer, tbl_order_hdr -> Order.
GENERIC_WORDS = {"master", "mstr", "mast", "table", "tbl", "tab", "data", "header", "hdr", "dimension", "dim",
                 "fact", "fct", "record", "rec", "file"}
# Identifier-ish words: dropped from relation names, and evidence that a unique first column is the key.
KEY_WORDS = {"id", "uid", "key", "code", "cd", "number", "no", "num", "ref", "pk", "identifier"}
_ACRONYMS = {"id": "ID", "sku": "SKU", "url": "URL"}
_GLOSSARY_COLUMNS = ["term", "definition", "concept"]
_GOLD_COLUMNS = ["source", "asset", "field", "concept"]


# -- naming helpers (public: the CLI and tests may want them) --------------------------------------------------
def entity_words(identifier: str, abbreviations: Mapping[str, str]) -> list[str]:
    words = tokens(identifier, abbreviations) or [w.lower() for w in split_identifier(identifier)]
    while len(words) > 1 and words[-1] in GENERIC_WORDS:
        words.pop()
    while len(words) > 1 and words[0] in GENERIC_WORDS:
        words.pop(0)
    return words


def entity_id(identifier: str, abbreviations: Mapping[str, str]) -> str:
    """`cust_mstr` -> Customer, `sls_ord_hdr` -> SaleOrder, `order_items` -> OrderItem."""
    return "".join(w[:1].upper() + w[1:] for w in entity_words(identifier, abbreviations)) or "Asset"


def entity_name(words: list[str]) -> str:
    return " ".join(_ACRONYMS.get(w, w.capitalize()) for w in words)


def attribute_words(identifier: str, abbreviations: Mapping[str, str]) -> list[str]:
    return tokens(identifier, abbreviations) or [w.lower() for w in split_identifier(identifier)]


def attribute_id(identifier: str, abbreviations: Mapping[str, str]) -> str:
    """`fst_nm` -> first_name, `email_addr` -> email_address, `cust_id` -> customer_id."""
    return re.sub(r"[^a-z0-9_]", "", "_".join(attribute_words(identifier, abbreviations)))


def attribute_name(words: list[str]) -> str:
    out = [_ACRONYMS.get(w, w) for w in words]
    return " ".join(out)[:1].upper() + " ".join(out)[1:]


def relation_name(fk_field: str, target_entity: str, abbreviations: Mapping[str, str]) -> str:
    """`cust_id` -> Customer gives has_customer; `mgr_emp_id` -> Employee gives manager."""
    target = set(tokens(target_entity, abbreviations))
    core = [t for t in tokens(fk_field, abbreviations) if t not in KEY_WORDS]
    rest = [t for t in core if t not in target]
    name = "_".join(rest) if rest else "has_" + "_".join(tokens(target_entity, abbreviations))
    return re.sub(r"[^a-z0-9_]", "_", name)


# -- working state ----------------------------------------------------------------------------------------------
@dataclass
class _Entity:
    id: str
    name: str
    description: str = ""
    synonyms: list[str] = field(default_factory=list)
    attributes: dict[str, dict[str, Any]] = field(default_factory=dict)
    status: str = "new"  # "new" (drafted) or "existing" (copied as-is from the installed pack)
    assets: list[str] = field(default_factory=list)
    fields: list[tuple[Vertex, str, str | None]] = field(default_factory=list)  # (field, label, attribute id)
    attr_field: dict[str, str] = field(default_factory=dict)  # attribute id -> field label it came from
    syn_attr: dict[str, str] = field(default_factory=dict)  # normalised name/synonym -> attribute id
    new_attributes: list[str] = field(default_factory=list)

    def key(self) -> str | None:
        return next((a["id"] for a in self.attributes.values() if a.get("key")), None)

    def add_attribute(self, attr: dict[str, Any], label: str, abbr: Mapping[str, str]) -> None:
        self.attributes[attr["id"]] = attr
        self.attr_field[attr["id"]] = label
        for s in [attr["name"], *attr.get("synonyms", [])]:
            self.syn_attr.setdefault(attribute_id(s, abbr), attr["id"])

    def find_attribute(self, attr_id: str) -> str | None:
        if attr_id in self.attributes:
            return attr_id
        hit = self.syn_attr.get(attr_id)
        return hit if hit in self.attributes else None


@dataclass
class _AssetInfo:
    asset: Vertex
    label: str
    source: str
    base_id: str
    name: str
    synonyms: list[str]
    entity_id: str = ""
    how: str = ""


def _from_existing(e: Entity, abbr: Mapping[str, str]) -> _Entity:
    ent = _Entity(e.id, e.name, e.description, list(e.synonyms), status="existing")
    for a in e.attributes:
        ent.add_attribute({"id": a.id, "name": a.name, "description": a.description, "synonyms": list(a.synonyms),
                           "key": a.key}, "existing pack", abbr)
    return ent


def _new_report(ws: str, name: str, sources: list[str] | None, existing: DomainPack | None) -> dict[str, Any]:
    return {
        "workspace": ws, "pack": name, "sources": list(sources) if sources else [], "summary": [],
        "entities": [], "skipped_assets": [], "merged": [], "duplicate_attributes": [], "foreign_keys": [],
        "relations": [], "entities_without_key": [], "notes": [],
        "existing": None if existing is None else {
            "pack": existing.ref,
            "kept": {"entities": len(existing.entities),
                     "attributes": sum(len(e.attributes) for e in existing.entities),
                     "relations": len(existing.relations), "glossary": len(existing.glossary)},
            "matched_assets": [], "fields_already_mapped": 0, "already_present": [],
            "new_entities": [], "new_attributes": [], "new_relations": [], "skipped_relations": []},
    }


# -- step 1: candidate assets -----------------------------------------------------------------------------------
def _asset_label(graph: GraphStore, urn: str) -> str:
    v = graph.get(urn)
    u = parse_urn(urn)
    if v is None:
        return f"{u.namespace}.{u.path}"
    return f"{v.get('source') or u.namespace}.{v.get('name') or u.leaf}"


def _field_label(graph: GraphStore, urn: str) -> str:
    asset = q.asset_of(graph, urn)
    v = graph.get(urn)
    name = v.get("name") if v else parse_urn(urn).leaf
    return f"{_asset_label(graph, asset)}.{name}" if asset else f"{parse_urn(urn).namespace}.{parse_urn(urn).path}"


def _candidate_assets(graph: GraphStore, ws: str, abbr: Mapping[str, str], sources: list[str] | None,
                      report: dict[str, Any]) -> list[_AssetInfo]:
    infos: list[_AssetInfo] = []
    ignored = 0
    for a in sorted(graph.vertices("Asset", ws), key=lambda v: v.urn):
        source = a.get("source") or parse_urn(a.urn).namespace
        raw = a.get("name") or parse_urn(a.urn).leaf
        label = f"{source}.{raw}"
        if sources is not None and source not in sources:
            ignored += 1
            continue
        atype = a.get("asset_type")
        if atype not in ENTITY_ASSET_TYPES:
            reason = {"view": "view: a derived fact, dimension or report over the base entities",
                      "document": "document: prose has no fields to draft attributes from"}.get(
                atype, f"asset type {atype!r} is not tabular")
            report["skipped_assets"].append({"asset": label, "type": atype, "reason": reason})
            continue
        derived = [_asset_label(graph, e.dst) for e in graph.out_edges(a.urn, "DERIVED_FROM")]
        if derived:
            report["skipped_assets"].append({"asset": label, "type": atype, "reason": (
                "derived from " + ", ".join(sorted(derived)) + " (lineage): a fact, dimension or report, "
                "not an entity")})
            continue
        words = entity_words(raw, abbr)
        name = entity_name(words)
        business = (a.get("business_name") or "").strip()
        synonyms = _unique([business, raw], exclude=name)
        infos.append(_AssetInfo(a, label, source, entity_id(raw, abbr), name, synonyms))
    if ignored:
        report["notes"].append(f"{ignored} asset(s) outside the selected sources were ignored.")
    return infos


def _n(count: int, noun: str, plural: str | None = None) -> str:
    return f"{count} {noun if count == 1 else plural or noun + 's'}"


def _unique(values: list[str], exclude: str = "") -> list[str]:
    seen = {exclude.lower()}
    out = []
    for v in values:
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out


# -- step 1b: entity ids, merges ----------------------------------------------------------------------------------
def _mapped_entity(graph: GraphStore, asset: Vertex, existing_ids: set[str]) -> tuple[str, str] | None:
    """The installed-pack entity an asset already belongs to: its own mapping, else what most of its fields say."""
    m = q.accepted_mapping(graph, asset.urn)
    if m and m[0].get("concept_kind") == "entity" and m[0].get("concept_id") in existing_ids:
        return str(m[0].get("concept_id")), "the asset is mapped to that entity in the installed pack"
    votes: Counter[str] = Counter()
    for f in q.fields_of(graph, asset.urn):
        if any(q.asset_of(graph, e.dst) != asset.urn for e in graph.out_edges(f.urn, "REFERENCES")):
            continue  # a foreign key maps to the *other* entity's key: no evidence about this asset
        fm = q.accepted_mapping(graph, f.urn)
        if fm and fm[0].get("entity") in existing_ids:
            votes[str(fm[0].get("entity"))] += 1
    if votes:
        top, n = votes.most_common(1)[0]
        if n * 2 >= sum(votes.values()):
            return top, f"{n} of its fields map to that entity's attributes in the installed pack"
    return None


def _resolve_entity_ids(graph: GraphStore, infos: list[_AssetInfo], entities: dict[str, _Entity],
                        abbr: Mapping[str, str], report: dict[str, Any]) -> None:
    existing_ids = set(entities)
    syn_index: dict[str, str] = {}

    def register(synonym: str, owner: str) -> None:
        sid = entity_id(synonym, abbr)
        if sid != owner:
            syn_index.setdefault(sid, owner)

    for ent in entities.values():
        for s in ent.synonyms:
            register(s, ent.id)
    for info in infos:
        for s in info.synonyms:
            register(s, info.base_id)

    first_with: dict[str, str] = {}
    for info in infos:
        mapped = _mapped_entity(graph, info.asset, existing_ids) if existing_ids else None
        if mapped:
            info.entity_id, info.how = mapped
        elif info.base_id in existing_ids:
            info.entity_id, info.how = info.base_id, "same id as an entity in the installed pack"
        elif info.base_id in syn_index:
            info.entity_id, info.how = syn_index[info.base_id], f"its id {info.base_id} is a synonym of that entity"
        else:
            info.entity_id = info.base_id
        if info.entity_id in existing_ids:
            report["existing"]["matched_assets"].append(
                {"asset": info.label, "entity": info.entity_id, "reason": info.how})
        elif info.entity_id != info.base_id:
            report["merged"].append({"asset": info.label, "drafted_as": info.base_id, "into": info.entity_id,
                                     "reason": info.how})
        elif info.entity_id in first_with:
            report["merged"].append({"asset": info.label, "drafted_as": info.base_id, "into": info.entity_id,
                                     "reason": f"same entity id as {first_with[info.entity_id]}"})
        first_with.setdefault(info.entity_id, info.label)


# -- step 2: attributes -------------------------------------------------------------------------------------------
def _is_key(f: Vertex, words: list[str], prof: dict[str, Any]) -> bool:
    if f.get("is_primary_key"):
        return True
    id_like = (set(words) | {w.lower() for w in split_identifier(f.get("name") or "")}) & KEY_WORDS
    return f.get("ordinal") == 0 and float(prof.get("distinct_ratio") or 0) >= 0.99 and bool(id_like)


def _attribute(f: Vertex, ent: _Entity, abbr: Mapping[str, str]) -> dict[str, Any] | None:
    raw = f.get("name") or ""
    words = attribute_words(raw, abbr)
    aid = attribute_id(raw, abbr) or (f"field_{f.get('ordinal')}" if f.get("ordinal") is not None else "")
    if not aid:
        return None
    prof: dict[str, Any] = f.get("profile") or {}
    name = attribute_name(words) if words else aid
    key = _is_key(f, words, prof)
    desc = (f.get("description") or "").strip()
    if not desc:
        if key:
            desc = f"Unique identifier of the {ent.name.lower()}"
        else:
            desc = name
            if prof.get("pattern") and prof.get("pattern") != "empty":
                desc += f" ({prof['pattern']} values)"
        pii = (f.get("sensitivity") or prof.get("sensitivity")) == "pii"
        desc += "; personal data." if pii else "."
    business = (f.get("business_name") or "").strip()
    return {"id": aid, "name": name, "description": desc, "synonyms": _unique([raw, business], exclude=name),
            "key": key}


def _add_fields(graph: GraphStore, ent: _Entity, info: _AssetInfo, abbr: Mapping[str, str],
                existing_concepts: set[str], report: dict[str, Any]) -> None:
    ex = report["existing"]
    for f in q.fields_of(graph, info.asset.urn):
        label = f"{info.label}.{f.get('name')}"
        if existing_concepts:
            m = q.accepted_mapping(graph, f.urn)
            if m and m[0].get("concept_id") in existing_concepts:
                ex["fields_already_mapped"] += 1
                ent.fields.append((f, label, None))
                continue
        attr = _attribute(f, ent, abbr)
        if attr is None:
            report["notes"].append(f"{label}: could not derive an attribute id; skipped.")
            continue
        hit = ent.find_attribute(attr["id"])
        if hit is not None:
            if ent.status == "existing" and hit not in ent.new_attributes:
                ex["already_present"].append({"field": label, "concept": f"{ent.id}.{hit}"})
            else:
                ent.attributes[hit]["synonyms"] = _unique([*ent.attributes[hit]["synonyms"], *attr["synonyms"]],
                                                          exclude=ent.attributes[hit]["name"])
                report["duplicate_attributes"].append({"entity": ent.id, "attribute": hit, "field": label,
                                                       "kept": ent.attr_field.get(hit, "")})
            ent.fields.append((f, label, None))
            continue
        ent.add_attribute(attr, label, abbr)
        ent.fields.append((f, label, attr["id"]))
        if ent.status == "existing":
            ent.new_attributes.append(attr["id"])


# -- step 3: foreign keys and relations ---------------------------------------------------------------------------
def _best_reference(graph: GraphStore, f_urn: str, asset_entity: dict[str, str]) -> tuple[Edge, str] | None:
    best: tuple[tuple[bool, bool, float], Edge, str] | None = None
    for e in graph.out_edges(f_urn, "REFERENCES"):
        t_asset = q.asset_of(graph, e.dst)
        if t_asset is None or t_asset not in asset_entity:
            continue
        origin = e.props.get("origin")
        rank = (origin == "declared", origin == "reviewed", float(e.props.get("confidence") or 0))
        if best is None or rank > best[0]:
            best = (rank, e, t_asset)
    return (best[1], best[2]) if best else None


def _foreign_keys(graph: GraphStore, entities: dict[str, _Entity], asset_entity: dict[str, str],
                  abbr: Mapping[str, str], existing: DomainPack | None, report: dict[str, Any]) -> list[dict]:
    relations: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    existing_pairs: dict[tuple[str, str], str] = {}
    for r in existing.relations if existing else []:
        relations.append({"from": r.from_, "relation": r.relation, "to": r.to})
        seen.add((r.from_, r.relation, r.to))
        existing_pairs.setdefault((r.from_, r.to), r.relation)

    for ent in list(entities.values()):
        for f, label, aid in ent.fields:
            ref = _best_reference(graph, f.urn, asset_entity)
            if ref is None:
                dangling = graph.out_edges(f.urn, "REFERENCES")
                if aid and dangling:
                    targets = ", ".join(sorted(_field_label(graph, e.dst) for e in dangling))
                    report["foreign_keys"].append({
                        "field": label, "entity": ent.id, "references": targets,
                        "action": "attribute kept: the referenced asset is not a drafted entity"})
                continue
            edge, t_asset = ref
            t_ent = entities[asset_entity[t_asset]]
            evidence = f"{label} -> {_field_label(graph, edge.dst)} ({edge.props.get('origin')})"
            if t_ent is ent:
                action = "attribute kept: self-reference (a hierarchy pointer such as parent or manager)"
            else:
                t_key = t_ent.key()
                if t_key is None:
                    t_key = _promote_key(t_ent, edge.dst)
                    if t_key:
                        action = f"attribute skipped; {t_ent.id}.{t_key} promoted to key so this field maps to it"
                if t_key is None:
                    action = f"attribute kept: {t_ent.id} has no key attribute to map it to"
                elif aid is None:
                    action = f"no attribute drafted for this field; it means {t_ent.id}.{t_key}"
                else:
                    ent.attributes.pop(aid, None)
                    if aid in ent.new_attributes:
                        ent.new_attributes.remove(aid)
                    action = f"attribute skipped: map this field to {t_ent.id}.{t_key}"
            rel = relation_name(f.get("name") or "", t_ent.id, abbr)
            key = (ent.id, rel, t_ent.id)
            shown = f"{ent.id} -{rel}-> {t_ent.id}"
            if key in seen:
                rel_note = f"relation {shown} already drafted"
            elif (ent.id, t_ent.id) in existing_pairs:
                rel_note = f"relation not added: {ent.id} -{existing_pairs[(ent.id, t_ent.id)]}-> {t_ent.id} exists"
                report["existing"]["skipped_relations"].append({"relation": shown, "evidence": evidence})
            else:
                seen.add(key)
                relations.append({"from": ent.id, "relation": rel, "to": t_ent.id})
                report["relations"].append({"from": ent.id, "relation": rel, "to": t_ent.id, "evidence": evidence})
                if existing is not None:
                    report["existing"]["new_relations"].append({"relation": shown, "evidence": evidence})
                rel_note = f"relation {shown}"
            report["foreign_keys"].append({"field": label, "entity": ent.id,
                                           "references": _field_label(graph, edge.dst), "action": action,
                                           "relation": rel_note})
    return relations


def _promote_key(t_ent: _Entity, field_urn: str) -> str | None:
    """Mark the referenced attribute as key, but never touch an attribute copied from the installed pack."""
    for f, _label, aid in t_ent.fields:
        if f.urn == field_urn and aid and aid in t_ent.attributes:
            if t_ent.status == "existing" and aid not in t_ent.new_attributes:
                return None
            t_ent.attributes[aid]["key"] = True
            return aid
    return None


# -- output shapes ------------------------------------------------------------------------------------------------
def _attr_out(a: dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {"id": a["id"], "name": a["name"]}
    if a.get("key"):
        d["key"] = True
    if a.get("description"):
        d["description"] = a["description"]
    if a.get("synonyms"):
        d["synonyms"] = list(a["synonyms"])
    return d


def _entity_out(e: _Entity) -> dict[str, Any]:
    d: dict[str, Any] = {"id": e.id, "name": e.name}
    if e.description:
        d["description"] = e.description
    if e.synonyms:
        d["synonyms"] = list(e.synonyms)
    d["attributes"] = [_attr_out(a) for a in e.attributes.values()]
    return d


def draft_pack(graph: GraphStore, ws: str, name: str, abbreviations: Mapping[str, str], *,
               sources: list[str] | None = None, existing: DomainPack | None = None) -> dict[str, Any]:
    """Draft a pack from the workspace graph.

    Returns {"pack": manifest for pack.yaml, "ontology": {"entities", "relations"} in ontology.yaml shape,
    "glossary": rows for glossary.csv, "report": what was drafted, skipped and merged}. With `existing`, every
    entity, attribute, relation, glossary term and abbreviation of that pack is kept as-is and only additions are
    made. Never raises on an empty workspace."""
    abbr = dict(abbreviations)
    report = _new_report(ws, name, sources, existing)
    entities: dict[str, _Entity] = {}
    existing_concepts: set[str] = set()
    if existing is not None:
        for e in existing.entities:
            entities[e.id] = _from_existing(e, abbr)
        existing_concepts = {c["id"] for c in existing.concepts()}

    infos = _candidate_assets(graph, ws, abbr, sources, report)
    _resolve_entity_ids(graph, infos, entities, abbr, report)

    asset_entity: dict[str, str] = {}
    for info in infos:
        ent = entities.get(info.entity_id)
        if ent is None:
            desc = (info.asset.get("description") or "").strip()
            if not desc:
                desc = f"{info.asset.get('business_name') or info.name} records from {info.source}."
            ent = entities[info.entity_id] = _Entity(info.entity_id, info.name, desc)
        if ent.status == "new":
            ent.synonyms = _unique([*ent.synonyms, *info.synonyms], exclude=ent.name)
        ent.assets.append(info.label)
        asset_entity[info.asset.urn] = ent.id
        _add_fields(graph, ent, info, abbr, existing_concepts, report)

    relations = _foreign_keys(graph, entities, asset_entity, abbr, existing, report)

    # -- report ---------------------------------------------------------------------------------------------------
    for ent in entities.values():
        status = ent.status if not ent.new_attributes else "existing + new attributes"
        report["entities"].append({"id": ent.id, "name": ent.name, "status": status, "assets": list(ent.assets),
                                   "attributes": len(ent.attributes), "key": ent.key()})
        if ent.key() is None:
            report["entities_without_key"].append(ent.id)
        if not ent.attributes and ent.status == "new":
            report["notes"].append(f"{ent.id} has no attributes left (all its fields are foreign keys): it may be "
                                   "a link table better expressed as a relation.")
        if existing is not None:
            if ent.status == "new":
                report["existing"]["new_entities"].append(ent.id)
            for aid in ent.new_attributes:
                report["existing"]["new_attributes"].append({"concept": f"{ent.id}.{aid}",
                                                             "field": ent.attr_field.get(aid, "")})
    sources_seen = sorted({i.source for i in infos})
    report["sources"] = report["sources"] or sources_seen
    n_new = sum(1 for e in entities.values() if e.status == "new")
    n_attr = sum(len(e.attributes) for e in entities.values())
    if not infos:
        report["summary"].append(f"No tabular assets (tables or files) found in workspace {ws!r}"
                                 + (f" for sources {sources}" if sources else "") + ": nothing was drafted.")
    else:
        report["summary"].append(f"Drafted {_n(n_new, 'new entity', 'new entities')} from "
                                 f"{_n(len(infos), 'tabular asset')} in sources {', '.join(sources_seen)}; "
                                 f"{_n(n_attr, 'attribute')} and {_n(len(report['relations']), 'new relation')} "
                                 "in total.")
    if report["skipped_assets"]:
        kinds = {}
        for s in report["skipped_assets"]:
            kinds[s["type"]] = kinds.get(s["type"], 0) + 1
        report["summary"].append("Skipped " + ", ".join(f"{n} {k}(s)" for k, n in sorted(kinds.items()))
                                 + ": " + ", ".join(s["asset"] for s in report["skipped_assets"]) + ".")
    if report["merged"]:
        report["summary"].append(f"Merged {len(report['merged'])} asset(s) into entities drafted from other assets.")
    if report["entities_without_key"]:
        report["summary"].append("Entities without a key attribute: " + ", ".join(report["entities_without_key"])
                                 + ".")
    if existing is not None:
        ex = report["existing"]
        report["summary"].append(f"Kept everything from {ex['pack']}; added "
                                 f"{_n(len(ex['new_entities']), 'entity', 'entities')}, "
                                 f"{_n(len(ex['new_attributes']), 'attribute')} and "
                                 f"{_n(len(ex['new_relations']), 'relation')}; "
                                 f"{_n(ex['fields_already_mapped'], 'field')} were already mapped to its concepts.")

    description = (f"Draft pack built from workspace {ws!r} ({', '.join(sources_seen) or 'no sources'}). "
                   "Review DRAFT_REPORT.md, then rename, describe and prune before use.")
    if existing is not None:
        description = f"Extends {existing.ref}. " + description
    pack = {"name": name, "version": DRAFT_VERSION, "description": description,
            "ontology": "ontology.yaml", "glossary": "glossary.csv",
            "abbreviations": dict(existing.abbreviations) if existing else {}}
    glossary = [{"term": t.term, "definition": t.definition, "concept": t.concept}
                for t in (existing.glossary if existing else [])]
    return {"pack": pack,
            "ontology": {"entities": [_entity_out(e) for e in entities.values()], "relations": relations},
            "glossary": glossary, "report": report}


# -- writing ------------------------------------------------------------------------------------------------------
class _Flow(dict):
    """A mapping written in YAML flow style ({id: x, name: y}), like the commerce pack's attributes."""


class _FlowList(list):
    """A sequence written in YAML flow style ([a, b]), like the commerce pack's synonyms."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(_Flow, lambda d, data: d.represent_mapping("tag:yaml.org,2002:map", data, flow_style=True))
_Dumper.add_representer(_FlowList,
                        lambda d, data: d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True))


def _flow_entity(e: dict[str, Any]) -> dict[str, Any]:
    out = dict(e)
    if out.get("synonyms"):
        out["synonyms"] = _FlowList(out["synonyms"])
    out["attributes"] = [_Flow(a) for a in e.get("attributes", [])]
    return out


def _yaml(data: Any) -> str:
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=160)


def write_pack(draft: dict[str, Any], out_dir: Path) -> Path:
    """Write pack.yaml, ontology.yaml, glossary.csv, evals/mapping_gold.csv (only if absent, it may hold human
    labels) and DRAFT_REPORT.md into `out_dir`. The result loads with `load_pack(out_dir)`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evals").mkdir(exist_ok=True)
    (out / "pack.yaml").write_text(_yaml(draft["pack"]), encoding="utf-8")
    ontology = {"entities": [_flow_entity(e) for e in draft["ontology"]["entities"]],
                "relations": [_Flow(r) for r in draft["ontology"]["relations"]]}
    (out / "ontology.yaml").write_text(_yaml(ontology), encoding="utf-8")
    with (out / "glossary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, _GLOSSARY_COLUMNS)
        w.writeheader()
        w.writerows({k: row.get(k, "") for k in _GLOSSARY_COLUMNS} for row in draft["glossary"])
    gold = out / "evals" / "mapping_gold.csv"
    if not gold.exists():
        with gold.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(_GOLD_COLUMNS)
    (out / "DRAFT_REPORT.md").write_text(render_report(draft["report"]), encoding="utf-8")
    return out


def _bullets(items: list[str]) -> list[str]:
    return [f"- {i}" for i in items] if items else ["None."]


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    if not rows:
        return ["None.", ""]
    cell = lambda v: str(v if v is not None else "").replace("|", "\\|")  # noqa: E731
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(cell(c) for c in r) + " |" for r in rows), ""]


def render_report(report: dict[str, Any]) -> str:
    """The draft report as Markdown: where a human should look first."""
    lines = [f"# Draft report: pack `{report['pack']}` from workspace `{report['workspace']}`", "",
             "This pack was drafted from the graph, not written by a person. Check every name, description and "
             "relation, fill in the glossary, then drop `-draft` from the version in pack.yaml.", "",
             "## Summary", "", *(f"- {s}" for s in report["summary"]), "",
             "## Entities", "",
             *_table(["Entity", "Status", "From assets", "Attributes", "Key"],
                     [[e["id"], e["status"], ", ".join(e["assets"]), e["attributes"], e["key"] or "(none)"]
                      for e in report["entities"]]),
             "## Skipped assets", "",
             *_table(["Asset", "Type", "Why"], [[s["asset"], s["type"], s["reason"]]
                                                 for s in report["skipped_assets"]]),
             "## Merged assets", "",
             *_table(["Asset", "Drafted as", "Merged into", "Why"],
                     [[m["asset"], m["drafted_as"], m["into"], m["reason"]] for m in report["merged"]]),
             "## Duplicate attributes", "",
             *_table(["Entity", "Attribute", "Field", "Kept field"],
                     [[d["entity"], d["attribute"], d["field"], d["kept"]] for d in report["duplicate_attributes"]]),
             "## Foreign keys", "",
             *_table(["Field", "Entity", "References", "Action", "Relation"],
                     [[k["field"], k["entity"], k["references"], k["action"], k.get("relation", "")]
                      for k in report["foreign_keys"]]),
             "## Relations", "",
             *_table(["From", "Relation", "To", "Evidence"],
                     [[r["from"], r["relation"], r["to"], r["evidence"]] for r in report["relations"]]),
             "## Entities without a key attribute", "", *_bullets(report["entities_without_key"]), ""]
    ex = report.get("existing")
    if ex:
        kept = ex["kept"]
        lines += ["## Existing pack", "",
                  f"Kept as-is from {ex['pack']}: {kept['entities']} entities, {kept['attributes']} attributes, "
                  f"{kept['relations']} relations, {kept['glossary']} glossary terms. "
                  f"{ex['fields_already_mapped']} fields were already mapped to its concepts and were not drafted "
                  "again.", "",
                  "### Assets matched to existing entities", "",
                  *_table(["Asset", "Entity", "Why"],
                          [[m["asset"], m["entity"], m["reason"]] for m in ex["matched_assets"]]),
                  "### New entities", "", *_bullets(ex["new_entities"]), "",
                  "### New attributes", "",
                  *_table(["Concept", "From field"], [[a["concept"], a["field"]] for a in ex["new_attributes"]]),
                  "### New relations", "",
                  *_table(["Relation", "Evidence"], [[r["relation"], r["evidence"]] for r in ex["new_relations"]]),
                  "### Relations not added (entities already related)", "",
                  *_table(["Relation", "Evidence"],
                          [[r["relation"], r["evidence"]] for r in ex["skipped_relations"]]),
                  "### Fields whose attribute already exists", "",
                  *_table(["Field", "Concept"], [[a["field"], a["concept"]] for a in ex["already_present"]])]
    lines += ["## Notes", "", *_bullets(report["notes"]), ""]
    return "\n".join(lines)


# -- writing single pack files (used by the application when people edit a pack) --------------------------------
METRIC_KEYS = ("id", "name", "description", "synonyms", "entity", "expression", "filters", "dimensions", "unit")


def write_ontology(ontology: dict[str, Any], path: Path) -> Path:
    """Write ``{"entities": [...], "relations": [...]}`` as ontology.yaml in the same style as ``write_pack``."""
    data = {"entities": [_flow_entity(e) for e in ontology.get("entities", [])],
            "relations": [_Flow(r) for r in ontology.get("relations", [])]}
    path = Path(path)
    path.write_text(_yaml(data), encoding="utf-8")
    return path


def write_metrics(metrics: list[dict[str, Any]], path: Path) -> Path:
    """Write metrics.yaml (``metrics: [...]``). Keys follow the commerce pack's order; empty values are left out
    so a file people edit stays short; list values are written in flow style ([a, b])."""
    rows = []
    for m in metrics:
        row: dict[str, Any] = {}
        for k in METRIC_KEYS:
            v = m.get(k)
            if v in (None, "", []) and k not in {"id", "name", "expression"}:
                continue
            row[k] = _FlowList(v) if isinstance(v, list) else v
        for k, v in m.items():  # keep anything a person added that the loader ignores
            if k not in row and k not in METRIC_KEYS and v not in (None, "", []):
                row[k] = v
        rows.append(row)
    path = Path(path)
    path.write_text(_yaml({"metrics": rows}), encoding="utf-8")
    return path


def write_glossary(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write glossary.csv (term, definition, concept)."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, _GLOSSARY_COLUMNS)
        w.writeheader()
        w.writerows({k: row.get(k, "") for k in _GLOSSARY_COLUMNS} for row in rows)
    return path
