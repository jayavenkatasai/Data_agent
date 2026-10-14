"""Operational database (SQLite locally, PostgreSQL in production): workspaces, review queue,
audit log, LLM call ledger and LLM response cache. Graph *content* never lives here."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

md = MetaData()

workspaces = Table(
    "workspaces", md,
    Column("id", String(64), primary_key=True),
    Column("name", String(200), nullable=False),
    Column("packs", JSON, nullable=False, default=list),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

sources = Table(
    "sources", md,
    Column("workspace_id", String(64), primary_key=True),
    Column("name", String(100), primary_key=True),
    Column("connector", String(100), nullable=False),
    Column("config", JSON, nullable=False),
    Column("last_ingested_at", DateTime(timezone=True)),
)

reviews = Table(
    "reviews", md,
    Column("id", String(32), primary_key=True),
    Column("workspace_id", String(64), nullable=False, index=True),
    Column("kind", String(32), nullable=False),  # mapping | relationship
    Column("subject_urn", String(500), nullable=False),
    Column("candidate_urn", String(500)),
    Column("confidence", Float, nullable=False),
    Column("evidence", JSON, nullable=False),
    Column("alternatives", JSON, nullable=False, default=list),
    Column("status", String(16), nullable=False, default="pending", index=True),
    Column("decided_by", String(200)),
    Column("decided_at", DateTime(timezone=True)),
    Column("final_urn", String(500)),
    Column("note", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

audit_log = Table(
    "audit_log", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("principal", String(200), nullable=False),
    Column("workspace_id", String(64)),
    Column("action", String(100), nullable=False),
    Column("resource", String(500)),
    Column("outcome", String(16), nullable=False),
    Column("details", JSON),
)

llm_calls = Table(
    "llm_calls", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("prompt_id", String(100), nullable=False),
    Column("prompt_version", String(20), nullable=False),
    Column("model", String(200), nullable=False),
    Column("cache_hit", Integer, nullable=False),
    Column("latency_ms", Integer, nullable=False),
    Column("input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("cost_usd", Float),
    Column("ok", Integer, nullable=False),
    Column("error", Text),
)

llm_cache = Table(
    "llm_cache", md,
    Column("key", String(64), primary_key=True),
    Column("response", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

feedback = Table(  # users marking answers right or wrong; confirmed answers become eval questions
    "feedback", md,
    Column("id", String(32), primary_key=True),
    Column("workspace_id", String(64), nullable=False, index=True),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("principal", String(200), nullable=False),
    Column("question", Text, nullable=False),
    Column("source", String(100)),
    Column("sql", Text),
    Column("correct", Integer, nullable=False),
    Column("note", Text),
    Column("exported", Integer, nullable=False, default=0),
)

changes = Table(  # schema changes detected on re-ingest (added / dropped / retyped), with breaking flags
    "changes", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("workspace_id", String(64), nullable=False, index=True),
    Column("source", String(100), nullable=False),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("kind", String(16), nullable=False),
    Column("urn", String(500), nullable=False),
    Column("name", String(500), nullable=False),
    Column("label", String(16), nullable=False),
    Column("detail", JSON, nullable=False),
    Column("breaking", Integer, nullable=False, default=0),
    Column("reasons", JSON, nullable=False, default=list),
    Column("acknowledged", Integer, nullable=False, default=0),
)

profile_history = Table(  # one row per asset per profiling run: what data-quality signals compare against
    "profile_history", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("workspace_id", String(64), nullable=False, index=True),
    Column("urn", String(500), nullable=False, index=True),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("row_count", Integer),
    Column("last_record_at", String(40)),
    Column("null_rates", JSON, nullable=False),
)

workspace_settings = Table(  # per-workspace overrides (e.g. a calibrated auto-accept threshold)
    "workspace_settings", md,
    Column("workspace_id", String(64), primary_key=True),
    Column("key", String(100), primary_key=True),
    Column("value", JSON, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("updated_by", String(200)),
)


users = Table(  # application accounts (password hashes only; roles as in kp.governance.rbac)
    "users", md,
    Column("id", String(32), primary_key=True),
    Column("email", String(320), nullable=False, unique=True),
    Column("name", String(200), nullable=False),
    Column("password_hash", String(400), nullable=False),
    Column("role", String(32), nullable=False, default="analyst"),
    Column("disabled", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("last_login_at", DateTime(timezone=True)),
)

sessions = Table(  # browser sessions: the cookie carries a random token, only its hash is stored
    "sessions", md,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", String(32), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("user_agent", String(300)),
)

memberships = Table(  # who may use which workspace; "owner" may manage it, "member" may ask it questions
    "memberships", md,
    Column("workspace_id", String(64), primary_key=True),
    Column("user_id", String(32), primary_key=True),
    Column("role", String(16), nullable=False, default="member"),
    Column("added_at", DateTime(timezone=True), nullable=False),
    Column("added_by", String(32)),
)

api_keys = Table(  # programmatic keys created from the settings page (hash only), next to the optional YAML file
    "api_keys", md,
    Column("key_hash", String(64), primary_key=True),
    Column("id", String(32), nullable=False, unique=True),
    Column("user_id", String(32), nullable=False, index=True),
    Column("label", String(200), nullable=False),
    Column("role", String(32), nullable=False),
    Column("workspaces", JSON, nullable=False, default=list),
    Column("prefix", String(12), nullable=False),  # the first characters, so a person can recognise a key
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("last_used_at", DateTime(timezone=True)),
    Column("revoked", Integer, nullable=False, default=0),
)

runs = Table(  # pipeline and knowledge-setup jobs started from the application, with their progress
    "runs", md,
    Column("id", String(32), primary_key=True),
    Column("workspace_id", String(64), nullable=False, index=True),
    Column("kind", String(32), nullable=False),  # pipeline | knowledge
    Column("status", String(16), nullable=False, index=True),  # queued | running | done | failed
    Column("started_by", String(200), nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True)),
    Column("stages", JSON, nullable=False, default=list),
    Column("message", Text),  # the current step while running, the error when failed
    Column("result", JSON),
)


def _now() -> datetime:
    return datetime.now(UTC)


class OpsStore:
    def __init__(self, url: str) -> None:
        self.engine: Engine = create_engine(url, future=True)
        md.create_all(self.engine)  # production: replace with Alembic migrations

    # -- workspaces & sources ----------------------------------------------------------------------
    def ensure_workspace(self, ws: str, name: str | None = None) -> None:
        with self.engine.begin() as c:
            if c.execute(select(workspaces.c.id).where(workspaces.c.id == ws)).first() is None:
                c.execute(insert(workspaces).values(id=ws, name=name or ws, packs=[], created_at=_now()))

    def workspace(self, ws: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(workspaces).where(workspaces.c.id == ws)).mappings().first()
            return dict(r) if r else None

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(select(workspaces)).mappings()]

    def add_pack(self, ws: str, pack_ref: str) -> None:
        w = self.workspace(ws)
        assert w is not None
        packs = [p for p in w["packs"] if p.split("@")[0] != pack_ref.split("@")[0]] + [pack_ref]
        with self.engine.begin() as c:
            c.execute(update(workspaces).where(workspaces.c.id == ws).values(packs=packs))

    def upsert_source(self, ws: str, name: str, connector: str, config: dict[str, Any]) -> None:
        with self.engine.begin() as c:
            exists = c.execute(select(sources.c.name).where(
                (sources.c.workspace_id == ws) & (sources.c.name == name))).first()
            if exists:
                c.execute(update(sources).where((sources.c.workspace_id == ws) & (sources.c.name == name))
                          .values(connector=connector, config=config, last_ingested_at=_now()))
            else:
                c.execute(insert(sources).values(workspace_id=ws, name=name, connector=connector,
                                                 config=config, last_ingested_at=_now()))

    def list_sources(self, ws: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(select(sources).where(sources.c.workspace_id == ws)).mappings()]

    # -- schema changes ----------------------------------------------------------------------------
    def record_changes(self, ws: str, source: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = _now()
        with self.engine.begin() as c:
            c.execute(insert(changes), [{"workspace_id": ws, "source": source, "at": now, "kind": r["kind"],
                                         "urn": r["urn"], "name": r["name"], "label": r["label"],
                                         "detail": r.get("detail") or {}, "breaking": int(bool(r.get("breaking"))),
                                         "reasons": r.get("reasons") or [], "acknowledged": 0} for r in rows])

    def list_changes(self, ws: str, breaking: bool | None = None, source: str | None = None,
                     limit: int = 200) -> list[dict[str, Any]]:
        qry = select(changes).where(changes.c.workspace_id == ws).order_by(changes.c.id.desc()).limit(limit)
        if breaking is not None:
            qry = qry.where(changes.c.breaking == int(breaking))
        if source:
            qry = qry.where(changes.c.source == source)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(qry).mappings()]

    def acknowledge_changes(self, ws: str, ids: list[int]) -> int:
        if not ids:
            return 0
        with self.engine.begin() as c:
            res = c.execute(update(changes).where((changes.c.workspace_id == ws) & changes.c.id.in_(ids))
                            .values(acknowledged=1))
            return int(res.rowcount or 0)

    # -- profile history (data-quality signals) ----------------------------------------------------
    def record_profile(self, ws: str, urn: str, row_count: int | None, last_record_at: str | None,
                       null_rates: dict[str, float]) -> None:
        with self.engine.begin() as c:
            c.execute(insert(profile_history).values(workspace_id=ws, urn=urn, at=_now(), row_count=row_count,
                                                     last_record_at=last_record_at, null_rates=null_rates))

    def previous_profile(self, ws: str, urn: str) -> dict[str, Any] | None:
        """The most recent earlier profile of an asset (before the one being recorded now)."""
        with self.engine.connect() as c:
            r = c.execute(select(profile_history).where(
                (profile_history.c.workspace_id == ws) & (profile_history.c.urn == urn))
                .order_by(profile_history.c.id.desc()).limit(1)).mappings().first()
            return dict(r) if r else None

    # -- answer feedback ---------------------------------------------------------------------------
    def add_feedback(self, ws: str, principal: str, question: str, source: str | None, sql: str | None,
                     correct: bool, note: str | None) -> str:
        fid = uuid.uuid4().hex
        with self.engine.begin() as c:
            c.execute(insert(feedback).values(id=fid, workspace_id=ws, at=_now(), principal=principal,
                                              question=question, source=source, sql=sql, correct=int(correct),
                                              note=note, exported=0))
        return fid

    def list_feedback(self, ws: str, correct: bool | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        qry = select(feedback).where(feedback.c.workspace_id == ws).order_by(feedback.c.at.desc()).limit(limit)
        if correct is not None:
            qry = qry.where(feedback.c.correct == int(correct))
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(qry).mappings()]

    def mark_feedback_exported(self, ids: list[str]) -> None:
        if not ids:
            return
        with self.engine.begin() as c:
            c.execute(update(feedback).where(feedback.c.id.in_(ids)).values(exported=1))

    # -- per-workspace settings ------------------------------------------------------------------
    def get_setting(self, ws: str, key: str, default: Any = None) -> Any:
        with self.engine.connect() as c:
            r = c.execute(select(workspace_settings.c.value).where(
                (workspace_settings.c.workspace_id == ws) & (workspace_settings.c.key == key))).first()
            return r[0] if r else default

    def set_setting(self, ws: str, key: str, value: Any, by: str | None = None) -> None:
        with self.engine.begin() as c:
            exists = c.execute(select(workspace_settings.c.key).where(
                (workspace_settings.c.workspace_id == ws) & (workspace_settings.c.key == key))).first()
            if exists:
                c.execute(update(workspace_settings).where(
                    (workspace_settings.c.workspace_id == ws) & (workspace_settings.c.key == key))
                    .values(value=value, updated_at=_now(), updated_by=by))
            else:
                c.execute(insert(workspace_settings).values(workspace_id=ws, key=key, value=value,
                                                            updated_at=_now(), updated_by=by))

    def settings_for(self, ws: str) -> dict[str, Any]:
        with self.engine.connect() as c:
            rows = c.execute(select(workspace_settings.c.key, workspace_settings.c.value)
                             .where(workspace_settings.c.workspace_id == ws)).all()
        return {k: v for k, v in rows}

    # -- review queue (human in the loop) ---------------------------------------------------------
    def create_review(self, ws: str, kind: str, subject_urn: str, candidate_urn: str | None,
                      confidence: float, evidence: dict[str, Any], alternatives: list[dict[str, Any]]) -> str:
        with self.engine.begin() as c:
            existing = c.execute(select(reviews.c.id).where(
                (reviews.c.workspace_id == ws) & (reviews.c.kind == kind)
                & (reviews.c.subject_urn == subject_urn) & (reviews.c.status == "pending"))).first()
            if existing:  # idempotent: re-running the pipeline refreshes, never duplicates
                c.execute(update(reviews).where(reviews.c.id == existing[0]).values(
                    candidate_urn=candidate_urn, confidence=confidence, evidence=evidence,
                    alternatives=alternatives))
                return str(existing[0])
            decided = c.execute(select(reviews.c.id).where(
                (reviews.c.workspace_id == ws) & (reviews.c.kind == kind)
                & (reviews.c.subject_urn == subject_urn) & (reviews.c.status != "pending"))).first()
            if decided:  # a human already ruled on this subject; don't ask again
                return str(decided[0])
            rid = uuid.uuid4().hex
            c.execute(insert(reviews).values(
                id=rid, workspace_id=ws, kind=kind, subject_urn=subject_urn, candidate_urn=candidate_urn,
                confidence=confidence, evidence=evidence, alternatives=alternatives, status="pending",
                created_at=_now()))
            return rid

    def list_reviews(self, ws: str, status: str | None = "pending", kind: str | None = None,
                     limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        q = select(reviews).where(reviews.c.workspace_id == ws)
        if status:
            q = q.where(reviews.c.status == status)
        if kind:
            q = q.where(reviews.c.kind == kind)
        q = q.order_by(reviews.c.confidence.desc()).limit(limit).offset(offset)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    def get_review(self, rid: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(reviews).where(reviews.c.id == rid)).mappings().first()
            return dict(r) if r else None

    def decide_review(self, rid: str, status: str, by: str, final_urn: str | None, note: str | None) -> None:
        with self.engine.begin() as c:
            c.execute(update(reviews).where(reviews.c.id == rid).values(
                status=status, decided_by=by, decided_at=_now(), final_urn=final_urn, note=note))

    def close_pending(self, ws: str, kind: str, subject_urn: str, *, by: str, final_urn: str | None,
                      note: str | None = None) -> int:
        """Mark a pending review as superseded (e.g. the platform became confident enough on a later run)."""
        with self.engine.begin() as c:
            res = c.execute(update(reviews).where(
                (reviews.c.workspace_id == ws) & (reviews.c.kind == kind) & (reviews.c.subject_urn == subject_urn)
                & (reviews.c.status == "pending")).values(status="superseded", decided_by=by, decided_at=_now(),
                                                            final_urn=final_urn, note=note))
            return int(res.rowcount or 0)

    def review_counts(self, ws: str) -> dict[str, int]:
        with self.engine.connect() as c:
            rows = c.execute(select(reviews.c.status, func.count()).where(reviews.c.workspace_id == ws)
                             .group_by(reviews.c.status)).all()
        return {s: n for s, n in rows}

    # -- audit ---------------------------------------------------------------------------------
    def audit(self, principal: str, action: str, *, workspace_id: str | None = None,
              resource: str | None = None, outcome: str = "ok", details: dict[str, Any] | None = None) -> None:
        with self.engine.begin() as c:
            c.execute(insert(audit_log).values(at=_now(), principal=principal, workspace_id=workspace_id,
                                               action=action, resource=resource, outcome=outcome,
                                               details=details or {}))

    def audit_entries(self, workspace_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = select(audit_log).order_by(audit_log.c.id.desc()).limit(limit)
        if workspace_id:
            q = q.where(audit_log.c.workspace_id == workspace_id)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    # -- LLM ledger & cache ---------------------------------------------------------------------
    def record_llm_call(self, **row: Any) -> None:
        with self.engine.begin() as c:
            c.execute(insert(llm_calls).values(at=_now(), **row))

    def llm_usage(self) -> dict[str, Any]:
        with self.engine.connect() as c:
            r = c.execute(select(func.count(), func.sum(llm_calls.c.cache_hit), func.sum(llm_calls.c.cost_usd),
                                 func.avg(llm_calls.c.latency_ms))).first()
        assert r is not None
        return {"calls": r[0] or 0, "cache_hits": int(r[1] or 0), "cost_usd": round(float(r[2] or 0), 6),
                "avg_latency_ms": round(float(r[3] or 0), 1)}

    def last_llm_error(self) -> str | None:
        """The error of the most recent provider call, or None when the most recent call succeeded."""
        with self.engine.connect() as c:
            r = c.execute(select(llm_calls.c.ok, llm_calls.c.error).where(llm_calls.c.model != "offline-heuristic-v1")
                          .order_by(llm_calls.c.id.desc()).limit(1)).first()
        return None if r is None or r[0] else (r[1] or "provider call failed")

    def cache_get(self, key: str) -> str | None:
        with self.engine.connect() as c:
            r = c.execute(select(llm_cache.c.response).where(llm_cache.c.key == key)).first()
            return r[0] if r else None

    def cache_put(self, key: str, response: str) -> None:
        with self.engine.begin() as c:
            if c.execute(select(llm_cache.c.key).where(llm_cache.c.key == key)).first() is None:
                c.execute(insert(llm_cache).values(key=key, response=response, created_at=_now()))

    # -- sources (continued) ---------------------------------------------------------------------
    def delete_source(self, ws: str, name: str) -> None:
        with self.engine.begin() as c:
            c.execute(delete(sources).where((sources.c.workspace_id == ws) & (sources.c.name == name)))

    def delete_workspace(self, ws: str) -> None:
        with self.engine.begin() as c:
            for t in (sources, memberships, runs, workspace_settings, feedback, changes, profile_history):
                c.execute(delete(t).where(t.c.workspace_id == ws))
            c.execute(delete(workspaces).where(workspaces.c.id == ws))

    # -- users -----------------------------------------------------------------------------------
    def create_user(self, email: str, name: str, password_hash: str, role: str) -> dict[str, Any]:
        row = {"id": uuid.uuid4().hex, "email": email.strip().lower(), "name": name.strip(),
               "password_hash": password_hash, "role": role, "disabled": 0, "created_at": _now()}
        with self.engine.begin() as c:
            c.execute(insert(users).values(**row))
        return row

    def user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(users).where(users.c.email == email.strip().lower())).mappings().first()
            return dict(r) if r else None

    def user(self, user_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(users).where(users.c.id == user_id)).mappings().first()
            return dict(r) if r else None

    def list_users(self) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(select(users).order_by(users.c.created_at)).mappings()]

    def count_users(self) -> int:
        with self.engine.connect() as c:
            return int(c.execute(select(func.count()).select_from(users)).scalar() or 0)

    def update_user(self, user_id: str, **fields: Any) -> None:
        allowed = {k: v for k, v in fields.items() if k in {"name", "password_hash", "role", "disabled",
                                                              "last_login_at"}}
        if allowed:
            with self.engine.begin() as c:
                c.execute(update(users).where(users.c.id == user_id).values(**allowed))

    # -- sessions --------------------------------------------------------------------------------
    def create_session(self, token_hash: str, user_id: str, expires_at: datetime, user_agent: str | None) -> None:
        with self.engine.begin() as c:
            c.execute(insert(sessions).values(token_hash=token_hash, user_id=user_id, created_at=_now(),
                                              expires_at=expires_at, user_agent=(user_agent or "")[:300]))

    def session_user(self, token_hash: str) -> dict[str, Any] | None:
        """The user behind a live session, or None when the session is unknown, expired or the user disabled."""
        with self.engine.connect() as c:
            r = c.execute(select(sessions.c.expires_at, users).select_from(sessions.join(
                users, users.c.id == sessions.c.user_id)).where(sessions.c.token_hash == token_hash)
            ).mappings().first()
        if r is None or r["disabled"]:
            return None
        exp = r["expires_at"]
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=UTC)
        if exp < _now():
            self.delete_session(token_hash)
            return None
        return {k: v for k, v in r.items() if k != "expires_at"}

    def delete_session(self, token_hash: str) -> None:
        with self.engine.begin() as c:
            c.execute(delete(sessions).where(sessions.c.token_hash == token_hash))

    def delete_user_sessions(self, user_id: str) -> None:
        with self.engine.begin() as c:
            c.execute(delete(sessions).where(sessions.c.user_id == user_id))

    # -- memberships -----------------------------------------------------------------------------
    def add_member(self, ws: str, user_id: str, role: str = "member", by: str | None = None) -> None:
        with self.engine.begin() as c:
            exists = c.execute(select(memberships.c.role).where(
                (memberships.c.workspace_id == ws) & (memberships.c.user_id == user_id))).first()
            if exists:
                c.execute(update(memberships).where((memberships.c.workspace_id == ws) &
                                                    (memberships.c.user_id == user_id)).values(role=role))
            else:
                c.execute(insert(memberships).values(workspace_id=ws, user_id=user_id, role=role,
                                                     added_at=_now(), added_by=by))

    def remove_member(self, ws: str, user_id: str) -> None:
        with self.engine.begin() as c:
            c.execute(delete(memberships).where((memberships.c.workspace_id == ws) &
                                                (memberships.c.user_id == user_id)))

    def members_of(self, ws: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(memberships.c.role, memberships.c.added_at, users.c.id, users.c.email,
                                    users.c.name).select_from(memberships.join(
                                        users, users.c.id == memberships.c.user_id))
                             .where(memberships.c.workspace_id == ws)).mappings()
            return [dict(r) for r in rows]

    def workspaces_of(self, user_id: str) -> dict[str, str]:
        """workspace id -> membership role for one user."""
        with self.engine.connect() as c:
            rows = c.execute(select(memberships.c.workspace_id, memberships.c.role)
                             .where(memberships.c.user_id == user_id))
            return {r[0]: r[1] for r in rows}

    # -- api keys --------------------------------------------------------------------------------
    def create_api_key(self, key_hash: str, user_id: str, label: str, role: str, workspaces_: list[str],
                       prefix: str) -> dict[str, Any]:
        row = {"key_hash": key_hash, "id": uuid.uuid4().hex, "user_id": user_id, "label": label[:200],
               "role": role, "workspaces": list(workspaces_), "prefix": prefix[:12], "created_at": _now(),
               "revoked": 0}
        with self.engine.begin() as c:
            c.execute(insert(api_keys).values(**row))
        return {k: v for k, v in row.items() if k != "key_hash"}

    def api_key_by_hash(self, key_hash: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(api_keys).where((api_keys.c.key_hash == key_hash) &
                                                 (api_keys.c.revoked == 0))).mappings().first()
            if r is None:
                return None
            row = dict(r)
        with self.engine.begin() as c:
            c.execute(update(api_keys).where(api_keys.c.key_hash == key_hash).values(last_used_at=_now()))
        return row

    def list_api_keys(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            q = select(api_keys).where(api_keys.c.revoked == 0)
            if user_id:
                q = q.where(api_keys.c.user_id == user_id)
            return [{k: v for k, v in dict(r).items() if k != "key_hash"}
                    for r in c.execute(q.order_by(api_keys.c.created_at)).mappings()]

    def revoke_api_key(self, key_id: str, user_id: str | None = None) -> bool:
        with self.engine.begin() as c:
            q = update(api_keys).where(api_keys.c.id == key_id).values(revoked=1)
            if user_id:
                q = q.where(api_keys.c.user_id == user_id)
            return c.execute(q).rowcount > 0

    # -- runs (jobs) -----------------------------------------------------------------------------
    def create_run(self, ws: str, kind: str, by: str) -> dict[str, Any]:
        row = {"id": uuid.uuid4().hex, "workspace_id": ws, "kind": kind, "status": "queued", "started_by": by,
               "started_at": _now(), "stages": [], "message": None, "result": None}
        with self.engine.begin() as c:
            c.execute(insert(runs).values(**row))
        return row

    def update_run(self, run_id: str, **fields: Any) -> None:
        allowed = {k: v for k, v in fields.items() if k in {"status", "finished_at", "stages", "message", "result"}}
        if allowed:
            with self.engine.begin() as c:
                c.execute(update(runs).where(runs.c.id == run_id).values(**allowed))

    def add_run_stage(self, run_id: str, stage: dict[str, Any]) -> None:
        r = self.run(run_id)
        if r is not None:
            self.update_run(run_id, stages=[*r["stages"], stage], message=f"finished {stage.get('stage')}")

    def run(self, run_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(runs).where(runs.c.id == run_id)).mappings().first()
            return dict(r) if r else None

    def list_runs(self, ws: str, limit: int = 20) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(runs).where(runs.c.workspace_id == ws)
                             .order_by(runs.c.started_at.desc()).limit(limit)).mappings()
            return [dict(r) for r in rows]

    def active_run(self, ws: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(runs).where((runs.c.workspace_id == ws) &
                                             (runs.c.status.in_(["queued", "running"])))).mappings().first()
            return dict(r) if r else None


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, sort_keys=True)
