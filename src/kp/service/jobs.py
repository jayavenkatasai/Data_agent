"""Background jobs started from the application (pipeline runs, knowledge setup), tracked in the ops ``runs``
table so a browser can poll their progress.

Each job runs in a daemon thread. Because the graph writer is single-writer, pipeline jobs are serialised
through one process-wide lock: jobs for different workspaces queue behind each other (status ``queued`` while
they wait), and a workspace never has more than one queued/running job at a time."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from kp.common.observability import get_logger, log
from kp.platform import Platform

logger = get_logger(__name__)

Progress = Callable[[str, float, dict[str, Any]], None]
JobFn = Callable[[Progress], Any]

INTERRUPTED = "interrupted by a restart"
ACTIVE = ("queued", "running")


class JobBusy(Exception):
    """A job is already queued or running for this workspace."""


class JobRunner:
    """Runs one ``fn(progress) -> dict`` per workspace at a time and records its progress in ``ops.runs``.

    ``progress(stage, seconds, details)`` appends ``{"stage", "seconds", "details"}`` to the run's stages; the
    pseudo-stage ``"message"`` (``details={"text": ...}``) only updates the run's free-text status."""

    def __init__(self, p: Platform, *, recover: bool = True) -> None:
        self.p = p
        self.ops = p.ops
        self._pipeline_lock = threading.Lock()  # the graph writer is single-writer: one job at a time
        self._admission = threading.Lock()  # active_run check + create_run must be atomic
        self._threads: dict[str, threading.Thread] = {}
        if recover:
            self.recover()

    # -- lifecycle -------------------------------------------------------------------------------
    def recover(self) -> int:
        """Runs left queued/running by a process that died can never finish: mark them failed."""
        n = 0
        for w in self.ops.list_workspaces():
            for r in self.ops.list_runs(w["id"], limit=1000):
                if r["status"] in ACTIVE and r["id"] not in self._threads:
                    self.ops.update_run(r["id"], status="failed", finished_at=_now(), message=INTERRUPTED)
                    n += 1
        if n:
            log(logger, logging.WARNING, "runs interrupted by a restart marked failed", count=n)
        return n

    def start(self, ws: str, kind: str, by: str, fn: JobFn) -> dict[str, Any]:
        """Create a run row and execute ``fn`` in a daemon thread; raises JobBusy when the workspace has one."""
        with self._admission:
            active = self.ops.active_run(ws)
            if active is not None:
                raise JobBusy(f"workspace {ws!r} already has a {active['status']} {active['kind']} run "
                              f"({active['id']})")
            run = self.ops.create_run(ws, kind, by)
        t = threading.Thread(target=self._execute, args=(run["id"], ws, kind, fn),
                             name=f"kp-job-{run['id'][:8]}", daemon=True)
        self._threads[run["id"]] = t
        t.start()
        return run

    def run_pipeline(self, ws: str, by: str) -> dict[str, Any]:
        """Discover, profile, enrich, map and index every source of the workspace in the background."""
        return self.start(ws, "pipeline", by, lambda progress: self.p.run(ws, progress).as_dict())

    def wait(self, run_id: str, timeout: float | None = 120.0) -> dict[str, Any] | None:
        """Block until the job's thread finishes (or the timeout passes) and return the run row. For tests."""
        t = self._threads.get(run_id)
        if t is not None:
            t.join(timeout)
        return self.ops.run(run_id)

    def active(self) -> list[str]:
        """Ids of the runs whose threads are still alive."""
        return [rid for rid, t in self._threads.items() if t.is_alive()]

    # -- execution -------------------------------------------------------------------------------
    def _execute(self, run_id: str, ws: str, kind: str, fn: JobFn) -> None:
        def progress(stage: str, seconds: float, details: dict[str, Any] | None = None) -> None:
            details = details or {}
            if stage == "message":
                self.ops.update_run(run_id, message=str(details.get("text", "")))
                return
            self.ops.add_run_stage(run_id, {"stage": stage, "seconds": round(float(seconds or 0), 3),
                                            "details": _jsonable(details)})

        with self._pipeline_lock:
            self.ops.update_run(run_id, status="running", message="started")
            log(logger, logging.INFO, "job started", run=run_id, workspace=ws, kind=kind)
            try:
                result = fn(progress)
            except Exception as exc:  # noqa: BLE001 - the error is the run's outcome, not the server's
                message = str(exc).strip() or exc.__class__.__name__
                log(logger, logging.ERROR, "job failed", run=run_id, workspace=ws, kind=kind, error=message)
                self.ops.update_run(run_id, status="failed", finished_at=_now(), message=message)
            else:
                self.ops.update_run(run_id, status="done", finished_at=_now(), message="done",
                                    result=_jsonable(result if result is not None else {}))
                log(logger, logging.INFO, "job done", run=run_id, workspace=ws, kind=kind)
            finally:
                self._threads.pop(run_id, None)


def _now() -> datetime:
    return datetime.now(UTC)


def _jsonable(value: Any) -> Any:
    """What the JSON columns accept: dataclasses, paths and datetimes become strings."""
    return json.loads(json.dumps(value, default=str))
