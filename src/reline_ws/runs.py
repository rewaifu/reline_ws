"""Run registry: runs that outlive the connection that started them.

One run at a time (GPU-bound, `BusyGate`). The old contract cancelled the job
when its socket died; the new one keeps it running detached, so a client that
lost the network (sleeping tab, flapping tunnel, restarted proxy) can
`attach` by `run_id` and keep watching.

A client that lost the network before `accepted` cannot tell whether its `start`
got through, so it may name the run itself (`start {run_id}`) and repeat the
frame: a number the registry knows never begins a second job. That is why the
finished runs are remembered (`KEEP_FINISHED`), not the last one alone — it is
also how a client that dropped at 99 % reads its `done`.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .gate import BusyGate
from .protocol import E_WARNING, event

if TYPE_CHECKING:
    from .session import Connection

#: how long the last finished run is the answer to a `status` that names none
RETAIN_S = 300.0
#: how many finished runs are remembered by their number. A count and not a time:
#: a laptop that slept for hours still repeats the `start` it got no answer to
KEEP_FINISHED = 100

#: a number a client may give its run: it goes to the log and to other clients
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class BusyError(Exception):
    """A run is already in flight; `run_id` names it (None when unknown)."""

    def __init__(self, run_id: str | None) -> None:
        super().__init__("worker busy")
        self.run_id = run_id


@dataclass
class RunRecord:
    """One run: the work, its latest numbers, and who watches it."""

    run_id: str
    request_id: int
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    status: str = "running"  # running | done | failed | cancelled
    progress: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    finished_at: float | None = None
    #: key `id(conn)` -> the connection watching this run
    holders: dict[int, "Connection"] = field(default_factory=dict)


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def is_run_id(raw: Any) -> bool:
    return isinstance(raw, str) and _RUN_ID.fullmatch(raw) is not None


class RunRegistry:
    """The server-wide runs: at most one active, plus the finished ones."""

    def __init__(self, gate: BusyGate) -> None:
        self._gate = gate
        self._active: RunRecord | None = None
        #: run_id -> run, the oldest first
        self._finished: dict[str, RunRecord] = {}

    # -- lookup ----------------------------------------------------------

    def current(self) -> RunRecord | None:
        """The run in flight, if any."""
        return self._active

    def retained(self) -> RunRecord | None:
        """The last finished run, while its retention window lasts."""
        last = next(reversed(self._finished.values()), None)
        if last is None or last.finished_at is None:
            return None
        return last if time.monotonic() - last.finished_at <= RETAIN_S else None

    def get(self, run_id: str) -> RunRecord | None:
        """Active or finished run by id; None when unknown or long forgotten."""
        if self._active is not None and self._active.run_id == run_id:
            return self._active
        return self._finished.get(run_id)

    # -- lifecycle -------------------------------------------------------

    def start(self, request_id: int, run_id: str | None = None) -> RunRecord:
        """Take the gate for a new run; raises BusyError while one runs. `run_id`
        is the client's own number for it, one that `get` does not know."""
        if self._active is not None:
            raise BusyError(self._active.run_id)
        if not self._gate.acquire():
            raise BusyError(None)
        record = RunRecord(run_id=run_id or new_run_id(), request_id=request_id)
        self._active = record
        return record

    def abort(self, record: RunRecord) -> None:
        """Drop a run that never started (bad configs dir): no retain, no done."""
        if self._active is record:
            self._active = None
        record.holders.clear()
        self._gate.release()

    def finish(self, record: RunRecord, status: str, result: dict[str, Any]) -> None:
        """The job is over: retain the outcome, free the gate, let go of watchers."""
        record.status = status
        record.result = result
        record.finished_at = time.monotonic()
        record.task = None
        for conn in list(record.holders.values()):
            conn.follow.pop(record.run_id, None)
        record.holders.clear()
        if self._active is record:
            self._active = None
        self._finished[record.run_id] = record
        if len(self._finished) > KEEP_FINISHED:
            del self._finished[next(iter(self._finished))]
        self._gate.release()

    # -- watching ---------------------------------------------------------

    def attach(self, conn: "Connection", record: RunRecord, request_id: int) -> None:
        """Subscribe a connection to a run's frames (id maps to its request)."""
        conn.follow[record.run_id] = request_id
        record.holders[id(conn)] = conn

    def detach(self, conn: "Connection", run_id: str | None = None) -> None:
        """Unsubscribe a connection from one run, or from every run it follows."""
        names = [run_id] if run_id is not None else list(conn.follow)
        for name in names:
            conn.follow.pop(name, None)
            record = self.get(name)
            if record is not None:
                record.holders.pop(id(conn), None)

    def snapshot(self, record: RunRecord) -> dict[str, Any]:
        """What `status`/`attached` report: phase, last numbers, outcome."""
        data: dict[str, Any] = {"run_id": record.run_id, "status": record.status}
        if record.progress is not None:
            data["progress"] = record.progress
        if record.result is not None:
            data["result"] = record.result
        elif record.warnings:
            data["warnings"] = [*record.warnings]
        return data

    def note_progress(self, record: RunRecord, payload: dict[str, Any]) -> None:
        """Remember the latest numbers, so a late attacher sees where the run is."""
        record.progress = dict(payload)
        record.progress["run_id"] = record.run_id

    async def publish(self, record: RunRecord, method: str, payload: dict[str, Any] | None = None) -> None:
        """One frame to every watcher; a dead watcher just stops watching.

        A failed write detaches that connection only — the run itself is
        unaffected. Cancelling the job because one of several watchers went
        away would make `attach` useless the moment the first tab sleeps.
        """
        if method == E_WARNING and payload is not None:
            record.warnings.append(payload)
        frame_payload = dict(payload or {})
        frame_payload["run_id"] = record.run_id
        if method == "progress":
            self.note_progress(record, frame_payload)
        for conn in list(record.holders.values()):
            reply_id = conn.follow.get(record.run_id, record.request_id)
            if not await conn.send(event(method, reply_id, frame_payload)):
                self.detach(conn, record.run_id)
