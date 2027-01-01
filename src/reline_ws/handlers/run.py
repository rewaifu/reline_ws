"""`start` / `stop` / `status` / `attach`: the run lifecycle.

Path bases come from the request and are all optional: `root` (every node
path, the configs folder, a relative `models`), `models` (model files),
`configs` (presets folder). Without them the config is used as written, which
keeps old absolute-path configs running.

Validation happens before the gate is taken, so a rejected request can never
leave the server marked busy. The job always ends in a `finally` that retains
the outcome and releases the gate — a crashed pipeline, a stopped run or an
abandoned socket all free the server for the next start.

Failure contract: an exception anywhere in the run — a bare `BaseException` or
a Rust panic included — produces `done {ok: false, error, failure}`, never a
successful `done` and never silence. `failure` says what broke and where in a form
a client can translate (`errors.py`), `failure.env` what this machine runs. The UI
keeps errors in its run log, and a lying "готово" right after an error was exactly
the bug that made error messages appear to vanish.

Session contract: the run is owned by the registry, not by the socket that
started it. A dead socket only unsubscribes; the job keeps going, and a
reconnected client learns its `run_id` via `status` and resumes watching via
`attach`. A client that got no answer to its `start` repeats it: with a `run_id`
of its own the repeat joins the run it began instead of doing the work twice.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from ..environment import environment
from ..errors import Code, RunError, explain, in_worker
from ..pipeline import (
    PipelineWs,
    check_device,
    check_folders,
    check_input,
    check_order,
    check_readers,
    check_root,
    make_folders,
    place_outputs,
    sources_of,
)
from ..preprocess import MODELS_DIR, paths_of, run_preprocessors
from ..progress import Phase, ProgressTracker, Stage, Window, pipeline_windows, preprocess_windows
from ..protocol import (
    E_ACCEPTED,
    E_ATTACHED,
    E_DONE,
    E_PROGRESS,
    E_STATUS,
    E_WARNING,
    done_payload,
)
from ..runs import BusyError, RunRecord, RunRegistry, is_run_id

if TYPE_CHECKING:
    from ..session import Connection

logger = logging.getLogger("uvicorn.error")


async def handle_start(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    run_id = d.get("run_id")
    if run_id is not None:
        if not is_run_id(run_id):
            reason = "run_id must be 1-64 letters, digits, `-` or `_`"
            raise RunError(Code.INVALID_REQUEST, reason, reason=reason)
        known = conn.registry.get(run_id)
        if known is not None:
            await _rejoin(conn, request_id, known, d)
            return
    if conn.owned is not None:
        record = conn.registry.get(conn.owned)
        if record is not None and record.status == "running":
            raise RunError(Code.ALREADY_RUNNING, "this connection already has a run in progress")
        conn.owned = None
    raw_pipeline = d.get("pipeline")
    if raw_pipeline is None:
        raise RunError(Code.INVALID_REQUEST, "pipeline required", reason="pipeline required")
    root = conn.resolve_root(d.get("root"))
    try:
        nodes, preprocess, postprocess = PipelineWs.prepare_config(raw_pipeline, root)
    except Exception as exc:
        raise explain(exc, fallback=Code.INVALID_CONFIG)
    # both path bases come from `start` and are optional: absent `root` keeps
    # absolute/relative paths exactly as the config wrote them, absent `models`
    # keeps the server-wide folder (`RELINE_MODELS_DIR`).
    models_dir = conn.resolve_models(d.get("models")) or MODELS_DIR
    try:
        record = conn.registry.start(request_id, run_id)
    except BusyError as exc:
        # `run_id` sits next to the message: that is where a client that knows no
        # codes looks for the run to attach to. A client that numbered its own run
        # is told that this one is not it: an older runner cannot say, and there a
        # repeated `start` has to take the run in flight for its own
        await conn.refuse(
            request_id,
            RunError(Code.BUSY, "worker busy"),
            **({"run_id": exc.run_id} if exc.run_id else {}),
            **({"own": False} if run_id is not None else {}),
        )
        return
    try:
        conn.prepare_configs_dir(d.get("configs"))
    except OSError:
        conn.registry.abort(record)
        raise
    conn.owned = record.run_id
    conn.registry.attach(conn, record, request_id)
    await conn.reply(request_id, E_ACCEPTED, {"run_id": record.run_id})
    presets = [conn.configs_dir, conn.default_configs_dir]
    record.task = asyncio.create_task(
        _run_job(conn.registry, record, nodes, preprocess, postprocess, models_dir, root, presets)
    )


async def _rejoin(
    conn: "Connection", request_id: int, record: RunRecord, d: dict[str, Any]
) -> None:
    """A `start` that was already taken up: the client lost the answer, not the run.
    It gets the frames the first one would have got, from where the run is now, and
    its new connection remembers the same folders."""
    conn.resolve_root(d.get("root"))
    conn.resolve_models(d.get("models"))
    # a presets folder that cannot be made is no reason to refuse a run already taken
    with suppress(OSError):
        conn.prepare_configs_dir(d.get("configs"))
    result = record.result
    if result is None:
        conn.owned = record.run_id
        conn.registry.attach(conn, record, request_id)
    # taken together with `attach`: what comes later goes to the new connection by itself
    warnings = [*record.warnings]
    logger.info("run %s: start repeated, %s", record.run_id, record.status)
    await conn.reply(request_id, E_ACCEPTED, {"run_id": record.run_id})
    if result is not None:
        await conn.reply(request_id, E_DONE, result)
        return
    for warning in warnings:
        if record.result is None:
            await conn.reply(request_id, E_WARNING, {**warning, "run_id": record.run_id})
    if record.progress is not None and record.result is None:
        await conn.reply(request_id, E_PROGRESS, record.progress)


async def handle_stop(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    raw = d.get("run_id")
    run_id = raw if isinstance(raw, str) and raw else (conn.owned or _followed(conn))
    # without a number it is the caller's own run or none: a client that was just
    # told `busy` must not end the run it was refused for
    record = conn.registry.get(run_id) if run_id else None
    if record is None or record.status != "running":
        logger.debug("stop ignored: no running run to apply it to")
        await conn.reply(request_id, "ok")
        return
    record.cancel_event.set()
    await conn.reply(request_id, "ok")


def _followed(conn: "Connection") -> str | None:
    for run_id in conn.follow:
        return run_id
    return None


async def handle_status(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    raw = d.get("run_id")
    if isinstance(raw, str) and raw:
        record = conn.registry.get(raw)
        if record is None:
            raise RunError(Code.UNKNOWN_RUN, "unknown run_id")
        await conn.reply(request_id, E_STATUS, conn.registry.snapshot(record))
        return
    record = conn.registry.current() or conn.registry.retained()
    if record is None:
        await conn.reply(request_id, E_STATUS, {"status": "idle"})
        return
    await conn.reply(request_id, E_STATUS, conn.registry.snapshot(record))


async def handle_attach(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    raw = d.get("run_id")
    record = conn.registry.get(raw) if isinstance(raw, str) and raw else conn.registry.current()
    if record is None:
        if isinstance(raw, str) and raw:
            raise RunError(Code.UNKNOWN_RUN, "unknown run_id")
        raise RunError(Code.NO_ACTIVE_RUN, "no active run")
    # an attach remembers the run as "ours" when we are not already busy with
    # our own: `stop` without a `run_id` then stops the watched run
    own = conn.registry.get(conn.owned) if conn.owned is not None else None
    if own is None or own.status != "running":
        conn.owned = record.run_id
    conn.registry.attach(conn, record, request_id)
    await conn.reply(request_id, E_ATTACHED, conn.registry.snapshot(record))


async def _run_job(
    registry: RunRegistry,
    record: RunRecord,
    nodes: list[dict],
    preprocess: list[dict],
    postprocess: list[dict],
    models_dir: str,
    root: str | None,
    presets: list[str | None],
) -> None:
    """The run's task. However the work ends, the watchers get their `done` and the
    gate opens: a run that dies without either blocks the server until a restart."""

    async def publish(method: str, payload: dict[str, Any] | None) -> None:
        await registry.publish(record, method, payload)

    # the traceback of a failed run still holds its tensors: gigabytes of video memory
    gc.collect()
    tracker = ProgressTracker(publish, record.request_id)
    began = time.monotonic()
    logger.info("run %s started: %s", record.run_id, _outline(nodes, preprocess, postprocess))
    status = "failed"
    outcome = done_payload(ok=False, error="the run was interrupted")
    outcome["run_id"] = record.run_id
    try:
        error: RunError | None = None
        try:
            finished = await _work(
                record, tracker, nodes, preprocess, postprocess, models_dir, root, presets
            )
            status = "done" if finished else "cancelled"
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise  # the server is going down: there is nobody left to tell
        except BaseException as exc:
            error = explain(exc)
        seconds = time.monotonic() - began
        if error is None:
            outcome = done_payload(
                ok=status == "done", cancelled=status == "cancelled", warnings=record.warnings
            )
            logger.info("run %s %s in %.1fs", record.run_id, status, seconds)
        else:
            logger.error(
                "run %s failed after %.1fs [%s]: %s",
                record.run_id,
                seconds,
                error.code.value,
                error.line(),
                exc_info=error.__cause__,
            )
            failure = error.payload()
            failure["env"] = await asyncio.to_thread(environment)
            outcome = done_payload(
                ok=False, error=error.line(), failure=failure, warnings=record.warnings
            )
        outcome["run_id"] = record.run_id
        # Whoever comes while `done` is on its way to the others is not on their
        # list: the record is what tells it that the run is over.
        record.status, record.result = status, outcome
        # Terminal frame first: `finish` unsubscribes the watchers, so publishing
        # after it would deliver `done` to nobody — exactly the silent-run bug.
        await registry.publish(record, E_DONE, dict(outcome))
    finally:
        registry.finish(record, status, outcome)


async def _work(
    record: RunRecord,
    tracker: ProgressTracker,
    nodes: list[dict],
    preprocess: list[dict],
    postprocess: list[dict],
    models_dir: str,
    root: str | None,
    presets: list[str | None],
) -> bool:
    """Both phases of a run. Returns False when it was cancelled."""
    if not nodes and not preprocess and not postprocess:
        raise RunError(Code.EMPTY_PIPELINE, "pipeline is empty: nothing to do")
    await in_worker(check_order, nodes)
    await in_worker(check_device, nodes)
    await in_worker(check_folders, nodes)
    await in_worker(check_root, nodes, root)
    # `cleandir` goes last, wherever the config has it: it deletes the previous result,
    # so everything that can refuse the run has to come before it. A folder is unpacked
    # before the folders inside it: they may come out of its archives
    preprocess = sorted(
        preprocess,
        key=lambda item: (item.get("type") == "cleandir", *paths_of("unarchive", [item], root)),
    )
    cleaned = paths_of("cleandir", preprocess, root)
    outputs = [*cleaned, *paths_of("folder_writer", nodes, root)]

    async def run_kinds(*kinds: str) -> bool:
        return await run_preprocessors(
            preprocess,
            nodes,
            root,
            tracker,
            preprocess_windows(preprocess),
            record.cancel_event,
            models_dir,
            [*presets, *await in_worker(sources_of, nodes, postprocess)],
            kinds,
            outputs,
        )

    # Two phases, two bars: the preprocessors fill the bar from 0 %, and
    # `begin_phase` resets it once they are through, so a long download
    # does not eat the image loop's scale.
    if preprocess:
        await tracker.begin_phase(Phase.PREPROCESS)
        await run_kinds()
        unpacked = paths_of("unarchive", preprocess, root)
        await in_worker(check_readers, nodes, unpacked)
        if not await run_kinds("download", "unarchive"):
            return False
    for problem in await in_worker(place_outputs, nodes, postprocess, cleaned, root):
        await tracker.warn(problem)
    if cleaned:
        await tracker.open_stage(Stage.READ, Window(0.0, 0.0))
    else:
        await tracker.begin_phase(Phase.PROCESS)
    await in_worker(check_input, nodes, cleaned, record.cancel_event)
    if record.cancel_event.is_set():
        return False
    # `build` constructs every node, and an upscale node loads its model
    # (disk, CUDA init) right there: seconds of blocking work. On the
    # event loop it froze the heartbeat and every other socket — the
    # client then gave the connection up as dead exactly when a run
    # started, and could not redial until the load was over.
    pipeline = await in_worker(PipelineWs.build, nodes, postprocess)
    if cleaned:
        if not await run_kinds("cleandir"):
            return False
        await in_worker(make_folders, pipeline.steps)
        await tracker.begin_phase(Phase.PROCESS)
    read_window, image_window = pipeline_windows()
    if not await pipeline.run(tracker, record.cancel_event, read_window, image_window):
        return False
    await tracker.finish()
    return True


def _outline(*sections: list[dict]) -> str:
    """The run in one log line: `folder_reader > upscale > folder_writer | download`."""
    chains = (" > ".join(str(item.get("type")) for item in items) for items in sections)
    return " | ".join(chain for chain in chains if chain) or "empty"
