"""Preprocessors: the part of a config that runs before the pipeline.

Three kinds, all real (WS_API.md, «Препроцессоры»):

* `download` — installs an upscale model into the run's model folder (the
  `models` base from `start`, `RELINE_MODELS_DIR` when absent) and repoints every
  upscale node that asked for it by name (see `models.py`);
* `unarchive` — unpacks the archives in a reader's folder and in its subfolders
  (see `archives.py`);
* `cleandir` — empties a writer's output folder before the run, so stale files
  from the previous run cannot mix with the new ones. Goes last, after the checks
  of the pipeline: a run that is refused keeps the previous result.

Both are blocking file work, so each item runs in a worker thread while the
event loop polls a small shared state for progress and cancellation. The
thread cannot be killed. One that changes the files of the user ends at the next
file, and the cancelled run waits for that; a download ends at its next chunk, an
unpacker finishes in the background, in a temporary folder.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Collection

from ..errors import MAX_FILES, Code, RunError, abandon, in_worker
from ..pipeline import (
    PATH_PREPROCESSORS,
    PICTURE_EXTENSIONS,
    check_source,
    holds,
    place_of,
    resolve_path,
    visible_files,
)
from ..progress import ProgressTracker, Stage, Window
from .archives import ARCHIVE_SUFFIXES, dearchive, find_archives
from .models import install_model, normalize_options, rewrite_upscale_models

logger = logging.getLogger("uvicorn.error")

MODELS_DIR = os.environ.get("RELINE_MODELS_DIR") or "/content/models"
#: how often the event loop checks the worker for news
POLL_S = 0.2
PREPROCESSORS = ("download", *PATH_PREPROCESSORS)


@dataclass
class StepState:
    """Progress of one item: written by the worker thread, read by the loop."""

    done: int = 0
    total: int = 0
    label: str | None = None
    bytes_done: int = 0
    bytes_total: int = 0
    #: what the user should hear about, the loop passes it on
    warnings: list[RunError] = field(default_factory=list)
    stopped: bool = False
    #: from here on the worker changes the files of the user, a stop waits for its end
    changes_files: bool = False

    def check_stop(self) -> None:
        if self.stopped:
            raise InterruptedError("the run was stopped")


def _stage_of(item: dict[str, Any]) -> tuple[Stage, str]:
    kind = str(item.get("type"))
    if kind == "download":
        options = normalize_options(item.get("options"))
        return Stage.DOWNLOAD, str(options.get("name") or "download")
    if kind == "cleandir":
        options = normalize_options(item.get("options"))
        return Stage.UNARCHIVE, os.path.basename(str(options.get("path") or "cleandir"))
    return Stage.UNARCHIVE, os.path.basename(str(normalize_options(item.get("options")).get("path") or "unarchive"))


def _run_download(state: StepState, models_dir: str, nodes: list[dict], options: dict[str, Any]) -> None:
    name = str(options.get("name") or "").strip()
    if not name:
        logger.warning("download: empty name, skipped")
        return
    url = options.get("url")
    state.label = name

    def on_bytes(done: int, total: int) -> None:
        state.check_stop()
        # bytes only: the tracker turns them into percent and speed itself
        state.bytes_done = done
        state.bytes_total = total

    path = install_model(models_dir, name, url if isinstance(url, str) else None, on_bytes)
    rewritten = rewrite_upscale_models(nodes, name, path)
    if rewritten:
        logger.info("download: %d upscale node(s) repointed to %s", rewritten, path)


_UNPACKING = threading.Lock()


def _run_unarchive(state: StepState, folder: str, outputs: Collection[str] = ()) -> None:
    def on_archive(name: str, finished: bool) -> None:
        state.check_stop()
        # the name labels the unpack while it runs; the counter only moves once
        # the archive is actually out (see `StepCallback`)
        state.label = name
        if finished:
            state.done += 1

    def before_moving() -> None:
        state.changes_files = True
        state.check_stop()

    while not _UNPACKING.acquire(timeout=POLL_S):
        state.check_stop()
    try:
        to_come = any(holds(folder, output) or holds(output, folder) for output in outputs)
        check_source(folder, folder=True, to_come=to_come)
        # that was the place of an archive in older versions
        for suffix in sorted(ARCHIVE_SUFFIXES):
            archive = os.path.normpath(folder) + suffix
            if os.path.isfile(archive):
                message = f"{archive} lies next to {folder}, not in it"
                state.warnings.append(RunError(Code.ARCHIVE_BESIDE, message, path=archive))
        state.total = len(find_archives(folder, outputs))
        dearchive(folder, on_archive, outputs, state.warnings.append, before_moving)
        # nested archives can push the total up while we unpack
        state.total = max(state.total, state.done)
    finally:
        _UNPACKING.release()


def _remove(path: str, state: StepState) -> None:
    """`shutil.rmtree` that a stop ends at the next file."""
    state.check_stop()
    # on an exFAT disk macOS deletes `._a.png` along with `a.png`
    with suppress(FileNotFoundError):
        if os.path.isdir(path) and not os.path.islink(path) and not os.path.isjunction(path):
            for entry in os.listdir(path):
                _remove(os.path.join(path, entry), state)
            os.rmdir(path)
        else:
            os.remove(path)


def _run_cleandir(state: StepState, target: str) -> None:
    """Empty `target` in place: every entry inside goes, the folder itself
    stays (the writer recreates what it needs). A missing folder is already
    fine — nothing to clean. Anything that cannot be removed is logged, left
    alone and counted: old files next to the new ones are a warning, not a run
    error."""
    state.total = 1
    state.label = os.path.basename(target) or target
    if not os.path.isdir(target):
        state.done = 1
        return
    others = [
        path
        for path in visible_files(target)
        if os.path.splitext(path)[1].lower() not in PICTURE_EXTENSIONS
    ]
    left = 0
    state.changes_files = True
    for entry in os.listdir(target):
        path = os.path.join(target, entry)
        try:
            _remove(path, state)
        except InterruptedError:
            break
        except OSError as exc:
            logger.warning("cleandir: cannot remove %s: %s", path, exc)
            left += 1
    if left:
        state.warnings.append(
            RunError(
                Code.CLEAN_INCOMPLETE,
                f"{left} entries could not be removed from {target}",
                path=target,
                count=left,
            )
        )
    deleted = sorted(os.path.relpath(path, target) for path in others if not os.path.lexists(path))
    if deleted:
        state.warnings.append(
            RunError(
                Code.FILES_DELETED,
                f"{len(deleted)} files that are not images were deleted from {target}",
                path=target,
                count=len(deleted),
                names=deleted[:MAX_FILES],
            )
        )
    state.done = 1


def paths_of(kind: str, preprocess: list[dict[str, Any]], root: str | None) -> list[str]:
    """What the preprocessors of one kind are going to work on."""
    return [
        resolve_path(str(normalize_options(item.get("options")).get("path")), root)
        for item in preprocess
        if item.get("type") == kind
    ]


def check_preprocess(preprocess: list[dict[str, Any]], root: str | None, keep: list[str]) -> None:
    """Refuse the section before any of it runs.

    A type this runner does not know is not skipped: the pipeline behind it counts
    on what it was meant to prepare. And `cleandir` never takes down a folder with
    something the run (or the machine) needs inside — the images it is about to
    read, the models, the saved presets, the root itself. One wrong path in the UI
    would otherwise delete them all, and there is no undo.
    """
    for position, item in enumerate(preprocess):
        kind = item.get("type")
        error: RunError | None = None
        if kind not in PREPROCESSORS:
            error = RunError(Code.UNKNOWN_NODE, f"unknown preprocessor: {kind}", type=str(kind))
        elif kind == "cleandir":
            target = resolve_path(str(normalize_options(item.get("options")).get("path")), root)
            held = next((path for path in keep if holds(target, path)), None)
            if held is not None:
                error = RunError(
                    Code.CLEAN_REFUSED,
                    f"refusing to empty {target}: {held} is inside",
                    path=target,
                    holds=held,
                )
        if error is not None:
            error.at = place_of("preprocess", item, position)
            raise error


async def _run_step(
    tracker: ProgressTracker,
    cancel_event: asyncio.Event,
    window: Window,
    stage: Stage,
    label: str,
    worker: Any,
    path: str,
    at: dict[str, Any],
) -> bool:
    """Run one blocking worker in a thread, streaming its progress and warnings.
    Returns False when the run was cancelled meanwhile. `path` is what it works on,
    for an error that does not say."""
    state = StepState()

    async def warn() -> None:
        while state.warnings:
            problem = state.warnings.pop(0)
            problem.at = at
            await tracker.warn(problem)

    # `node` tells emptying from unpacking: older editors would not know a new stage
    await tracker.open_stage(stage, window, label=label, node=at["node"])
    task = asyncio.create_task(in_worker(worker, state, path=path, **at))
    while not task.done():
        await tracker.update(
            done=state.done,
            total=state.total,
            label=state.label,
            bytes_done=state.bytes_done,
            bytes_total=state.bytes_total,
        )
        await warn()
        state.stopped = cancel_event.is_set()
        if state.stopped and not state.changes_files:
            break
        await asyncio.sleep(POLL_S)
    await warn()
    if state.stopped:
        logger.info("preprocess cancelled while %s was running", label)
        abandon(task)
        return False
    await task
    # closing frame of the step: forced, because a step faster than the
    # throttle interval would otherwise never report what it did
    await tracker.update(
        done=state.done or 1,
        total=state.total or max(state.done, 1),
        label=state.label,
        bytes_done=state.bytes_done,
        bytes_total=state.bytes_total,
        force=True,
    )
    return True


async def run_preprocessors(
    preprocess: list[dict[str, Any]],
    nodes: list[dict],
    root: str | None,
    tracker: ProgressTracker,
    windows: list[Window],
    cancel_event: asyncio.Event,
    models_dir: str = MODELS_DIR,
    keep: list[str | None] | None = None,
    kinds: tuple[str, ...] = PREPROCESSORS,
    outputs: Collection[str] = (),
) -> bool:
    """Run the preprocess section, or only the `kinds` whose turn it is: it is checked
    whole every time. Returns False when cancelled.

    `nodes` is mutated in place (upscale model paths are repointed at the
    installed files), so the pipeline must be built after this returns. `keep`
    is what must survive, the images the run reads first of all: `cleandir`
    refuses a folder that holds any of it. `outputs` is where the config writes:
    `unarchive` leaves the archives there alone.
    """
    held = [path for path in (root, models_dir, *(keep or ())) if path]
    await in_worker(check_preprocess, preprocess, root, held)
    for index, item in enumerate(preprocess):
        if item.get("type") not in kinds:
            continue
        if cancel_event.is_set():
            return False
        stage, label = _stage_of(item)
        options = normalize_options(item.get("options"))
        at = place_of("preprocess", item, index)
        window = windows[index] if index < len(windows) else Window(0.0, 0.0)
        target = models_dir if stage is Stage.DOWNLOAD else resolve_path(str(options.get("path")), root)
        if stage is Stage.DOWNLOAD:
            worker = lambda state, _o=options: _run_download(state, models_dir, nodes, _o)
        elif item.get("type") == "cleandir":
            worker = lambda state, _t=target: _run_cleandir(state, _t)
        else:
            worker = lambda state, _t=target: _run_unarchive(state, _t, outputs)
        if not await _run_step(tracker, cancel_event, window, stage, label, worker, target, at):
            return False
    return True
