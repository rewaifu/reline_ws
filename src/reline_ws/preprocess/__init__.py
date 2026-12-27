"""Preprocessors: the part of a config that runs before the pipeline.

Three kinds, all real (WS_API.md, «Препроцессоры»):

* `download` — installs an upscale model into the run's model folder (the
  `models` base from `start`, `RELINE_MODELS_DIR` when absent) and repoints every
  upscale node that asked for it by name (see `models.py`);
* `unarchive` — unpacks every archive in a folder, given as `/raws` or `/raws.zip`;
  an empty folder is filled from the archive of its name (see `archives.py`);
* `cleandir` — empties a writer's output folder before the run, so stale files
  from the previous run cannot mix with the new ones. Goes last, after the checks
  of the pipeline: a run that is refused keeps the previous result.

Both are blocking file work, so each item runs in a worker thread while the
event loop polls a small shared state for progress and cancellation. The
thread cannot be killed; a cancelled step therefore stops being reported and
the run ends, while the worker finishes what it was doing in the background.
"""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import shutil
import threading
from dataclasses import dataclass
from typing import Any

from ..errors import Code, RunError, abandon, in_worker
from ..pipeline import PATH_PREPROCESSORS, holds, place_of, resolve_path
from ..progress import ProgressTracker, Stage, Window
from .archives import STAGING, archive_beside, dearchive, find_archives, unpacked_folder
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
    #: entries `cleandir` could not remove
    left: int = 0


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
        # bytes only: the tracker turns them into percent and speed itself
        state.bytes_done = done
        state.bytes_total = total

    path = install_model(models_dir, name, url if isinstance(url, str) else None, on_bytes)
    rewritten = rewrite_upscale_models(nodes, name, path)
    if rewritten:
        logger.info("download: %d upscale node(s) repointed to %s", rewritten, path)


_UNPACKING = threading.Lock()


def _run_unarchive(state: StepState, target: str) -> None:
    def on_archive(name: str, finished: bool) -> None:
        # the name labels the unpack while it runs; the counter only moves once
        # the archive is actually out (see `StepCallback`)
        state.label = name
        if finished:
            state.done += 1

    with _UNPACKING:
        folder = unpacked_folder(os.path.abspath(target))
        empty = all(name.startswith(".") for _, _, names in os.walk(folder) for name in names)
        interrupted = os.path.isdir(f"{folder}{STAGING}")
        archive = target if os.path.isfile(target) else None
        if archive is None and (empty or interrupted):
            archive = archive_beside(folder)
        if archive is None and empty:
            raise RunError(Code.ARCHIVE_NOT_FOUND, f"archive does not exist: {target}", path=target)
        state.total = 1 if archive else len(find_archives(folder))
        dearchive(archive or folder, on_archive)
        # nested archives can push the total up while we unpack
        state.total = max(state.total, state.done)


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
    for entry in os.listdir(target):
        path = os.path.join(target, entry)
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
        except OSError as exc:
            logger.warning("cleandir: cannot remove %s: %s", path, exc)
            state.left += 1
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
    would otherwise delete them all, and there is no undo. The pages of an archive are
    among them: `cleandir` comes after `unarchive`, and the archive is gone by then.
    """
    archives = paths_of("unarchive", preprocess, root)
    for position, item in enumerate(preprocess):
        kind = item.get("type")
        error: RunError | None = None
        if kind not in PREPROCESSORS:
            error = RunError(Code.UNKNOWN_NODE, f"unknown preprocessor: {kind}", type=str(kind))
        elif kind == "cleandir":
            target = resolve_path(str(normalize_options(item.get("options")).get("path")), root)
            filled = [
                unpacked_folder(path)
                for archive in archives
                for path in (archive, *glob.glob(f"{glob.escape(os.path.abspath(target))}.*"))
                if holds(archive, path) or holds(unpacked_folder(archive), path)
            ]
            held = next((path for path in (*keep, *filled) if holds(target, path)), None)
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
) -> StepState | None:
    """Run one blocking worker in a thread, streaming its progress. Returns what
    the worker counted, or None when the run was cancelled meanwhile. `path` is
    what it works on, for an error that does not say."""
    state = StepState()
    await tracker.open_stage(stage, window, label=label)
    task = asyncio.create_task(in_worker(worker, state, path=path, **at))
    while not task.done():
        await tracker.update(
            done=state.done,
            total=state.total,
            label=state.label,
            bytes_done=state.bytes_done,
            bytes_total=state.bytes_total,
        )
        if cancel_event.is_set():
            logger.info("preprocess cancelled while %s was running", label)
            abandon(task)
            return None
        await asyncio.sleep(POLL_S)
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
    return state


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
) -> bool:
    """Run the preprocess section, or only the `kinds` whose turn it is: it is checked
    whole every time. Returns False when cancelled.

    `nodes` is mutated in place (upscale model paths are repointed at the
    installed files), so the pipeline must be built after this returns. `keep`
    is what must survive, the images the run reads first of all: `cleandir`
    refuses a folder that holds any of it.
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
            worker = lambda state, _t=target: _run_unarchive(state, _t)
        state = await _run_step(tracker, cancel_event, window, stage, label, worker, target, at)
        if state is None:
            return False
        if state.left:
            problem = RunError(
                Code.CLEAN_INCOMPLETE,
                f"{state.left} entries could not be removed from {target}",
                path=target,
                count=state.left,
            )
            problem.at = at
            tracker.warn(problem)
    return True
