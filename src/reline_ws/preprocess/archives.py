"""Archive helpers for the `unarchive` preprocessor (patool based).

Extraction is recursive: an archive inside an archive is unpacked where it
landed, and an archive is removed only after its content has been fully
extracted, so an interrupted run never loses data it has not written yet.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Callable

import patoolib
from patoolib.util import PatoolError

from ..errors import Code, RunError, reason_of

logger = logging.getLogger("uvicorn.error")

ARCHIVE_SUFFIXES = {
    ".zip",
    ".tar",
    ".7z",
    ".rar",
    ".gz",
    ".bz2",
    ".xz",
    ".zst",
    ".lz4",
    ".lzma",
}

#: `on_step(name, finished)`: the archive that is being unpacked right now, and
#: whether it is through. Announcing the name at the start is what labels a long
#: extraction; counting it at the end is what keeps the bar honest — a counter
#: that ticks before `extract` returns parks the bar at 100 % for as long as the
#: unpack really takes.
StepCallback = Callable[[str, bool], None]


def is_archive(path: str) -> bool:
    try:
        return os.path.isfile(path) and patoolib.is_archive(path)
    except Exception:
        return False


def strip_archive_suffixes(name: str) -> str:
    """`4x_a.tar.xz` -> `4x_a` (patool names multi-suffix archives too)."""
    stem = name
    while Path(stem).suffix.lower() in ARCHIVE_SUFFIXES:
        stem = Path(stem).stem
    return stem


def count_archives(target: str) -> int:
    """How many archives an `unarchive` step starts with — a cheap scandir
    walk, used to size the progress of that step. Nested archives are only
    discovered while unpacking, so the count grows as the step runs and the
    caller keeps reporting the latest value."""
    if os.path.isfile(target):
        return 1
    if not os.path.isdir(target):
        return 0
    return sum(
        1
        for _dirpath, _dirnames, filenames in os.walk(target)
        for name in filenames
        if Path(name).suffix.lower() in ARCHIVE_SUFFIXES
    )


def _merge(source: str, target: str) -> None:
    """Move everything under `source` into `target`, overwriting by name."""
    for entry in os.listdir(source):
        src = os.path.join(source, entry)
        dst = os.path.join(target, entry)
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            _merge(src, dst)
        else:
            os.replace(src, dst)


def extract(archive: str, outdir: str) -> None:
    """Unpack one archive into `outdir`, replacing what is already there.

    Extracting straight into a folder that already holds the same names is not
    overwriting: the unpacker appends `_1` to every collision, so a second run
    of the same config doubled its own input (220 images became 440, then 880)
    and the reader happily processed the copies. A staging folder plus a
    name-for-name merge makes the step idempotent — a re-run, or the replayed
    `start` of a reconnected client, lands the same files in the same place.
    """
    staging = f"{outdir}.part"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        # never interactive: on an archive with a password the unpacker would sit
        # on its prompt in the server's terminal, and the run with it, forever
        patoolib.extract_archive(archive, outdir=staging, verbosity=-1, interactive=False)
        # the merge starts only once the archive is fully out, so `outdir` never
        # shows a half-extracted tree
        os.makedirs(outdir, exist_ok=True)
        _merge(staging, outdir)
    except PatoolError as exc:
        raise _archive_error(archive, outdir, exc) from exc
    finally:
        # half an archive left behind would be read as images by the next run
        shutil.rmtree(staging, ignore_errors=True)


#: `could not find an executable program to extract format rar; candidates are rar,unrar,7z`
_NO_PROGRAM = re.compile(r"could not find an executable program to \w+ format ([\w-]+).*candidates are (.*)")
#: `Command `['/usr/bin/7z', 'x', '-y', …]' returned non-zero exit status 2`
_GAVE_UP = re.compile(r"Command `\['([^']+)'.*returned non-zero exit status (-?\d+)", re.DOTALL)
#: a disk with less than this left is what stopped the unpacker
_NO_SPACE_BYTES = 1024 * 1024


def _archive_error(archive: str, outdir: str, exc: PatoolError) -> RunError:
    """patool shells out: either the unpacker is not installed on this machine, or
    it ran and gave up — and then all patool knows is its exit status."""
    parent = os.path.dirname(outdir) or "."
    if shutil.disk_usage(parent).free < _NO_SPACE_BYTES:
        return RunError(
            Code.DISK_FULL, f"no space left on the disk to unpack {archive}", path=parent
        )
    missing = _NO_PROGRAM.search(str(exc))
    if missing is not None:
        return RunError(
            Code.ARCHIVE_TOOL_MISSING,
            f"no program to unpack {missing[1]} is installed (any of: {missing[2]}): {archive}",
            path=archive,
            format=missing[1],
            tools=missing[2],
        )
    gave_up = _GAVE_UP.search(str(exc))
    return RunError(
        Code.ARCHIVE_INVALID,
        f"archive cannot be unpacked: {archive}",
        path=archive,
        # the whole command line is noise to a person; the traceback keeps it
        reason=f"{os.path.basename(gave_up[1])} exited with status {gave_up[2]}"
        if gave_up is not None
        else reason_of(exc),
    )


def _dearchive_folder(folder: str, on_step: StepCallback | None) -> None:
    for entry in sorted(os.listdir(folder)):
        obj = os.path.join(folder, entry)
        if os.path.isdir(obj):
            _dearchive_folder(obj, on_step)
        elif is_archive(obj):
            base = strip_archive_suffixes(entry)
            if not base:
                logger.warning("unarchive: cannot derive a folder name for %s, skipped", obj)
                continue
            outdir = os.path.join(folder, base)
            if on_step is not None:
                on_step(entry, False)
            extract(obj, outdir)
            if on_step is not None:
                on_step(entry, True)
            _dearchive_folder(outdir, on_step)
            os.remove(obj)


def unpacked_folder(archive: str) -> str:
    """Where an archive ends up: `/data/ch01.zip` -> `/data/ch01`."""
    return os.path.join(
        os.path.dirname(archive) or ".", strip_archive_suffixes(os.path.basename(archive))
    )


def dearchive(target: str, on_step: StepCallback | None = None) -> None:
    """Unpack `target` (an archive, or a folder of archives) in place."""
    if os.path.isdir(target):
        _dearchive_folder(target, on_step)
        return
    outdir = unpacked_folder(target)
    if on_step is not None:
        on_step(os.path.basename(target), False)
    extract(target, outdir)
    if on_step is not None:
        on_step(os.path.basename(target), True)
    _dearchive_folder(outdir, on_step)
    os.remove(target)
