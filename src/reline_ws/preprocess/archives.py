"""Archive helpers for the `unarchive` preprocessor (patool based).

Extraction is recursive: an archive inside an archive is unpacked where it
landed, and an archive is removed only after its content has been fully
extracted, so an interrupted run never loses data it has not written yet.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
from pathlib import Path
from typing import Callable

import patoolib
from patoolib.util import PatoolError

from ..errors import Code, RunError, reason_of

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
    ".tgz",
    ".tbz2",
    ".txz",
    ".cbz",
    ".cbr",
    ".cb7",
    ".cbt",
}

STAGING = ".reline.part"

#: `on_step(name, finished)`: the archive that is being unpacked right now, and
#: whether it is through. Announcing the name at the start is what labels a long
#: extraction; counting it at the end is what keeps the bar honest — a counter
#: that ticks before `extract` returns parks the bar at 100 % for as long as the
#: unpack really takes.
StepCallback = Callable[[str, bool], None]


def is_archive(name: str) -> bool:
    return Path(name).suffix.lower() in ARCHIVE_SUFFIXES and not name.startswith(".")


def strip_archive_suffixes(name: str) -> str:
    """`4x_a.tar.xz` -> `4x_a` (patool names multi-suffix archives too)."""
    stem = name
    while Path(stem).suffix.lower() in ARCHIVE_SUFFIXES:
        stem = Path(stem).stem
    return stem


def find_archives(folder: str) -> list[str]:
    return sorted(
        os.path.join(path, name)
        for path, _, names in os.walk(folder)
        for name in names
        if is_archive(name) and STAGING not in path
    )


def archive_beside(folder: str) -> str | None:
    named = glob.glob(f"{glob.escape(folder)}.*")
    return min((path for path in named if unpacked_folder(path) == folder), default=None)


def _merge(source: str, target: str) -> None:
    """Move everything under `source` into `target`, overwriting by name."""
    for entry in os.listdir(source):
        src = os.path.join(source, entry)
        dst = os.path.join(target, entry)
        if entry.startswith("._") or os.path.islink(src):
            continue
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
    staging = f"{outdir}{STAGING}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        # never interactive: on an archive with a password the unpacker would sit
        # on its prompt in the server's terminal, and the run with it, forever
        patoolib.extract_archive(archive, outdir=staging, verbosity=-1, interactive=False)
    except PatoolError as exc:
        error = _archive_error(archive, outdir, exc)
        # half an archive left behind would be read as images by the next run
        shutil.rmtree(staging, ignore_errors=True)
        raise error from exc
    # the merge starts only once the archive is fully out, so `outdir` never
    # shows a half-extracted tree
    os.makedirs(outdir, exist_ok=True)
    _merge(staging, outdir)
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


def unpacked_folder(archive: str) -> str:
    """Where an archive ends up: `/data/ch01.zip` -> `/data/ch01`."""
    return os.path.join(
        os.path.dirname(archive) or ".", strip_archive_suffixes(os.path.basename(archive))
    )


def _refuse_collisions(archives: list[str]) -> None:
    taken: dict[str, str] = {}
    for archive in archives:
        folder = unpacked_folder(archive)
        first = taken.setdefault(folder, archive)
        if first != archive:
            raise RunError(
                Code.ARCHIVES_COLLIDE,
                f"{first} and {archive} would be unpacked into the same folder",
                path=folder,
                count=2,
                names=[os.path.basename(first), os.path.basename(archive)],
            )


def dearchive(target: str, on_step: StepCallback | None = None) -> None:
    """Unpack `target` (an archive, or a folder of archives) in place."""
    if os.path.isdir(target):
        folder, archives = target, find_archives(target)
    else:
        folder, archives = unpacked_folder(target), [target]
    while archives:
        _refuse_collisions(archives)
        for archive in archives:
            if on_step is not None:
                on_step(os.path.basename(archive), False)
            extract(archive, unpacked_folder(archive))
            if on_step is not None:
                on_step(os.path.basename(archive), True)
            os.remove(archive)
        archives = find_archives(folder)
