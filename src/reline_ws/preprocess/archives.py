"""Archive helpers for the `unarchive` preprocessor (patool based).

Every archive is unpacked into a folder of its name next to it, those inside
subfolders and other archives too. They are removed together, after the last one
is out, so an interrupted run never loses data it has not written yet.
"""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Collection

import patoolib
from patoolib.util import PatoolError

from ..errors import MAX_NAMES, Code, RunError, reason_of
from ..pipeline import STAGING, is_result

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


def find_archives(folder: str, outputs: Collection[str] = ()) -> list[str]:
    """What there is to unpack in `folder`; the packed results of the config are left alone."""
    found: list[str] = []
    for path, folders, names in os.walk(folder):
        folders[:] = [
            name
            for name in folders
            if not name.endswith(STAGING) and not is_result(os.path.join(path, name), outputs)
        ]
        archives = [os.path.join(path, name) for name in names if is_archive(name)]
        found += [path for path in archives if not is_result(unpacked_folder(path), outputs)]
    return sorted(found)


def extract(archive: str, outdir: str) -> None:
    """Unpack one archive into `outdir`, a new folder. Links and the service files of a Mac
    do not come along."""
    try:
        # never interactive: on an archive with a password the unpacker would sit
        # on its prompt in the server's terminal, and the run with it, forever
        patoolib.extract_archive(archive, outdir=outdir, verbosity=-1, interactive=False)
    except PatoolError as exc:
        raise _archive_error(archive, outdir, exc) from exc
    for path, folders, names in os.walk(outdir):
        for name in (*folders, *names):
            entry = os.path.join(path, name)
            if os.path.islink(entry) or (name.startswith("._") and os.path.isfile(entry)):
                os.remove(entry)


#: `could not find an executable program to extract format rar; candidates are rar,unrar,7z`
_NO_PROGRAM = re.compile(r"could not find an executable program to \w+ format ([\w-]+).*candidates are (.*)")
#: `Command `['/usr/bin/7z', 'x', '-y', …]' returned non-zero exit status 2`
_GAVE_UP = re.compile(r"Command `\['([^']+)'.*returned non-zero exit status (-?\d+)", re.DOTALL)
#: a disk with less than this left is what stopped the unpacker
_NO_SPACE_BYTES = 1024 * 1024


def _seen_by_user(path: str) -> str:
    """`raws/vol.zip.reline.part/ch1.zip` is `raws/vol.zip/ch1.zip`: inside the archive."""
    return path.replace(STAGING, "")


def _archive_error(archive: str, outdir: str, exc: PatoolError) -> RunError:
    """patool shells out: either the unpacker is not installed on this machine, or
    it ran and gave up — and then all patool knows is its exit status."""
    parent = os.path.dirname(outdir) or "."
    archive = _seen_by_user(archive)
    if shutil.disk_usage(parent).free < _NO_SPACE_BYTES:
        return RunError(
            Code.DISK_FULL,
            f"no space left on the disk to unpack {archive}",
            path=_seen_by_user(parent),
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


def _same_on_disk(folder: str) -> str:
    """One spelling for the names that some disks take for the same folder."""
    return unicodedata.normalize("NFC", os.path.abspath(folder)).casefold()


def choose_folders(archives: Collection[str], outputs: Collection[str] = ()) -> dict[str, str]:
    """`ch1.zip` goes to `ch1`, but next to a `ch1.rar` to `ch1_zip`."""
    taken = Counter(map(_same_on_disk, (*outputs, *map(unpacked_folder, archives))))
    folders: dict[str, str] = {}
    for archive in archives:
        folder = unpacked_folder(archive)
        if taken[_same_on_disk(folder)] > 1:
            extension = os.path.basename(archive).removeprefix(os.path.basename(folder))
            while taken[_same_on_disk(folder)]:
                folder += extension.replace(".", "_")
            taken[_same_on_disk(folder)] += 1
        folders[archive] = folder
    return folders


def dearchive(
    folder: str,
    on_step: StepCallback | None = None,
    outputs: Collection[str] = (),
    on_warning: Callable[[RunError], None] | None = None,
    before_moving: Callable[[], None] | None = None,
) -> None:
    """Unpack every archive in `folder`, those inside other archives too, then delete them.

    The folders get their names at the very end: whatever stops the unpacking before that,
    the next start finds the archives and no folder it would take for the user's."""
    unpacked: dict[str, tuple[int, int]] = {}
    folders: dict[str, str] = {}

    def left() -> dict[str, tuple[int, int]]:
        # by size and time as well: one that was replaced meanwhile is not unpacked yet
        found = {
            path: (os.path.getsize(path), int(os.path.getmtime(path)))
            for path in find_archives(folder, outputs)
        }
        return {path: stamp for path, stamp in found.items() if unpacked.get(path) != stamp}

    def about(code: Code, message: str, made: list[str]) -> RunError:
        place = _seen_by_user(folder)
        names = [os.path.relpath(path, folder) for path in made]
        text = f"{message} in {place}: {', '.join(names)}"
        return RunError(code, text, path=place, count=len(names), names=names[:MAX_NAMES])

    try:
        while archives := left():
            folders = choose_folders(sorted({*unpacked, *archives}), outputs)
            there = [made for made in folders.values() if os.path.lexists(made)]
            if there:
                raise about(Code.ARCHIVE_FOLDER_EXISTS, "archives have folders already", there)
            apart = [folders[path] for path in archives if folders[path] != unpacked_folder(path)]
            if apart and on_warning is not None:
                message = "archives of one name go to separate folders"
                on_warning(about(Code.ARCHIVES_SAME_NAME, message, apart))
            for archive, stamp in archives.items():
                staging = archive + STAGING
                shutil.rmtree(staging, ignore_errors=True)
                if on_step is not None:
                    on_step(os.path.basename(archive), False)
                extract(archive, staging)
                if on_step is not None:
                    on_step(os.path.basename(archive), True)
                dearchive(staging, on_step, (), on_warning)
                unpacked[archive] = stamp
        if before_moving is not None:
            before_moving()
        for archive in unpacked:
            os.replace(archive + STAGING, folders[archive])
            try:
                Path(archive).unlink(missing_ok=True)
            except OSError:
                if os.path.lexists(archive):
                    shutil.rmtree(folders[archive], ignore_errors=True)
                raise
    finally:
        for archive in folders:
            shutil.rmtree(archive + STAGING, ignore_errors=True)
