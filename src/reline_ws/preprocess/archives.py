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

from ..errors import MAX_NAMES, Code, RunError
from ..pipeline import STAGING, is_result
from ..postprocess import natural_key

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


_VOLUME = re.compile(r"\.part\d+(?=\.rar$)|(?<=\.7z|zip)\.\d{3}$", re.IGNORECASE)
_FIRST = re.compile(r"\D0*1\D*$")


def _in_one_piece(archive: str) -> str:
    """`ch1.rar` for its volume `ch1.part2.rar`. Two archives may be called `ch1.part1.rar` and
    `ch1.part2.rar` as well: the first bytes tell, or the second one would be deleted unread."""
    if not _VOLUME.search(archive):
        return archive
    with open(archive, "rb") as file:
        head = file.read(64) + bytes(16)
    first = _FIRST.search(archive)
    if archive[-1].isdigit():
        # of a cut `ch1.7z` only the first piece starts like an archive
        volume = first or not head.startswith((b"7z\xbc\xaf", b"PK\x03\x04"))
    elif head.startswith(b"Rar!\x1a\x07\x01\x00"):
        # numbers of a byte or more: the size of the header, its type and flags, the size of its
        # extra area if the lowest flag is set, the flags of the archive: a volume, not the first
        _, _, flags, *rest = re.findall(rb"[\x80-\xff]*[\x00-\x7f]", head[12:])
        kind = rest[flags[0] & 1][0]
        volume = kind & 1 and (first or kind & 2)
    elif head.startswith(b"Rar!\x1a\x07\x00"):
        # here the second flag is set in the first volume
        volume = head[10] & 1 and (first or not head[11] & 1)
    else:
        volume = False
    return _VOLUME.sub("", archive) if volume else archive


def _next_volume(archive: str) -> str:
    """`ch1.part10.rar` after `ch1.part9.rar`, `ch1.part02.rar` after `ch1.part01.rar`."""
    start, number, end = re.split(r"(\d+)(?=\D*$)", archive)
    return start + str(int(number) + 1).zfill(len(number)) + end


def find_archives(folder: str, outputs: Collection[str] = ()) -> list[tuple[list[str], str]]:
    """What there is to unpack in `folder`: the files of every archive, more than one when it is
    cut into volumes, and the folder it goes to. The packed results of the config are left alone."""
    found: list[tuple[list[str], str]] = []
    for path, folders, names in os.walk(folder):
        folders[:] = [
            name
            for name in folders
            if not name.endswith(STAGING) and not is_result(os.path.join(path, name), outputs)
        ]
        volumes: dict[str, str] = {}
        for name in names:
            archive = os.path.join(path, name)
            whole = _in_one_piece(archive)
            place = unpacked_folder(whole)
            if not is_archive(os.path.basename(whole)) or is_result(place, outputs):
                continue
            if whole == archive:
                found.append(([archive], place))
            else:
                volumes[archive] = place
        for first in filter(_FIRST.search, sorted(volumes)):
            files, place = [first], volumes.pop(first)
            while volumes.pop(following := _next_volume(files[-1]), None):
                files.append(following)
            found.append((files, place))
        if volumes:
            lost = _seen_by_user(min(volumes, key=natural_key))
            message = f"the volume before this one is missing: {lost}"
            raise RunError(Code.ARCHIVE_INVALID, message, path=lost)
    return sorted(found)


def extract(archive: str, outdir: str) -> None:
    """Unpack one archive into `outdir`, a new folder. Links and the service files of a Mac
    do not come along."""
    # patool would call one that may not be read a broken one
    open(archive, "rb").close()
    try:
        # never interactive: on an archive with a password the unpacker would sit
        # on its prompt in the server's terminal, and the run with it, forever;
        # given to `zipfile`, the first volume of a zip would pass for all of it
        kind = "7z" if archive.endswith(".001") else None
        patoolib.extract_archive(
            archive, outdir=outdir, verbosity=-1, interactive=False, format=kind
        )
    except PatoolError as exc:
        raise _archive_error(archive, exc) from exc
    for path, folders, names in os.walk(outdir):
        for name in (*folders, *names):
            entry = os.path.join(path, name)
            if os.path.islink(entry) or (name.startswith("._") and os.path.isfile(entry)):
                os.remove(entry)


#: `could not find an executable program to extract format rar; candidates are rar,unrar,7z`
_NO_PROGRAM = re.compile(r"could not find an executable program to \w+ format ([\w-]+).*candidates are (.*)")
#: a disk with less than this left is what stopped the unpacker
_NO_SPACE_BYTES = 1024 * 1024


def _staging(archive: str) -> str:
    """Where the pages wait. Not `ch1.zip.reline.part`: that would not fit after a long name."""
    return os.path.join(os.path.dirname(archive), STAGING, os.path.basename(archive))


def _seen_by_user(path: str) -> str:
    """`raws/.reline.part/vol.zip/ch1.zip` is `raws/vol.zip/ch1.zip`: inside the archive."""
    return path.replace(os.sep + STAGING, "")


def _archive_error(archive: str, exc: PatoolError) -> RunError:
    """patool shells out: either the unpacker is not installed on this machine, or
    it ran and gave up — and then all patool knows is its exit status."""
    parent = os.path.dirname(archive) or "."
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
    return RunError(Code.ARCHIVE_INVALID, f"archive cannot be unpacked: {archive}", path=archive)


def unpacked_folder(archive: str) -> str:
    """Where an archive ends up: `/data/ch01.zip` -> `/data/ch01`."""
    return os.path.join(
        os.path.dirname(archive) or ".", strip_archive_suffixes(os.path.basename(archive))
    )


def _same_on_disk(folder: str) -> str:
    """One spelling for the names that some disks take for the same folder."""
    return unicodedata.normalize("NFC", os.path.abspath(folder)).casefold()


def choose_folders(places: dict[str, str], outputs: Collection[str] = ()) -> dict[str, str]:
    """`ch1.zip` goes to `ch1`, but next to a `ch1.rar` to `ch1_zip`."""
    taken = Counter(map(_same_on_disk, (*outputs, *places.values())))
    folders: dict[str, str] = {}
    for archive, folder in sorted(places.items()):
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
    unpacked: dict[str, list[tuple[str, int, int]]] = {}
    places: dict[str, str] = {}
    folders: dict[str, str] = {}

    def left() -> dict[str, list[tuple[str, int, int]]]:
        # by size and time as well: one that was replaced meanwhile is not unpacked yet
        found: dict[str, list[tuple[str, int, int]]] = {}
        for files, place in find_archives(folder, outputs):
            places[files[0]] = place
            found[files[0]] = [
                (path, os.path.getsize(path), int(os.path.getmtime(path))) for path in files
            ]
        return {path: stamp for path, stamp in found.items() if unpacked.get(path) != stamp}

    def about(code: Code, message: str, made: list[str]) -> RunError:
        place = _seen_by_user(folder)
        names = [os.path.relpath(path, folder) for path in made]
        text = f"{message} in {place}: {', '.join(names)}"
        return RunError(code, text, path=place, count=len(names), names=names[:MAX_NAMES])

    try:
        while archives := left():
            folders = choose_folders(places, outputs)
            there = [made for made in folders.values() if os.path.lexists(made)]
            if there:
                raise about(Code.ARCHIVE_FOLDER_EXISTS, "archives have folders already", there)
            apart = [folders[path] for path in archives if folders[path] != places[path]]
            if apart and on_warning is not None:
                message = "archives of one name go to separate folders"
                on_warning(about(Code.ARCHIVES_SAME_NAME, message, apart))
            for archive, stamp in archives.items():
                staging = _staging(archive)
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
        for archive, files in unpacked.items():
            os.replace(_staging(archive), folders[archive])
            try:
                for path, *_ in files:
                    Path(path).unlink(missing_ok=True)
            except OSError:
                if os.path.lexists(archive):
                    shutil.rmtree(folders[archive], ignore_errors=True)
                raise
    except OSError as exc:
        if exc.filename:
            exc.filename = _seen_by_user(exc.filename)
        raise
    finally:
        for archive in folders:
            shutil.rmtree(os.path.dirname(_staging(archive)), ignore_errors=True)
