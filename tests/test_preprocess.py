"""Preprocessors: model install, archives, and the progress they report."""

from __future__ import annotations

import asyncio
import errno
import io
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest import mock

from _harness import Checks, finish, no_access

from reline_ws.errors import located
from reline_ws.preprocess import _UNPACKING, StepState, _run_cleandir, _run_unarchive, archives, run_preprocessors
from reline_ws.preprocess.archives import choose_folders, dearchive, find_archives, unpacked_folder
from reline_ws.preprocess.models import find_installed, install_model, rewrite_upscale_models
from reline_ws.progress import ProgressTracker, preprocess_windows


class Recorder:
    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []

    async def __call__(self, method: str, payload: dict[str, Any]) -> None:
        if method == "progress":
            self.frames.append(payload)

    @property
    def stages(self) -> list[str]:
        return [frame["stage"] for frame in self.frames]


def make_zip(path: str | io.BytesIO, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)


def packed(files: dict[str, bytes]) -> bytes:
    body = io.BytesIO()
    make_zip(body, files)
    return body.getvalue()


def lay_out(root: str, files: dict[str, bytes]) -> None:
    for name, body in files.items():
        os.makedirs(os.path.dirname(os.path.join(root, name)), exist_ok=True)
        if not name.endswith("/"):
            with open(os.path.join(root, name), "wb") as handle:
                handle.write(body)


def files_in(root: str) -> list[str]:
    """…and the empty folders, those end with a slash."""
    found = [os.path.join(folder, name) for folder, folders, names in os.walk(root) for name in (names if folders or names else [""])]
    return sorted(os.path.relpath(path, root) + "/" * path.endswith("/") for path in found)


def check_unarchive(checks: Checks, tmp: str) -> None:
    page = packed({"1.png": b"new"})
    two_pages = packed({"1.png": b"new", "2.png": b"new"})
    volume = packed({"1.png": b"new", "c.zip": page})
    pair = packed({"c.cbz": page, "c.zip": page})
    from_a_mac = packed({"1.png": b"new", "._1.png": b"", "__MACOSX/._1.png": b"", "._mine/2.png": b"new"})
    for name, before, after in (
        ("every archive in the folder gets a folder of its name", {"raws/a.zip": page, "raws/b.cbz": page}, ["raws/a/1.png", "raws/b/1.png"]),
        ("…and so do those in subfolders and in other archives", {"raws/vol/a.zip": page, "raws/b.zip": volume}, ["raws/b/1.png", "raws/b/c/1.png", "raws/vol/a/1.png"]),
        ("a folder without archives stays as it is", {"raws/1.png": b"old", "raws.zip": page}, ["raws.zip", "raws/1.png"]),
        ("two archives of one name do not mix their pages", {"raws/a.zip": page, "raws/b.cbz": page, "raws/b.zip": two_pages}, ["raws/a/1.png", "raws/b_cbz/1.png", "raws/b_zip/1.png", "raws/b_zip/2.png"]),
        ("…nor do those inside another archive", {"raws/a.zip": pair}, ["raws/a/c_cbz/1.png", "raws/a/c_zip/1.png"]),
        ("the packed results of the run stay", {"raws/a.zip": page, "raws/output.7z.001": page, "raws/output.zip": page, "raws/output/b.zip": page}, ["raws/a/1.png", "raws/output.7z.001", "raws/output.zip", "raws/output/b.zip"]),
        ("what a killed run has left is thrown away", {"raws/.reline.part/a.zip/half.zip": b"PK", "raws/a.zip": page}, ["raws/a/1.png"]),
        ("the volumes of an archive are one archive", {"raws/a.ZIP.001": page, "raws/a.ZIP.002": b"rest", "raws/b.7z.001": page, "raws/b.7z.002": b"rest"}, ["raws/a/1.png", "raws/b/1.png"]),
        ("…and not a part of another one", {"raws/a.zip.001": page, "raws/a.zip.002": b"rest", "raws/a.zip": two_pages}, ["raws/a_zip/1.png", "raws/a_zip/2.png", "raws/a_zip_001/1.png"]),
        ("two archives called like volumes are both unpacked", {"raws/a.part1.rar": page, "raws/a.part2.rar": two_pages}, ["raws/a.part1/1.png", "raws/a.part2/1.png", "raws/a.part2/2.png"]),
        ("…or the second one stays", {"raws/a.zip.001": page, "raws/a.zip.002": two_pages, "raws/b.7z.001": page, "raws/b.7z.002": b"7z\xbc\xaf"}, ["raws/a.zip.002", "raws/a/1.png", "raws/b.7z.002", "raws/b/1.png"]),
        ("a name may be as long as the disk allows", {f"raws/{'x' * 251}.zip": page}, [f"raws/{'x' * 251}/1.png"]),
        ("the service files of a Mac stay in the archive", {"raws/a.zip": from_a_mac, "raws/._a.zip": b""}, ["raws/._a.zip", "raws/a/._mine/2.png", "raws/a/1.png", "raws/a/__MACOSX/"]),
    ):
        for folder in ("raws", "raws/"):
            root = tempfile.mkdtemp(dir=tmp)
            lay_out(root, before)
            outputs = [root, os.path.join(root, "raws", "output")]
            _run_unarchive(StepState(), os.path.join(root, folder), outputs)
            checks.eq(f"{name}: {folder}", files_in(root), after)

    rar4, rar5 = b"Rar!\x1a\x07\x00..s", b"Rar!\x1a\x07\x01\x00...."
    part, first = rar4 + b"\x11", rar5 + bytes([3, 1, 0, 1])
    for name, heads, folders in (
        ("the header of a RAR 5 tells a volume", (first, rar5 + bytes([129, 1, 1, 1, 130, 1, 3])), ["a"]),
        ("…from a whole archive", (rar5 + bytes([3, 1, 0, 4]),) * 2, ["a.part1", "a.part2"]),
        ("…also from one that did fit into its first volume", (first, first), ["a", "a.part2"]),
        ("the header of a RAR 4 tells a volume", (part + b"\x01", part), ["a"]),
        ("…from a whole archive", (rar4 + b"\x08",) * 2, ["a.part1", "a.part2"]),
        ("…also from one that did fit into its first volume", (part + b"\x01",) * 2, ["a", "a.part2"]),
        ("a RAR cut short is no volume", (rar5[:7], rar5[:8]), ["a.part1", "a.part2"]),
        ("…nor is what is no RAR", (b"no RAR at all",) * 2, ["a.part1", "a.part2"]),
    ):
        root = tempfile.mkdtemp(dir=tmp)
        lay_out(root, {f"a.part{number}.rar": head for number, head in enumerate(heads, 1)})
        checks.eq(name, [os.path.basename(place) for _, place in find_archives(root)], folders)

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"a.rar": rar4, "a.part1_1.rar": part, **{f"a.part{number}.rar": part for number in ("01", "02", *range(1, 12))}})
    found = [[os.path.basename(path) for path in files] for files, _ in find_archives(root)]
    checks.eq("volumes go in their numbers, those of another archive apart", found, [["a.part01.rar", "a.part02.rar"], [f"a.part{number}.rar" for number in range(1, 12)], ["a.part1_1.rar"], ["a.rar"]])

    root = tempfile.mkdtemp(dir=tmp)
    checks.raises("a folder that is not there is an error", FileNotFoundError, _run_unarchive, StepState(), os.path.join(root, "raws"))

    for name, archived, folders in (
        ("alone, an archive goes to the folder of its name", ["a.zip", "vol/a.rar"], ["a", "vol/a"]),
        ("next to one of the same name the extension is added", ["a.7z", "a.rar", "a.tar.gz"], ["a_7z", "a_rar", "a_tar_gz"]),
        ("…also when the letter case differs", ["A.rar", "a.zip"], ["A_rar", "a_zip"]),
        ("…or the way an accent is written", ["\u00e9.rar", "e\u0301.zip"], ["\u00e9_rar", "e\u0301_zip"]),
        ("…and the folder of a third archive is not taken", ["a.rar", "a.zip", "a_zip.7z"], ["a_rar", "a_zip_zip", "a_zip"]),
        ("…nor one that was given already", ["a.tar.gz", "a.zip", "a_tar.gz", "a_tar.zip"], ["a_tar_gz", "a_zip", "a_tar_gz_gz", "a_tar_zip"]),
    ):
        paths = [f"/raws/{path}" for path in archived]
        chosen = choose_folders({path: unpacked_folder(path) for path in paths})
        checks.eq(name, [chosen[path] for path in paths], [f"/raws/{path}" for path in folders])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/b.cbz": page, "raws/b.zip": page})
    _run_unarchive(StepState(), os.path.join(root, "raws"), [os.path.join(root, "raws", "b_zip")])
    checks.eq("no archive is unpacked into the folder of the result", files_in(root), ["raws/b_cbz/1.png", "raws/b_zip_zip/1.png"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/a.zip": pair, "raws/b.cbz": page, "raws/b.zip": page, **{f"raws/{number}.{kind}": page for number in "123" for kind in ("cbz", "zip")}})
    state = StepState()
    _run_unarchive(state, os.path.join(root, "raws"))
    lay_out(root, {"alone/a.zip": page, "alone/b.zip": page})
    _run_unarchive(state, os.path.join(root, "alone"))
    told = [(problem.code.value, problem.params["path"], problem.params["count"], problem.params["names"]) for problem in state.warnings]
    checks.eq(
        "the user hears of archives of one name as they are met, and only of them",
        told,
        [
            ("archives_same_name", os.path.join(root, "raws"), 8, ["1_cbz", "1_zip", "2_cbz", "2_zip", "3_cbz"]),
            ("archives_same_name", os.path.join(root, "raws", "a.zip"), 2, ["c_cbz", "c_zip"]),
        ],
    )

    spoiled = packed({"1.png": b"new", "b.zip": b"broken"})
    for name, before, path in (
        ("a broken archive", {"raws/a.zip": page, "raws/b.zip": b"broken", "raws/c.zip": page}, "raws/b.zip"),
        ("…inside another archive", {"raws/a.zip": spoiled}, "raws/a.zip/b.zip"),
        ("…of the same name as another one", {"raws/a.cbz": page, "raws/a.zip": spoiled}, "raws/a.zip/b.zip"),
        ("a volume without the one before it", {"raws/a.zip.001": page, "raws/a.zip.003": b"rest"}, "raws/a.zip.003"),
        ("…without the first one, which an interrupted deletion took", {"raws/a.part10.rar": part, "raws/a.part2.rar": part, "raws/a/1.png": b"new"}, "raws/a.part2.rar"),
        ("…inside another archive", {"raws/a.zip": packed({"b.7z.002": b"rest"})}, "raws/a.zip/b.7z.002"),
    ):
        root = tempfile.mkdtemp(dir=tmp)
        lay_out(root, before)
        for start in ("first", "second"):
            error = checks.fails(f"{name} stops the unpacking, {start} start", "archive_invalid", _run_unarchive, StepState(), os.path.join(root, "raws"))
            checks.eq("…is named by the place to look for it", os.path.relpath(error.params["path"], root), path)
            checks.eq("…and everything is as it was", files_in(root), sorted(before))

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"closed/a.zip": page, "secret/a.zip": page})
    os.chmod(os.path.join(root, "secret", "a.zip"), 0)
    if no_access(os.path.join(root, "closed")):
        for name, folder, path in (("a folder closed for writing", "closed", "closed"), ("an archive closed for reading", "secret", "secret/a.zip")):
            error = checks.fails(name, "no_permission", located()(_run_unarchive), StepState(), os.path.join(root, folder))
            checks.eq("…is the one that is named", os.path.relpath(error.params["path"], root), path)
    os.chmod(os.path.join(root, "closed"), 0o755)

    both = packed({"c.zip": page, "c/1.png": b"old"})
    many = {f"raws/{number}.zip": page for number in range(7)}
    for name, before, path, count, names in (
        ("a folder with the name of an archive", {"raws/a.zip": page, "raws/b.zip": page, "raws/b/2.png": b"old"}, "raws", 1, ["b"]),
        ("…also an empty one", {"raws/vol/b.zip": page, "raws/vol/b/": b""}, "raws", 1, ["vol/b"]),
        ("…or a file", {"raws/b.zip": page, "raws/b": b"old"}, "raws", 1, ["b"]),
        ("…or one of the two for archives of one name", {"raws/b.cbz": page, "raws/b.zip": page, "raws/b_zip/2.png": b"old"}, "raws", 1, ["b_zip"]),
        ("…or one that lies in an archive next to another", {"raws/a.zip": both, "raws/b.zip": page}, "raws/a.zip", 1, ["c"]),
        ("many such folders", {**many, **{path.removesuffix(".zip") + "/2.png": b"old" for path in many}}, "raws", 7, ["0", "1", "2", "3", "4"]),
    ):
        root = tempfile.mkdtemp(dir=tmp)
        lay_out(root, before)
        error = checks.fails(f"{name} stops the unpacking", "archive_folder_exists", _run_unarchive, StepState(), os.path.join(root, "raws"))
        checks.eq("…and is named", (os.path.relpath(error.params["path"], root), error.params["count"], error.params["names"]), (path, count, names))
        checks.eq("…and nothing is unpacked", files_in(root), sorted(before))

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/b.zip": page})
    os.symlink("nowhere", os.path.join(root, "raws", "b"))
    checks.fails("a link that leads nowhere is in the way as well", "archive_folder_exists", _run_unarchive, StepState(), os.path.join(root, "raws"))

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/b.cbz": page, "raws/b.zip": page, "raws/b/2.png": b"old"})
    _run_unarchive(StepState(), os.path.join(root, "raws"))
    checks.eq("a folder that no archive goes to is left alone", files_in(root), ["raws/b/2.png", "raws/b_cbz/1.png", "raws/b_zip/1.png"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/a.cbz": page, "raws/a.zip.001": page, "raws/a.zip.002": b"rest"})
    remove = archives.Path.unlink

    def locked(path: archives.Path, **options: Any) -> None:
        if path.name == "a.zip.001":
            raise PermissionError("the file is in use")
        remove(path, **options)

    with mock.patch.object(archives.Path, "unlink", locked):
        checks.raises("an archive that cannot be deleted is an error", PermissionError, _run_unarchive, StepState(), os.path.join(root, "raws"))
    checks.eq("…and the pages are kept once, packed or not", files_in(root), ["raws/a.zip.001", "raws/a.zip.002", "raws/a_cbz/1.png"])

    def torn(path: archives.Path, **options: Any) -> None:
        remove(path, **options)
        raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))

    with mock.patch.object(archives.Path, "unlink", torn):
        checks.raises("…so is one that is gone all the same", OSError, _run_unarchive, StepState(), os.path.join(root, "raws"))
    checks.eq("…and its pages stay", files_in(root), ["raws/a.zip.002", "raws/a/1.png", "raws/a_cbz/1.png"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/d.zip.002": b"rest", **{f"raws/{name}": page for name in ("a.zip", "b.zip.001", "c.cbz", "c.zip", "d.zip.001")}})
    unpack = archives.patoolib.extract_archive
    state = StepState()
    kinds: list[str | None] = []

    def meanwhile(archive: str, **options: Any) -> None:
        unpack(archive, **options)
        kinds.append(options["format"])
        checks.eq("the archives are counted before the first one is out", state.total, 5)
        if archive.endswith("c.zip"):
            lay_out(root, {"raws/a.zip": two_pages, "raws/d.zip.002": b"another rest"})
            os.remove(os.path.join(root, "raws", "b.zip.001"))

    with mock.patch.object(archives.patoolib, "extract_archive", meanwhile):
        _run_unarchive(state, os.path.join(root, "raws"))
    checks.eq("an archive replaced during the unpacking is unpacked again", files_in(root), ["raws/a/1.png", "raws/a/2.png", "raws/b/1.png", "raws/c_cbz/1.png", "raws/c_zip/1.png", "raws/d/1.png"])
    checks.eq("…also when it was one of the volumes, and those are always for 7z", kinds, [None, "7z", None, None, "7z", None, "7z"])
    checks.eq("…and the user does not hear of the others twice", len(state.warnings), 1)

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/a.zip": two_pages})
    with mock.patch.object(os, "replace", side_effect=OSError("the disk is gone")):
        checks.raises("a disk lost at the very end", OSError, _run_unarchive, StepState(), os.path.join(root, "raws"))
    checks.eq("…leaves the archive and no folder", files_in(root), ["raws/a.zip"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"mine/1.png": b"old", "raws/2.png": b"old"})
    with tarfile.open(os.path.join(root, "raws", "a.tar"), "w") as archive:
        link = tarfile.TarInfo("out")
        link.type, link.linkname = tarfile.SYMTYPE, os.path.join(root, "mine")
        archive.addfile(link)
    _run_unarchive(StepState(), os.path.join(root, "raws"))
    checks.eq("a link in an archive does not take away the files it leads to", files_in(root), ["mine/1.png", "raws/2.png", "raws/a/"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/a.zip": two_pages})
    at_work: list[str] = []
    seen: list[int] = []

    def slowly(archive: str, **options: Any) -> None:
        at_work.append(archive)
        seen.append(len(at_work))
        time.sleep(0.3)
        unpack(archive, **options)
        at_work.pop()

    with mock.patch.object(archives.patoolib, "extract_archive", slowly):
        starts = [threading.Thread(target=_run_unarchive, args=(StepState(), os.path.join(root, "raws"))) for _ in range(2)]
        for start in starts:
            start.start()
        for start in starts:
            start.join()
    checks.eq("a start waits for the unpacking that a stopped run goes on with", (seen, files_in(root)), ([1], ["raws/a/1.png", "raws/a/2.png"]))
    with ThreadPoolExecutor() as pool, _UNPACKING:
        waiting = pool.submit(_run_unarchive, StepState(stopped=True), os.path.join(root, "raws"))
        checks.eq("…until it is stopped too", type(waiting.exception(timeout=5)), InterruptedError)


def main() -> int:
    checks = Checks("preprocess")
    print("preprocess:", flush=True)
    tmp = tempfile.mkdtemp(prefix="reline_ws_test_")
    try:
        models = os.path.join(tmp, "models")
        os.makedirs(models)

        # -- model install ---------------------------------------------
        with open(os.path.join(models, "4x_a.pth"), "wb") as handle:
            handle.write(b"weights")
        checks.eq("installed model: stem match, no download", install_model(models, "4x_a", None), os.path.join(models, "4x_a.pth"))
        checks.eq("find_installed returns None when absent", find_installed(models, "4x_zzz"), None)

        archive = os.path.join(tmp, "4x_b.tar.xz")
        make_zip(archive, {"sub/dir/4x_b.pth": b"weights-b"})
        installed = install_model(models, "4x_b", "file://" + archive)
        checks.eq("archive url: model found inside and moved", os.path.basename(installed), "4x_b.pth")
        checks.eq("…with its bytes", open(installed, "rb").read(), b"weights-b")

        raw = os.path.join(tmp, "4x_c.safetensors")
        with open(raw, "wb") as handle:
            handle.write(b"weights-c")
        checks.eq(
            "model file url: moved as-is",
            os.path.basename(install_model(models, "4x_c", "file://" + raw)),
            "4x_c.safetensors",
        )

        with open(os.path.join(models, "4x_e.ckpt"), "wb") as handle:
            handle.write(b"weights-e")
        checks.eq("a .ckpt is an installed model as well", install_model(models, "4x_e", None), os.path.join(models, "4x_e.ckpt"))
        raw = os.path.join(tmp, "4x_f.ckpt")
        with open(raw, "wb") as handle:
            handle.write(b"weights-f")
        checks.eq("…and a link may lead to one", install_model(models, "4x_f", "file://" + raw), os.path.join(models, "4x_f.ckpt"))
        archive = os.path.join(tmp, "4x_g.zip")
        make_zip(archive, {"4x_g.ckpt": b"weights-g"})
        checks.eq("…or an archive hold one", install_model(models, "4x_g", "file://" + archive), os.path.join(models, "4x_g.ckpt"))

        disk = os.path.join(tmp, "disk")
        lay_out(disk, {"4x_f.ckpt.part": b"left by a killed runner"})
        at_work: list[str] = []
        seen: list[int] = []

        def slowly(source: str, target: str) -> None:
            at_work.append(source)
            seen.append(len(at_work))
            time.sleep(0.3)
            shutil.copyfile(source, target)
            at_work.pop()

        with mock.patch.object(shutil, "move", slowly), ThreadPoolExecutor() as pool:
            list(pool.map(install_model, [disk] * 2, ["4x_f"] * 2, ["file://" + raw] * 2))
        checks.eq("a start waits for the copy that a stopped run goes on with", max(seen), 1)
        checks.eq("…and the model is all that is left", files_in(disk), ["4x_f.ckpt"])

        error = checks.fails("a missing model without a url is an error", "model_not_found", install_model, models, "4x_missing", None)
        checks.eq("…that names the model", error.params["model"], "4x_missing")

        nodes = [
            {"type": "upscale", "options": {"model": "4x_b", "dtype": "F32"}},
            {"type": "upscale", "options": {"model": "4x_a"}},
            {"type": "folder_reader", "options": {"path": "/x"}},
        ]
        checks.eq("upscale nodes repointed by name", rewrite_upscale_models(nodes, "4x_b", "/models/4x_b.pth"), 1)
        checks.eq("…the matching one", nodes[0]["options"]["model"], "/models/4x_b.pth")
        checks.eq("…and only it", nodes[1]["options"]["model"], "4x_a")

        # -- archives --------------------------------------------------
        room = os.path.join(tmp, "room")
        os.makedirs(room)
        inner = os.path.join(tmp, "inner.tar.gz")
        with tarfile.open(inner, "w:gz") as tar:
            tar.add(os.path.join(models, "4x_a.pth"), arcname="img.png")
        make_zip(os.path.join(room, "pack.zip"), {"data/inner.tar.gz": open(inner, "rb").read()})
        checks.eq("archives are found before unpacking", find_archives(room), [([os.path.join(room, "pack.zip")], os.path.join(room, "pack"))])
        events: list[tuple[str, bool]] = []
        dearchive(room, lambda name, finished: events.append((name, finished)))
        checks.eq(
            "an archive is announced before it is unpacked",
            [name for name, finished in events if not finished],
            ["pack.zip", "inner.tar.gz"],
        )
        checks.eq(
            "…and counted only once it is on disk",
            [name for name, finished in events if finished],
            ["pack.zip", "inner.tar.gz"],
        )
        checks.true("the source archive is gone", not os.path.exists(os.path.join(room, "pack.zip")))
        checks.true("nested archive unpacked in place", os.path.isfile(os.path.join(room, "pack", "data", "inner", "img.png")))

        check_unarchive(checks, tmp)

        # -- cleaning --------------------------------------------------
        lay_out(tmp, {"old/a.png": b"old", "old/ch1/a.png": b"old", "mine/a.png": b"mine"})
        os.symlink(os.path.join(tmp, "mine"), os.path.join(tmp, "old", "ch1", "link"))
        state = StepState()
        listdir = os.listdir
        with mock.patch.object(os, "listdir", lambda folder: [*listdir(folder), "._a.png"]):
            _run_cleandir(state, os.path.join(tmp, "old"))
        checks.eq("a file that goes away by itself is not one that cannot be deleted", (os.listdir(os.path.join(tmp, "old")), state.warnings), ([], []))
        checks.eq("…and the folder behind a link stays as it is", os.listdir(os.path.join(tmp, "mine")), ["a.png"])

        # -- orchestration + progress ----------------------------------
        base = os.path.join(tmp, "base")
        page = packed({"a.png": b"a"})
        lay_out(base, {"raws/ch1.zip": page, "raws/ch2.zip": page})
        # a model that is NOT installed yet, otherwise the step is a no-op
        fresh = os.path.join(tmp, "4x_d.tar.xz")
        make_zip(fresh, {"4x_d.pth": b"weights-d" * 2048})
        preprocess = [
            {"type": "download", "options": {"name": "4x_d", "url": "file://" + fresh}},
            {"type": "unarchive", "options": {"path": "raws"}},
        ]
        job_nodes = [{"type": "upscale", "options": {"model": "4x_d"}}]
        recorder = Recorder()
        tracker = ProgressTracker(recorder, request_id=7)
        windows = preprocess_windows(preprocess)
        cancel = asyncio.Event()

        async def run() -> bool:
            return await run_preprocessors(preprocess, job_nodes, base, tracker, windows, cancel, models)

        checks.true("preprocessors finish", asyncio.run(run()))
        checks.eq("both stages are reported", sorted(set(recorder.stages)), ["download", "unarchive"])
        checks.eq("…each with its preprocessor", list(dict.fromkeys(frame.get("node") for frame in recorder.frames)), ["download", "unarchive"])
        checks.eq("the bar ends full when the preprocessors are through", tracker.percent, 100.0)
        download_frames = [frame for frame in recorder.frames if frame["stage"] == "download"]
        checks.true("download reports bytes", any(frame.get("bytes_done", 0) > 0 for frame in download_frames))
        checks.eq("download is labelled with the model", download_frames[0]["label"], "4x_d")
        unpack_frames = [frame for frame in recorder.frames if frame["stage"] == "unarchive"]
        checks.eq("unpack counts archives", (unpack_frames[-1]["done"], unpack_frames[-1]["total"]), (2, 2))
        checks.eq("unpack is labelled with the archive", unpack_frames[-1]["label"], "ch2.zip")
        checks.eq("the archives are gone, their pages are there", files_in(base), ["raws/ch1/a.png", "raws/ch2/a.png"])
        checks.eq("upscale node repointed at the installed model", job_nodes[0]["options"]["model"], os.path.join(models, "4x_d.pth"))

        cancel.set()
        checks.eq("a cancelled run reports nothing new", asyncio.run(run()), False)

        cancel.clear()
        lay_out(base, {"raws/ch4.zip": page, "raws/ch5.zip": page})
        unpack = archives.patoolib.extract_archive

        def stopped(archive: str, **options: Any) -> None:
            unpack(archive, **options)
            cancel.set()
            time.sleep(0.5)

        with mock.patch.object(archives.patoolib, "extract_archive", stopped):
            checks.eq("a run is stopped while it unpacks", asyncio.run(run()), False)
        checks.eq("…and no archive is deleted", files_in(base), ["raws/ch1/a.png", "raws/ch2/a.png", "raws/ch4.zip", "raws/ch5.zip"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
