"""Preprocessors: model install, archives, and the progress they report."""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from typing import Any
from unittest import mock

from _harness import Checks, finish

from reline_ws.preprocess import StepState, _run_unarchive, archives, run_preprocessors
from reline_ws.preprocess.archives import dearchive, find_archives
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
        with open(os.path.join(root, name), "wb") as handle:
            handle.write(body)


def files_in(root: str) -> list[str]:
    return sorted(os.path.relpath(os.path.join(folder, name), root) for folder, _, names in os.walk(root) for name in names)


def check_unarchive(checks: Checks, tmp: str) -> None:
    page = packed({"1.png": b"new"})
    two_pages = packed({"1.png": b"new", "2.png": b"new"})
    from_a_mac = packed({"1.png": b"new", "._1.png": b"", "__MACOSX/._1.png": b""})
    for name, before, after in (
        ("every archive in the folder gets a folder of its name", {"raws/a.zip": page, "raws/b.cbz": page, "raws/vol/c.zip": page}, ["raws/a/1.png", "raws/b/1.png", "raws/vol/c/1.png"]),
        ("a folder without archives stays as it is", {"raws/1.png": b"old"}, ["raws/1.png"]),
        ("a folder that is not there is filled from the archive of its name", {"raws.cbz": page, "raws.a.cbz": two_pages}, ["raws.a.cbz", "raws/1.png"]),
        ("…and so is an empty one", {"raws/.DS_Store": b"", "raws.cbz": page}, ["raws/.DS_Store", "raws/1.png"]),
        ("…but not one with files", {"raws/1.png": b"old", "raws.cbz": page}, ["raws.cbz", "raws/1.png"]),
        ("…unless a killed run was filling it", {"raws/1.png": b"new", "raws.reline.part/2.png": b"new", "raws.cbz": two_pages}, ["raws/1.png", "raws/2.png"]),
        ("half an archive from a killed run is not looked into", {"raws/a.reline.part/half.zip": b"PK", "raws/a.zip": page}, ["raws/a/1.png"]),
        ("the service files of a Mac stay in the archive", {"raws/a.zip": from_a_mac, "raws/._a.zip": b""}, ["raws/._a.zip", "raws/a/1.png"]),
    ):
        for target in ("raws", "raws/", "raws.zip"):
            root = tempfile.mkdtemp(dir=tmp)
            lay_out(root, before)
            _run_unarchive(StepState(), os.path.join(root, target))
            checks.eq(f"{name}: asked for {target}", files_in(root), after)

    root = tempfile.mkdtemp(dir=tmp)
    before = {"raws/a.zip": page, "raws/b.cbz": page, "raws/b.zip": page}
    lay_out(root, before)
    checks.fails("two archives for one folder are refused", "archives_collide", _run_unarchive, StepState(), os.path.join(root, "raws"))
    checks.eq("…before anything is unpacked", files_in(root), sorted(before))

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/vol.zip": packed({"a.zip": b"broken", "b.zip": page})})
    broken = os.path.join(root, "raws", "vol", "a.zip")
    error = checks.fails("a broken archive inside another one is named", "archive_invalid", _run_unarchive, StepState(), os.path.join(root, "raws"))
    checks.eq("…by its path", error.params["path"], broken)
    os.remove(broken)
    _run_unarchive(StepState(), os.path.join(root, "raws"))
    checks.eq("…and without it the rest is unpacked", files_in(root), ["raws/vol/b/1.png"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws.cbz": two_pages})
    moved: list[str] = []
    move = os.replace

    def move_one(source: str, target: str) -> None:
        if moved:
            raise OSError("the disk is gone")
        moved.append(target)
        move(source, target)

    with mock.patch.object(os, "replace", move_one):
        checks.raises("a lost disk leaves a folder half filled", OSError, _run_unarchive, StepState(), os.path.join(root, "raws"))
    _run_unarchive(StepState(), os.path.join(root, "raws"))
    checks.eq("…and the next start fills it", files_in(root), ["raws/1.png", "raws/2.png"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"mine/1.png": b"old", "raws/2.png": b"old"})
    with tarfile.open(os.path.join(root, "raws", "a.tar"), "w") as archive:
        link = tarfile.TarInfo("out")
        link.type, link.linkname = tarfile.SYMTYPE, os.path.join(root, "mine")
        archive.addfile(link)
    _run_unarchive(StepState(), os.path.join(root, "raws"))
    checks.eq("a link in an archive does not take away the files it leads to", files_in(root), ["mine/1.png", "raws/2.png"])

    root = tempfile.mkdtemp(dir=tmp)
    lay_out(root, {"raws/a.zip": two_pages})
    at_work: list[str] = []
    seen: list[int] = []
    unpack = archives.patoolib.extract_archive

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
        checks.eq("archives are found before unpacking", find_archives(room), [os.path.join(room, "pack.zip")])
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

        # a re-run must land the same files, not copies: the unpacker renames
        # collisions, so extracting into a populated folder doubles the input
        again = os.path.join(tmp, "again")
        os.makedirs(again)
        make_zip(os.path.join(again, "pack.zip"), {"a.png": b"a", "b.png": b"b"})
        dearchive(again)
        dearchive_path = os.path.join(again, "pack")
        checks.eq("first unpack lands both files", sorted(os.listdir(dearchive_path)), ["a.png", "b.png"])
        make_zip(os.path.join(again, "pack.zip"), {"a.png": b"a", "b.png": b"b"})
        dearchive(again)
        checks.eq("unpacking again does not duplicate", sorted(os.listdir(dearchive_path)), ["a.png", "b.png"])
        checks.eq("…and leaves no staging folder", [n for n in os.listdir(again) if n.endswith(".part")], [])
        checks.true("the source archive is gone", not os.path.exists(os.path.join(room, "pack.zip")))
        checks.true("nested archive unpacked in place", os.path.isfile(os.path.join(room, "pack", "data", "inner", "img.png")))

        check_unarchive(checks, tmp)

        # -- orchestration + progress ----------------------------------
        base = os.path.join(tmp, "base")
        os.makedirs(base)
        make_zip(os.path.join(base, "raws.zip"), {"a.png": b"a", "b.png": b"b"})
        # a model that is NOT installed yet, otherwise the step is a no-op
        fresh = os.path.join(tmp, "4x_d.tar.xz")
        make_zip(fresh, {"4x_d.pth": b"weights-d" * 2048})
        preprocess = [
            {"type": "download", "options": {"name": "4x_d", "url": "file://" + fresh}},
            {"type": "unarchive", "options": {"path": "raws.zip"}},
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
        checks.eq("the bar ends full when the preprocessors are through", tracker.percent, 100.0)
        download_frames = [frame for frame in recorder.frames if frame["stage"] == "download"]
        checks.true("download reports bytes", any(frame.get("bytes_done", 0) > 0 for frame in download_frames))
        checks.eq("download is labelled with the model", download_frames[0]["label"], "4x_d")
        unpack_frames = [frame for frame in recorder.frames if frame["stage"] == "unarchive"]
        checks.eq("unpack counts archives", (unpack_frames[-1]["done"], unpack_frames[-1]["total"]), (1, 1))
        checks.eq("unpack is labelled with the archive", unpack_frames[0]["label"], "raws.zip")
        checks.true("unpacked into its folder", os.path.isfile(os.path.join(base, "raws", "a.png")))
        checks.true("source archive removed", not os.path.exists(os.path.join(base, "raws.zip")))
        checks.eq("upscale node repointed at the installed model", job_nodes[0]["options"]["model"], os.path.join(models, "4x_d.pth"))

        cancel.set()
        checks.eq("a cancelled run reports nothing new", asyncio.run(run()), False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
