"""Failures the way they really happen, and what a user gets told about each.

Nothing here is a made-up exception where the real one can be had: a read-only
folder, broken models, a server that hangs up, an archive with a password. Two
styles of failure matter most — a bare `BaseException` and a Rust panic, which no
`except Exception` sees: each used to leave the run without a `done` and the
server busy until a restart.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import gc
import logging
import os
import shutil
import sys
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest import mock

import numpy as np
import pepeline
import torch

from _harness import Checks, finish, no_access
from reline.static import ImageFile
from resr.tiling import ExactTileSize, MaxTileSize, NoTiling, process_tiles

from reline_ws import patches, pipeline
from reline_ws.errors import MAX_DETAIL, MAX_FILES, Code, RunError, explain, in_worker, located
from reline_ws.gate import BusyGate
from reline_ws.pipeline import PipelineWs, PlanStep, check_device, holds, images_skipped, sources_of
from reline_ws.preprocess import StepState, _run_download, run_preprocessors
from reline_ws.preprocess.archives import extract
from reline_ws.preprocess.models import install_model
from reline_ws.progress import ProgressTracker, preprocess_windows
from reline_ws.session import Connection
from test_preprocess import make_zip
from test_session import FakeSocket, code_of

#: `zip -P secret`: one file, no way in without the password
LOCKED_ZIP = base64.b64decode(
    "UEsDBAoACQAAADQTm10gMDo2EgAAAAYAAAAFABwAYS5wbmdVVAkAA/NMMGvzTDBrdXgLAAEE9QEAAAQAAAAAb7iC"
    "ayVDldoZvi79D6r1hxiWUEsHCCAwOjYSAAAABgAAAFBLAQIeAwoACQAAADQTm10gMDo2EgAAAAYAAAAFABgAAAAA"
    "AAEAAACkgQAAAABhLnBuZ1VUBQAD80wwa3V4CwABBPUBAAAEAAAAAFBLBQYAAAAAAQABAEsAAABhAAAAAAA="
)
HALFTONE = {"dot_size": 7, "angle": 0, "dot_type": "circle", "halftone_mode": "gray", "ssaa_scale": None, "ssaa_filter": "shamming4"}


def make_image(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pepeline.save(np.full((24, 32, 3), 0.5, dtype=np.float32), path)


def reader(path: str) -> dict[str, Any]:
    return {"type": "folder_reader", "options": {"path": path, "mode": "rgb", "recursive": False}}


def writer(path: str) -> dict[str, Any]:
    return {"type": "folder_writer", "options": {"path": path, "format": "png"}}


def upscale(model: str) -> dict[str, Any]:
    return {"type": "upscale", "options": {"model": model, "tiler": "no_tiling", "allow_cpu_upscale": True}}


async def run(config: dict[str, Any], **start: Any) -> dict[str, Any]:
    """One run through a real connection; returns the payload of its `done`."""
    conn = Connection(FakeSocket(), BusyGate())
    await conn.dispatch({"m": "start", "id": 1, "d": {"pipeline": config, **start}})
    record = conn.registry.current()
    assert record is not None and record.task is not None, conn.ws.last
    # a run that never ends is the very bug: do not let it hang the suite
    await asyncio.wait_for(record.task, timeout=60)
    assert conn.registry.current() is None and not conn.gate.busy, "the server stayed busy"
    done = conn.ws.of("done")
    assert len(done) == 1, f"expected one done frame, got {conn.ws.frames}"
    return done[0]["d"]


# -- classification --------------------------------------------------------


def check_names(checks: Checks) -> None:
    """What the system, Rust and torch say, by the words they really use."""

    class PanicException(BaseException):
        """pyo3's own, as far as `except Exception` is concerned."""

    def code(exc: BaseException) -> str:
        return explain(exc, path="/data/out").code.value

    cases: list[tuple[str, BaseException, str]] = [
        ("errno: no space", OSError(errno.ENOSPC, "No space left on device"), "disk_full"),
        ("errno: read-only disk", OSError(errno.EROFS, "Read-only file system"), "no_permission"),
        ("errno: permission", PermissionError(errno.EACCES, "Permission denied"), "no_permission"),
        ("errno: missing", FileNotFoundError(errno.ENOENT, "No such file"), "path_not_found"),
        ("errno: file for a folder", NotADirectoryError(errno.ENOTDIR, "Not a directory"), "path_conflict"),
        ("errno: Google Drive fell off", OSError(errno.ENOTCONN, "Transport endpoint is not connected"), "storage_lost"),
        ("errno: …in the middle of a read", OSError(errno.ECONNABORTED, "Software caused connection abort"), "storage_lost"),
        ("errno: a disk that stopped answering", OSError(errno.EIO, "Input/output error"), "storage_lost"),
        ("errno: one nobody mapped", OSError(errno.EMFILE, "Too many open files"), "internal"),
        ("rust: a disk that stopped answering", PanicException('Failed to save image: RGBSaveError("IoError(Os { code: 5, kind: Uncategorized, message: \\"Input/output error\\" })")'), "storage_lost"),
        ("rust: permission", PanicException('Failed to save image: RGBSaveError("IoError(Os { code: 13, kind: PermissionDenied, message: \\"Permission denied\\" })")'), "no_permission"),
        ("rust: no space", PanicException('Failed to save image: RGBSaveError("IoError(Custom { kind: Other, error: \\"No space left on device (os error 28)\\" })")'), "disk_full"),
        ("rust: a folder in the way", PanicException('Failed to save image: RGBSaveError("Os { code: 21, kind: IsADirectory, message: \\"Is a directory\\" }")'), "path_conflict"),
        ("torch: GPU memory", torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB."), "out_of_memory"),
        ("torch: main memory", RuntimeError("[enforce fail at alloc_cpu.cpp:126] . DefaultCPUAllocator: can't allocate memory: you tried to allocate 1 bytes."), "out_of_memory"),
        ("python: main memory", MemoryError(), "out_of_memory"),
        ("torch: a broken GPU", RuntimeError("CUDA error: no kernel image is available for execution on the device"), "cuda_error"),
        ("anything else", KeyError("nope"), "internal"),
    ]
    for name, exc, want in cases:
        checks.eq(name, code(exc), want)

    checks.eq("whose memory: the GPU's", explain(torch.OutOfMemoryError("CUDA out of memory")).params, {"device": "cuda"})
    checks.eq("…or the machine's", explain(MemoryError()).params, {"device": "cpu"})
    checks.eq("a system error keeps its own file name", explain(FileNotFoundError(errno.ENOENT, "No such file", "/a"), path="/b").params, {"path": "/a"})
    checks.eq("…and borrows one when it has none", explain(OSError(errno.ENOSPC, "No space"), path="/b").params, {"path": "/b"})
    checks.eq("a text like `'nope'` gets its type", explain(KeyError("nope")).params, {"reason": "KeyError: 'nope'"})
    checks.eq("…and so does no text at all", explain(AssertionError()).params, {"reason": "AssertionError"})
    named = RunError(Code.NO_IMAGES, "x")
    checks.true("a named error is left alone", explain(named) is named)

    # -- place: the innermost block knows best ------------------------------
    def nested() -> None:
        with located(path="/data/in", index=0, node="folder_reader", done=3, total=9):
            with located(fallback=Code.NODE_FAILED, index=2, node="sharp", image="ch/01"):
                raise ZeroDivisionError("division by zero")

    error = checks.fails("a failure is named after the block it left", "node_failed", nested)
    checks.eq("…placed by the inner block, completed by the outer", error.at, {"index": 2, "node": "sharp", "image": "ch/01", "done": 3, "total": 9})
    detail = error.payload()["detail"]
    checks.true("the original traceback goes along", "ZeroDivisionError: division by zero" in detail and "nested" in detail)

    def deep() -> None:
        with located():
            raise RuntimeError("x" * 3 * MAX_DETAIL + "the end")

    detail = checks.fails("a huge traceback…", "internal", deep).payload()["detail"]
    checks.true("…is cut to its tail", len(detail) < MAX_DETAIL + 10 and detail.endswith("the end"))


async def check_worker(checks: Checks) -> None:
    def bare() -> None:
        raise BaseException("CUDA is not available")

    try:
        await in_worker(bare, fallback=Code.NODE_FAILED, node="upscale")
    except Exception as exc:  # noqa: BLE001 - the point is that this clause sees it now
        checks.eq("a bare BaseException leaves a worker as an ordinary error", (type(exc).__name__, str(exc)), ("RunError", "BaseException: CUDA is not available"))
    checks.eq("a result passes through", await in_worker(lambda a, b: a + b, 2, 3), 5)


class SmallGpu(torch.nn.Module):
    """Doubles a picture and has room for tiles of `room` px: how a real GPU runs
    out of memory, on a machine that has none."""

    def __init__(self, room: int) -> None:
        super().__init__()
        self.room = room
        #: sides of the tiles that did not fit, in order
        self.refused: list[int] = []

    def forward(self, tile: torch.Tensor) -> torch.Tensor:
        side = max(tile.shape[-2:])
        if side > self.room:
            self.refused.append(side)
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB.")
        return tile.repeat_interleave(2, -1).repeat_interleave(2, -2)


def check_video_memory(checks: Checks) -> None:
    def enlarge(gpu: SmallGpu, tiler: Any) -> tuple[int, ...]:
        picture = np.zeros((400, 300, 3), dtype=np.float32)
        with located(fallback=Code.NODE_FAILED):
            return process_tiles(picture, gpu, None, 2, tiler, device=torch.device("cpu"), amp=False).shape

    gpu, tiler = SmallGpu(110), MaxTileSize()
    checks.eq("`max`: a tile that does not fit is halved until it does", (enlarge(gpu, tiler), gpu.refused), ((800, 600, 3), [400, 205]))
    enlarge(gpu, tiler)
    checks.eq("…and the next image starts from the size that did", gpu.refused, [400, 205])
    error = checks.fails("…but not down to nothing", "out_of_memory", enlarge, SmallGpu(50), MaxTileSize())
    checks.eq("…which is the GPU's memory", error.params, {"device": "cuda"})
    # both raise a ValueError about tiling, with the real reason behind it
    checks.fails("`exact`: too big a tile is a lack of memory", "out_of_memory", enlarge, SmallGpu(110), ExactTileSize(256))
    checks.fails("`no_tiling`: so is the whole image", "out_of_memory", enlarge, SmallGpu(110), NoTiling())


# -- the run always ends -----------------------------------------------------


async def check_runs(checks: Checks, tmp: str) -> None:
    source, target = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    for name in ("a", "b"):
        make_image(os.path.join(source, f"{name}.png"))

    # -- a Rust panic in a node ----------------------------------------------
    halftone = {"type": "halftone", "options": {**HALFTONE, "dot_size": 0}}
    done = await run({"nodes": [reader(source), halftone, writer(target)]})
    checks.eq("a panic in a node ends the run", (done["ok"], code_of({"d": done})), (False, "node_failed"))
    at = dict(done["failure"]["at"])
    checks.eq("…naming the image", at.pop("image"), "a")
    checks.eq("…the node and the progress", at, {"section": "nodes", "index": 1, "node": "halftone", "done": 0, "total": 2})
    checks.true("…with the traceback for a developer", "PanicException" in done["failure"]["detail"])
    checks.true("…and what the machine runs", {"version", "python", "torch", "reline", "pepeline", "device"} <= done["failure"]["env"].keys())
    checks.true("…and a line for a client that knows no codes", "nodes[1] halftone" in done["error"] and "0/2 done" in done["error"])

    build = PipelineWs.build
    held: list[bool] = []

    def look_and_build(*args: Any) -> PipelineWs:
        held.append(any(isinstance(item, ImageFile) for item in gc.get_objects()))
        return build(*args)

    gc.disable()
    await run({"nodes": [reader(source), halftone, writer(target)]})
    with mock.patch.object(PipelineWs, "build", look_and_build):
        await run({"nodes": [reader(source), writer(os.path.join(tmp, "next"))]})
    gc.enable()
    checks.eq("the next run starts without the images of the failed one", held, [False])

    # -- a Rust panic in the writer: the folder is there, writing is not allowed --
    sealed = os.path.join(tmp, "sealed")
    os.makedirs(sealed)
    if no_access(sealed):
        done = await run({"nodes": [reader(source), writer(sealed)]})
        checks.eq("a folder without write permission is named", (code_of({"d": done}), done["failure"]["params"]), ("no_permission", {"path": sealed}))
        checks.eq("…at the writer", done["failure"]["at"]["node"], "folder_writer")
        done = await run({"nodes": [reader(source), writer(os.path.join(sealed, "new"))]})
        checks.eq("…also when the folder has yet to be created", (code_of({"d": done}), done["failure"]["params"]["path"]), ("no_permission", os.path.join(sealed, "new")))
    os.chmod(sealed, 0o755)

    # -- the config: which node, counting the switched-off ones --------------------
    off = {**halftone, "meta": {"disabled": True}}
    done = await run({"nodes": [reader(source), off, {"type": "level", "options": {"zzz": 1}}, writer(target)]})
    checks.eq("a wrong option is named", code_of({"d": done}), "bad_options")
    checks.true("…with the reason", "zzz" in done["failure"]["params"]["reason"])
    checks.eq("…counting nodes the way the user sees them", done["failure"]["at"]["index"], 2)
    done = await run({"nodes": [reader(source), {"type": "nope", "options": {}}, writer(target)]})
    checks.eq("an unknown node is named", (code_of({"d": done}), done["failure"]["params"]), ("unknown_node", {"type": "nope"}))
    checks.eq("…without a traceback: there is nothing in it", "detail" in done["failure"], False)
    done = await run({"nodes": [], "preprocess": [{"type": "nope", "options": {"path": "x"}}]})
    checks.eq("an unknown preprocessor is refused, not taken for `unarchive`", (code_of({"d": done}), done["failure"]["at"]["section"]), ("unknown_node", "preprocess"))
    done = await run({"nodes": []})
    checks.eq("an empty config is named", code_of({"d": done}), "empty_pipeline")

    # -- images ----------------------------------------------------------------------
    done = await run({"nodes": [reader(os.path.join(tmp, "nowhere")), writer(target)]})
    checks.eq("a missing folder is named", (code_of({"d": done}), done["failure"]["params"]["path"]), ("path_not_found", os.path.join(tmp, "nowhere")))

    other = os.path.join(tmp, "other")
    os.makedirs(other)
    with open(os.path.join(other, "notes.txt"), "w") as handle:
        handle.write("no pictures here")
    done = await run({"nodes": [reader(other), writer(target)]})
    checks.eq("a folder without pictures is a failure, not a green done", (code_of({"d": done}), done["failure"]["params"]), ("no_images", {"path": other, "files": 1}))

    broken = os.path.join(tmp, "broken")
    os.makedirs(broken)
    for name in ("p1.png", "p2.jpg"):
        with open(os.path.join(broken, name), "wb") as handle:
            handle.write(b"not a picture")
    done = await run({"nodes": [reader(broken), writer(target)]})
    params = done["failure"]["params"]
    checks.eq("nothing but broken pictures is another failure", (code_of({"d": done}), params["count"], params["names"]), ("images_unreadable", 2, ["p1.png", "p2.jpg"]))

    make_image(os.path.join(broken, "good.png"))
    with open(os.path.join(broken, "Thumbs.db"), "wb") as handle:
        handle.write(b"junk nobody misses")
    done = await run({"nodes": [reader(broken), writer(target)]})
    checks.eq("some broken pictures: the run finishes", (done["ok"], done["error"]), (True, None))
    checks.eq("…and tells which pages are missing", [(item["code"], item["params"]["count"], item["params"]["names"]) for item in done["warnings"]], [("images_skipped", 2, ["p1.png", "p2.jpg"])])

    many = os.path.join(tmp, "many")
    make_image(os.path.join(many, "good.png"))
    os.makedirs(os.path.join(many, "ch1"))
    lost = [os.path.join("ch1", f"{number}.heic") for number in range(1, 9)]
    for name in (*lost, "._good.png", os.path.join("ch1", "._1.heic")):
        with open(os.path.join(many, name), "wb") as handle:
            handle.write(b"not a picture")
    recursive = {"type": "folder_reader", "options": {"path": many, "recursive": True, "mode": "rgb"}}
    done = await run({"nodes": [recursive, writer(os.path.join(tmp, "many_out"))]})
    params = done["warnings"][0]["params"]
    checks.eq("every missing page is named, the twins macOS makes are not pages", (params["count"], params["names"]), (8, lost))
    twins = os.path.join(tmp, "twins")
    os.makedirs(twins)
    with open(os.path.join(twins, "._1.png"), "wb") as handle:
        handle.write(b"not a picture")
    done = await run({"nodes": [reader(twins), writer(target)]})
    checks.eq("a folder of such twins has no pictures", code_of({"d": done}), "no_images")
    step = PlanStep("folder_reader", "Folder Reader", None)  # pyright: ignore[reportArgumentType]
    params = images_skipped(step, [f"{number}.png" for number in range(3000)], 3000).params
    checks.eq("a folder of thousands is named in part and counted in full", (len(params["names"]), params["count"]), (MAX_FILES, 3000))

    done = await run({"nodes": [reader(source), writer(os.path.join(tmp, "clean"))]})
    checks.eq("a clean run has nothing to add", "warnings" in done, False)

    # the one thing that cannot be had for real here: Google Drive falling off mid-run
    def fallen_off(path: str, _mode: str) -> Any:
        raise OSError(errno.ENOTCONN, "Transport endpoint is not connected", path)

    patches.open = fallen_off  # type: ignore[attr-defined]
    try:
        done = await run({"nodes": [reader(source), writer(target)]})
    finally:
        del patches.open  # type: ignore[attr-defined]
    checks.eq("pages lost with the disk are not `broken pictures`", (done["ok"], code_of({"d": done}), done["failure"]["at"]["node"]), (False, "storage_lost", "folder_reader"))

    single = {"type": "file_reader", "options": {"path": os.path.join(broken, "p1.png"), "mode": "rgb"}}
    done = await run({"nodes": [single, writer(target)]})
    checks.eq("a single broken file is about the file", (code_of({"d": done}), done["failure"]["params"]["path"]), ("images_unreadable", os.path.join(broken, "p1.png")))


async def check_lost_folders(checks: Checks, tmp: str) -> None:
    raws, scans, more, last = (os.path.join(tmp, name) for name in ("raws", "scans", "more", "last"))
    for name in ("a", "b", "c"):
        make_image(os.path.join(raws, f"{name}.png"))
        make_image(os.path.join(more, f"{name}.png"))
    nodes = [reader(raws), writer(scans), reader(more), writer(last)]
    write = pipeline.FolderWriter.single_process
    for index, folder in ((1, scans), (0, raws), (2, more), (3, last)):

        def write_and_lose(node: pipeline.FolderWriter, file: ImageFile) -> None:
            write(node, file)
            if os.path.exists(folder):
                os.rename(folder, f"{folder}_away")

        with mock.patch.object(pipeline.FolderWriter, "single_process", write_and_lose):
            done = await run({"nodes": nodes})
        checks.eq(f"a folder that goes away after the first page is named: nodes[{index}]", (code_of({"d": done}), done["failure"]["params"], done["failure"]["at"]["index"]), ("path_not_found", {"path": folder}, index))
        os.rename(f"{folder}_away", folder)

    everything = reader(raws)
    everything["options"]["recursive"] = True
    torn = OSError(errno.EIO, os.strerror(errno.EIO), raws)
    with mock.patch.object(os, "listdir", side_effect=torn):
        done = await run({"nodes": [everything, writer(scans)]})
    checks.eq("a folder that opens but cannot be listed is not an empty one", code_of({"d": done}), "storage_lost")
    for name, code in ((".Trashes", None), ("lost+found", None), ("ch2", "no_permission")):
        closed = os.path.join(raws, name)
        os.makedirs(closed, mode=0o300)
        done = await run({"nodes": [everything, writer(scans)]})
        if not os.access(closed, os.R_OK):
            checks.eq(f"a closed folder among the images: {name}", code_of({"d": done}), code)
        os.chmod(closed, 0o755)


async def check_psd(checks: Checks, tmp: str) -> None:
    source, target = os.path.join(tmp, "psd_in"), os.path.join(tmp, "psd_out")
    fresh = os.path.join(tmp, "psd_fresh")
    backgrounds = os.path.join(tmp, "psd_raw")
    make_image(os.path.join(source, "a.png"))
    os.makedirs(backgrounds)

    def config(path: str, target: str = target) -> dict[str, Any]:
        options = {"path": target, "source_path": path, "fit": "original", "delete_originals": False}
        return {"nodes": [reader(source), writer(target)], "postprocess": [{"type": "psd_postprocess", "options": options}]}

    done = await run(config(backgrounds))
    checks.eq("no backgrounds to pair with: the images are there, the PSDs are not", (done["ok"], [item["code"] for item in done["warnings"]]), (True, ["psd_none"]))
    make_image(os.path.join(backgrounds, "a.png"))
    done = await run(config(backgrounds, fresh))
    checks.eq("a PSD that worked out needs no words", (done["ok"], "warnings" in done, os.listdir(os.path.join(fresh, "psd"))), (True, False, ["a.psd"]))
    sealed = os.path.join(tmp, "psd_sealed", "psd")
    os.makedirs(sealed)
    if no_access(sealed):
        done = await run(config(backgrounds, os.path.dirname(sealed)))
        checks.eq("a PSD folder that cannot be written fails the run", (code_of({"d": done}), done["failure"]["at"]["section"]), ("no_permission", "postprocess"))
    os.chmod(sealed, 0o755)

    conn = Connection(FakeSocket(), BusyGate())
    await conn.dispatch({"m": "start", "id": 5, "d": {"pipeline": config("")}})
    checks.eq("PSD without a backgrounds folder is refused at once", (code_of(conn.ws.last), conn.ws.last["d"]["failure"]["params"]), ("path_not_set", {"option": "source_path"}))


async def check_same_names(checks: Checks, tmp: str) -> None:
    raws, out = os.path.join(tmp, "same_in"), os.path.join(tmp, "same_out")
    for name in ("1.jpg", "1.png", "10.jpg", "10.png", "ch1/2.jpg", "ch1/2.png", "ch2/2.jpg", "3.png"):
        make_image(os.path.join(raws, name))
    os.rename(os.path.join(raws, "ch1", "2.png"), os.path.join(raws, "ch1", "2.psd"))
    for name in ("3.heic", "3.txt", "4.jfif", "5.jpe", "._1.jpg", "._1.png"):
        open(os.path.join(raws, name), "wb").close()
    everything = reader(raws)
    everything["options"]["recursive"] = True
    failing = {"type": "halftone", "options": {**HALFTONE, "dot_size": 0}}
    done = await run({"nodes": [everything, failing, writer(out)]})
    checks.eq("the namesakes are told before the first page", [item["code"] for item in done["warnings"]], ["files_skipped", "pages_same_name"])
    _, told, skipped = (await run({"nodes": [everything, writer(out)]}))["warnings"]
    names = ["1.jpg", "1.png", "10.jpg", "10.png", "ch1/2.jpg", "ch1/2.psd"]
    want = {"code": "pages_same_name", "params": {"path": raws, "count": 6, "names": names}, "at": {"section": "nodes", "index": 0, "node": "folder_reader"}}
    checks.eq("pages of one name are told", told, want)
    made = {os.path.relpath(os.path.join(folder, name), out) for folder, _, files in os.walk(out) for name in files}
    checks.eq("…and all of them are kept", made, {f"{name}.png" for name in names} | {"3.png", "ch2/2.png"})
    checks.eq("a broken page is named whatever its extension", skipped["params"]["names"], ["3.heic", "4.jfif", "5.jpe"])


async def check_only_images(checks: Checks, tmp: str) -> None:
    raws, out = os.path.join(tmp, "only_in"), os.path.join(tmp, "only_out")
    for name in ("1.PNG", "2.png", "ch1/3.png", ".cache/4.png"):
        make_image(os.path.join(raws, name))
    os.rename(os.path.join(raws, "2.png"), os.path.join(raws, "2"))
    others = ["2", "10.txt", "ch1.zip", "ch1/credits.txt"]
    os.mkdir(os.path.join(raws, "$RECYCLE.BIN"))
    for name in (*others[1:], "Thumbs.db", ".DS_Store", "._1.png", ".cache/notes.txt", "$RECYCLE.BIN/5.txt"):
        open(os.path.join(raws, name), "wb").close()
    everything = reader(raws)
    everything["options"]["recursive"] = True
    done = await run({"nodes": [everything, writer(out)]})
    want = {"code": "files_skipped", "params": {"path": raws, "count": 4, "names": others}, "at": {"section": "nodes", "index": 0, "node": "folder_reader"}}
    checks.eq("files without the extension of an image are told", done["warnings"], [want])
    made = {os.path.relpath(os.path.join(folder, name), out) for folder, _, files in os.walk(out) for name in files}
    checks.eq("…and left out", made, {"1.png", "ch1/3.png", ".cache/4.png"})
    failing = {"type": "halftone", "options": {**HALFTONE, "dot_size": 0}}
    done = await run({"nodes": [everything, failing, writer(out)]})
    checks.eq("…also of the count", done["failure"]["at"]["total"], 3)


async def check_archive_beside(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "beside")
    raws, archives = os.path.join(root, "raws"), [os.path.join(root, name) for name in ("raws.rar", "raws.zip")]
    make_image(os.path.join(raws, "a.png"))
    os.mkdir(os.path.join(root, "raws.7z"))
    for path in (*archives, os.path.join(root, "other.zip")):
        make_zip(path, {"b.png": b""})
    at = {"section": "preprocess", "index": 0, "node": "unarchive"}
    want = [{"code": "archive_beside", "params": {"path": path}, "at": at} for path in archives]

    async def told(out: str, *preprocess: dict[str, Any]) -> tuple[str | None, Any]:
        done = await run({"nodes": [reader("raws"), writer(out)], "preprocess": list(preprocess)}, root=root)
        return code_of({"d": done}), done.get("warnings")

    unpacking = {"type": "unarchive", "options": {"path": "raws/"}}
    checks.eq("archives next to the folder to unpack are told", await told("out", unpacking), (None, want))
    checks.eq("…and stay there", [os.path.isfile(path) for path in archives], [True, True])
    checks.eq("…but need no words when nothing is to be unpacked", await told("plain"), (None, None))
    os.remove(os.path.join(raws, "a.png"))
    checks.eq("archives next to an empty folder are told, too", await told("empty", unpacking), ("no_images", want))
    os.rmdir(raws)
    checks.eq("a folder that is not there is told by its error alone", await told("none", unpacking), ("path_not_found", None))


# -- models --------------------------------------------------------------------


def check_models(checks: Checks, tmp: str) -> None:
    def build(model: str) -> None:
        PipelineWs.build([{**upscale(model), "index": 1}])

    garbage = os.path.join(tmp, "page.pth")
    with open(garbage, "wb") as handle:
        handle.write(b"<html>404 Not Found</html>")
    error = checks.fails("a web page saved as a model is named", "model_invalid", build, garbage)
    checks.eq("…with the file", error.params["path"], garbage)
    checks.eq("…and the node", error.at, {"section": "nodes", "index": 1, "node": "upscale"})
    for name, body in (("empty.pth", b""), ("junk.safetensors", b"junk")):
        path = os.path.join(tmp, name)
        with open(path, "wb") as handle:
            handle.write(body)
        checks.fails(f"…and so is {name}", "model_invalid", build, path)

    strange = os.path.join(tmp, "strange.pth")
    torch.save({"some.unknown.weight": torch.zeros(1)}, strange)
    checks.fails("an architecture nobody knows is another thing", "model_unsupported", build, strange)
    if not hasattr(torch.jit, "load"):
        script = os.path.join(tmp, "script.pt")
        make_zip(script, {"script/version": b"3"})
        error = checks.fails("…and so is a .pt under a torch that dropped them", "model_unsupported", build, script)
        checks.true("…with the reason", "torch.jit" in error.params["reason"])
    checks.fails("a model file that is not there", "model_not_found", build, os.path.join(tmp, "gone.pth"))
    checks.fails("a bare name nobody installed", "model_not_found", build, "4x_fake")
    checks.fails("no model at all", "model_not_set", build, "")

    def cut(size: int) -> None:
        item = upscale(strange)
        PipelineWs.build([{**item, "options": {**item["options"], "tiler": "exact", "exact_tiler_size": size}}])

    error = checks.fails("a tile smaller than its overlaps is refused before the first image", "bad_options", cut, 64)
    checks.true("…and not with a bare AssertionError", "must be above 64" in error.params["reason"])
    checks.fails("…one that is larger gets past that", "model_unsupported", cut, 65)

    bare = {**upscale("4x_fake"), "index": 3}
    bare["options"] = {**bare["options"], "allow_cpu_upscale": False}
    if torch.cuda.is_available():
        check_device([bare])
        checks.ok("a machine with a GPU needs no permission")
    else:
        error = checks.fails("no GPU and no permission for the CPU", "cuda_unavailable", check_device, [bare])
        checks.eq("…before anything is downloaded for it", error.at["index"], 3)
    check_device([upscale("4x_fake")])
    checks.ok("the CPU switch lets it through")


class Shelf(BaseHTTPRequestHandler):
    """A model host with every bad habit."""

    def do_GET(self) -> None:  # noqa: N802 - the name is http.server's
        path = self.path.partition("?")[0]
        if path == "/gone.pth":
            self.send_error(404)
            return
        body = b"\n<!DOCTYPE html><html>x.pth - a page about it" if path.startswith("/blob/") else b"weights" * 1000
        self.send_response(200)
        # `cut`: promises more than it sends, like a tunnel that drops
        self.send_header("Content-Length", str(len(body) * (10 if path == "/cut.pth" else 1)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def shelf() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Shelf)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def check_downloads(checks: Checks, tmp: str) -> None:
    models = os.path.join(tmp, "installed")
    with shelf() as host:
        error = checks.fails("the host says 404", "download_refused", install_model, models, "gone", f"{host}/gone.pth?token=secret")
        checks.eq("…with the status", error.params, {"model": "gone", "url": f"{host}/gone.pth", "status": 404})
        checks.true("…and no key from the link anywhere", "secret" not in str(error.payload()))

        error = checks.fails("the host hangs up half way", "download_incomplete", install_model, models, "cut", f"{host}/cut.pth")
        checks.eq("…with what arrived", (error.params["received"], error.params["total"]), (7000, 70000))
        checks.eq("…and no half of a model installed", os.listdir(models), [])

        checks.fails("a page about the model is not the model", "download_not_model", install_model, models, "x", f"{host}/blob/main/x.pth")
        checks.fails("…nor is something that is no archive either", "download_not_model", install_model, models, "x", f"{host}/x.bin")
        checks.eq("…and neither is installed", os.listdir(models), [])

        fine = {"name": "fine", "url": f"{host}/fine.pth?download=true"}
        checks.fails("a stopped download ends", "internal", _run_download, StepState(stopped=True), models, [], fine)
        path = install_model(models, "fine", f"{host}/fine.pth?download=true")
        checks.eq("a query is not part of the file name", (os.path.basename(path), os.listdir(models)), ("fine.pth", ["fine.pth"]))
        checks.eq("…and the file is whole", os.path.getsize(path), 7000)
    error = checks.fails("nobody answers", "download_unreachable", install_model, models, "x", f"{host}/x.pth")
    checks.true("…with the reason", "ConnectionRefusedError" in error.params["reason"])
    for text in ("models/x.pth", r"C:\models\x.pth", "ask a friend", "link: https://host/x.pth"):
        name = f"a text where the link should be: {text}"
        checks.fails(name, "download_not_model", install_model, models, "x", text)

    pack = os.path.join(tmp, "pack.zip")
    make_zip(pack, {"readme.txt": b"no model here"})
    checks.fails("an archive without the model", "download_not_model", install_model, models, "4x_b", f"file://{pack}")

    def no_room(source: str, target: str) -> None:
        shutil.copyfile(source, target)
        raise OSError(errno.ENOSPC, "No space left on device", source, None, target)

    make_zip(pack, {"4x_b.pth": b"weights"})
    args = (models, "4x_b", f"file://{pack}")
    with mock.patch.object(shutil, "move", no_room):
        error = checks.fails("no room for the model", "disk_full", install_model, *args)
    final = os.path.join(models, "4x_b.pth")
    checks.eq("…on the disk of models, not the temporary one", error.params["path"], final)
    checks.eq("…and no part of it stays there", os.listdir(models), ["fine.pth"])


def check_archives(checks: Checks, tmp: str) -> None:
    room = os.path.join(tmp, "room")
    os.makedirs(room)

    def put(name: str, body: bytes) -> str:
        path = os.path.join(room, name)
        with open(path, "wb") as handle:
            handle.write(body)
        return path

    out = os.path.join(room, "out")
    broken = put("broken.zip", b"PK\x03\x04 and then nothing")
    error = checks.fails("a broken archive is named", "archive_invalid", extract, broken, out)
    checks.eq("…by its path", error.params, {"path": broken})
    checks.true("…and the traceback keeps what the unpacker said", "returned non-zero exit status" in error.payload()["detail"])
    checks.true("…and kept", os.path.exists(broken))
    checks.fails("a text file is no archive", "archive_invalid", extract, put("notes.zip", b"plain text\n"), out)
    # interactive, the unpacker asks for the password on the server's terminal
    checks.fails("an archive with a password fails instead of asking", "archive_invalid", extract, put("locked.zip", LOCKED_ZIP), out)


# -- preprocessors: the root is not a target -------------------------------------


async def check_cleandir(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "data")
    source, target, models = (os.path.join(root, name) for name in ("src", "out", "models"))
    for folder in (source, target, models):
        make_image(os.path.join(folder, "a.png"))
    os.symlink(source, os.path.join(root, "link"))

    async def clean(path: str, nodes: list[dict[str, Any]]) -> dict[str, Any]:
        preprocess = [{"type": "cleandir", "options": {"path": path}}]
        return await run({"nodes": nodes, "preprocess": preprocess}, root=root, models="models")

    for name, path in (("the root", "."), ("the root, spelled out", root), ("its parent", tmp), ("the models", "models"), ("the source", "src"), ("the source behind a symlink", "link")):
        done = await clean(path, [reader("src"), writer("out")])
        checks.eq(f"cleandir refuses {name}", (code_of({"d": done}), done["failure"]["at"]["node"]), ("clean_refused", "cleandir"))
    checks.eq("…and nothing was touched", [len(os.listdir(folder)) for folder in (source, target, models)], [1, 1, 1])

    done = await clean("out", [reader("src"), writer("out")])
    checks.eq("an output folder is what it is for", (done["ok"], "warnings" in done, os.listdir(target)), (True, False, ["a.png"]))

    # two passes: the second reads what the first wrote, so emptying it is right
    passes = [reader("src"), writer("tmp"), reader("tmp"), writer("out")]
    make_image(os.path.join(root, "tmp", "stale.png"))
    done = await clean("tmp", passes)
    checks.eq("a folder an earlier writer fills may be emptied", (done["ok"], sorted(os.listdir(os.path.join(root, "tmp")))), (True, ["a.png"]))
    checks.eq("…because it is not a source", sources_of([reader("/d/src"), writer("/d/tmp"), reader("/d/tmp"), writer("/d/out")], []), ["/d/src"])
    checks.eq("a folder does not hold its neighbour", holds("/data/out", "/data/out2"), False)

    # -- a second start of the same config: the archive is gone, its folder is not --
    pack = os.path.join(root, "raws", "vol", "ch01.zip")
    os.makedirs(os.path.dirname(pack))
    with zipfile.ZipFile(pack, "w") as archive:
        archive.write(os.path.join(source, "a.png"), "a.png")
    config = {"nodes": [reader("raws/vol/ch01"), writer("out")], "preprocess": [{"type": "unarchive", "options": {"path": "raws"}}]}
    checks.eq("an archive is unpacked and removed", ((await run(config, root=root))["ok"], os.path.exists(pack)), (True, False))
    checks.eq("…so the same config starts again", (await run(config, root=root))["ok"], True)
    make_zip(os.path.join(root, "pack.zip"), {})
    for name, path, code in (("a folder that is not there", "nowhere", "path_not_found"), ("an archive in place of the folder", "pack.zip", "path_conflict")):
        done = await run({"nodes": [reader(path), writer("out")], "preprocess": [{"type": "unarchive", "options": {"path": path}}]}, root=root)
        checks.eq(f"{name} is an error of its reader", (code_of({"d": done}), done["failure"]["at"]["node"]), (code, "folder_reader"))

    page = open(os.path.join(source, "a.png"), "rb").read()
    for name in ("raws/b.cbz", "raws/b.zip", "spoiled/c.cbz"):
        os.makedirs(os.path.dirname(os.path.join(root, name)), exist_ok=True)
        make_zip(os.path.join(root, name), {"a.png": page})
    stuck = os.path.join(target, "stuck")
    make_image(os.path.join(stuck, "old.png"))
    preprocess = [{"type": "cleandir", "options": {"path": "out"}}, {"type": "unarchive", "options": {"path": "raws"}}]
    unpacked = ("archives_same_name", {"section": "preprocess", "index": 1, "node": "unarchive"})
    cleaned = ("clean_incomplete", {"section": "preprocess", "index": 0, "node": "cleandir"})
    expected = [unpacked, cleaned] if no_access(stuck) else [unpacked]
    done = await run({"nodes": [reader("raws/b_zip"), writer("out")], "preprocess": preprocess}, root=root)
    os.chmod(stuck, 0o755)
    checks.eq("the warnings of the preprocessors name their place", (done["ok"], [(item["code"], item["at"]) for item in done["warnings"]]), (True, expected))
    with open(os.path.join(root, "spoiled", "c.zip"), "wb") as handle:
        handle.write(b"broken")
    preprocess = [{"type": "unarchive", "options": {"path": "spoiled"}}]
    done = await run({"nodes": [reader("spoiled"), writer("new")], "preprocess": preprocess}, root=root)
    checks.eq("…and are not lost when the step fails", (code_of({"d": done}), [item["code"] for item in done["warnings"]]), ("archive_invalid", ["archives_same_name"]))


async def check_cancelled_worker(checks: Checks) -> None:
    """A stopped download may still fail in its thread: nobody is waiting for it."""
    noise: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, context: noise.append(context))
    release = threading.Event()

    def slow_reader(*_args: Any) -> str:
        release.wait(10)
        raise OSError(errno.ENOSPC, "No space left on device")

    import reline_ws.preprocess as preprocess_module

    original = preprocess_module.install_model
    preprocess_module.install_model = slow_reader  # type: ignore[assignment]
    try:

        async def publish(_method: str, _payload: dict[str, Any]) -> None:
            pass

        items = [{"type": "download", "options": {"name": "x", "url": "https://host/x.pth"}}]
        cancel = asyncio.Event()
        job = asyncio.create_task(run_preprocessors(items, [], None, ProgressTracker(publish, 1), preprocess_windows(items), cancel, "/models"))
        await asyncio.sleep(0.1)
        cancel.set()
        checks.eq("a stop does not wait for the worker", await asyncio.wait_for(job, 5), False)
        release.set()
        await asyncio.sleep(0.2)
    finally:
        preprocess_module.install_model = original
    gc.collect()
    checks.eq("…and its late failure bothers nobody", noise, [])


async def check_dispatch(checks: Checks) -> None:
    """A handler that crashes answers under the id of the request."""
    from reline_ws import session

    async def crash(_conn: Any, _id: int, _d: dict[str, Any]) -> None:
        raise ZeroDivisionError("division by zero")

    original = session.ROUTES["ls"]
    session.ROUTES["ls"] = crash
    logging.getLogger("uvicorn.error").disabled = True
    try:
        conn = Connection(FakeSocket(), BusyGate())
        await conn.dispatch({"m": "ls", "id": 77, "d": {"path": "/"}})
    finally:
        session.ROUTES["ls"] = original
        logging.getLogger("uvicorn.error").disabled = False
    checks.eq("a crashed handler answers the request it was for", (conn.ws.last["m"], conn.ws.last["id"], code_of(conn.ws.last)), ("error", 77, "internal"))


def main() -> int:
    checks = Checks("errors")
    print("errors:", flush=True)
    patches.apply()
    # the failures below are deliberate; their tracebacks would drown the report
    log = logging.getLogger("uvicorn.error")
    level = log.level
    log.setLevel(logging.CRITICAL)
    tmp = tempfile.mkdtemp(prefix="reline_ws_errors_")
    try:
        check_names(checks)
        asyncio.run(check_worker(checks))
        check_video_memory(checks)
        asyncio.run(check_runs(checks, tmp))
        asyncio.run(check_lost_folders(checks, tmp))
        asyncio.run(check_psd(checks, tmp))
        asyncio.run(check_same_names(checks, tmp))
        asyncio.run(check_only_images(checks, tmp))
        asyncio.run(check_archive_beside(checks, tmp))
        check_models(checks, tmp)
        check_downloads(checks, tmp)
        check_archives(checks, tmp)
        asyncio.run(check_cleandir(checks, tmp))
        asyncio.run(check_cancelled_worker(checks))
        asyncio.run(check_dispatch(checks))
    finally:
        log.setLevel(level)
        shutil.rmtree(tmp, ignore_errors=True)
    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
