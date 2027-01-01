"""A run that is refused leaves the disk as it was.

`cleandir` used to go first and the output folder was made along with its node, so a typo
in a path cost the previous result and left stray folders behind. Every refusal runs here
for real and twice: into a folder that is to be emptied, and into one that is not there yet.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from copy import deepcopy
from itertools import groupby
from typing import Any
from unittest import mock

import pepeline
from reline.nodes import LevelNode

from _harness import Checks, finish, no_access

from reline_ws import patches
from reline_ws.gate import BusyGate
from reline_ws.pipeline import PipelineWs
from reline_ws.preprocess import archives
from reline_ws.session import Connection
from test_errors import make_image, reader, run, upscale, writer
from test_preprocess import make_zip
from test_session import FakeSocket, code_of

Config = dict[str, Any]


def put(path: str, body: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(body)


def pack(path: str, page: str) -> None:
    """An archive with one page in it."""
    make_image(f"{path}.png")
    with open(f"{path}.png", "rb") as image:
        make_zip(path, {page: image.read()})
    os.remove(f"{path}.png")


def tree(root: str) -> list[str]:
    """Every file and folder below `root`."""
    return sorted(
        os.path.relpath(os.path.join(folder, name), root)
        for folder, folders, files in os.walk(root)
        for name in (*folders, *files)
    )


def clean(*paths: str) -> list[Config]:
    return [{"type": "cleandir", "options": {"path": path}} for path in paths]


def unarchive(path: str) -> Config:
    return {"type": "unarchive", "options": {"path": path}}


def psd(path: str, source: str) -> list[Config]:
    return [{"type": "psd_postprocess", "options": {"path": path, "source_path": source}}]


def everything(path: str) -> Config:
    """A reader that looks into the subfolders too."""
    return {"type": "folder_reader", "options": {"path": path, "mode": "rgb", "recursive": True}}


#: name, code of the failure, config for an output folder
REFUSALS: list[tuple[str, str, Callable[[str], Config]]] = [
    ("a typo in the reader path", "path_not_found", lambda out: {"nodes": [reader("rows"), writer(out)]}),
    ("a node of a plugin", "unknown_node", lambda out: {"nodes": [reader("raws"), {"type": "nope", "options": {}}, writer(out)]}),
    ("a wrong option", "bad_options", lambda out: {"nodes": [reader("raws"), {"type": "level", "options": {"zzz": 1}}, writer(out)]}),
    ("no model picked", "model_not_set", lambda out: {"nodes": [reader("raws"), upscale(""), writer(out)]}),
    ("no such model", "model_not_found", lambda out: {"nodes": [reader("raws"), upscale("weights/4x.pth"), writer(out)]}),
    ("a broken model", "model_invalid", lambda out: {"nodes": [reader("raws"), upscale("broken.pth"), writer(out)]}),
    ("no backgrounds folder", "path_not_found", lambda out: {"nodes": [reader("raws"), writer(out)], "postprocess": psd(out, "rows")}),
    ("no images", "no_images", lambda out: {"nodes": [reader("notes"), writer(out)]}),
    ("not one image that opens", "images_unreadable", lambda out: {"nodes": [reader("torn"), writer(out)]}),
    ("no images for both passes", "no_images", lambda out: {"nodes": [reader("notes"), writer(out), reader(out), writer(f"{out}/2")]}),
    ("a second chain that saves nothing", "no_writer", lambda out: {"nodes": [reader("raws"), writer(out), reader("raws")]}),
    ("a second reader in a row", "extra_reader", lambda out: {"nodes": [reader("raws"), reader("raws"), writer(out)]}),
    ("a second writer in a row", "extra_writer", lambda out: {"nodes": [reader("raws"), writer("first"), writer(out)]}),
    ("a node of a plugin that may be the writer", "unknown_node", lambda out: {"nodes": [reader("raws"), {"type": "nope", "options": {}}]}),
    ("a file in place of the second output", "path_conflict", lambda out: {"nodes": [reader("raws"), writer(out), reader("raws"), writer("broken.pth")]}),
    ("a second output that cannot be made", "no_permission", lambda out: {"nodes": [reader("raws"), writer(out), reader("raws"), writer("sealed/new")]}),
]


async def check_refusals(checks: Checks, tmp: str) -> None:
    for number, (name, code, config) in enumerate(REFUSALS):
        root = os.path.join(tmp, f"refusal{number}")
        make_image(os.path.join(root, "raws", "a.png"))
        make_image(os.path.join(root, "out", "old", "a.png"))
        put(os.path.join(root, "notes", "notes.txt"), b"no pictures here")
        put(os.path.join(root, "torn", "a.png"), b"not a picture")
        put(os.path.join(root, "broken.pth"), b"<html>")
        os.makedirs(os.path.join(root, "sealed"))
        if not no_access(os.path.join(root, "sealed")) and code == "no_permission":
            continue
        before = tree(root)
        done = await run({**config("out"), "preprocess": clean("out")}, root=root)
        checks.eq(f"{name}: the previous result stays", (code_of({"d": done}), tree(root)), (code, before))
        done = await run(config("new/deep"), root=root)
        checks.eq("…and no folder is made", (code_of({"d": done}), tree(root)), (code, before))


async def check_layouts(checks: Checks, tmp: str) -> None:
    # -- nothing is there yet: the paths the UI starts with ------------------------------
    drive = os.path.join(tmp, "MyDrive")
    os.makedirs(drive)
    done = await run({"nodes": [reader("raws"), writer("raws/output")]}, root=drive)
    checks.eq("an output inside a missing input: the input is named", (code_of({"d": done}), done["failure"]["params"]), ("path_not_found", {"path": os.path.join(drive, "raws")}))
    checks.eq("…and not made on the way", tree(drive), [])
    make_image(os.path.join(drive, "raws", "a.png"))
    before = tree(drive)
    done = await run({"nodes": [reader("raws"), writer("psd/out")], "postprocess": psd("psd/out", "psd")}, root=drive)
    checks.eq("…the same for the backgrounds of a PSD", (code_of({"d": done}), done["failure"]["at"]["section"], tree(drive)), ("path_not_found", "postprocess", before))
    make_image(os.path.join(drive, "raws", "output", "old.png"))
    done = await run({"nodes": [reader("raws"), writer("raws/output")], "preprocess": clean("raws/output")}, root=drive)
    checks.eq("with the pages in place the output is emptied and filled", (done["ok"], tree(drive)), (True, ["raws", "raws/a.png", "raws/output", "raws/output/a.png"]))

    # -- the only images are the ones about to go ----------------------------------------
    root = os.path.join(tmp, "inside")
    make_image(os.path.join(root, "raws", "output", "ch1", "old.png"))
    before = tree(root)
    done = await run({"nodes": [everything("raws"), writer("raws/output")], "preprocess": clean("raws/output")}, root=root)
    checks.eq("the previous result does not count as input", (code_of({"d": done}), tree(root)), ("no_images", before))

    # -- several passes: a folder that this very config makes and fills --------------------
    root = os.path.join(tmp, "passes")
    make_image(os.path.join(root, "raws", "a.png"))
    two = {"nodes": [reader("raws"), writer("tmp"), reader("tmp"), writer("out")]}
    done = await run(two, root=root)
    checks.eq("two passes from scratch", (done["ok"], tree(os.path.join(root, "out"))), (True, ["a.png"]))
    for folder in ("tmp", "out"):
        make_image(os.path.join(root, folder, "old.png"))
    done = await run({**two, "preprocess": clean("tmp", "out")}, root=root)
    checks.eq("…and again, with both folders emptied", (done["ok"], tree(os.path.join(root, "tmp")), tree(os.path.join(root, "out"))), (True, ["a.png"], ["a.png"]))
    around = [reader("raws"), writer("work/1"), everything("work"), writer("all")]
    done = await run({"nodes": around, "postprocess": psd("all", "work")}, root=root)
    checks.eq("a folder around the one an earlier pass fills, as input and as backgrounds", (done["ok"], os.path.exists(os.path.join(root, "all", "1", "a.png"))), (True, True))
    os.symlink(root, os.path.join(root, "alias"))
    done = await run({"nodes": [reader("raws"), writer("alias/mid"), reader("mid"), writer("end")]}, root=root)
    checks.eq("the folder of an earlier pass under another name", (done["ok"], tree(os.path.join(root, "end"))), (True, ["a.png"]))

    # -- unpacking makes the folder to read, so it cannot wait for the checks --------------
    root = os.path.join(tmp, "packed")
    make_image(os.path.join(root, "out", "old.png"))
    before = tree(root)
    config = {"nodes": [reader("raws/ch1"), writer("out")], "preprocess": [*clean("out"), unarchive("raws")]}
    done = await run(config, root=root)
    checks.eq("no folder to unpack: the previous result stays", (code_of({"d": done}), tree(root)), ("path_not_found", before))
    checks.eq("…and the entry is counted the way it was sent", done["failure"]["at"]["index"], 1)

    pack(os.path.join(root, "raws", "ch1.zip"), "a.png")
    conn = Connection(FakeSocket(), BusyGate())
    done = await start(conn, config, root)
    checks.eq("an archive is unpacked, and the run starts clean", (done["ok"], tree(os.path.join(root, "out"))), (True, ["a.png"]))
    frames = [frame["d"] for frame in conn.ws.of("progress")]
    phases = [(phase, [frame["percent"] for frame in group]) for phase, group in groupby(frames, lambda frame: frame["phase"])]
    checks.eq("the bar still fills twice", [(phase, bar[0], bar[-1], bar == sorted(bar)) for phase, bar in phases], [("preprocess", 0, 100, True), ("process", 0, 100, True)])
    labels = [label for label, _ in groupby(frame.get("label") for frame in frames if frame["stage"] == "unarchive")]
    checks.eq("…with the emptying at the end of the first one", labels, ["raws", "ch1.zip", "out"])

    pack(os.path.join(root, "raws", "ch1.zip"), "a.png")
    before = tree(root)
    done = await run(config, root=root)
    checks.eq("a folder with the name of an archive: nothing changes, the previous result stays", (code_of({"d": done}), tree(root)), ("archive_folder_exists", before))
    checks.eq("…and it is an error of the unpacking", done["failure"]["at"]["node"], "unarchive")


async def check_archives(checks: Checks, tmp: str) -> None:
    """The run would put its pages over the unpacked results, and their archive is gone by then."""
    root = os.path.join(tmp, "unpacked")
    make_image(os.path.join(root, "raws", "output", "old.png"))
    pack(os.path.join(root, "raws", "output", "old.zip"), "old.png")
    pack(os.path.join(root, "raws", "ch1.zip"), "a.png")
    want = ["raws", "raws/ch1", "raws/ch1/a.png", "raws/output", "raws/output/a.png"]
    beside = ["raws/output_1", "raws/output_1/a.png"]
    for name, cleaned, more in (
        ("an output inside the folder of archives is emptied and filled", "raws/output", []),
        ("…and again: the archive is gone, the result packed by the user stays", "raws/output", ["raws/output.zip"]),
        ("…also when it is not emptied, and so does the archive of a folder that is", "raws/ch2", ["raws/ch2.zip", "raws/output.zip", *beside]),
    ):
        for path in more:
            if path.endswith(".zip"):
                pack(os.path.join(root, path), "a.png")
        config = {"nodes": [reader("raws/ch1"), writer("raws/output")], "preprocess": [*clean(cleaned), unarchive("raws")]}
        done = await run(config, root=root)
        checks.eq(name, (code_of({"d": done}), tree(root)), (None, sorted(want + more)))

    os.remove(os.path.join(root, "raws", "output.zip"))
    pack(os.path.join(root, "raws", "ch3.zip"), "a.png")
    done = await run({"nodes": [reader("raws/ch3"), writer("third")], "preprocess": [unarchive("raws/ch3"), unarchive("raws")]}, root=root)
    checks.eq("a folder is unpacked before those that come out of it", (code_of({"d": done}), tree(os.path.join(root, "third"))), (None, ["a.png"]))

    for number, (source, first, second, unpacked) in enumerate((
        ("raws/ch1", "first", "first", "first"),
        ("raws/ch1", "work/pages", "work/pages", "work"),
        ("raws", "stage", "stage/ch1", "stage/ch1"),
    )):
        nodes = [everything(source), writer(first), reader(second), writer(f"last{number}")]
        done = await run({"nodes": nodes, "preprocess": [unarchive(unpacked)]}, root=root)
        checks.eq(f"there is nothing to unpack in {unpacked} that the run itself makes", (code_of({"d": done}), tree(os.path.join(root, f"last{number}"))), (None, ["a.png"]))


async def check_one_folder(checks: Checks, tmp: str) -> None:
    for number, (name, chains, code) in enumerate((
        ("the folder of the images", [("raws", "raws")], "same_folder"),
        ("its full path", [("raws", "{root}/raws")], "same_folder"),
        ("a longer way to it", [("raws", "./pages/../raws/")], "same_folder"),
        ("a link to it", [("raws", "link")], "same_folder"),
        ("the whole storage", [(".", "{root}")], "same_folder"),
        ("the images of an earlier chain", [("raws", "out"), ("pages", "raws")], "same_folder"),
        ("a folder inside", [("raws", "raws/output")], None),
        ("the result of an earlier chain", [("raws", "./out"), ("out", "out")], None),
    )):
        for emptied in (False, True):
            root = os.path.join(tmp, f"one{number}{emptied}")
            for folder in ("raws", "pages"):
                make_image(os.path.join(root, folder, "a.png"))
            pack(os.path.join(root, "raws", "ch1.zip"), "b.png")
            os.symlink(os.path.join(root, "raws"), os.path.join(root, "link"))
            before = tree(root)
            paths = [(source, output.format(root=root)) for source, output in chains]
            nodes = [node for source, output in paths for node in (reader(source), writer(output))]
            preprocess = [unarchive("raws"), *clean(*(output for _, output in paths if emptied))]
            done = await run({"nodes": nodes, "preprocess": preprocess}, root=root)
            checks.eq(f"writing to {name}{', emptied' * emptied}", (code_of({"d": done}), tree(root) == before), (code, code is not None))


async def check_links(checks: Checks, tmp: str) -> None:
    for number, (name, link, target, source, bases) in enumerate((
        ("the images behind a link", "raws", "out/raws", "raws", {}),
        ("the images under another name of the disk", "drive", ".", "drive/out/raws", {}),
        ("the link the images are read through", "out/link", "pages", "out/link", {}),
        ("the models behind a link", "weights", "out/weights", "pages", {"models": "weights"}),
        ("the presets behind a link", "presets", "out/presets", "pages", {"configs": "presets"}),
    )):
        root = os.path.join(tmp, f"link{number}")
        for folder in ("pages", "out/raws", "out/weights", "out/presets"):
            make_image(os.path.join(root, folder, "a.png"))
        os.symlink(os.path.join(root, target), os.path.join(root, link))
        before = tree(root)
        done = await run({"nodes": [reader(source), writer("out")], "preprocess": clean("out")}, root=root, **bases)
        checks.eq(f"cleandir refuses a folder with {name}", (code_of({"d": done}), tree(root)), ("clean_refused", before))


async def check_first(checks: Checks, tmp: str) -> None:
    """A typo in a path is known before a model is downloaded for the run."""
    root = os.path.join(tmp, "typo")
    put(os.path.join(root, "4x.pth"), b"weights")
    before = tree(root)
    download = {"type": "download", "options": {"name": "4x_a", "url": f"file://{root}/4x.pth"}}
    for name, code, preprocess in (
        ("a preprocessor nobody knows here may be the one to make the folder", "unknown_node", [{"type": "nope", "options": {}}, download]),
        ("a typo in the reader path does not wait for a model", "path_not_found", [download]),
    ):
        done = await run({"nodes": [reader("rows"), upscale("4x_a"), writer("out")], "preprocess": preprocess}, root=root, models="weights")
        checks.eq(name, (code_of({"d": done}), tree(root)), (code, before))

    pack(os.path.join(root, "raws", "ch1.zip"), "a.png")
    before = tree(root)
    done = await run({"nodes": [everything("raws"), everything("raws"), writer("out")], "preprocess": [unarchive("raws")]}, root=root)
    checks.eq("two readers in a row leave the archives packed", (code_of({"d": done}), tree(root)), ("extra_reader", before))


async def check_lost_drive(checks: Checks, tmp: str) -> None:
    """A drive of Windows that is not plugged in: `E:\\` is not there, and nothing is above it."""
    root = os.path.join(tmp, "drive")
    make_image(os.path.join(root, "raws", "a.png"))
    lexists = os.path.lexists
    looked: list[str] = []

    def nowhere(path: str) -> bool:
        looked.append(path)
        assert len(looked) < 100, f"going round in circles at {path}"
        return False

    os.path.lexists = nowhere
    try:
        done = await run({"nodes": [reader("raws"), writer("out")]}, root=root)
    finally:
        os.path.lexists = lexists
    checks.eq("the way up to a missing folder ends at the top", (done.get("error"), looked[-1]), (None, os.path.abspath(os.sep)))


async def check_missing_root(checks: Checks, tmp: str) -> None:
    machine = os.path.join(tmp, "machine")
    disk, raws = os.path.join(machine, "disk"), os.path.join(machine, "raws")
    root = os.path.join(disk, "root")
    make_image(os.path.join(raws, "a.png"))
    pack(os.path.join(raws, "ch1.zip"), "b.png")
    before = tree(machine)
    config = {"nodes": [reader(raws), writer("out")], "preprocess": [unarchive(raws)]}
    for name, nodes, index in (("writer", config["nodes"], 1), ("reader", [reader("raws"), writer("out")], 0)):
        done = await run({**config, "nodes": nodes}, root=root)
        seen = (code_of({"d": done}), done["failure"]["params"], done["failure"]["at"]["index"], tree(machine))
        checks.eq(f"a {name} on a disk that is not mounted: nothing is unpacked or made", seen, ("drive_not_mounted", {"path": root}, index, before))
    done = await run({"nodes": [reader(raws), writer(os.path.join(machine, "out"))]}, root=root)
    checks.eq("…but not for the folders of the machine itself", (done.get("error"), os.listdir(os.path.join(machine, "out"))), (None, ["a.png"]))
    os.makedirs(root)
    os.chmod(disk, 0)
    try:
        if not os.path.exists(root):
            done = await run(config, root=root)
            checks.eq("…and a root without permission is not taken for a missing one", code_of({"d": done}), "no_permission")
    finally:
        os.chmod(disk, 0o755)
    done = await run(config, root=root)
    checks.eq("a mounted disk gets the pages", (done.get("error"), "a.png" in os.listdir(os.path.join(root, "out"))), (None, True))


async def start(conn: Connection, config: Config, root: str) -> dict[str, Any]:
    """`run` over a connection at hand."""
    await conn.dispatch({"m": "start", "id": 1, "d": {"pipeline": config, "root": root}})
    record = conn.registry.current()
    assert record is not None and record.task is not None, conn.ws.last
    await asyncio.wait_for(record.task, timeout=60)
    return conn.ws.last["d"]


async def check_presets(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "shelf")
    presets = os.path.join(root, "out", "presets")
    make_image(os.path.join(root, "raws", "a.png"))
    put(os.path.join(presets, "mine.json"), b"{}")
    before = tree(root)
    config = {"nodes": [reader("raws"), writer("out")], "preprocess": clean("out")}
    want = ("clean_refused", {"path": os.path.join(root, "out"), "holds": presets})
    done = await start(Connection(FakeSocket(), BusyGate(), presets_dir=presets), config, root)
    checks.eq("cleandir refuses the saved presets", (code_of({"d": done}), done["failure"]["params"], tree(root)), (*want, before))
    done = await run(config, root=root, configs="out/presets")
    checks.eq("…also the ones a client keeps in its own folder", (code_of({"d": done}), done["failure"]["params"], tree(root)), (*want, before))


async def check_stop(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "stopped")
    make_image(os.path.join(root, "raws", "a.png"))
    make_image(os.path.join(root, "out", "old.png"))
    for name in ("a.png", "b.png"):
        put(os.path.join(root, "torn", name), b"not a picture")
    before = tree(root)
    conn = Connection(FakeSocket(), BusyGate())

    def stop() -> None:
        record = conn.registry.current()
        assert record is not None
        record.cancel_event.set()

    build = PipelineWs.build.__func__  # type: ignore[attr-defined]

    def slow_build(cls: type[PipelineWs], *args: Any) -> PipelineWs:
        stop()
        return build(cls, *args)

    PipelineWs.build = classmethod(slow_build)  # type: ignore[method-assign,assignment]
    try:
        done = await start(conn, {"nodes": [reader("raws"), writer("out")], "preprocess": clean("out")}, root)
    finally:
        PipelineWs.build = classmethod(build)  # type: ignore[method-assign]
    checks.eq("a stop while the model loads: the previous result stays", (done["cancelled"], tree(root)), (True, before))

    def slow_open(path: str, _mode: str) -> Any:
        stop()
        raise PermissionError(path)

    patches.open = slow_open  # type: ignore[attr-defined]
    try:
        done = await start(conn, {"nodes": [reader("torn"), writer("new")]}, root)
    finally:
        del patches.open  # type: ignore[attr-defined]
    checks.eq("a stop while images are looked for", (done["cancelled"], tree(root)), (True, before))


def check_stop_at_work(checks: Checks, tmp: str) -> None:
    """No file changes after the answer. `asyncio.run` waits for the threads a run has left."""
    raws = ["raws/a.png", "raws/b.png", "raws/c.png"]
    packed = ["raws/ch1.zip", "raws/ch2.zip"]
    chain = [reader("raws"), {"type": "level", "options": {}}, writer("out")]
    options = {"path": "out", "source_path": "raws", "delete_originals": True}
    layered = {"nodes": chain, "postprocess": [{"type": "psd_postprocess", "options": options}]}
    unpacked = {"nodes": [everything("raws"), writer("out")], "preprocess": [unarchive("raws")]}
    for number, (name, owner, work, call, before, config, left) in enumerate((
        ("while the folder is emptied", os, "remove", 2, ["raws/a.png", "out/ch/a.png", "out/ch/b.png", "out/ch/c.png"], {"nodes": chain, "preprocess": clean("out")}, {"raws": 1, "out/ch": 1}),
        ("on the last page", LevelNode, "single_process", 3, raws, {"nodes": chain}, {"raws": 3, "out": 2}),
        ("among the PSDs", pepeline, "compose_psd", 2, raws, layered, {"raws": 3, "out": 1, "out/psd": 2}),
        ("when all the archives are out", archives, "find_archives", 4, packed, unpacked, {"raws": 2}),
        ("when their folders get the names", os, "replace", 1, packed, unpacked, {"raws/ch1": 1, "raws/ch2": 1}),
    )):
        root = os.path.join(tmp, f"work{number}")
        for path in before:
            if path.endswith(".zip"):
                pack(os.path.join(root, path), "a.png")
            else:
                make_image(os.path.join(root, path))
        conn = Connection(FakeSocket(), BusyGate())
        go_on = getattr(owner, work)
        calls: list[Any] = []

        def stop(*args: Any, **more: Any) -> Any:
            calls.append(args)
            if len(calls) == call and (current := conn.registry.current()) is not None:
                current.cancel_event.set()
                time.sleep(0.5)
            return go_on(*args, **more)

        def files() -> dict[str, int]:
            """Those of the user: an unpacker goes on for a while in its own folder."""
            return {os.path.relpath(folder, root): len(names) for folder, _, names in os.walk(root) if names and ".reline.part" not in folder}

        async def answer() -> tuple[bool, dict[str, int]]:
            return (await start(conn, deepcopy(config), root))["cancelled"], files()

        with mock.patch.object(owner, work, stop):
            checks.eq(f"a stop {name}", asyncio.run(answer()), (True, left))
        checks.eq("…and nothing changes after the answer", files(), left)


def main() -> int:
    checks = Checks("refused")
    print("refused:", flush=True)
    patches.apply()
    # the failures below are deliberate; the next file of `run.py` may need the log
    log = logging.getLogger("uvicorn.error")
    level = log.level
    log.setLevel(logging.CRITICAL)
    tmp = tempfile.mkdtemp(prefix="reline_ws_refused_")
    try:
        asyncio.run(check_refusals(checks, tmp))
        asyncio.run(check_layouts(checks, tmp))
        asyncio.run(check_archives(checks, tmp))
        asyncio.run(check_one_folder(checks, tmp))
        asyncio.run(check_links(checks, tmp))
        asyncio.run(check_first(checks, tmp))
        asyncio.run(check_lost_drive(checks, tmp))
        asyncio.run(check_missing_root(checks, tmp))
        asyncio.run(check_presets(checks, tmp))
        asyncio.run(check_stop(checks, tmp))
        check_stop_at_work(checks, tmp)
    finally:
        log.setLevel(level)
        shutil.rmtree(tmp, ignore_errors=True)
    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
