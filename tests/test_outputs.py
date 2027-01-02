"""Where the result goes: an output folder with files in it is not written over.

Every config runs twice and gets one page more in between, so a pass that reads the
previous result instead of the new one is a page short.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from typing import Any
from unittest import mock

import pepeline

from _harness import Checks, finish, no_access

from reline_ws import patches, pipeline
from reline_ws.gate import BusyGate
from reline_ws.pipeline import place_outputs
from reline_ws.preprocess import archives
from reline_ws.session import Connection
from test_errors import make_image, reader, run, writer
from test_refused import Config, clean, everything, pack, psd, put, start, tree, unarchive
from test_session import FakeSocket, code_of


def adding(path: str, extension: str = "png") -> Config:
    """A writer that skips the pages which are in its folder already."""
    options = {"path": path, "format": extension, "skip_ready": True}
    return {"type": "folder_writer", "options": options}


def pages(root: str) -> dict[str, str]:
    """What is in every folder that has files: `{"raws": "a b"}`."""
    return {
        os.path.relpath(folder, root): " ".join(sorted(name.removesuffix(".png") for name in names))
        for folder, _, names in os.walk(root)
        if names
    }


#: name, folders with the images, nodes, what is in the folders after two runs
TWICE: list[tuple[str, list[str], list[Config], dict[str, str]]] = [
    (
        "an output inside the input is not read again",
        ["raws"],
        [everything("raws"), writer("raws/output")],
        {"raws/output": "a", "raws/output_1": "a b"},
    ),
    (
        "a slash at the end changes nothing",
        ["raws"],
        [everything("raws/"), writer("raws/output/")],
        {"raws/output": "a", "raws/output_1": "a b"},
    ),
    (
        "a folder that only looks like a result is read",
        ["raws/output_old", "raws/output2", "raws/output_01", "raws/my_output_1", "raws/ch/output"],
        [everything("raws"), writer("raws/output")],
        {
            f"raws/{result}/{folder}": names
            for result, names in (("output", "a"), ("output_1", "a b"))
            for folder in ("output_old", "output2", "output_01", "my_output_1", "ch/output")
        },
    ),
    (
        "a result of long ago is not read either, nor what a broken-off unpacking left",
        ["raws", "raws/output_10", "raws/.reline.part/ch.zip"],
        [everything("raws"), writer("raws/output")],
        {"raws/output": "a", "raws/output_1": "a b"},
    ),
    (
        "two chains from one folder do not read each other",
        ["raws"],
        [everything("raws"), writer("raws/one (new)"), everything("raws"), writer("raws/two")],
        {"raws/one (new)": "a", "raws/one (new)_1": "a b", "raws/two": "a", "raws/two_1": "a b"},
    ),
    (
        "a chain walks past the results of the ones below it",
        ["raws", "more"],
        [everything("raws"), writer("copy"), reader("more"), writer("raws/out")],
        {"copy": "a", "copy_1": "a b", "raws/out": "a", "raws/out_1": "a b"},
    ),
    (
        "…or above it, when those pages are among its own",
        ["raws/ch"],
        [reader("raws/ch"), writer("raws/out"), everything("raws"), writer("copy")],
        {"raws/out": "a", "raws/out_1": "a b", "copy/ch": "a", "copy_1/ch": "a b"},
    ),
    (
        "a second pass reads what the first one has just written",
        ["raws"],
        [everything("raws"), writer("raws/stage"), reader("raws/stage"), writer("raws/final")],
        {"raws/stage": "a", "raws/stage_1": "a b", "raws/final": "a", "raws/final_1": "a b"},
    ),
    (
        "…also when it reads a folder inside",
        ["raws/ch"],
        [everything("raws"), writer("stage"), reader("stage/ch"), writer("final")],
        {"stage/ch": "a", "stage_1/ch": "a b", "final": "a", "final_1": "a b"},
    ),
    (
        "…that has come through two chains",
        ["raws/ch"],
        [everything("raws"), writer("one"), everything("one"), writer("two"), reader("two/ch"), writer("three")],
        {"one/ch": "a", "two/ch": "a", "three": "a", "one_1/ch": "a b", "two_1/ch": "a b", "three_1": "a b"},
    ),
    (
        "…or the folder around",
        ["raws", "more"],
        [reader("raws"), writer("work/1"), reader("more"), writer("work/2"), everything("work"), writer("work/all")],
        {
            "work/1": "a",
            "work/1_1": "a b",
            "work/2": "a",
            "work/2_1": "a b",
            "work/all/1": "a",
            "work/all/2": "a",
            "work/all_1/1_1": "a b",
            "work/all_1/2_1": "a b",
        },
    ),
    (
        "two chains into one folder stay together",
        ["raws/1", "raws/2"],
        [reader("raws/1"), writer("out"), reader("raws/2"), writer("out/2")],
        {"out": "a", "out/2": "a", "out_1": "a b", "out_1/2": "a b"},
    ),
    (
        "a chain that reads a folder before another one writes there gets the old pages",
        ["raws", "out/x"],
        [reader("out/x"), writer("copy"), reader("raws"), writer("out")],
        {"copy": "a", "copy_1": "a b", "out_1": "a", "out_2": "a b"},
    ),
    (
        "a second pass over the folder around the first one gets its pages",
        ["raws"],
        [reader("raws"), writer("work/pages"), everything("work"), writer("last")],
        {"work/pages": "a", "last/pages": "a", "work/pages_1": "a b", "last_1/pages_1": "a b"},
    ),
    (
        "a third one walks past the result of the second",
        ["raws"],
        [reader("raws"), writer("stage"), reader("stage"), writer("stage/small"), everything("stage"), writer("final")],
        {"stage": "a", "stage/small": "a", "final": "a", "stage_1": "a b", "stage_1/small": "a b", "final_1": "a b"},
    ),
    (
        "the user's own folder inside an output is read where it is",
        ["raws", "comic/covers"],
        [reader("raws"), writer("comic"), reader("comic/covers"), writer("covers")],
        {"comic_1": "a", "comic_2": "a b", "covers": "a", "covers_1": "a b"},
    ),
    (
        "a writer that skips the ready pages adds the others to its folder",
        ["raws"],
        [everything("raws"), adding("raws/output")],
        {"raws/output": "a b"},
    ),
    (
        "…and no other writer does",
        ["raws"],
        [everything("raws"), adding("raws/one"), everything("raws"), writer("raws/one/two")],
        {"raws/one": "a b", "raws/one/two": "a", "raws/one/two_1": "a b"},
    ),
    (
        "…also in two passes",
        ["raws/ch"],
        [everything("raws"), adding("stage"), everything("stage"), adding("stage/final")],
        {"stage/ch": "a b", "stage/final/ch": "a b"},
    ),
]


async def check_twice(checks: Checks, tmp: str) -> None:
    for name, sources, nodes, results in TWICE:
        root = tempfile.mkdtemp(dir=tmp)
        for page in ("a", "b"):
            for folder in sources:
                make_image(os.path.join(root, folder, f"{page}.png"))
            done = await run({"nodes": nodes}, root=root)
            assert done["ok"], (name, done)
            codes = {item["code"] for item in done.get("warnings", [])}
            assert codes <= {"output_exists", "pages_ready"}, (name, done)
        checks.eq(name, pages(root), {**dict.fromkeys(sources, "a b"), **results})


async def check_emptied(checks: Checks, tmp: str) -> None:
    """Only the inner folder is emptied, so it stays where it is when the outer one moves."""
    root = os.path.join(tmp, "emptied")
    config = {
        "nodes": [reader("raws"), writer("out"), reader("raws"), writer("out/2"), reader("out/2"), writer("final")],
        "preprocess": clean("out/2"),
    }
    for page in ("a", "b"):
        make_image(os.path.join(root, "raws", f"{page}.png"))
        await run(config, root=root)
    want = {"raws": "a b", "out": "a", "out_1": "a b", "out/2": "a b", "final": "a", "final_1": "a b"}
    checks.eq("a folder that is emptied does not go along with the one around it", pages(root), want)


async def check_deleted(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "deleted")
    make_image(os.path.join(root, "raws", "a.png"))
    others = ["ch/raws.zip", "notes.txt", "run.py", "stuck/kept.txt", "todo.txt"]
    for name in ("a.PNG", "a.psd", ".DS_Store", "Thumbs.db", *others):
        put(os.path.join(root, "out", name), b"")
    stuck = os.path.join(root, "out", "stuck")
    if no_access(stuck):
        others.remove("stuck/kept.txt")
    done = await run({"nodes": [reader("raws"), writer("out")], "preprocess": clean("out")}, root=root)
    if os.path.exists(stuck):
        os.chmod(stuck, 0o755)
    told = [(item["params"]["names"], item["params"]["count"], item["at"]["node"]) for item in done.get("warnings", []) if item["code"] == "files_deleted"]
    checks.eq("the user is told what was deleted besides images", told, [(others, len(others), "cleandir")])


async def check_names(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "names")
    make_image(os.path.join(root, "raws", "a.png"))
    config = {"nodes": [everything("raws"), writer("raws/output")]}

    async def told() -> list[tuple[str, str, Any]]:
        warnings = (await run(config, root=root)).get("warnings", [])
        return [
            (os.path.relpath(item["params"]["path"], root), os.path.relpath(item["params"]["result"], root), item["at"]["index"])
            for item in warnings
            if item["code"] == "output_exists"
        ]

    os.makedirs(os.path.join(root, "raws", "output", "psd"))
    for name in (".DS_Store", "Thumbs.db", "desktop.ini"):
        put(os.path.join(root, "raws", "output", name), b"")
    make_image(os.path.join(root, "raws", "output", ".ipynb_checkpoints", "old.png"))
    checks.eq("a folder without files is free", (await told(), pages(root)["raws/output"]), ([], ".DS_Store Thumbs.db a desktop.ini"))
    put(os.path.join(root, "raws", "output_1"), b"a file")
    checks.eq("the first free name is taken, and the user is told", await told(), [("raws/output", "raws/output_2", 1)])
    os.remove(os.path.join(root, "raws", "output_1"))
    checks.eq("…a gap in the numbers first", await told(), [("raws/output", "raws/output_1", 1)])
    checks.eq("…then the next one", await told(), [("raws/output", "raws/output_3", 1)])
    shutil.rmtree(os.path.join(root, "raws", "output"))
    checks.eq("…and the folder itself when it is free again", (await told(), pages(root)["raws/output"]), ([], "a"))
    config["preprocess"] = clean("raws/output")
    before = pages(root)
    make_image(os.path.join(root, "raws", "output", "old.png"))
    checks.eq("a folder that is emptied stays, the numbered ones are not read", (await told(), pages(root)), ([], before))

    config = {"nodes": [reader("raws"), writer(".")]}
    checks.eq("the root itself does not move", (await told(), pages(root)["."], os.path.exists(f"{root}_1")), ([], "a", False))

    make_image(os.path.join(root, "first", "old.png"))
    make_image(os.path.join(root, "more", "b.png"))
    config = {"nodes": [reader("raws"), writer("first"), reader("more"), writer("first_1/ch")]}
    checks.eq("a folder of another chain is not taken", (await told(), pages(root)["first_1/ch"], pages(root)["first_2"]), ([("first", "first_2", 1)], "b", "a"))

    make_image(os.path.join(root, "outer", "2", "old.png"))
    config = {"nodes": [reader("raws"), writer("outer/2")], "preprocess": clean("outer")}
    checks.eq("an output inside a folder that is emptied stays as well", (await told(), pages(root)["outer/2"]), ([], "a"))

    root = os.path.join(tmp, "brackets")
    make_image(os.path.join(root, "raws", "a.png"))
    for _ in range(3):
        await run({"nodes": [everything("raws"), writer("raws/x4 (new)")]}, root=root)
    names = ["raws", "raws/x4 (new)", "raws/x4 (new)_1", "raws/x4 (new)_2"]
    checks.eq("the name of the folder may be anything", pages(root), dict.fromkeys(names, "a"))


async def check_unknown(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "unknown")
    make_image(os.path.join(root, "raws", "a.png"))
    make_image(os.path.join(root, "raws", "unread", "a.png"))
    make_image(os.path.join(root, "out", "ch", "old.png"))
    config = {"nodes": [reader("raws"), writer("out")]}
    scandir = os.scandir

    def torn(path: Any = ".") -> Any:
        if str(path).endswith(os.path.join("out", "ch")):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return scandir(path)

    pack(os.path.join(root, "more", "ch.zip"), "a.png")
    before = pages(root)
    with mock.patch.object(os, "scandir", torn):
        done = await run(config, root=root)
    checks.eq("a folder that cannot be listed is not taken for an empty one", (code_of({"d": done}), pages(root)), ("storage_lost", before))

    second = [*config["nodes"], reader("out/unread"), writer("final")]
    typo = [everything("raws"), writer("out"), reader("out/typo"), writer("final")]
    for name, path, more in (
        ("a folder that no chain brings to an output", "out/unread", {"nodes": second}),
        ("…that is emptied", "out/unread", {"nodes": second, "preprocess": clean("out")}),
        ("…or is mistyped, whatever is unpacked elsewhere", "out/typo", {"nodes": typo, "preprocess": [unarchive("more")]}),
        ("…or a folder of backgrounds that is not there", "out/unread", {**config, "postprocess": psd("out", "out/unread")}),
        ("…with the name that the result would get", "out_1", {**config, "postprocess": psd("out", "out_1")}),
    ):
        done = await run(more, root=root)
        checks.eq(f"{name} is an error", (code_of({"d": done}), pages(root)), ("path_not_found", before))
        checks.eq("…and is named the way it was typed", os.path.relpath(done["failure"]["params"]["path"], root), path)


async def check_helpers(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "helpers")
    make_image(os.path.join(root, "raws", "a.png"))
    config = {"nodes": [reader("raws"), writer("raws/output")], "postprocess": psd("raws/output", "raws")}
    done: dict[str, Any] = {}
    for _ in range(2):
        done = await run(config, root=root)
    checks.eq("the PSDs go along with the result", (done["ok"], pages(root)["raws/output_1/psd"]), (True, "a.psd"))

    twice = {"nodes": [reader("raws"), writer("stage"), reader("stage"), writer("final")], "postprocess": psd("final", "stage")}
    for page in ("a", "b"):
        make_image(os.path.join(root, "raws", f"{page}.png"))
        await run(twice, root=root)
    checks.eq("…with the backgrounds of this run, not of the last one", pages(root)["final_1/psd"], "a.psd b.psd")
    unpack = [unarchive("raws")]
    for folder in ("raws/clean", "book/clean", "book/covers"):
        make_image(os.path.join(root, folder, "a.png"))
    for result, more in (
        ("book_1", {"nodes": [reader("raws"), writer("book")], "postprocess": psd("book", "book/clean")}),
        ("book_2", {"nodes": [everything("raws"), writer("book")], "postprocess": psd("book", "book/covers"), "preprocess": unpack}),
    ):
        await run(more, root=root)
        checks.eq("…and the user's own are read where they are", pages(root).get(f"{result}/psd"), "a.psd")
    inside = {"nodes": [reader("more"), writer("comic/clean"), reader("more"), writer("comic")], "postprocess": psd("comic", "comic/clean")}
    for page in ("a", "b"):
        make_image(os.path.join(root, "more", f"{page}.png"))
        await run(inside, root=root)
    checks.eq("…but not those of the last run", pages(root)["comic_1/psd"], "a.psd b.psd")
    raws, inside, more, final = (os.path.join(root, name) for name in ("raws", "raws/clean", "more", "final"))
    for name, nodes, result, source, found in (
        ("images processed in place have the originals under them", [reader(raws), writer(raws)], raws, raws, raws),
        ("…also when another chain writes there", [reader(raws), writer(raws), reader(more), writer(raws)], raws, raws, raws),
        ("…unless a chain above went over them", [reader(raws), writer(raws), reader(raws), writer(final)], final, raws, f"{raws}_1"),
        ("…or over the folder around", [reader(more), writer(raws), reader(inside), writer(final)], final, raws, f"{raws}_1"),
        ("…while those below come too late", [reader(more), writer(final), reader(more), writer(raws)], final, raws, raws),
        ("a folder inside the images goes along with the result", [everything(raws), writer(raws)], raws, inside, f"{raws}_1/clean"),
    ):
        postprocess = psd(result, source)
        place_outputs(nodes, postprocess, [], root)
        checks.eq(name, postprocess[0]["options"]["source_path"], found)
    make_image(os.path.join(root, "few", "clean", "a.png"))
    make_image(os.path.join(root, "few", "a.png"))
    brought = {"nodes": [everything("few"), writer("fresh")], "postprocess": psd("fresh", "fresh/clean")}
    done = await run(brought, root=root)
    checks.eq("…and those that come with the pages are waited for", (done["ok"], pages(root).get("fresh/psd")), (True, "a.psd"))
    itself = {"nodes": [reader("few"), writer("same")], "postprocess": psd("same", "same")}
    for page in ("a", "b"):
        make_image(os.path.join(root, "few", f"{page}.png"))
        await run(itself, root=root)
    checks.eq("a result that is its own background is not mixed with the last one", pages(root)["same_1/psd"], "a.psd b.psd")

    results = ["raws/output.zip", "raws/output_1.zip", "raws/output/old.zip", "raws/output_1/old.zip"]
    for path in [*results, "raws/ch.zip"]:
        pack(os.path.join(root, path), "a.png")
    done = await run({"nodes": [everything("raws"), writer("raws/output")], "preprocess": unpack}, root=root)
    left = [path for path in results if os.path.exists(os.path.join(root, path))]
    checks.eq("the packed results stay, those of earlier runs too", (done["ok"], left), (True, results))
    checks.eq("…and only the images are read", (pages(root)["raws/output_2"], pages(root)["raws/output_2/ch"]), ("a b", "a"))
    for result, page in (("whole", "a"), ("whole_1", "b")):
        shutil.rmtree(os.path.join(root, "new"), ignore_errors=True)
        pack(os.path.join(root, "new", "ch.zip"), f"{page}.png")
        nodes = [everything("new"), writer("half"), everything("half"), writer("most"), reader("most/ch"), writer("whole")]
        await run({"nodes": nodes, "preprocess": [unarchive("new")]}, root=root)
        checks.eq("a second pass gets the pages that were in an archive yet", pages(root).get(result), page)
    make_image(os.path.join(root, "box", "a.png"))
    pack(os.path.join(root, "box", "ch.zip"), "output/old.png")
    await run({"nodes": [everything("box"), writer("box/ch/output")], "preprocess": [unarchive("box")]}, root=root)
    checks.eq("earlier results may come out of an archive as well", (pages(root)["box/ch/output"], pages(root).get("box/ch/output_1")), ("old", "a"))

    root = os.path.join(tmp, "links")
    make_image(os.path.join(root, "raws", "a.png"))
    os.symlink(root, os.path.join(root, "alias"))
    config = {"nodes": [reader("raws"), writer("alias/raws/mid"), reader("raws/mid"), writer("raws/end")]}
    await run(config, root=root)
    make_image(os.path.join(root, "raws", "b.png"))
    await run(config, root=root)
    checks.eq("the folder of an earlier pass is found under another name", (pages(root)["raws/mid"], pages(root)["raws/end_1"]), ("a", "a b"))
    config = {"nodes": [everything("alias/raws"), writer("raws/mid")]}
    await run(config, root=root)
    checks.eq("…and so is a result", {folder for folder in pages(root) if folder.startswith("raws/mid_2")}, {"raws/mid_2", "raws/mid_2/end", "raws/mid_2/end_1"})
    make_image(os.path.join(root, "book", "ch", "a.png"))
    make_image(os.path.join(root, "book", "ready", "old.png"))
    os.symlink(os.path.join(root, "book", "ready"), os.path.join(root, "shortcut"))
    await run({"nodes": [everything("book"), writer("shortcut")]}, root=root)
    checks.eq("…also one behind a link", {folder for folder in pages(root) if folder.startswith("shortcut")}, {"shortcut_1/ch"})


async def check_ready(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "ready")
    out = os.path.join(root, "raws", "out")
    for page in ("1.jpg", "1.png", "2.png", "ch/1.png", "ch/2.png"):
        make_image(os.path.join(root, "raws", page))
    results = ["1.jpg.png", "1.png.png", "2.png", "ch", "ch/1.png", "ch/2.png"]
    nodes = [everything("raws"), adding("raws/out")]
    told: list[dict[str, Any]] = []

    async def seen(nodes: list[Config] = nodes) -> list[Any]:
        """The warnings of a run and the totals of its bar, in the order they come."""
        conn = Connection(FakeSocket(), BusyGate())
        done = await start(conn, {"nodes": nodes}, root)
        assert done["ok"], done
        told[:] = done["warnings"]
        frames = [frame["d"].get("code") or frame["d"].get("total") for frame in conn.ws.frames]
        return [*dict.fromkeys(filter(None, frames))]

    same = "pages_same_name"
    twice = [everything("raws"), adding("own"), everything("own"), adding("own")]
    checks.eq("a pass over its own folder leaves no page out", await seen(twice), [same, 5])
    checks.eq("no page is ready yet, so there is nothing to tell", await seen(), [same, 5])
    checks.eq("…and all of them are made", tree(out), results)
    for page in ("1.png.png", "ch/1.png"):
        os.remove(os.path.join(out, page))
    put(os.path.join(out, "2.png"), b"")
    put(os.path.join(out, "1.jpg.png"), b"made before")
    checks.eq("an empty file is a missing page", await seen(), [same, "pages_ready", 3])
    params = {"path": out, "count": 2, "total": 5}
    at = {"section": "nodes", "index": 1, "node": "folder_writer"}
    got = told[1]["params"], told[1]["at"]
    checks.eq("…the user learns how many are ready", got, (params, at))
    checks.eq("…the names are those they would have got at once", tree(out), results)
    sizes = [os.path.getsize(os.path.join(out, page)) for page in ("1.jpg.png", "2.png")]
    checks.true("…the ready ones stay as they are", sizes[0] == len(b"made before") < sizes[1])
    checks.eq("nothing left to do is not an error", await seen(), [same, "pages_ready"])
    put(os.path.join(root, "raws", "torn.png"), b"not a picture")
    left = [same, "pages_ready", 1, "images_skipped"]
    checks.eq("…nor is a page that never opens", await seen(), left)
    jpeg = [everything("raws"), adding("raws/out", "jpeg")]
    checks.eq("pages in another format are made", await seen(jpeg), [same, 6, "images_skipped"])
    await run({"nodes": nodes, "preprocess": clean("raws/out")}, root=root)
    checks.eq("a folder that is emptied has no ready pages", tree(out), results)
    os.remove(os.path.join(out, "2.png"))
    await run({"nodes": nodes, "postprocess": psd("raws/out", "raws")}, root=root)
    got = tree(os.path.join(out, "psd"))
    layered = ["1.jpg.psd", "1.png.psd", "2.psd", "ch", "ch/1.psd", "ch/2.psd"]
    checks.eq("a page that was ready gets its PSD too", got, layered)

    listed = os.scandir

    def one_deleted(folder: str) -> Any:
        """The first file of the folder goes away as soon as it is listed."""
        files = sorted(listed(folder), key=lambda file: file.name)
        os.remove(files[0])
        return nullcontext(files)

    raws = os.path.join(root, "raws")
    files = [os.path.join(raws, page) for page in ("1.jpg", "1.png", "2.png")]
    left = pipeline.Pages(files, raws, pepeline.ImgColor.RGB)
    node = pipeline.FolderWriter(pipeline.FolderWriterOptions(path=out, format="png"), True)
    with mock.patch.object(os, "scandir", one_deleted):
        ready = pipeline.leave_out_ready(left, node, False)
    checks.eq("a file deleted meanwhile does not hide the others", ready, 2)


async def check_unfinished(checks: Checks, tmp: str) -> None:
    root = os.path.join(tmp, "unfinished")
    longest = f"{'a' * 251}.png"
    for page in ("raws/a.png", f"long/{longest}"):
        make_image(os.path.join(root, page))

    def copied(owner: Any, name: str) -> Any:
        """Copies the result when the file is written, but has yet to get its name."""
        work = getattr(owner, name)

        def work_and_copy(*args: Any, **more: Any) -> None:
            work(*args, **more)
            shutil.copytree(os.path.join(root, "out"), os.path.join(root, f"killed_{name}"))

        return mock.patch.object(owner, name, work_and_copy)

    config = {"nodes": [reader("raws"), writer("out")], "postprocess": psd("out", "raws")}
    with copied(pipeline, "save"), copied(pepeline, "compose_psd"):
        await run(config, root=root)
    for name, source, out, want in (
        ("half a page of a killed runner is not read", "killed_save", "one", ("no_images", [])),
        ("…nor is half a PSD", "killed_compose_psd", "two", (None, ["a.png"])),
        ("…and the next run writes there", "raws", "killed_save", (None, ["a.png"])),
        ("the longest name there may be fits", "long", "three", (None, [longest])),
    ):
        done = await run({"nodes": [everything(source), writer(out)]}, root=root)
        checks.eq(name, (code_of({"d": done}), tree(os.path.join(root, out))), want)

    def no_space(_data: Any, path: str) -> None:
        put(path, b"half a page")
        raise BaseException("No space left on device (os error 28)")

    with mock.patch.object(pipeline, "save", no_space):
        done = await run({"nodes": [reader("raws"), writer("full")]}, root=root)
    left = (code_of({"d": done}), tree(os.path.join(root, "full")))
    checks.eq("a page that does not fit on the disk leaves nothing", left, ("disk_full", []))
    taken = os.path.join(root, "taken")
    os.makedirs(os.path.join(taken, "a.png"))
    failure = (await run({"nodes": [reader("raws"), writer("taken")]}, root=root))["failure"]
    left = (failure["params"], failure["at"]["image"], tree(taken))
    checks.eq("…nor does one whose name is taken", left, ({"path": taken}, "a", ["a.png"]))


async def check_frames(checks: Checks, tmp: str) -> None:
    """A warning comes as it happens, and whoever joins later gets it as well."""
    root = os.path.join(tmp, "frames")
    make_image(os.path.join(root, "raws", "a.png"))
    make_image(os.path.join(root, "out", "old.png"))
    put(os.path.join(root, "raws", "torn.png"), b"not a picture")
    conn = Connection(FakeSocket(), BusyGate())
    done = await start(conn, {"nodes": [reader("raws"), writer("out")]}, root)
    order = [frame["m"] for frame in conn.ws.frames]
    sent = [frame["d"] for frame in conn.ws.of("warning")]
    checks.eq("the folder is told before the work begins", order[:3], ["accepted", "warning", "progress"])
    checks.eq("every warning is sent as it happens", [item["code"] for item in sent], ["output_exists", "images_skipped"])
    checks.eq("…with the number of its run", {item.pop("run_id") for item in sent}, {done["run_id"]})
    checks.eq("…and `done` has them all", done["warnings"], sent)
    done = await run({"nodes": [reader("nowhere"), writer("out")]}, root=root)
    checks.eq("…also when the run fails", (done["ok"], [item["code"] for item in done["warnings"]]), (False, ["output_exists"]))
    conn = Connection(FakeSocket(), BusyGate())
    await conn.dispatch({"m": "start", "id": 1, "d": {"pipeline": {"nodes": [reader("raws"), writer("out")]}, "root": root}})
    record = conn.registry.current()
    assert record is not None and record.task is not None
    await conn.dispatch({"m": "stop", "id": 2})
    await record.task
    checks.eq("…or is stopped", (conn.ws.last["d"]["cancelled"], [item["code"] for item in conn.ws.last["d"]["warnings"]]), (True, ["output_exists"]))

    for name in ("ch.cbz", "ch.zip"):
        pack(os.path.join(root, "book", name), "a.png")
    unpack = archives.patoolib.extract_archive

    def slowly(archive: str, **options: Any) -> None:
        time.sleep(0.3)
        unpack(archive, **options)

    conn = Connection(FakeSocket(), BusyGate())
    with mock.patch.object(archives.patoolib, "extract_archive", slowly):
        await start(conn, {"nodes": [everything("book"), writer("read")], "preprocess": [unarchive("book")]}, root)
    order = [frame["d"].get("label", frame["d"].get("code")) for frame in conn.ws.frames]
    checks.eq("the unpacking warns while it goes on", order.index("archives_same_name") < order.index("ch.zip"), True)


def main() -> int:
    checks = Checks("outputs")
    print("outputs:", flush=True)
    logging.disable(logging.CRITICAL)
    patches.apply()
    tmp = tempfile.mkdtemp(prefix="reline_ws_outputs_")
    try:
        for check in (
            check_twice,
            check_emptied,
            check_deleted,
            check_names,
            check_unknown,
            check_helpers,
            check_ready,
            check_unfinished,
            check_frames,
        ):
            asyncio.run(check(checks, tmp))
    finally:
        logging.disable(logging.NOTSET)
        shutil.rmtree(tmp, ignore_errors=True)
    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
