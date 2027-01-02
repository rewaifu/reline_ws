"""PSD postprocess: stem pairing, natural order, quiet skips.

Pure-logic side (no images, no pepeline): matched stems pair first, leftovers
pair in OS-like order, a stem missing on either side is skipped — never an
error. Then whole runs with pages in chapters.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import sys
import tempfile
import time
from typing import Any
from unittest import mock

import numpy as np
import pepeline

from _harness import Checks, finish

from reline_ws import patches, postprocess
from reline_ws.gate import BusyGate
from reline_ws.postprocess import natural_key, page_names, pair_stems
from reline_ws.session import Connection
from test_errors import run, writer
from test_outputs import adding
from test_refused import everything, start
from test_session import FakeSocket


def draw(root: str, size: int, greys: dict[str, int]) -> None:
    for name, grey in greys.items():
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pepeline.save(np.full((size, size, 3), grey, np.uint8), path)


def look(root: str) -> dict[str, tuple[int, int]]:
    """The greys of every picture in the corner, where a PSD shows the page, and in the
    middle, where its smaller source lies."""
    seen = {}
    for folder, folders, names in os.walk(root):
        assert folders or names, f"{folder} is empty"
        for name in names:
            path = os.path.join(folder, name)
            image = pepeline.read(path, pepeline.ImgColor.RGB, pepeline.ImgFormat.U8)
            seen[os.path.relpath(path, root)] = (int(image[0, 0, 0]), int(image[16, 16, 0]))
    return seen


async def check_chapters(checks: Checks, tmp: str) -> None:
    raws, clean, root = (os.path.join(tmp, name) for name in ("raws", "clean", "root"))
    left = {f"ch2/{number}.png": 40 for number in range(1, 8)}
    greys = {"1.png": 10, "ch1/1.png": 20, "ch1/deep/1.png": 30, **left}
    draw(raws, 32, greys)
    with open(os.path.join(raws, "cover.png"), "wb") as torn:
        torn.write(b"not a picture")
    draw(clean, 8, {"1.png": 110, "2.png": 115, "ch1/1.png": 120, "ch1/deep/1.png": 130})
    draw(clean, 8, {"cover.png": 140, "ch2/.reline.part-1.png": 150})
    draw(root, 32, {"1.jpeg": 200, "cover.png": 210})
    pages = {name: (grey, grey) for name, grey in greys.items()}
    psds = {"psd/1.psd": (10, 110), "psd/ch1/1.psd": (20, 120), "psd/ch1/deep/1.psd": (30, 130)}
    own = {"1.jpeg": (200, 200), "cover.png": (210, 210)}

    def psd(path: str, delete: bool, source: str = clean) -> list[dict[str, Any]]:
        options = {"path": path, "source_path": source, "delete_originals": delete}
        return [{"type": "psd_postprocess", "options": options}]

    nodes = [everything(raws), writer(".")]
    done = await run({"nodes": nodes, "postprocess": psd(".", True)}, root=root)
    kept = own | {name: pages[name] for name in left}
    checks.eq("only what is in a PSD is deleted, chapters included", look(root), kept | psds)
    named = [item["params"]["names"] for item in done.get("warnings", [])]
    lone = [name.removesuffix(".png") for name in left]
    checks.eq("every page without a source is named", named, [["cover.png"], lone])
    nodes = [everything(raws), writer("stage"), everything("stage"), writer("final")]
    await run({"nodes": nodes, "postprocess": psd("stage", False)}, root=root)
    checks.eq("every page gets the source of its chapter", look(f"{root}/stage"), pages | psds)
    checks.eq("a second pass does not take the PSDs for pages", look(f"{root}/final"), pages)
    draw(tmp, 32, {"r1/1.png": 50, "r2/2.png": 60, "bg/a.png": 150, "bg/b.png": 160})
    for path, delete, source, want in (
        ("both", False, f"{tmp}/bg", {"1.psd": 150, "2.psd": 160}),
        ("gone", True, clean, {"1.psd": 110, "2.psd": 115}),
    ):
        into = {"type": "folder_writer", "options": {"path": path, "format": "jpeg"}}
        nodes = [everything(f"{tmp}/r1"), into, everything(f"{tmp}/r2"), into]
        done = await run({"nodes": nodes, "postprocess": psd(path, delete, source)}, root=root)
        made = {name: grey for name, (_, grey) in look(f"{root}/{path}/psd").items()}
        checks.eq("two chains into one folder are paired together", made, want)
        checks.eq("a page already in a PSD is not asked for again", done.get("warnings"), None)

    twins, one = f"{tmp}/twins", f"{tmp}/one"
    drawn = {"1.jpg": 10, "1.jpg.png": 30, "1.png": 50, "2.png": 90, "2.png.webp": 95, "3.png": 99, "4.gif": 70, "4.png": 80}
    names = ["1.jpg", "1.jpg.png", "1.png", "2", "2.png", "3", "4.gif", "4.png"]
    greys = dict(zip(names, drawn.values()))
    draw(twins, 32, drawn)
    draw(one, 8, {"1.png": 150, "2.png": 190, "3.bmp": 155, "3.jpg": 160, "3.webp": 165, "4.gif": 170, "4.webp": 180})
    os.rename(f"{one}/3.bmp", f"{one}/3")
    pages = {f"{name}.png": (grey, grey) for name, grey in greys.items()}
    for source, tops in ((twins, greys), (one, {"1.jpg": 150, "1.png": 150, "2": 190, "3": 160, "4.gif": 170, "4.png": 180})):
        once, twice = (f"{os.path.basename(source)}_{number}" for number in (1, 2))
        nodes = [everything(twins), writer(once), everything(once), writer(twice)]
        await run({"nodes": nodes, "postprocess": psd(twice, False, source)}, root=root)
        psds = {f"psd/{name}.psd": (greys[name], top) for name, top in tops.items()}
        checks.eq("both pages of one name get a source", look(f"{root}/{twice}"), pages | psds)


async def check_ready(checks: Checks, tmp: str) -> None:
    raws, clean, root = (os.path.join(tmp, f"ready_{name}") for name in ("raws", "clean", "root"))
    pages = {"ch1/1.png": 10, "ch1/2.png": 20, "ch1/3.png": 30, "ch2/1.png": 40, "ch2/2.png": 50}
    sources = {"ch1/a.png": 110, "ch1/b.png": 120, "ch1/c.png": 130, "ch2/1.png": 140}
    draw(clean, 8, sources | {"1.png": 150, "2.png": 160})
    os.mkdir(root)

    async def made(nodes: list[dict[str, Any]], path: str, delete: bool = False) -> list[Any]:
        """What the run tells about the pages and the PSDs, then the totals of its bars."""
        options = {"path": path, "source_path": clean, "delete_originals": delete}
        entry = {"type": "psd_postprocess", "options": options}
        conn = Connection(FakeSocket(), BusyGate())
        done = await start(conn, {"nodes": nodes, "postprocess": [entry]}, root)
        assert done["ok"], done
        warnings = [(item["code"], item["params"]) for item in done.get("warnings", [])]
        totals = [frame["d"].get("total") for frame in conn.ws.of("progress")]
        told = [(code, params["count"], params["total"]) for code, params in warnings]
        return [*told, *dict.fromkeys(filter(None, totals))]

    lone = ("psd_skipped", 1, 5)
    for path, delete in (("kept", False), ("gone", True)):
        nodes, out = [everything(raws), adding(path)], os.path.join(root, path)
        draw(raws, 32, pages)
        checks.eq("a page without a source is told", await made(nodes, path), [lone, 5, 4])
        want = look(out) | {"ch1/2.png": (77, 77), "psd/ch1/2.psd": (77, 120)}
        want["psd/ch1/1.psd"] = want["psd/ch2/1.psd"]
        for name in ("ch1/3.png", "psd/ch1/2.psd", "psd/ch1/3.psd"):
            os.remove(os.path.join(out, name))
        draw(out, 32, {"ch1/2.png": 77})
        shutil.copy(os.path.join(out, "psd/ch2/1.psd"), os.path.join(out, "psd/ch1/1.psd"))
        if delete:
            os.remove(os.path.join(out, "ch1/1.png"))
            want = {name: greys for name, greys in want.items() if not name.startswith("ch1/")}
        got = await made(nodes, path, delete)
        checks.eq("an image or a PSD makes a page ready", got, [("pages_ready", 4, 5), lone, 1, 2])
        checks.eq("…which stays as it is, and the rest get their own sources", look(out), want)
        os.remove(os.path.join(raws, "ch2/2.png"))
        with mock.patch.object(postprocess, "_collect_stems", side_effect=AssertionError):
            got = await made(nodes, path, delete)
        checks.eq("no source is opened when every PSD is there", got, [("pages_ready", 4, 4)])
        checks.eq("…and nothing changes", look(out), want)
    got = await made([everything(raws), adding("gone")], "elsewhere")
    checks.eq("without PSDs only an image makes it ready", got, [("pages_ready", 1, 4), 3])

    draw(raws, 32, {"one/1.png": 50, "two/2.png": 60})
    into, out = adding("both"), os.path.join(root, "both/psd")
    nodes = [everything(f"{raws}/one"), into, everything(f"{raws}/two"), into]
    await made(nodes, "both")
    shutil.copy(os.path.join(out, "2.psd"), os.path.join(out, "1.psd"))
    await made(nodes, "both")
    checks.eq("the next chain into the folder leaves it as well", look(out)["1.psd"], (60, 160))


async def check_progress(checks: Checks, tmp: str) -> None:
    raws, clean = os.path.join(tmp, "slow"), os.path.join(tmp, "slow_clean")
    draw(raws, 8, {f"{number}.png": 40 for number in range(6)})
    draw(clean, 8, {f"{number}.png": 140 for number in range(4)})
    collect, (compose, *rest) = postprocess._collect_stems, postprocess._pepeline()

    def slow_collect(*args: Any) -> dict[str, str]:
        time.sleep(1)
        return collect(*args)

    def slow_compose(background: Any, foreground: Any, path: str, **fit: Any) -> None:
        time.sleep(0.6)
        if path.endswith("3.psd"):
            raise ValueError("no PSD of this one")
        compose(background, foreground, path, **fit)

    config = {
        "nodes": [everything(raws), writer("slow_out")],
        "postprocess": [{"type": "psd_postprocess", "options": {"path": "slow_out", "source_path": clean}}],
    }
    conn = Connection(FakeSocket(), BusyGate())
    with (
        mock.patch.object(postprocess, "_collect_stems", slow_collect),
        mock.patch.object(postprocess, "_pepeline", lambda: (slow_compose, *rest)),
    ):
        done = await start(conn, config, tmp)
    frames = [frame["d"] for frame in conn.ws.of("progress") if frame["d"].get("node") == "psd_compose"]
    opening, making = ([frame for frame in frames if frame["stage"] == stage] for stage in ("read", "process"))
    checks.eq("the PSDs start the bar anew", [frame["percent"] for frame in (opening[0], making[0], making[-1])], [0, 0, 100])
    checks.true("…with every page that has a source, a failed one too", all((frame["done"] * 25, 4) == (frame["percent"], frame["total"]) for frame in making))
    left = {frame["done"]: frame["eta"] for frame in frames if "eta" in frame}
    checks.true("the time spent on the sources is not taken for PSDs", bool(left) and max(left.values()) < 4)
    checks.true("the time left changes only with a finished PSD", all(left[frame["done"]] == frame["eta"] for frame in making if "eta" in frame))
    moments = [len({frame["elapsed"] for frame in part}) for part in (opening, making)]
    checks.true("…and the elapsed time goes on", moments[0] > 2 and moments[1] > 6)
    lost = done["warnings"][0]["params"]
    checks.eq("the warning counts every page of the run", (lost["count"], lost["total"], lost["names"]), (3, 6, ["4", "5", "3"]))

    os.mkdir(os.path.join(tmp, "no_clean"))
    config = {
        "nodes": [everything(raws), writer("first"), everything(raws), writer("second")],
        "postprocess": [{"type": "psd_postprocess", "options": {"path": "first", "source_path": "no_clean"}}],
    }
    conn = Connection(FakeSocket(), BusyGate())
    await start(conn, config, tmp)
    frames = [frame["d"] for frame in conn.ws.of("progress")]
    last = max(index for index, frame in enumerate(frames) if frame.get("node") == "psd_compose")
    checks.eq("without a single source the bar is full in the end", (frames[last]["stage"], frames[last]["percent"]), ("process", 100))
    checks.eq("…and stays so for the next pass", {frame["percent"] for frame in frames[last:]}, {100})


def main() -> int:
    checks = Checks("postprocess")

    checks.eq(
        "numeric runs sort as numbers",
        sorted(["img10.png", "img2.png", "img1.png"], key=natural_key),
        ["img1.png", "img2.png", "img10.png"],
    )
    checks.eq(
        "a superscript is not a number",
        sorted(["5²3.png", "5.png", "10.png"], key=natural_key),
        ["5.png", "5²3.png", "10.png"],
    )
    checks.eq(
        "letter case does not decide the order",
        sorted(["B.png", "a.png"], key=natural_key),
        ["a.png", "B.png"],
    )
    checks.eq("no sources means no pairs", pair_stems({"a": "x"}, {}), [])
    checks.eq("no output means no pairs", pair_stems({}, {"a": "x"}), [])
    checks.eq("both sides empty", pair_stems({}, {}), [])

    checks.eq(
        "unpaired tails zip by position, extras dropped",
        [stem for stem, _, _ in pair_stems({"a": "x", "c": "y"}, {"b": "z"})],
        ["a"],
    )

    checks.eq(
        "leftover pairing walks both sides in order until one runs out",
        [
            (proc, src)
            for _, proc, src in pair_stems(
                {"p1": "o/p1", "p2": "o/p2", "p3": "o/p3"},
                {"s1": "s/s1", "s2": "s/s2"},
            )
        ],
        [("o/p1", "s/s1"), ("o/p2", "s/s2")],
    )

    for names, sources, want in (
        ("1.jpg 1.png a", "1 b", "1 1 b"),
        ("1.jpg 1.png a", "b c", "b b c"),
        ("1.jpg 1.png a", "1 1.jpg 1.png b", "1.jpg 1.png b"),
        ("1.jpg 1.png a", "1.jpg b", "1.jpg 1.jpg b"),
        ("2 2.png a", "b c d", "b c d"),
        ("ch1.5 ch1.6", "ch1 x", "ch1 x"),
    ):
        made, given = ({name: name for name in side.split()} for side in (names, sources))
        pairs = {page: source for _, page, source in pair_stems(made, given)}
        checks.eq(f"pages {names} take {want}", pairs, dict(zip(names.split(), want.split())))

    checks.eq(
        "pages of one name keep the extension",
        page_names(["1.psb", "1.PNG", "1.txt", "2.png", "2.bak", "3.ico"]),
        {"1.psb": "1.psb", "1.PNG": "1.PNG", "1.txt": "1.txt", "2.png": "2", "2.bak": "2.bak", "3.ico": "3"},
    )
    checks.eq(
        "…next to the results of an earlier run too",
        page_names(["1.jpg", "1.png", "1.jpg.png", "1.jpg.png.png"]),
        {name: name for name in ("1.jpg", "1.png", "1.jpg.png", "1.jpg.png.png")},
    )

    logging.disable(logging.CRITICAL)
    patches.apply()
    try:
        with tempfile.TemporaryDirectory(prefix="reline_ws_psd_") as tmp:
            asyncio.run(check_chapters(checks, tmp))
            asyncio.run(check_ready(checks, tmp))
            asyncio.run(check_progress(checks, tmp))
    finally:
        logging.disable(logging.NOTSET)
    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
