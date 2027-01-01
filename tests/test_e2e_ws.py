"""End-to-end: a real uvicorn server, a real folder of images, real frames.

Runs the whole stack the way the UI does — structured `start`, MessagePack
frames, a reader → level → writer pipeline — and checks the contract that the
frontend depends on: detailed progress, the final `done`, and the failure
invariant (a broken run never ends in a successful `done`).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pepeline
import websockets

from _harness import REPO_ROOT, SRC, Checks, finish
from reline_ws.protocol import pack, unpack

LEVEL_OPTIONS = {
    "low_input": 0,
    "high_input": 255,
    "low_output": 0,
    "high_output": 255,
    "gamma": 1.0,
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def make_images(folder: str, count: int) -> None:
    os.makedirs(folder, exist_ok=True)
    pixel = np.zeros((24, 32, 3), dtype=np.float32)
    for index in range(count):
        pixel[:, :, 0] = index / max(count - 1, 1)
        pepeline.save(pixel, os.path.join(folder, f"img_{index:03d}.png"))


def wait_for_port(port: int, deadline: float) -> bool:
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.2)
    return False


async def send(ws: Any, frame: dict[str, Any]) -> None:
    await ws.send(pack(frame))


async def read_frame(ws: Any, timeout: float = 120.0) -> dict[str, Any]:
    return unpack(await asyncio.wait_for(ws.recv(), timeout=timeout))


async def read_until_done(ws: Any) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    while True:
        frame = await read_frame(ws)
        frames.append(frame)
        if frame["m"] == "done":
            return frames


def pipeline(nodes: list[dict[str, Any]], preprocess: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"nodes": nodes, "preprocess": preprocess or []}


def read_log(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


#: big enough that a run which ignores the disconnect is still writing when the
#: checks below look at the output folder
ABANDON_IMAGES = 240


async def resume(checks: Checks, tmp: str, endpoint: str, log_path: str) -> None:
    """The tab closes mid-run and comes back: the run keeps going detached,
    and a fresh socket re-attaches by `run_id` instead of repeating `start`.
    A blind repeat is refused with `worker busy {run_id}` — that is what tells
    the client which run to attach to."""
    source = os.path.join(tmp, "resume_in")
    target = os.path.join(tmp, "resume_out")
    make_images(source, ABANDON_IMAGES)
    ws = await websockets.connect(endpoint, max_size=None)
    await send(
        ws,
        {
            "m": "start",
            "id": 50,
            "d": {
                "pipeline": pipeline(
                    [
                        {"type": "folder_reader", "options": {"path": source, "mode": "rgb", "recursive": False}},
                        {"type": "level", "options": LEVEL_OPTIONS},
                        {"type": "folder_writer", "options": {"path": target, "format": "png"}},
                    ]
                )
            },
        },
    )
    accepted = await read_frame(ws)
    checks.eq("the run starts", accepted["m"], "accepted")
    run_id = accepted["d"].get("run_id")
    checks.true("…with a run_id", isinstance(run_id, str) and bool(run_id))
    await read_frame(ws)  # real work is in flight now
    transport = getattr(ws, "transport", None)
    if transport is not None:
        transport.abort()  # no close frame: the next write just fails
    else:
        await ws.close()
    checks.ok("the client vanished mid-run")

    # a fresh connection first asks what is going on, then watches the run
    async with websockets.connect(endpoint, max_size=None) as probe:
        await send(probe, {"m": "status", "id": 51, "d": {}})
        status = await read_frame(probe)
        checks.eq("status names the detached run", (status["m"], status["d"].get("run_id")), ("status", run_id))
        checks.eq("…as still running", status["d"]["status"], "running")
        checks.true("…with numbers to place the bar", isinstance(status["d"].get("progress"), dict))

        # a blind repeat is refused — and names the run to attach to
        await send(
            probe,
            {
                "m": "start",
                "id": 52,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": source, "mode": "rgb", "recursive": False}},
                            {"type": "level", "options": LEVEL_OPTIONS},
                            {"type": "folder_writer", "options": {"path": target, "format": "png"}},
                        ]
                    )
                },
            },
        )
        busy = await read_frame(probe)
        checks.eq("a repeat start is refused", (busy["m"], busy["d"]["message"]), ("error", "worker busy"))
        checks.eq("…naming the run to attach to", busy["d"].get("run_id"), run_id)

        await send(probe, {"m": "attach", "id": 53, "d": {"run_id": run_id}})
        attached = await read_frame(probe)
        checks.eq("attach is confirmed", (attached["m"], attached["d"].get("run_id")), ("attached", run_id))
        try:
            frames = await read_until_done(probe)
        except Exception as exc:  # noqa: BLE001 - the server log says why
            raise AssertionError(f"the resumed run failed: {exc!r}\n\n{read_log(log_path)[-2000:]}") from exc
        checks.eq("the resumed run finishes", frames[-1]["d"]["ok"], True)
        checks.eq("…under the same run_id", frames[-1]["d"].get("run_id"), run_id)

    written = len(sorted(os.listdir(target)))
    checks.eq("…and the detached batch ran to the end", written, ABANDON_IMAGES)


async def repeat(checks: Checks, tmp: str, endpoint: str) -> None:
    """The link drops between `start` and `accepted`, and the run is over by the time
    the client is back: its second `start` used to wipe the result and do it all again."""
    target = os.path.join(tmp, "repeat_out")
    start = {
        "pipeline": pipeline(
            [
                {"type": "folder_reader", "options": {"path": os.path.join(tmp, "in"), "mode": "rgb", "recursive": False}},
                {"type": "folder_writer", "options": {"path": target, "format": "png"}},
            ],
            [{"type": "cleandir", "options": {"path": target}}],
        ),
        "run_id": "e2e-repeat",
    }
    ws = await websockets.connect(endpoint, max_size=None)
    await send(ws, {"m": "start", "id": 60, "d": start})
    async with websockets.connect(endpoint, max_size=None) as probe:
        deadline = time.monotonic() + 60
        while True:
            await send(probe, {"m": "status", "id": 61, "d": {"run_id": "e2e-repeat"}})
            status = (await read_frame(probe))["d"].get("status")
            if status == "done":
                break
            assert time.monotonic() < deadline, f"the run did not finish: {status}"
            await asyncio.sleep(0.05)
    ws.transport.abort()
    # not one of ours: a second run would clean it away
    marker = os.path.join(target, "marker.txt")
    Path(marker).touch()

    async with websockets.connect(endpoint, max_size=None) as ws:
        await send(ws, {"m": "start", "id": 62, "d": start})
        frames = await read_until_done(ws)
    checks.eq("a repeated start answers with the end of the first run", [(frame["m"], frame["d"]["run_id"]) for frame in frames], [("accepted", "e2e-repeat"), ("done", "e2e-repeat")])
    checks.eq("…a good one", frames[-1]["d"]["ok"], True)
    checks.eq("…and leaves the result alone", len(os.listdir(target)), 13)


async def no_gpu(checks: Checks, tmp: str, endpoint: str) -> None:
    """Upscale on a machine without CUDA and without the permission to use the CPU.
    `reline` says so with a bare `BaseException`: it used to slip through every
    `except Exception`, so no `done` ever came and every later start was refused as
    `worker busy` until somebody restarted the server."""
    source = os.path.join(tmp, "in")
    nodes = [
        {"type": "folder_reader", "options": {"path": source, "mode": "rgb", "recursive": False}},
        {"type": "upscale", "options": {"model": "/models/4x_any.pth", "tiler": "max"}},
        {"type": "folder_writer", "options": {"path": os.path.join(tmp, "out_gpu"), "format": "png"}},
    ]
    async with websockets.connect(endpoint, max_size=None) as ws:
        await send(ws, {"m": "start", "id": 70, "d": {"pipeline": pipeline(nodes)}})
        done = (await read_until_done(ws))[-1]["d"]
        checks.eq("an upscale without CUDA fails instead of hanging", (done["ok"], done["failure"]["code"]), (False, "cuda_unavailable"))
        checks.eq("…pointing at the node", done["failure"]["at"], {"section": "nodes", "index": 1, "node": "upscale"})
        checks.eq("…and saying what the runner runs on", done["failure"]["env"]["device"], "cpu")

        await send(ws, {"m": "status", "id": 71, "d": {"run_id": done["run_id"]}})
        kept = (await read_frame(ws))["d"]
        checks.eq("a client that comes back later still learns why", (kept["status"], kept["result"]["failure"]["code"]), ("failed", "cuda_unavailable"))

        del nodes[1]
        await send(ws, {"m": "start", "id": 72, "d": {"pipeline": pipeline(nodes)}})
        done = (await read_until_done(ws))[-1]["d"]
        checks.eq("the server is free for the next run", done["ok"], True)


async def scenario(checks: Checks, tmp: str, endpoint: str) -> None:
    source = os.path.join(tmp, "in")
    target = os.path.join(tmp, "out")

    # -- happy path ----------------------------------------------------
    async with websockets.connect(endpoint, max_size=None) as ws:
        await send(
            ws,
            {
                "m": "start",
                "id": 1,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": source, "mode": "rgb", "recursive": False}},
                            {"type": "level", "options": LEVEL_OPTIONS},
                            {"type": "folder_writer", "options": {"path": target, "format": "png"}},
                        ]
                    )
                },
            },
        )
        frames = await read_until_done(ws)
        checks.eq("the run is accepted", frames[0]["m"], "accepted")
        progress = [frame for frame in frames if frame["m"] == "progress"]
        checks.true("progress is streamed", len(progress) >= 2)

        stages = {frame["d"]["stage"] for frame in progress}
        checks.true("the read stage is reported", "read" in stages)
        checks.true("the image stages are reported", bool(stages & {"process", "write"}))

        percents = [frame["d"]["percent"] for frame in progress]
        checks.eq("percent never decreases", percents, sorted(percents))
        checks.eq("the bar ends full", percents[-1], 100)
        checks.eq("a config without preprocessors has one phase", {frame["d"]["phase"] for frame in progress}, {"process"})

        counted = [frame["d"] for frame in progress if frame["d"].get("total") == 12]
        checks.true("counters describe the images", bool(counted) and counted[-1]["done"] == 12)
        checks.eq("frames carry the elapsed time", all("elapsed" in frame["d"] for frame in progress), True)
        checks.true("speed is measured", any(frame["d"].get("rate") for frame in progress))
        checks.true("frames name the running node", any(frame["d"].get("node") for frame in progress))

        done = frames[-1]["d"]
        checks.eq("the run is done", (done["ok"], done["cancelled"], done["error"]), (True, False, None))
        checks.eq("every image was written", len(sorted(os.listdir(target))), 12)

        await send(ws, {"m": "ls", "id": 2, "d": {"path": os.path.join(source, "")}})
        listing = await read_frame(ws)
        checks.eq("ls works on the same socket", listing["id"], 2)
        checks.eq("…and sees the images", len(listing["d"]["entries"]), 12)

        # -- failure invariant ----------------------------------------
        await send(ws, {"m": "start", "id": 3, "d": {"pipeline": pipeline([{"type": "nope", "options": {}}])}})
        broken = await read_until_done(ws)
        final = broken[-1]["d"]
        checks.eq("a broken pipeline fails", final["ok"], False)
        checks.true("…with an error message", bool(final["error"]) or final["cancelled"] is True)
        checks.eq("…and never reports success", any(frame.get("d", {}).get("ok") is True for frame in broken), False)
        checks.eq("the connection stays usable", broken[-1]["m"], "done")

        # -- a run that would do nothing is a failure, not a green done ----
        # Reported from a deployment: reader → level with no writer, a folder
        # that is not mounted, an empty folder — all finished "ok" with no
        # output, which reads as a tool that simply does not work.
        await send(
            ws,
            {
                "m": "start",
                "id": 4,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": source, "mode": "rgb"}},
                            {"type": "level", "options": LEVEL_OPTIONS},
                        ]
                    )
                },
            },
        )
        frames = await read_until_done(ws)
        checks.eq("a chain without a writer fails", frames[-1]["d"]["ok"], False)
        checks.true("…saying what is missing", "no writer" in (frames[-1]["d"]["error"] or ""))

        missing = os.path.join(tmp, "not_mounted")
        await send(
            ws,
            {
                "m": "start",
                "id": 5,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": missing, "mode": "rgb"}},
                            {"type": "folder_writer", "options": {"path": target, "format": "png"}},
                        ]
                    )
                },
            },
        )
        frames = await read_until_done(ws)
        checks.eq("a reader folder that is not there fails", frames[-1]["d"]["ok"], False)
        checks.true("…naming the folder", missing in (frames[-1]["d"]["error"] or ""))

        empty_source = os.path.join(tmp, "empty")
        empty_target = os.path.join(tmp, "out_empty")
        os.makedirs(empty_source, exist_ok=True)
        await send(
            ws,
            {
                "m": "start",
                "id": 6,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": empty_source, "mode": "rgb"}},
                            {"type": "folder_writer", "options": {"path": empty_target, "format": "png"}},
                        ]
                    )
                },
            },
        )
        frames = await read_until_done(ws)
        checks.eq("an empty reader folder fails", frames[-1]["d"]["ok"], False)
        checks.true("…naming the folder", empty_source in (frames[-1]["d"]["error"] or ""))
        written = sorted(os.listdir(empty_target)) if os.path.isdir(empty_target) else []
        checks.eq("…and writes no file", written, [])

        await send(ws, {"m": "start", "id": 7, "d": {"pipeline": pipeline([])}})
        frames = await read_until_done(ws)
        checks.eq("an empty pipeline fails", frames[-1]["d"]["ok"], False)

        # a refused run must not leave the server busy (the gate is released in
        # `finally`, and the next start on this very socket proves it)
        await send(
            ws,
            {
                "m": "start",
                "id": 8,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": source, "mode": "rgb", "recursive": False}},
                            {"type": "folder_writer", "options": {"path": target, "format": "png"}},
                        ]
                    )
                },
            },
        )
        frames = await read_until_done(ws)
        checks.eq("the server is free after the refusals", frames[-1]["d"]["ok"], True)

    # -- preprocessors, same server, fresh socket ----------------------
    archive = os.path.join(tmp, "pack.zip")
    with zipfile.ZipFile(archive, "w") as zipped:
        for name in sorted(os.listdir(source)):
            zipped.write(os.path.join(source, name), name)
    unpacked = os.path.join(tmp, "unpacked")
    os.makedirs(unpacked, exist_ok=True)
    shutil.move(archive, os.path.join(unpacked, "pack.zip"))

    async with websockets.connect(endpoint, max_size=None) as ws:
        await send(
            ws,
            {
                "m": "start",
                "id": 9,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": os.path.join(unpacked, "pack"), "mode": "rgb", "recursive": False}},
                            {"type": "level", "options": LEVEL_OPTIONS},
                            {"type": "folder_writer", "options": {"path": os.path.join(tmp, "out2"), "format": "png"}},
                        ],
                        [{"type": "unarchive", "options": {"path": "."}}],
                    ),
                    "root": unpacked,
                },
            },
        )
        frames = await read_until_done(ws)
        progress = [frame for frame in frames if frame["m"] == "progress"]
        unpack_frames = [frame for frame in progress if frame["d"]["stage"] == "unarchive"]
        checks.true("the unpack stage is reported", bool(unpack_frames))
        checks.eq("…labelled with the archive", unpack_frames[-1]["d"]["label"], "pack.zip")
        checks.true("…and counted", unpack_frames[-1]["d"].get("total", 0) >= 1)
        checks.eq("the unpacked source was removed", os.path.exists(os.path.join(unpacked, "pack.zip")), False)
        checks.eq("the pipeline ran after the unpack", frames[-1]["d"]["ok"], True)

    # -- the launch bases: the client sends a config and nothing else -----
    # A deployment sets `RELINE_ROOT`/`RELINE_MODELS_DIR` (see `main`), so the
    # frames below carry no path parameters at all — the same frames the UI
    # sends.
    base = os.path.join(tmp, "base")
    shutil.copytree(source, os.path.join(base, "src"), dirs_exist_ok=True)
    weight = os.path.join(tmp, "fake.pth")
    with open(weight, "wb") as handle:
        handle.write(b"pth")

    async with websockets.connect(endpoint, max_size=None) as ws:
        await send(ws, {"m": "ls", "id": 21, "d": {"path": "src/img_00"}})
        listing = await read_frame(ws)
        checks.eq("ls browses the launch root", sorted(listing["d"]["entries"]), [f"img_{index:03d}.png" for index in range(10)])

        await send(
            ws,
            {
                "m": "start",
                "id": 22,
                "d": {
                    "pipeline": pipeline(
                        [
                            {"type": "folder_reader", "options": {"path": "src", "mode": "rgb", "recursive": False}},
                            {"type": "level", "options": LEVEL_OPTIONS},
                            {"type": "folder_writer", "options": {"path": "done", "format": "png"}},
                        ],
                        [{"type": "download", "options": {"name": "fake", "url": Path(weight).as_uri()}}],
                    )
                },
            },
        )
        frames = await read_until_done(ws)
        checks.eq("relative node paths run against the launch root", frames[-1]["d"]["ok"], True)
        checks.eq("…writing under it", len(sorted(os.listdir(os.path.join(base, "done")))), 12)
        checks.eq("a relative launch models folder receives the download", os.path.exists(os.path.join(base, "weights", "fake.pth")), True)

        # two phases, two bars: the download fills the bar, then the image loop
        # starts its own scale instead of inheriting the download's sliver
        phases = [frame["d"]["phase"] for frame in frames if frame["m"] == "progress"]
        checks.eq("preprocessors run in their own phase", sorted(set(phases)), ["preprocess", "process"])
        checks.true("…which comes first", phases.index("preprocess") < phases.index("process"))
        download_percents = [frame["d"]["percent"] for frame in frames if frame["m"] == "progress" and frame["d"]["phase"] == "preprocess"]
        image_percents = [frame["d"]["percent"] for frame in frames if frame["m"] == "progress" and frame["d"]["phase"] == "process"]
        checks.eq("the preprocess phase ends full", download_percents[-1], 100)
        checks.eq("…and the process phase starts from zero", image_percents[0], 0)
        checks.true("…climbing to the end", image_percents[-1] == 100 and image_percents == sorted(image_percents))

        # no frame ever carried this: the connection starts from the launch base
        await send(ws, {"m": "ls", "id": 23, "d": {"path": "src/img_00"}})
        listing = await read_frame(ws)
        checks.eq("a later ls keeps browsing there", sorted(listing["d"]["entries"]), [f"img_{index:03d}.png" for index in range(10)])


async def panel(checks: Checks, tmp: str, origin: str) -> None:
    config = pipeline([
        {"type": "folder_reader", "options": {"path": os.path.join(tmp, "in"), "mode": "rgb"}},
        {"type": "level", "options": LEVEL_OPTIONS},
        {"type": "folder_writer", "options": {"path": "panel_out", "format": "png"}},
    ])
    async with websockets.connect(origin + "/run") as editor, websockets.connect(origin + "/panel") as ui:
        async def ask(method: str, **fields: Any) -> dict:
            await ui.send(json.dumps({"m": method, **fields}))
            return json.loads(await asyncio.wait_for(ui.recv(), 10))

        name = "draft.json"
        checks.true("panel starts without a draft", name not in (await ask("list")).get("d", {}))
        content = json.dumps({"id": "draft", "name": "draft", "pipeline": config})
        await send(editor, {"m": "config_write", "id": 1, "d": {"name": name, "content": content}})
        await read_frame(editor)
        folder = Path(tmp) / "base/presets"
        checks.true("editor file excludes the pipeline", "pipeline" not in json.loads((folder / name).read_text()))
        runnable = folder / "pipelines" / name
        checks.eq("the second file is a standalone run config", json.loads(runnable.read_text()), config)
        version = (await ask("list"))["d"][name]["version"]
        checks.eq("panel rejects a stale selection", (await ask("start", file=name, version="old"))["m"], "error")
        original = runnable.read_bytes()
        runnable.write_text("{}")
        checks.eq("a mismatched pair cannot run", (await ask("start", file=name, version=version))["m"], "error")
        runnable.write_bytes(original)
        broken = json.dumps({"id": "user-1", "name": "Broken", "pipeline": {"nodes": "none"}})
        await send(editor, {"m": "config_write", "id": 3, "d": {"name": "user-1.json", "content": broken}})
        await read_frame(editor)
        chosen = (await ask("list"))["d"]["user-1.json"]
        refusal = await ask("start", file="user-1.json", version=chosen["version"])
        checks.eq("a config the runner refuses is explained", (refusal["m"], refusal["d"]["failure"]["code"]), ("error", "invalid_config"))
        await ask("list")
        accepted = await ask("start", file=name, version=version)
        checks.eq("panel starts the saved pipeline", accepted["m"], "accepted")
        progress = False
        while True:
            frame = json.loads(await asyncio.wait_for(ui.recv(), 30))
            progress |= frame["m"] == "progress"
            if frame["m"] == "done":
                checks.true("panel receives progress and completion", progress and frame["d"]["ok"])
                break
        checks.eq("panel uses the saved output path", len(list((Path(tmp) / "base/panel_out").glob("*.png"))), 12)
        make_images(os.path.join(tmp, "in"), ABANDON_IMAGES)
        second = await ask("start", file=name, version=version)
        checks.eq("panel can start again", second["m"], "accepted")
        await ui.send(json.dumps({"m": "stop", "run_id": second["d"]["run_id"]}))
        while True:
            frame = json.loads(await asyncio.wait_for(ui.recv(), 30))
            if frame["m"] == "done":
                checks.true("panel cancels only the active job", frame["d"]["cancelled"])
                break
        checks.eq("panel remains connected after stop", (await ask("status"))["d"]["status"], "cancelled")
        await send(editor, {"m": "config_delete", "id": 2, "d": {"name": name}})
        await read_frame(editor)
        checks.true("deleting also removes the pipeline", not runnable.exists())
        checks.true("panel sees deletion", name not in (await ask("list")).get("d", {}))


def main() -> int:
    checks = Checks("e2e ws")
    print("e2e ws:", flush=True)
    tmp = tempfile.mkdtemp(prefix="reline_ws_e2e_")
    port = free_port()
    # the log goes to a file, not a pipe: `resume` needs to read what the
    # server said *after* a checkpoint, and a pipe cannot be peeked at.
    log_path = os.path.join(tmp, "server.log")
    log_file = open(log_path, "w", encoding="utf-8")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "info",
        ],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([SRC, REPO_ROOT]),
            # a deployment configures its bases once, at launch; the client is
            # expected to send nothing but the pipeline
            "RELINE_ROOT": os.path.join(tmp, "base"),
            "RELINE_MODELS_DIR": "weights",
            # the test needs no model list: no network, no cache in $HOME
            "RELINE_MODELS_DB_URL": "",
            "RELINE_CACHE_DIR": os.path.join(tmp, "cache"),
            "RELINE_PRESETS_DIR": "presets",
            # the same machine for everybody: a GPU would change `no_gpu`
            "CUDA_VISIBLE_DEVICES": "",
        },
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        make_images(os.path.join(tmp, "in"), 12)
        if not wait_for_port(port, deadline=time.monotonic() + 60):
            raise AssertionError(f"server did not start on port {port}:\n{read_log(log_path)}")
        checks.ok("the server answers on the endpoint")
        asyncio.run(scenario(checks, tmp, f"ws://127.0.0.1:{port}/run"))
        asyncio.run(no_gpu(checks, tmp, f"ws://127.0.0.1:{port}/run"))
        asyncio.run(repeat(checks, tmp, f"ws://127.0.0.1:{port}/run"))
        log = read_log(log_path)
        checks.true("a failed run is in the log with its code and place", "[cuda_unavailable]" in log and "nodes[1] upscale" in log)
        checks.true("…next to what the machine runs", "runs on version " in log)
        asyncio.run(panel(checks, tmp, f"ws://127.0.0.1:{port}"))
        # Deployment probes, the ones a 502 hunt needs: `/health` proves the
        # origin is alive, and a plain GET on `/run` is 404 because the route
        # only speaks the WebSocket upgrade.
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10) as http:
            health = http.get("/health")
            checks.eq("health answers 200", health.status_code, 200)
            checks.eq("…with the version", health.json()["ok"], True)
            checks.eq("…and the launch root it reads from", health.json()["root"], os.path.join(tmp, "base"))
            checks.eq("…and what it runs on", {"python", "torch", "reline", "device"} <= health.json()["env"].keys(), True)
            checks.eq("…including a relative models folder", health.json()["models"], os.path.join(tmp, "base", "weights"))
            checks.eq("…and the presets folder under the same root", health.json()["presets"], os.path.join(tmp, "base", "presets"))
            # the page reads /health from another origin: without CORS it could not
            # tell this server's answer from a network failure
            cors = http.get("/health", headers={"Origin": "https://ui.example"})
            checks.eq("health is readable from a page on another origin", cors.headers.get("access-control-allow-origin"), "*")
            checks.eq("a plain GET on /run is not a route", http.get("/run").status_code, 404)

        # Everything the deliberate failures above wrote is behind us: only what
        # the vanished client produces is read here.
        marker = len(read_log(log_path))
        asyncio.run(resume(checks, tmp, f"ws://127.0.0.1:{port}/run", log_path))
        time.sleep(0.5)
        tail = read_log(log_path)[marker:]
        checks.true("a vanished client is logged as detached", "client detached" in tail)
        checks.eq("…never as a failed run", " failed after " in tail, False)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        log_file.close()
        shutil.rmtree(tmp, ignore_errors=True)
    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
