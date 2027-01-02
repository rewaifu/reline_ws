"""Config handling and the per-image chain of the pipeline runner."""

from __future__ import annotations

import asyncio
import atexit
import os
import shutil
import sys
import tempfile
import time
from typing import Any, cast

from _harness import Checks, finish

from reline_ws.pipeline import PipelineWs, PlanStep, check_order, label_of, resolve_path, split_config
from reline_ws.pipeline import _run_chain
from reline.static import Node


class FakeNode:
    """Stands in for a real node: sleeps, then hands the image on."""

    def __init__(self, cost: float) -> None:
        self.cost = cost
        self.calls = 0

    def single_process(self, image: Any) -> Any:
        self.calls += 1
        time.sleep(self.cost)
        return image


def fake_steps(costs: list[float]) -> tuple[list[PlanStep], list[FakeNode]]:
    nodes = [FakeNode(cost) for cost in costs]
    steps = [
        PlanStep(type=f"fake_{index}", label=f"Fake {index}", node=cast(Node, node))
        for index, node in enumerate(nodes)
    ]
    return steps, nodes


def main() -> int:
    checks = Checks("pipeline")
    print("pipeline:", flush=True)

    # -- config --------------------------------------------------------
    nodes, preprocess = split_config({"nodes": [{"type": "level"}], "preprocess": [{"type": "unarchive"}]})
    checks.eq("map config splits", (len(nodes), len(preprocess)), (1, 1))
    legacy_nodes, legacy_preprocess = split_config([{"type": "level"}])
    checks.eq("legacy flat config still runs", (len(legacy_nodes), legacy_preprocess), (1, []))
    checks.fails("a non-map config is rejected", "invalid_config", split_config, "nope")
    checks.fails("node lists must be lists", "invalid_config", split_config, {"nodes": "x"})

    checks.eq("paths join onto root", resolve_path("in", "/data"), "/data/in")
    checks.eq("absolute paths survive", resolve_path("/data/in", "/data"), "/data/in")
    checks.eq("…even with a trailing slash on root", resolve_path("/data", "/data/"), "/data")
    checks.eq("no root -> untouched", resolve_path("in", None), "in")

    prepared, preprocess_left, postprocess_left = PipelineWs.prepare_config(
        {
            "nodes": [
                {"type": "folder_reader", "options": {"path": "in"}},
                {"type": "level", "options": {"low_input": 0}, "meta": {"disabled": True}},
                {"type": "folder_writer", "options": {"path": "out"}},
            ],
            "preprocess": [{"type": "download", "options": {"name": "x"}, "meta": {"disabled": True}}],
            "postprocess": [
                {
                    "type": "psd_postprocess",
                    "options": {"path": "out", "source_path": "in", "fit": "original", "delete_originals": False},
                }
            ],
        },
        "/data",
    )
    checks.eq("disabled nodes are dropped", [item["type"] for item in prepared], ["folder_reader", "folder_writer"])
    checks.eq("…and their preprocessors too", preprocess_left, [])
    checks.eq("reader path resolved against root", prepared[0]["options"]["path"], "/data/in")
    checks.eq(
        "postprocess section passes through with resolved paths",
        [(item["type"], item["options"]["path"], item["options"]["source_path"]) for item in postprocess_left],
        [("psd_postprocess", "/data/out", "/data/in")],
    )

    # -- upscale `model`: a file or a download request -------------------
    def model_of(value: str, extra: dict[str, Any] | None = None) -> str:
        prepared, _, _ = PipelineWs.prepare_config(
            {"nodes": [{"type": "upscale", "options": {"model": value, **(extra or {})}}]},
            "/data",
        )
        return prepared[0]["options"]["model"]

    checks.eq("a bare model name waits for its download", model_of("4x_fake"), "4x_fake")
    checks.eq("a mounted path is left alone", model_of("/mnt/models/4x_a.pth"), "/mnt/models/4x_a.pth")
    checks.eq("a relative model path lands under root", model_of("weights/4x_a.pth"), "/data/weights/4x_a.pth")
    for name in ("4x_a.pth", "4x_a.pt", "4x_a.ckpt", "4x_a.safetensors"):
        checks.eq(f"…also without a slash: {name}", model_of(name), f"/data/{name}")
    checks.eq("a model url is not a path", model_of("https://cdn.example/4x_a.pth"), "https://cdn.example/4x_a.pth")
    checks.eq("nothing is invented without root", PipelineWs.prepare_config({"nodes": [{"type": "upscale", "options": {"model": "weights/4x_a.pth"}}]}, None)[0][0]["options"]["model"], "weights/4x_a.pth")

    checks.eq("wire type becomes a label", label_of("folder_reader"), "Folder Reader")
    checks.eq("single word types stay", label_of("upscale"), "Upscale")

    # -- a chain that cannot write is refused, not silently green --------
    work = tempfile.mkdtemp(prefix="reline_ws_steps_")
    atexit.register(shutil.rmtree, work, ignore_errors=True)
    source = os.path.join(work, "in")
    target = os.path.join(work, "out")
    os.makedirs(source, exist_ok=True)
    os.makedirs(target, exist_ok=True)
    reader = {"type": "folder_reader", "options": {"path": source}}
    writer = {"type": "folder_writer", "options": {"path": target}}

    error = checks.fails("a chain without a writer is refused", "no_writer", check_order, [reader])
    checks.eq("…pointing at the reader whose images go nowhere", error.at, {"section": "nodes", "index": 0, "node": "folder_reader"})
    for order in ([writer], [{"type": "level"}]):
        checks.fails("a chain without a reader is refused", "no_reader", check_order, order)
    for name, code, order, index in (
        ("a second reader in a row", "extra_reader", [reader, reader, writer], 1),
        ("a second writer in a row", "extra_writer", [reader, {"type": "file_writer"}, writer], 2),
        ("a writer above the reader", "extra_writer", [writer, reader, writer], 0),
        ("a writer below a switched-off node", "extra_writer", [reader, writer, {**writer, "index": 3}], 3),
    ):
        error = checks.fails(f"{name} is refused", code, check_order, order)
        checks.eq("…by its place", error.at["index"], index)
    backgrounds = {
        "type": "psd_postprocess",
        "options": {
            "path": target,
            "source_path": os.path.join(work, "nope"),
            "fit": "original",
            "delete_originals": False,
        },
    }
    error = checks.fails("a missing backgrounds folder is refused", "path_not_found", PipelineWs.build, [reader, writer], [backgrounds])
    checks.eq("…by name", error.params["path"], os.path.join(work, "nope"))
    checks.eq("…and place", error.at, {"section": "postprocess", "index": 0, "node": "psd_postprocess"})
    checks.eq("a reader with a writer passes", len(PipelineWs.build([reader, writer]).steps), 2)
    checks.eq("nothing to chain is not an error here", len(PipelineWs.build([]).steps), 0)

    # -- the order of the pages -----------------------------------------
    names = "1.png 2.png 10.png ch1/2.png ch1/10.png ch1.5/1.png ch2/1.png ch10/1.png".split()
    for name in names:
        os.makedirs(os.path.dirname(os.path.join(source, name)), exist_ok=True)
        open(os.path.join(source, name), "wb").close()
    everything = {"type": "folder_reader", "options": {"path": source, "recursive": True}}
    node = cast(Any, PipelineWs.build([everything, writer]).steps[0].node)
    found = [os.path.relpath(path, source) for path in node.single_process(None).image_paths]
    checks.eq("the pages go chapter by chapter, the way a person counts them", found, names)

    # -- per-image chain ------------------------------------------------
    steps, nodes = fake_steps([0.01, 0.06, 0.01])
    timings = [0.0] * len(steps)
    cancel = asyncio.Event()
    hot = _run_chain(steps, object(), timings, cancel)
    checks.eq("every node saw the image", [node.calls for node in nodes], [1, 1, 1])
    assert hot is not None
    checks.eq("the slowest node is reported", hot.label, "Fake 1")
    checks.true("timings are measured", all(timing > 0 for timing in timings))

    cancel.set()
    hot = _run_chain(steps, object(), timings, cancel)
    checks.eq("a cancelled chain stops before the first node", sum(node.calls for node in nodes), 3)
    checks.eq("…and reports nothing", hot, None)

    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
