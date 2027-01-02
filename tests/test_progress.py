"""Progress arithmetic: bar windows, speed, ETA, throttling."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from _harness import Checks, finish

from reline_ws.progress import (
    MIN_INTERVAL_S,
    ProgressTracker,
    Stage,
    Window,
    Phase,
    pipeline_windows,
    preprocess_windows,
    preprocess_weights,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Recorder:
    """Collects the frames a tracker would put on the wire."""

    def __init__(self) -> None:
        self.frames: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, method: str, payload: dict[str, Any]) -> None:
        self.frames.append((method, payload))

    @property
    def progress(self) -> list[dict[str, Any]]:
        return [payload for method, payload in self.frames if method == "progress"]

    @property
    def last(self) -> dict[str, Any]:
        return self.progress[-1]


async def scenario(checks: Checks) -> None:
    clock = FakeClock()
    recorder = Recorder()
    tracker = ProgressTracker(recorder, request_id=1, clock=clock)

    read_window, image_window = pipeline_windows()
    await tracker.open_stage(Stage.READ, read_window, label="Folder Reader", node="folder_reader")
    checks.eq("open_stage announces the step", recorder.last["stage"], "read")
    checks.eq("…with the label", recorder.last["label"], "Folder Reader")
    checks.eq("…from the window start", recorder.last["percent"], 0)

    clock.advance(1.0)
    await tracker.update(done=50, total=50)
    checks.eq("read window is a sliver of the bar", recorder.last["percent"], 5)

    await tracker.open_stage(Stage.PROCESS, image_window, label="Sharp", node="sharp", total=100)
    checks.eq("process window opens after read", recorder.last["percent"], 5)
    checks.eq("frames name their phase", recorder.last["phase"], "process")
    checks.eq("counters are reported", (recorder.last["done"], recorder.last["total"]), (0, 100))

    clock.advance(1.0)
    await tracker.update(done=25, total=100)
    first = recorder.last
    checks.eq("quarter of the images move a quarter of the window", first["percent"], 28)
    checks.eq("rate is units per second", first["rate"], 25.0)
    checks.true("eta is reported", first["eta"] > 0)
    checks.eq("elapsed comes from the clock", first["elapsed"], 2.0)

    # throttle: a burst inside MIN_INTERVAL_S must not add frames
    sent_after_first = len(recorder.progress)
    for done in range(26, 40):
        await tracker.update(done=done, total=100)
    checks.eq("bursts are throttled", len(recorder.progress), sent_after_first)

    clock.advance(MIN_INTERVAL_S)
    await tracker.update(done=40, total=100)
    checks.eq("next frame after the interval", len(recorder.progress), sent_after_first + 1)

    # monotone: a stale or shrinking counter never walks the bar backwards
    before = tracker.percent
    clock.advance(1.0)
    await tracker.update(done=5, total=100)
    checks.eq("percent never decreases", tracker.percent, before)

    # the hot node may switch the stage inside the same window (writer step)
    clock.advance(1.0)
    await tracker.update(done=100, total=100, stage=Stage.WRITE, label="Folder Writer", node="folder_writer")
    checks.eq("stage follows the hot node", recorder.last["stage"], "write")
    checks.eq("…and the window is complete", recorder.last["percent"], 100)

    await tracker.finish()
    checks.eq("finish fills the bar", recorder.last["percent"], 100)

    # a new phase restarts the bar: the preprocessors are through, the images
    # get their own scale instead of the sliver a download would leave them
    clock.advance(3.0)
    await tracker.begin_phase(Phase.PREPROCESS)
    checks.eq("a phase starts at zero", recorder.last["percent"], 0)
    checks.eq("…and says which one it is", recorder.last["phase"], "preprocess")
    checks.eq("…with no stage to name yet", "done" in recorder.last, False)
    checks.eq("…and its own clock", recorder.last["elapsed"], 0.0)

    await tracker.open_stage(Stage.DOWNLOAD, Window(0.0, 100.0), label="4x_a")
    clock.advance(1.0)
    await tracker.update(bytes_done=512, bytes_total=1024, force=True)
    checks.eq("the preprocess phase fills the bar end to end", recorder.last["percent"], 50)

    await tracker.begin_phase(Phase.PROCESS)
    checks.eq("the process phase resets the bar", recorder.last["percent"], 0)
    checks.eq("…under its own name", recorder.last["phase"], "process")
    checks.eq("…and drops the download counters", ("done" in recorder.last, "bytes_done" in recorder.last), (False, False))

    await tracker.open_stage(Stage.PROCESS, image_window, label="Sharp", node="sharp", total=10)
    clock.advance(100.0)
    await tracker.update(done=10)
    await tracker.open_bar(Stage.READ, label="Folder Writer PSD", node="psd_compose")
    clock.advance(20.0)
    await tracker.update()
    checks.eq("a bar of its own starts at zero, the run goes on", (recorder.last["percent"], recorder.last["phase"], recorder.last["elapsed"]), (0, "process", 120.0))
    checks.eq("…with no time left before the first PSD", "eta" in recorder.last, False)
    await tracker.open_bar(Stage.PROCESS, label="Folder Writer PSD", node="psd_compose", total=4)
    clock.advance(0.4)
    await tracker.update(done=1)
    checks.eq("…and the time before them is not counted as theirs", (recorder.last["percent"], recorder.last.get("eta")), (25, None))
    clock.advance(1.6)
    await tracker.update(done=2)
    checks.eq("…nor later", (recorder.last["percent"], recorder.last["eta"]), (50, 2.0))
    clock.advance(10.0)
    await tracker.tick()
    checks.eq("until the next one only the elapsed time goes on", recorder.last, recorder.progress[-2] | {"elapsed": 132.0})

    # download: bytes, not items
    clock2 = FakeClock()
    recorder2 = Recorder()
    downloader = ProgressTracker(recorder2, request_id=2, clock=clock2)
    await downloader.open_stage(Stage.DOWNLOAD, Window(0.0, 60.0), label="4x_a")
    clock2.advance(2.0)
    await downloader.update(bytes_done=4096, bytes_total=8192, force=True)
    frame = recorder2.last
    checks.eq("download reports bytes", (frame["bytes_done"], frame["bytes_total"]), (4096, 8192))
    checks.eq("download percent comes from the bytes", frame["percent"], 30)
    checks.eq("download speed is bytes per second", frame["rate"], 2048.0)
    checks.eq("no item counters while downloading", "done" in frame, False)
    checks.eq("download has an eta", frame["eta"], 4.7)
    await downloader.open_stage(Stage.READ, Window(0.0, 0.0))
    checks.eq("a stage without a share of the bar does not inherit it", (recorder2.last["percent"], "eta" in recorder2.last), (30, False))

    clock3 = FakeClock()
    recorder3 = Recorder()
    pages = ProgressTracker(recorder3, request_id=3, clock=clock3)
    clock3.advance(8.0)
    await pages.open_stage(Stage.PROCESS, image_window, label="Sharp", node="sharp", total=3)
    await pages.update(done=0)
    for pause, done in ((0.05, 1), (0.17, 2)):
        clock3.advance(pause)
        await pages.update(done=done)
    frames = recorder3.progress
    told = [frame["done"] for frame in frames]
    checks.eq("the first page is told at once, the second in its turn", told, [0, 1, 2])
    told = [("rate" in frame, "eta" in frame) for frame in frames]
    checks.eq("…and one page makes no speed", told, [(False, True), (False, False), (True, True)])

    await pages.open_stage(Stage.PROCESS, image_window, label="Sharp", node="sharp", total=1000)
    for done in range(1, 1001):
        clock3.advance(0.01)
        await pages.update(done=done)
    last = recorder3.last
    checks.eq("the last page is told at once too", (last["done"], last["percent"]), (1000, 100))
    frames = [frame for frame in recorder3.progress if frame["total"] == 1000]
    checks.true("…and the pages between them wait", len(frames) <= 53)

    await pages.open_bar(Stage.READ, label="Folder Writer PSD", node="psd_compose")
    await pages.tick()
    checks.eq("the next bar lets the full one be seen", recorder3.last, last)
    clock3.advance(0.25)
    await pages.tick()
    shown = (recorder3.last["percent"], recorder3.last["label"])
    checks.eq("…and comes a moment later", shown, (0, "Folder Writer PSD"))


def run_tracker_checks(checks: Checks) -> None:
    asyncio.run(scenario(checks))


def main() -> int:
    checks = Checks("progress")
    print("progress:", flush=True)

    checks.eq("download outweighs unpack", preprocess_weights([{"type": "download"}, {"type": "unarchive"}]), [1.0, 0.25])
    windows = preprocess_windows([{"type": "download"}, {"type": "unarchive"}])
    checks.eq("the preprocess phase owns the whole bar", (windows[0].start, windows[-1].end), (0.0, 100.0))
    checks.eq("download window", (round(windows[0].start, 3), round(windows[0].end, 3)), (0.0, 80.0))
    checks.eq("unarchive window", (round(windows[1].start, 3), round(windows[1].end, 3)), (80.0, 100.0))

    lone = preprocess_windows([{"type": "unarchive"}])
    checks.eq("a lone unpack takes the bar alone", (lone[0].start, lone[0].end), (0.0, 100.0))
    checks.eq("no preprocessors -> no windows", preprocess_windows([]), [])

    read, images = pipeline_windows()
    checks.eq("the process phase starts at zero", read.start, 0.0)
    checks.eq("images own the rest of the bar", (round(images.start, 3), images.end), (5.0, 100.0))
    checks.eq("window maps counters to percent", Window(10.0, 30.0).percent(1, 4), 15.0)
    checks.eq("unknown total keeps the window start", Window(10.0, 30.0).percent(3, 0), 10.0)

    run_tracker_checks(checks)
    return finish(checks)


if __name__ == "__main__":
    sys.exit(main())
