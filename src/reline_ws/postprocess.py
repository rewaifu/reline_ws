"""PSD postprocess: pair processed images with their sources, save layered PSDs.

Runs after the main chain, in the same `process` phase but on its own bar: for every
image the chain wrote, the written file is re-read as the background (it
defines the canvas, so the processed result is never scaled or clipped) and
the matching source file goes on top as the overlay, fitted per the node's
`fit` method. The two-layer PSD lands in the `psd/` subfolder of the writer
output, that of `ch1/01.png` as `psd/ch1/01.psd`.

Pairing is by file stem (name without extension) inside one chapter:

1. images whose stem exists on both sides pair up first; `001.jpg.png`, one of two
   pages `001`, takes `001.jpg` if it is there, or else any other `001`;
2. leftovers pair in OS-like (natural) order — `img2` before `img10`, two pages of one
   name together — until either side runs out.

A PSD that could not be composed, or a page without a source, does not fail the run — the
flat images are already written — but the user is told (`done.warnings`). What
would fail every next file the same way (no space, no permission) does fail it.
"""

import asyncio
import logging
import os
import re
from collections import Counter
from collections.abc import Collection, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

from .errors import MAX_FILES, Code, RunError, explain, in_worker
from .progress import ProgressTracker, Stage

logger = logging.getLogger("uvicorn.error")


def _pepeline() -> Any:
    """pepeline with PSD compose (1.3+): imported late so the pairing logic
    stays importable (and testable) on older installs."""
    import pepeline

    try:
        compose = pepeline.compose_psd  # pyright: ignore[reportAttributeAccessIssue]
        overlay_fit = pepeline.OverlayFit  # pyright: ignore[reportAttributeAccessIssue]
    except AttributeError:
        from pepeline import pepeline as native  # pyright: ignore[reportAttributeAccessIssue]

        compose = native.compose_psd
        overlay_fit = native.OverlayFit
    return compose, overlay_fit, pepeline.ImgColor, pepeline.ImgFormat, pepeline.read


#: image extensions the matcher walks
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
#: what counts as a page, the folder reader opens all of these
READABLE_EXTENSIONS = (*IMAGE_EXTENSIONS, ".gif", ".jfif", ".jpe", ".psb", ".psd")
#: how the name of a file begins until all of it is written
UNFINISHED = ".reline.part-"


def natural_key(name: str) -> list[int | str]:
    """OS-like sort key: `img2` before `img10` (numeric runs compare as numbers)."""
    return [int(part) if part.isdecimal() else part.lower() for part in re.split(r"(\d+)", name)]


def is_readable(path: str) -> bool:
    return path.lower().endswith(READABLE_EXTENSIONS)


@contextmanager
def whole_file(path: str) -> Iterator[str]:
    """Gives another name to write to, and the file gets its own when all of it is there: half a
    page, left by a runner that was killed, must not pass for a whole one."""
    folder, name = os.path.split(path)
    # only the end of the name, a long one would not fit
    part = os.path.join(folder, UNFINISHED + name[-60:])
    try:
        yield part
        os.replace(part, path)
    except BaseException as exc:
        with suppress(OSError):
            os.remove(part)
        if isinstance(exc, OSError) and exc.filename == part:
            del exc.filename
        raise


def page_names(paths: list[str]) -> dict[str, str]:
    """`001.jpg` and `001.png` cannot both become `001.png`: such pages keep the extension."""
    stems = {path: os.path.splitext(path)[0] for path in paths}
    wanted = Counter(stem for path, stem in stems.items() if is_readable(path))
    names = {path: path if wanted[stem] - is_readable(path) else stem for path, stem in stems.items()}
    # `001.jpg.png` of an earlier run may lie next to them
    while len(taken := Counter(names.values())) < len(names):
        names = {path: path if taken[name] > 1 else name for path, name in names.items()}
    return names


def _collect_stems(folder: str, state: "PostState", pages: Collection[str]) -> dict[str, str]:
    """File stem -> absolute path for every image directly inside `folder`. Of two pages
    `001`, called `001.jpg` and `001.png` in `pages`, each finds the file it was made from.

    Only files `pepeline.read` can actually decode: a broken file is skipped
    here, not mid-run — `compose_psd` would otherwise raise on it (or worse,
    the read panics out of the worker thread).
    """
    _, _, ImgColor, ImgFormat, read = _pepeline()
    found: dict[str, str] = {}
    own: dict[str, str] = {}
    try:
        names = [name for name in os.listdir(folder) if not name.startswith(UNFINISHED)]
        entries = sorted(names, key=natural_key)
    except OSError as exc:
        logger.warning("postprocess: cannot list %s: %s", folder, exc)
        return found
    for entry, name in page_names(entries).items():
        if state.stopped:
            break
        stem, ext = os.path.splitext(entry)
        twin = name == entry and entry in pages and is_readable(entry)
        if not twin and (ext.lower() not in IMAGE_EXTENSIONS or stem in found):
            continue
        path = os.path.join(folder, entry)
        try:
            read(path, ImgColor.RGB, ImgFormat.U8)
        except Exception as exc:
            logger.warning("postprocess: %s unreadable, skipped: %s", entry, exc)
            continue
        if ext.lower() in IMAGE_EXTENSIONS:
            found.setdefault(stem, path)
        if twin:
            own[entry] = path
    return found | own


def pair_stems(processed: dict[str, str], sources: dict[str, str]) -> list[tuple[str, str, str]]:
    """(stem, processed path, source path): matched stems first, then leftovers
    pair in natural order until either side runs out. A stem missing on either
    side is skipped quietly — pairing never fails, it just yields fewer pairs."""
    # two pages of one name take one source, or all the next ones would shift
    twins = {
        name: stem
        for name in processed
        if is_readable(name) and (stem := os.path.splitext(name)[0]) not in processed
    }
    sources = {stem: sources[name] for name, stem in twins.items() if name in sources} | sources
    groups: dict[str, list[str]] = {}
    for name in processed:
        groups.setdefault(name if name in sources else twins.get(name, name), []).append(name)
    matched = sorted(set(groups) & set(sources), key=natural_key)
    left_groups = sorted(set(groups) - set(sources), key=natural_key)
    left_sources = sorted(set(sources) - set(groups) - set(twins.values()), key=natural_key)
    couples = [*zip(matched, matched), *zip(left_groups, left_sources)]
    return [(name, processed[name], sources[source]) for group, source in couples for name in groups[group]]


FIT_NAMES = ("original", "fit", "cover", "stretch")


@dataclass
class PostState:
    """Progress of the PSD pass: written by the worker thread, read by the loop."""

    done: int = 0
    total: int = 0
    #: pages of the run, those without a source included
    pages: int = 0
    #: stems whose PSD could not be composed
    skipped: list[str] = field(default_factory=list)
    stopped: bool = False


#: not about one file: the next PSD would fail the same way
_HOPELESS = (Code.DISK_FULL, Code.NO_PERMISSION, Code.STORAGE_LOST, Code.OUT_OF_MEMORY)


def _run_postprocess(
    state: PostState,
    processed_dir: str,
    pages: list[str],
    composed: set[str],
    source_dir: str,
    fit_name: str,
    delete_originals: bool = False,
) -> None:
    compose_psd, overlay_fit, ImgColor, ImgFormat, read = _pepeline()
    chapters: dict[str, dict[str, str]] = {}
    for page in sorted(pages, key=natural_key):
        chapter, name = os.path.split(page)
        path = os.path.join(processed_dir, page)
        if os.path.splitext(page)[0] in composed or os.path.isfile(path):
            chapters.setdefault(chapter, {})[os.path.splitext(name)[0]] = path
    pairs: list[tuple[str, str, str]] = []
    for chapter, stems in chapters.items():
        if all(os.path.join(chapter, stem) in composed for stem in stems):
            continue
        sources = _collect_stems(os.path.join(source_dir, chapter), state, stems)
        # the finished pages are paired too: without them the others would get wrong sources
        for stem, processed_path, original_path in pair_stems(stems, sources):
            if (page := os.path.join(chapter, stem)) not in composed:
                pairs.append((page, processed_path, original_path))
    if not pairs and not composed:
        return
    paired = {stem for stem, _, _ in pairs} | composed
    written = [os.path.join(chapter, stem) for chapter, stems in chapters.items() for stem in stems]
    state.skipped = [stem for stem in written if stem not in paired]
    state.pages = len(written)
    state.total = len(pairs)
    psd_dir = os.path.join(processed_dir, "psd")
    # the binding's OverlayFit members are Capitalized (Fit, Cover, ...),
    # the wire sends lowercase ("fit", "cover", ...) — index by name so an
    # unknown value falls back to Original instead of raising mid-run
    fit_by_name = {name.lower(): member for name, member in vars(overlay_fit).items() if not name.startswith("_")}
    fit = fit_by_name.get(str(fit_name).lower(), overlay_fit.Original)
    for stem, processed_path, original_path in pairs:
        if state.stopped:
            return
        psd_path = os.path.join(psd_dir, f"{stem}.psd")
        os.makedirs(os.path.dirname(psd_path), exist_ok=True)
        try:
            background = read(processed_path, ImgColor.RGB, ImgFormat.U8)
            foreground = read(original_path, ImgColor.RGB, ImgFormat.U8)
            # background (the processed file) defines the canvas: the
            # processed result is never scaled or clipped, the source on
            # top is fitted into it per the node's fit method. The fit box
            # is the canvas itself — without it the binding passes 0x0 and
            # any non-Original fit would crush the overlay to 1x1.
            bh, bw = background.shape[0], background.shape[1]
            with whole_file(psd_path) as part:
                compose_psd(background, foreground, part, fit=fit, fit_width=bw, fit_height=bh)
        except BaseException as exc:  # a Rust panic is not an `Exception`
            error = explain(exc, path=psd_path)
            if error.code in _HOPELESS:
                raise error from exc
            logger.warning("postprocess: %s skipped: %s", stem, error)
            state.skipped.append(stem)
            state.done += 1
            continue
        # the PSD now holds the layer: the flat file it was composed from can
        # go when the node asked for it (the processed flat, never the source)
        if delete_originals:
            try:
                os.remove(processed_path)
            except OSError as exc:
                logger.warning("postprocess: cannot remove %s: %s", processed_path, exc)
            with suppress(OSError):
                os.removedirs(os.path.dirname(processed_path))
        state.done += 1


async def run_postprocess(
    tracker: ProgressTracker,
    cancel_event: asyncio.Event,
    label: str,
    processed_dir: str,
    pages: list[str],
    composed: set[str],
    source_dir: str,
    fit_name: str,
    delete_originals: bool,
    at: dict[str, Any],
) -> bool:
    """Compose PSDs for one writer's output. Returns False when cancelled.

    `at` is the place of the config entry, for whatever goes wrong here."""
    state = PostState()
    # every source is opened before the first PSD: a stage of its own, or that time counts as PSDs
    stage, done = Stage.READ, 0
    await tracker.open_bar(stage, label=label, node="psd_compose")
    task = asyncio.create_task(
        in_worker(
            _run_postprocess,
            state,
            processed_dir,
            pages,
            composed,
            source_dir,
            fit_name,
            delete_originals,
            **at,
        )
    )
    while not task.done():
        if stage is Stage.READ and state.total:
            stage = Stage.PROCESS
            await tracker.open_bar(stage, label=label, node="psd_compose", total=state.total)
        if state.done > done:
            done = state.done
            await tracker.update(done=done, force=True)
        else:
            await tracker.tick()
        state.stopped = cancel_event.is_set()
        await asyncio.sleep(0.2)
    await task
    if state.stopped:
        return False
    await tracker.update(done=state.done, total=state.total, stage=Stage.PROCESS)
    await tracker.finish()
    problem = _psd_problem(state, processed_dir, source_dir)
    if problem is not None:
        problem.at = at
        await tracker.warn(problem)
    return True


def _psd_problem(state: PostState, processed_dir: str, source_dir: str) -> RunError | None:
    """What the pass has to confess to, when the PSDs are not all there."""
    if state.skipped:
        return RunError(
            Code.PSD_SKIPPED,
            f"{len(state.skipped)} of {state.pages} PSD files could not be composed",
            path=processed_dir,
            count=len(state.skipped),
            total=state.pages,
            names=state.skipped[:MAX_FILES],
        )
    if state.pages == 0:
        return RunError(
            Code.PSD_NONE,
            f"no PSD was composed: nothing in {source_dir} pairs with {processed_dir}",
            path=processed_dir,
            source=source_dir,
        )
    return None
