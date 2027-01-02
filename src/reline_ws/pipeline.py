"""Pipeline runner: config in, images through the nodes, progress out.

Layout of a run (see WS_API.md): the config is split into `preprocess` and
`nodes`; preprocessors run first (they may rewrite node options, e.g. install a
model and repoint the upscale node at the file), then the pipeline streams
images through the node chain between a reader and the next writer. `cleandir`
alone waits for `check_input` and `PipelineWs.build`: a run that they refuse must
not cost the previous result.

Performance notes (why it looks like this):

* a whole image group runs in **one** worker-thread hop, not one per node — a
  6-node pipeline over 1000 images saves 5000 thread handoffs, and the image
  never bounces between threads;
* the worker measures each node, the loop reports the *hot* node, so the UI can
  name what actually costs time without a round trip per node;
* the reader's iterator is lazy, so `len()` gives the total without decoding
  a single file (and without holding the images in memory).

Every node call is wrapped in `errors.located`: a failure leaves this module as a
`RunError` that names the node and the image it happened on.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import suppress
from dataclasses import dataclass
from functools import cache, cached_property
from typing import Any, cast

from pepeline import ImgColor, save
from reline.nodes import (
    INTERNAL_REGISTRY,
    FileReaderNode,
    FileWriterNode,
    FolderReaderNode,
    FolderReaderOptions,
    FolderWriterNode,
    FolderWriterOptions,
)
from reline.nodes.folder_reader.node import ImageIterator
from reline.pipeline import Pipeline
from reline.static import ImageFile, Node
from resselt.registry import ArchitectureNotFound

from .environment import cuda_available
from .errors import MAX_FILES, MAX_NAMES, Code, RunError, in_worker, located, raised_in, reason_of
from .patches import TILE_OVERLAP, unreadable_files
from .progress import ProgressTracker, Stage, Window
from .postprocess import (
    IMAGE_EXTENSIONS,
    READABLE_EXTENSIONS,
    UNFINISHED,
    is_readable,
    natural_key,
    page_names,
    run_postprocess,
    whole_file,
)

logger = logging.getLogger("uvicorn.error")

READER_NODES = (FileReaderNode, FolderReaderNode)
WRITER_NODES = (FileWriterNode, FolderWriterNode)
READER_TYPES = ("file_reader", "folder_reader")
WRITER_TYPES = ("file_writer", "folder_writer")

#: the folder archives are being unpacked into
STAGING = ".reline.part"

#: pictures by name, readable here or not (`pepeline` knows no HEIC, AVIF, TGA…)
PICTURE_EXTENSIONS = frozenset(
    (*READABLE_EXTENSIONS, ".avif", ".heic", ".heif", ".jp2", ".jxl", ".tga")
    + (".apng", ".dib", ".exr", ".hdr", ".jif", ".pbm", ".pgm", ".pjp", ".pjpeg", ".pnm", ".ppm")
)

#: what Windows keeps in a folder; other systems start such names with a dot
SYSTEM_FILES = ("desktop.ini", "thumbs.db")


def label_of(node_type: str) -> str:
    """`folder_reader` -> `Folder Reader` (same wording as the UI registry)."""
    return " ".join(part.capitalize() for part in node_type.split("_") if part)


@dataclass(frozen=True)
class PlanStep:
    """One configured node: what it is, what to call it, and the node itself."""

    type: str
    label: str
    node: Node
    #: position in the config's `nodes` as the client sent it
    index: int = 0

    @property
    def at(self) -> dict[str, Any]:
        """This step, as `RunError.at` spells a place."""
        return {"section": "nodes", "index": self.index, "node": self.type}

    @property
    def path(self) -> str | None:
        """The folder or file a reader or a writer works with."""
        path = getattr(getattr(self.node, "options", None), "path", None)
        return path if isinstance(path, str) and path else None

    @property
    def is_reader(self) -> bool:
        return isinstance(self.node, READER_NODES)

    @property
    def is_writer(self) -> bool:
        return isinstance(self.node, WRITER_NODES)


def resolve_path(path: str, root: str | None) -> str:
    """Absolute paths are kept as-is; anything else is joined onto root."""
    if not root:
        return path
    if path == root or path.startswith(root.rstrip(os.sep) + os.sep):
        return path
    return os.path.join(root, path)


def holds(folder: str, path: str) -> bool:
    """Is `path` the folder itself or something inside it?

    Compared by inode on the way up, so a symlink or another letter case does not
    hide the match; by name where there is nothing on disk yet — `unarchive` may
    create that folder a moment before `cleandir` empties it. Both miss a link that
    leads inside from elsewhere, so the real paths are compared as well."""
    folder = os.path.abspath(folder)
    current = os.path.abspath(path)
    while True:
        try:
            if current == folder or os.path.samefile(current, folder):
                return True
        except OSError:
            pass
        parent = os.path.dirname(current)
        if parent == current:
            real = os.path.realpath(folder), os.path.realpath(path)
            return real != (folder, os.path.abspath(path)) and holds(*real)
        current = parent


def same_path(one: str, other: str) -> bool:
    try:
        return os.path.abspath(one) == os.path.abspath(other) or os.path.samefile(one, other)
    except OSError:
        return False


def is_result(folder: str, outputs: Collection[str]) -> bool:
    """Is it one of `outputs` or a numbered one next to it: `output_2` for `output`?"""
    parent, name = os.path.split(os.path.abspath(folder))
    for output in outputs:
        beside, base = os.path.split(os.path.abspath(output))
        if same_path(folder, output):
            return True
        if re.fullmatch(rf"{re.escape(base)}(_[1-9]\d*)?", name) and same_path(parent, beside):
            return True
    return False


def is_picture(path: str) -> bool:
    """By the name alone. `._001.png` is what macOS keeps next to `001.png` on a disk of
    another system."""
    name = os.path.basename(path)
    if name.startswith(("._", UNFINISHED)):
        return False
    return os.path.splitext(name)[1].lower() in PICTURE_EXTENSIONS


def is_visible(path: str) -> bool:
    """Of a path relative to the folder: nothing on the way to the file is hidden either."""
    *folders, name = path.split(os.sep)
    hidden = name.startswith(".") or any(folder.startswith(SYSTEM_FOLDERS) for folder in folders)
    return not hidden and name.lower() not in SYSTEM_FILES


def visible_files(folder: str, onerror: Callable[[OSError], None] | None = None) -> Iterator[str]:
    for path, folders, names in os.walk(folder, onerror=onerror):
        for name in names:
            if is_visible(name):
                yield os.path.join(path, name)
        folders[:] = [name for name in folders if not name.startswith(".")]


def has_files(folder: str) -> bool:
    """Empty folders do not count, a run that failed before its first page leaves them;
    nor does what the system hides there. A folder that cannot be listed ends the run,
    its files would be written over."""

    def fail(error: OSError) -> None:
        if not isinstance(error, (FileNotFoundError, NotADirectoryError)):
            raise error

    return next(visible_files(folder, fail), None) is not None


def free_folder(folder: str, named: Collection[str]) -> str:
    """The first of `output_1`, `output_2`… that has no files and is not among `named`, the
    folders of the config."""
    number = 1
    while (
        os.path.isfile(beside := f"{folder}_{number}")
        or has_files(beside)
        or any(holds(beside, path) for path in named)
    ):
        number += 1
    return beside


def follow(path: str, placed: dict[str, str]) -> str:
    """Where `path` is when the folders of `placed` are somewhere else: the closest one
    around it decides."""
    for folder in sorted(placed, key=len, reverse=True):
        if holds(folder, path):
            if placed[folder] == folder:
                return path
            inner = os.path.relpath(os.path.realpath(path), os.path.realpath(folder))
            return os.path.normpath(os.path.join(placed[folder], inner))
    return path


#: a reader and the writer its images go to
Chain = tuple[dict, dict]


def makes(chains: list[Chain], path: str, unpacked: Collection[str] = ()) -> bool:
    """Will one of `chains` put anything into `path`? The output repeats the subfolders that
    were read: `stage/ch` comes from `raws/ch`, which may be in an archive yet when `raws`
    is about to be `unpacked`."""
    for number, (reader, writer) in enumerate(chains):
        source, output = reader["options"], writer["options"]["path"]
        if holds(path, output):
            return True
        if source.get("recursive") and holds(output, path):
            inner = os.path.relpath(os.path.realpath(path), os.path.realpath(output))
            origin = os.path.join(source["path"], inner)
            packed = any(holds(folder, origin) for folder in unpacked)
            if packed or os.path.isdir(origin) or makes(chains[:number], origin, unpacked):
                return True
    return False


def chains_of(nodes: list[dict]) -> list[Chain]:
    chains: list[Chain] = []
    reader: dict | None = None
    for item in nodes:
        options = item.get("options")
        if not isinstance(options, dict) or not isinstance(options.get("path"), str):
            continue
        if item.get("type") in READER_TYPES:
            reader = item
        elif item.get("type") in WRITER_TYPES and reader is not None:
            chains.append((reader, item))
            reader = None
    return chains


def place_outputs(
    nodes: list[dict], postprocess: list[dict], cleaned: list[str], root: str | None
) -> list[RunError]:
    """Keep the results of earlier runs: an output folder that has files and is not about to
    be emptied stays as it is, and the result goes to `output_1`, unless the writer is to add
    the missing pages (`skip_ready`). The root itself does not move: next to it is outside of
    the storage. Returns what to tell the user about it."""
    chains = chains_of(nodes)
    for reader, writer in chains:
        # a second pass over its own folder: every page is there before it begins
        if same_path(reader["options"]["path"], writer["options"]["path"]):
            writer["options"].pop("skip_ready", None)
    writers = {
        os.path.abspath(writer["options"]["path"]): writer
        for _, writer in chains
        if writer["type"] == "folder_writer"
    }
    named = [node["options"]["path"] for chain in chains for node in chain]
    named += sources_of([], postprocess)
    placed: dict[str, str] = {}
    problems: list[RunError] = []
    # an outer folder first: what is inside goes along with it
    for folder in sorted(writers, key=len):
        emptied = any(holds(target, folder) for target in cleaned)
        continued = writers[folder]["options"].get("skip_ready")
        in_place = emptied or continued or (root is not None and holds(folder, root))
        placed[folder] = folder if in_place else follow(folder, placed)
        if in_place or placed[folder] != folder or not has_files(folder):
            continue
        placed[folder] = free_folder(folder, named)
        problem = RunError(
            Code.OUTPUT_EXISTS,
            f"{folder} has files already, the result goes to {placed[folder]}",
            path=folder,
            result=placed[folder],
        )
        problem.at = place_of("nodes", writers[folder], 0)
        logger.info("%s", problem)
        problems.append(problem)
    redirect(chains, postprocess, placed)
    return problems


def redirect(chains: list[Chain], postprocess: list[dict], placed: dict[str, str]) -> None:
    """Send the writers to the folders they were given, and whoever reads the result too.
    What no chain above writes is the user's own and is read where it is.

    The readers learn where the config writes, to walk past it: with `raws/output` inside
    `raws` every run would read the previous one as well. What a chain above has just
    brought there from another folder is to be read, that is how a second pass gets its
    images.
    """

    def source_of(path: str, above: list[Chain]) -> str:
        moved = follow(path, placed)
        return moved if makes(above, moved) else path

    for number, (reader, writer) in enumerate(chains):
        source = source_of(reader["options"]["path"], chains[:number])
        reader["options"] = {**reader["options"], "path": source}
        reader["results"] = {*placed, *placed.values()}
        reader["brought"] = [
            output["options"]["path"]
            for origin, output in chains[:number]
            if not holds(source, origin["options"]["path"])
        ]
        target = follow(writer["options"]["path"], placed)
        writer["options"] = {**writer["options"], "path": target}

    for item in postprocess:
        options = item.get("options")
        if not isinstance(options, dict) or not isinstance(options.get("path"), str):
            continue
        output = follow(options["path"], placed)
        item["options"] = {**options, "path": output}
        for reader, _ in chains:
            reader["results"].add(os.path.join(output, "psd"))
        # the PSDs are made right after the chains that write there, before those below
        done = chains
        while done and done[-1][1]["options"]["path"] != output:
            done = done[:-1]
        read = [origin["options"]["path"] for origin, to in done if to["options"]["path"] == output]
        source = options.get("source_path")
        if isinstance(source, str) and not any(same_path(source, path) for path in read):
            item["options"]["source_path"] = source_of(source, done)


def sources_of(nodes: list[dict], postprocess: list[dict]) -> list[str]:
    """What has to be on the disk before the run: images, own models, backgrounds.

    A folder that an earlier writer of the same config fills is not one of them:
    the second pass of a two-pass pipeline reads it, and emptying it first is
    exactly what `cleandir` is for."""
    written: list[str] = []
    sources: list[str] = []
    for item in nodes:
        options = item.get("options")
        if not isinstance(options, dict):
            continue
        kind, path, model = item.get("type"), options.get("path"), options.get("model")
        if isinstance(path, str):
            if kind in WRITER_TYPES:
                written.append(path)
            elif kind in READER_TYPES and not any(holds(folder, path) for folder in written):
                sources.append(path)
        if kind == "upscale" and isinstance(model, str) and looks_like_model_path(model):
            sources.append(model)
    for item in postprocess:
        options = item.get("options")
        source = options.get("source_path") if isinstance(options, dict) else None
        if not isinstance(options, dict) or not isinstance(source, str):
            continue
        others = [folder for folder in written if folder != options.get("path")]
        if not any(holds(folder, source) for folder in others):
            sources.append(source)
    return sources


def check_order(nodes: list[dict]) -> None:
    """Refuse a reader or a writer without a pair, before anything is done for the run.

    Such a run would report success although the reader's images are saved nowhere or the
    writer gets none, and `cleandir` would empty the writer's folder all the same. A run
    without nodes (preprocess only) is left alone.
    """
    kinds = {str(item.get("type")) for item in nodes}
    # one that `build` does not know may read or write as well
    if not kinds or any(kind not in INTERNAL_REGISTRY for kind in kinds):
        return
    if kinds.isdisjoint(READER_TYPES):
        raise RunError(Code.NO_READER, "pipeline has no reader: nothing would be read")
    #: the reader whose images have nowhere to go yet
    unsaved: dict[str, Any] | None = None
    for position, item in enumerate(nodes):
        at = place_of("nodes", item, position)
        with located(**at):
            if item["type"] in WRITER_TYPES:
                if unsaved is None:
                    raise RunError(Code.EXTRA_WRITER, "no images would reach this writer")
                unsaved = None
            elif item["type"] in READER_TYPES:
                if unsaved is not None:
                    raise RunError(Code.EXTRA_READER, "two readers in a row, no writer between")
                unsaved = at
    if unsaved is not None:
        with located(**unsaved):
            raise RunError(Code.NO_WRITER, "pipeline has no writer: nothing would be written")


def check_readers(nodes: list[dict], unpacked: list[str]) -> list[PlanStep]:
    """Refuse a reader whose folder is not there, unless an earlier writer makes it: that
    is how the second pass of a two-pass pipeline gets its images. Before `unarchive` has
    run, what is inside the folders it fills (`unpacked`) is left for the second call.
    Returns the readers and the writers.
    """
    positions = [
        position
        for position, item in enumerate(nodes)
        if item.get("type") in (*READER_TYPES, *WRITER_TYPES)
    ]
    steps = [build_step(nodes[position], position) for position in positions]
    for position, step in zip(positions, steps):
        if step.is_writer or step.path is None:
            continue
        if any(holds(folder, step.path) and not holds(step.path, folder) for folder in unpacked):
            continue
        to_come = makes(chains_of(nodes[:position]), step.path, unpacked)
        with located(path=step.path, **step.at):
            check_source(step.path, folder=isinstance(step.node, FolderReaderNode), to_come=to_come)
    return steps


def check_input(nodes: list[dict], cleaned: list[str], cancel_event: asyncio.Event) -> None:
    """Refuse a run that has nothing to read, before anything is deleted or created for it.

    The folders have to be there, and one image has to open. Names prove nothing, a
    folder of half-downloaded pages looks fine; what lies in the `cleaned` folders does
    not count, `cleandir` is about to delete it. That may take a while, so a stop ends
    the search.
    """
    steps = check_readers(nodes, [])

    @cache
    def doomed(path: str) -> bool:
        return any(holds(folder, path) for folder in cleaned)

    empty: list[RunError] = []
    for step in steps:
        if not isinstance(step.node, READER_NODES):
            continue
        with located(fallback=Code.IMAGES_UNREADABLE, path=step.path, **step.at):
            if step.path is None:
                raise TypeError("path must be a string")
            to_come = doomed(step.path) or not os.path.exists(step.path)
            images = [] if to_come else step.node.single_process(None)
            if isinstance(images, Pages):
                files = [path for path in images.files if not doomed(os.path.dirname(path))]
                files.sort(key=lambda path: not path.lower().endswith(IMAGE_EXTENSIONS))
                images = Pages(files, images.dir_path, images.mode)
            feed = iter(images)
            for _ in range(len(images)):
                if cancel_event.is_set() or next(feed, None) is not None:
                    return
        empty.append(nothing_read(step, images))
    if empty and not cancel_event.is_set():
        raise empty[0]


def check_source(path: str, *, folder: bool, to_come: bool) -> None:
    """Open what is about to be read. Upstream logs a folder it cannot list and
    goes on with zero images, so the run would finish green over nothing.

    One that is `to_come` may be missing: the run makes it, but only when every check is
    through.
    """
    try:
        if folder:
            os.scandir(path).close()
        else:
            open(path, "rb").close()
    except FileNotFoundError:
        if not to_come:
            raise


def check_postprocess(postprocess: list[dict], nodes: list[dict]) -> None:
    """Fail fast on a PSD background folder that is not there — same rule as
    the reader folder: finishing green over zero PSDs reads as a dead tool."""
    for position, item in enumerate(postprocess):
        options = item.get("options")
        source = options.get("source_path") if isinstance(options, dict) else None
        if isinstance(options, dict) and isinstance(source, str) and source:
            # a source around its own output would come along with it, but empty
            chains = [
                (reader, writer)
                for reader, writer in chains_of(nodes)
                if (output := writer["options"]["path"]) != options.get("path")
                or holds(output, source)
            ]
            with located(path=source, **place_of("postprocess", item, position)):
                check_source(source, folder=True, to_come=makes(chains, source))


def check_device(nodes: list[dict]) -> None:
    """Refuse an upscale this machine is not allowed to do, before the
    preprocessors download a model for it. `reline` finds out only while building
    the node, and says so with a bare `BaseException`."""
    for position, item in enumerate(nodes):
        options = item.get("options")
        if item.get("type") != "upscale" or not isinstance(options, dict):
            continue
        if not options.get("allow_cpu_upscale") and not cuda_available():
            error = RunError(
                Code.CUDA_UNAVAILABLE,
                "CUDA is not available, and the upscale node is not allowed to run on "
                "the CPU (allow_cpu_upscale)",
            )
            error.at = place_of("nodes", item, position)
            raise error


def check_folders(nodes: list[dict]) -> None:
    """Refuse to write into the folder of the images. A second pass may write back into the
    folder that it reads: the first one has filled it."""
    sources: list[str] = []
    results: list[str] = []
    for reader, writer in chains_of(nodes):
        source, path = reader["options"]["path"], writer["options"]["path"]
        if not any(same_path(source, result) for result in results):
            sources.append(source)
        if writer["type"] == "folder_writer" and any(same_path(path, one) for one in sources):
            error = RunError(
                Code.SAME_FOLDER, f"reading and writing use the same folder: {path}", path=path
            )
            error.at = place_of("nodes", writer, 0)
            raise error
        results.append(path)


def check_mounted(path: str, root: str | None) -> None:
    """Refuse a path under a root that is not there: most likely its disk is not mounted, and
    the files would go to the disk of the machine."""
    if root is None or os.path.isdir(root) or not holds(root, path):
        return
    try:
        os.stat(root)
    except FileNotFoundError:
        message = f"the root folder is not there: {root}"
        raise RunError(Code.DRIVE_NOT_MOUNTED, message, path=root) from None


def check_root(nodes: list[dict], root: str | None) -> None:
    for position, item in enumerate(nodes):
        options = item.get("options")
        path = options.get("path") if isinstance(options, dict) else None
        if isinstance(path, str):
            with located(**place_of("nodes", item, position)):
                check_mounted(path, root)


def check_model(options: dict) -> None:
    """Refuse an upscale without a model file. Handed to torch, a bare name comes
    back as `Unsupported model file extension .`, which explains nothing."""
    model = options.get("model")
    if not isinstance(model, str) or not model.strip():
        raise RunError(Code.MODEL_NOT_SET, "the upscale node has no model")
    if not os.path.isfile(model):
        raise RunError(Code.MODEL_NOT_FOUND, f"model file does not exist: {model}", model=model)


def check_tile(options: dict[str, Any]) -> None:
    """Refuse a tile `resr` cannot cut an image into: it would say so with a bare
    `AssertionError`, and only at the first image."""
    size = options.get("exact_tiler_size")
    if options.get("tiler") == "exact" and isinstance(size, int) and size <= TILE_OVERLAP:
        reason = f"exact_tiler_size must be above {TILE_OVERLAP}, not {size}"
        raise RunError(Code.BAD_OPTIONS, reason, reason=reason)


#: how the system names its own folders on a disk: they may be closed to everybody
SYSTEM_FOLDERS = (".", "lost+found", "System Volume Information", "$RECYCLE.BIN")


class Pages(ImageIterator):
    """The images of a folder, each under a name of its own."""

    def __init__(self, files: list[str], dir_path: str, mode: ImgColor) -> None:
        super().__init__([path for path in files if is_picture(path)], dir_path, mode)
        self.files = files

    @cached_property
    def others(self) -> list[str]:
        """The other files a person sees in the folder."""
        others = [os.path.relpath(path, self.dir_path) for path in self.files if not is_picture(path)]
        return sorted(filter(is_visible, others), key=natural_key)

    @cached_property
    def names(self) -> dict[str, str]:
        return page_names(self.image_paths)

    def __next__(self) -> ImageFile | None:
        page = super().__next__()
        if page is not None:
            page.basename = os.path.basename(self.names[self.image_paths[self.current - 1]])
        return page


class FolderReader(FolderReaderNode):
    """Walks past the folders its own config writes to, see `place_outputs`."""

    def __init__(
        self,
        options: FolderReaderOptions,
        results: Collection[str] = (),
        brought: Collection[str] = (),
    ) -> None:
        super().__init__(options)
        self.results = results
        self.brought = brought

    def _scandir(self, dir_path: str) -> list[str]:
        if dir_path.endswith(STAGING):
            return []
        if dir_path != self.dir_path and is_result(dir_path, self.results):
            if not any(same_path(dir_path, path) for path in self.brought):
                return []
        if not os.path.basename(dir_path).startswith(SYSTEM_FOLDERS):
            # upstream only logs a folder it cannot list, and its pages would be missing
            with located():
                os.listdir(dir_path)
        return super()._scandir(dir_path)

    def single_process(self, _: object) -> Pages:
        files = self._scandir(self.dir_path)
        files.sort(key=lambda path: [natural_key(name) for name in path.split(os.sep)])
        return Pages(files, self.dir_path, self.mode)


class FolderWriter(FolderWriterNode):
    """Upstream makes the folder right in the constructor, so a refused run left it
    behind: `MyDrive/raws/output` where the disk has yet to be mounted, or
    `raws` itself, which then passed for a folder without images. Here the folder is up
    to `make_folders`. Nor is it made again in the middle of a run: it went away with its
    disk, and the other half of the book would land elsewhere."""

    def __init__(self, options: FolderWriterOptions, skip_ready: bool) -> None:
        super(FolderWriterNode, self).__init__(options)
        self.skip_ready = skip_ready
        self.written: list[str] = []
        #: names of the pages whose PSDs are there already
        self.composed: set[str] = set()

    def single_process(self, file: ImageFile) -> None:
        os.stat(self.options.path)
        page = os.path.join(cast(str, file.dir), f"{file.basename}.{self.options.format}")
        path = os.path.join(os.path.abspath(self.options.path), page)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with whole_file(path) as part:
            save(file.data, part)
        self.written.append(page)


def leave_out_ready(pages: Pages, writer: FolderWriter, with_psd: bool) -> int:
    """Skip the pages whose results are in the folder already: they count as written. In a run
    that makes PSDs a PSD is enough, the image may have been deleted after it.
    Returns how many."""
    names = {path: os.path.relpath(name, pages.dir_path) for path, name in pages.names.items()}
    results = {f"{name}.{writer.options.format}": name for name in names.values()}
    if with_psd:
        results |= {os.path.join("psd", f"{name}.psd"): name for name in names.values()}
    there: set[str] = set()
    for chapter in {os.path.dirname(result) for result in results}:
        folder = os.path.join(os.path.abspath(writer.options.path), chapter)
        # listed: a network disk takes long to look for thousands of pages one by one
        with suppress(FileNotFoundError), os.scandir(folder) as files:
            for file in files:
                result = os.path.join(chapter, file.name)
                # a file that was deleted meanwhile does not hide the others
                with suppress(FileNotFoundError):
                    if result in results and file.stat().st_size:
                        there.add(result)
    ready = {results[result] for result in there}
    writer.composed |= {results[result] for result in there if result.endswith(".psd")}
    writer.written += [f"{name}.{writer.options.format}" for name in ready]
    pages.image_paths = [path for path in pages.image_paths if names[path] not in ready]
    pages.end = len(pages.image_paths)
    return len(ready)


def make_folders(steps: list[PlanStep]) -> None:
    """Make the folders of the writers: all of them, or none when one cannot be made."""
    missing: list[str] = []
    #: chains that write into one folder share what is known about its pages
    known: dict[str | None, tuple[list[str], set[str]]] = {}
    try:
        for step in steps:
            if isinstance(step.node, FolderWriter):
                step.node.written, step.node.composed = known.setdefault(step.path, ([], set()))
                with located(fallback=Code.BAD_OPTIONS, path=step.path, **step.at):
                    folder = os.path.abspath(step.node.options.path)
                    while not os.path.lexists(folder) and folder != os.path.dirname(folder):
                        missing.append(folder)
                        folder = os.path.dirname(folder)
                    os.makedirs(step.node.options.path, exist_ok=True)
    except RunError:
        for folder in sorted(missing, key=len, reverse=True):
            with suppress(OSError):
                os.rmdir(folder)
        raise


def build_node(item: dict) -> Node:
    """`Pipeline.from_json` for one item, with the model problems put in words: a
    broken file comes out of torch as `invalid load key, '<'`, an unknown
    architecture with no text at all."""
    try:
        if item["type"] == "folder_reader":
            options = FolderReaderOptions(**item["options"])
            return FolderReader(options, item.get("results", ()), item.get("brought", ()))
        if item["type"] == "folder_writer":
            options = {**item["options"]}
            skip_ready = options.pop("skip_ready", False)
            return FolderWriter(FolderWriterOptions(**options), skip_ready)
        return Pipeline.from_json([item]).nodes[0]  # pyright: ignore[reportArgumentType]
    except Exception as exc:
        # a file that cannot be opened and a lack of memory name themselves
        if isinstance(exc, (OSError, MemoryError)) or not raised_in(exc, "resselt"):
            raise
        model = item["options"]["model"]
        reason = reason_of(exc)
        # nothing wrong with the file, this runner cannot use it: an architecture it
        # does not know, or a `.pt` under a torch that no longer has `jit.load`
        if isinstance(exc, (ArchitectureNotFound, AttributeError)):
            raise RunError(
                Code.MODEL_UNSUPPORTED,
                f"model is not supported by this runner: {model} ({reason})",
                path=model,
                reason=reason,
            ) from exc
        raise RunError(
            Code.MODEL_INVALID,
            f"model file cannot be read: {model} ({reason})",
            path=model,
            reason=reason,
        ) from exc


def build_step(item: dict, position: int) -> PlanStep:
    """One node, built on its own: from the whole list an error could not say
    which node it is about."""
    at = place_of("nodes", item, position)
    node_type = at["node"]
    with located(fallback=Code.BAD_OPTIONS, **at):
        if node_type not in INTERNAL_REGISTRY:
            raise RunError(Code.UNKNOWN_NODE, f"unknown node type: {node_type}", type=node_type)
        if node_type == "upscale":
            check_model(item["options"])
            check_tile(item["options"])
        node = build_node(item)
    return PlanStep(type=node_type, label=label_of(node_type), node=node, index=at["index"])


def place_of(section: str, item: dict, position: int) -> dict[str, Any]:
    """Where a config item stands, as `RunError.at` spells a place."""
    return {
        "section": section,
        "index": item.get("index", position),
        "node": str(item.get("type")),
    }


#: what an installed model file looks like
MODEL_SUFFIXES = (".pth", ".pt", ".ckpt", ".safetensors")


def looks_like_model_path(value: str) -> bool:
    """Does an upscale node's `model` name a file, or a download request?

    The wire format has no `is_own_model` flag: a bare name (`4x_fake`) asks
    for the `download` preprocessor to install it, while a mount path from an
    old config or a path typed by hand is a file the runner has to resolve
    itself (the UI says exactly that when it serializes an own model).
    """
    if not value or "://" in value:
        return False
    return (
        value.startswith(os.sep)
        or os.sep in value
        or os.path.splitext(value)[1].lower() in MODEL_SUFFIXES
    )


def split_config(data: Any) -> tuple[list[dict], list[dict]]:
    """Config arrives as `{nodes, preprocess}` or as a legacy flat list."""
    if isinstance(data, list):
        return data, []
    if not isinstance(data, dict):
        raise _invalid_config("pipeline must be a map or a list")
    nodes = data.get("nodes") or []
    preprocess = data.get("preprocess") or []
    if not isinstance(nodes, list) or not isinstance(preprocess, list):
        raise _invalid_config("nodes and preprocess must be lists")
    return nodes, preprocess


def _invalid_config(reason: str) -> RunError:
    return RunError(Code.INVALID_CONFIG, f"invalid pipeline config: {reason}", reason=reason)


def _is_disabled(item: Any) -> bool:
    """The UI marks a node it switched off with `meta.disabled`; a run must not
    execute it (this is what the enable switch in the node list means)."""
    if not isinstance(item, dict):
        return True
    meta = item.get("meta")
    return isinstance(meta, dict) and meta.get("disabled") is True


def _enabled(items: list) -> list[dict]:
    """The items to run. Each remembers its `index` in the config as it was sent:
    an error about "node 3" has to mean the third node the user sees."""
    return [
        {**item, "index": index} for index, item in enumerate(items) if not _is_disabled(item)
    ]


#: preprocessors that are nothing without a folder to work on
PATH_PREPROCESSORS = ("unarchive", "cleandir")


def check_paths(section: str, items: list[dict]) -> None:
    """Refuse an empty path before it is joined onto `root`, where it would
    quietly become the root itself: `cleandir` then empties the whole data
    folder and `unarchive` unpacks every archive in it."""
    for position, item in enumerate(items):
        options = item.get("options")
        if not isinstance(options, dict):
            options = {}
        required = section == "preprocess" and item.get("type") in PATH_PREPROCESSORS
        for key in ("path", "source_path"):
            if key not in options and not (required and key == "path"):
                continue
            value = options.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                error = RunError(
                    Code.PATH_NOT_SET, f"{item.get('type')}: `{key}` is empty", option=key
                )
                error.at = place_of(section, item, position)
                raise error


def psd_entry(writer: PlanStep, postprocess: list[dict]) -> tuple[int, dict] | None:
    """The entry of the `postprocess` section for one writer's output, with its position.

    The writer claims its entry by output path (`path` == its own folder):
    uids are reminted on every import, paths are the stable identity. No
    entry, or no `source_path` on it — nothing to do.
    """
    for position, item in enumerate(postprocess):
        options = item.get("options")
        if item.get("type") != "psd_postprocess" or not isinstance(options, dict):
            continue
        source = options.get("source_path")
        if options.get("path") == writer.path and isinstance(source, str) and source:
            return position, item
    return None


async def run_postprocess_for(
    tracker: ProgressTracker,
    cancel_event: asyncio.Event,
    writer: PlanStep,
    postprocess: list[dict],
) -> bool:
    """PSD pass for one writer's output."""
    entry = psd_entry(writer, postprocess)
    if entry is None or not isinstance(writer.node, FolderWriter):
        return True
    position, item = entry
    options = item["options"]
    return await run_postprocess(
        tracker,
        cancel_event,
        f"{writer.label} PSD",
        options["path"],
        writer.node.written,
        writer.node.composed,
        options["source_path"],
        str(options.get("fit") or "original"),
        bool(options.get("delete_originals") or False),
        place_of("postprocess", item, position),
    )


class PipelineWs:
    """A built pipeline plus the step plan the runner reports progress from."""

    def __init__(self, steps: list[PlanStep], postprocess: list[dict] | None = None) -> None:
        self.steps = steps
        self.postprocess = postprocess or []

    @classmethod
    def prepare_config(
        cls, data: Any, root: str | None
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """Split the config and resolve node paths against root. The pipeline
        itself is built later, AFTER the preprocessors ran — they rewrite
        options (upscale model paths) in place."""
        nodes, preprocess = split_config(data)
        postprocess = (
            data.get("postprocess") or [] if isinstance(data, dict) else []
        )
        if not isinstance(postprocess, list):
            raise _invalid_config("postprocess must be a list")
        nodes = _enabled(nodes)
        preprocess = _enabled(preprocess)
        postprocess = _enabled(postprocess)
        check_paths("nodes", nodes)
        check_paths("preprocess", preprocess)
        check_paths("postprocess", postprocess)
        for item in nodes:
            options = item.get("options")
            if not isinstance(options, dict):
                continue
            if isinstance(options.get("path"), str):
                options["path"] = resolve_path(options["path"], root)
            # an upscale pointed at a file (mount path from an old config, or a
            # path typed by hand) is resolved here; a bare model name is left
            # alone so the download preprocessor can install it
            model = options.get("model")
            if isinstance(model, str) and looks_like_model_path(model):
                options["model"] = resolve_path(model, root)
        for item in postprocess:
            options = item.get("options")
            if not isinstance(options, dict):
                continue
            # the PSD pass reads backgrounds from here and writes next to the
            # output folder — same rule as the reader path, one root for both
            for key in ("path", "source_path"):
                if isinstance(options.get(key), str):
                    options[key] = resolve_path(options[key], root)
        return nodes, preprocess, postprocess

    @classmethod
    def build(cls, nodes: list[dict], postprocess: list[dict] | None = None) -> PipelineWs:
        """Construct after the preprocessors ran (they may rewrite options)."""
        steps = [build_step(item, position) for position, item in enumerate(nodes)]
        check_postprocess(postprocess or [], nodes)
        # last: a run that is refused creates nothing
        make_folders(steps)
        return cls(steps, postprocess or [])

    async def run(
        self,
        tracker: ProgressTracker,
        cancel_event: asyncio.Event,
        read_window: Window,
        image_window: Window,
    ) -> bool:
        """Stream every reader group, emitting `progress`. Returns False when
        the run was cancelled."""
        index = 0
        total_steps = len(self.steps)
        #: why a reader gave its chain nothing, one per such reader
        empty: list[RunError] = []
        while index < total_steps:
            if cancel_event.is_set():
                return False
            step = self.steps[index]

            if not isinstance(step.node, READER_NODES):
                index += 1
                continue

            await tracker.open_stage(Stage.READ, read_window, label=step.label, node=step.type)
            # a folder reader only lists here; a file reader already decodes
            data = await in_worker(
                step.node.single_process,
                None,
                fallback=Code.IMAGES_UNREADABLE,
                path=step.path,
                **step.at,
            )
            total = len(data)

            end = total_steps
            for position in range(index + 1, total_steps):
                if self.steps[position].is_writer:
                    end = position + 1
                    break
            chain = self.steps[index + 1 : end]

            if isinstance(data, Pages):
                for problem in (files_skipped(step, data), pages_same_name(step, data)):
                    if problem is not None:
                        await tracker.warn(problem)
                last = self.steps[end - 1]
                if isinstance(last.node, FolderWriter) and last.node.skip_ready:
                    with_psd = psd_entry(last, self.postprocess) is not None
                    ready = await in_worker(
                        leave_out_ready, data, last.node, with_psd, path=last.path, **last.at
                    )
                    if ready:
                        await tracker.warn(pages_ready(last, ready, total))

            if chain:
                finished = await self._run_chain_group(
                    tracker, cancel_event, image_window, step, chain, data, len(data)
                )
                if not finished:
                    return False

            lost = unreadable_files(data)
            if len(lost) >= total:
                empty.append(nothing_read(step, data))
                index = end
                continue
            if lost:
                await tracker.warn(images_skipped(step, lost, total))

            if self.steps[end - 1].is_writer:
                finished = await run_postprocess_for(
                    tracker, cancel_event, self.steps[end - 1], self.postprocess
                )
                if not finished:
                    return False

            index = end

        # every reader empty: the run "succeeded" over nothing, which reads as
        # a broken tool — say so instead of writing a green done. A stop that
        # landed meanwhile stays a stop.
        readers = sum(1 for step in self.steps if step.is_reader)
        if not cancel_event.is_set() and empty and len(empty) == readers:
            raise empty[0]
        for problem in empty:
            await tracker.warn(problem)
        return True

    async def _run_chain_group(
        self,
        tracker: ProgressTracker,
        cancel_event: asyncio.Event,
        window: Window,
        reader: PlanStep,
        chain: list[PlanStep],
        data: Any,
        total: int,
    ) -> bool:
        """Feed one reader's images through one node chain."""
        timings = [0.0] * len(chain)
        first = chain[0]
        await tracker.open_stage(
            Stage.PROCESS, window, label=first.label, node=first.type, total=total
        )
        images = iter(data)
        for position in range(1, total + 1):
            if cancel_event.is_set():
                return False
            hot = await in_worker(
                _next_image,
                images,
                chain,
                timings,
                cancel_event,
                path=reader.path,
                done=position - 1,
                total=total,
                **reader.at,
            )
            if hot is not None:
                await tracker.update(
                    done=position,
                    total=total,
                    label=hot.label,
                    node=hot.type,
                    stage=Stage.WRITE if hot.is_writer else Stage.PROCESS,
                )
            else:
                await tracker.update(done=position, total=total)
        # the last page may have been dropped halfway
        return not cancel_event.is_set()


def nothing_read(step: PlanStep, data: object) -> RunError:
    """Why a reader fed the chain no image at all."""
    path = step.path or step.label
    lost = unreadable_files(data)
    if lost:
        error = RunError(
            Code.IMAGES_UNREADABLE,
            f"none of the {len(lost)} images could be read in: {path}",
            path=path,
            count=len(lost),
            names=lost[:MAX_NAMES],
        )
    else:
        files = len(data.others) if isinstance(data, Pages) else 0
        error = RunError(Code.NO_IMAGES, f"no images found in: {path}", path=path, files=files)
    error.at = step.at
    return error


def files_skipped(step: PlanStep, data: Pages) -> RunError | None:
    """The files of a folder that are not images: they are not even opened."""
    if not data.others:
        return None
    error = RunError(
        Code.FILES_SKIPPED,
        f"{len(data.others)} files in {step.path} are not images and will be skipped",
        path=step.path,
        count=len(data.others),
        names=data.others[:MAX_FILES],
    )
    error.at = step.at
    return error


def pages_same_name(step: PlanStep, data: Pages) -> RunError | None:
    """The pages that are saved with a double extension."""
    kept = [path for path, name in data.names.items() if name == path and is_readable(path)]
    names = sorted((os.path.relpath(path, data.dir_path) for path in kept), key=natural_key)
    if not names:
        return None
    error = RunError(
        Code.PAGES_SAME_NAME,
        f"{len(names)} pages share their names in {step.path}, the results keep the extension",
        path=step.path,
        count=len(names),
        names=names[:MAX_FILES],
    )
    error.at = step.at
    return error


def pages_ready(step: PlanStep, ready: int, total: int) -> RunError:
    """Nothing is wrong, the user learns how much is left to do."""
    notice = RunError(
        Code.PAGES_READY,
        f"{ready} of {total} pages are in {step.path} already and will be skipped",
        path=step.path,
        count=ready,
        total=total,
    )
    notice.at = step.at
    return notice


def images_skipped(step: PlanStep, lost: list[str], total: int) -> RunError:
    """Some pictures of a folder could not be read: the result misses pages."""
    error = RunError(
        Code.IMAGES_SKIPPED,
        f"{len(lost)} of {total} images could not be read and were skipped",
        path=step.path,
        count=len(lost),
        names=lost[:MAX_FILES],
    )
    error.at = step.at
    return error


def image_name(image: Any) -> str | None:
    """`ch01/003`: `reline` keeps the name of an image without its extension."""
    name = getattr(image, "basename", None)
    return os.path.join(getattr(image, "dir", None) or "", name) if name else None


def _next_image(
    images: Iterator[Any],
    chain: list[PlanStep],
    timings: list[float],
    cancel_event: asyncio.Event,
) -> PlanStep | None:
    """Decode the next image and run it through the chain. Decoding belongs in the
    worker too: from a slow network folder it would hold up the heartbeat."""
    image = next(images, None)
    if image is None:
        return None
    return _run_chain(chain, image, timings, cancel_event)


def _run_chain(
    chain: list[PlanStep],
    image: Any,
    timings: list[float],
    cancel_event: asyncio.Event,
) -> PlanStep | None:
    """Run one image through the chain in the worker thread; returns the node
    that spent the most time on it."""
    # taken now: a node may hand on something that no longer knows its name
    name = image_name(image)
    for position in range(len(timings)):
        timings[position] = 0.0
    for position, step in enumerate(chain):
        if cancel_event.is_set():
            break
        started = time.perf_counter()
        with located(fallback=Code.NODE_FAILED, path=step.path, image=name, **step.at):
            image = step.node.single_process(image)
        timings[position] = time.perf_counter() - started
        if step.is_writer:
            break
    if not any(timings):
        return None
    return chain[max(range(len(timings)), key=timings.__getitem__)]
