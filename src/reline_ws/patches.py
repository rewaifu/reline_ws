"""Runtime fixes for upstream bugs that never let a run end.

`reline`: `ImageIterator.__next__` forgets to advance `current` when a file fails
to decode: it returns None, the caller skips the image, and the next call decodes
the very same broken file again — `next()` then returns None forever and the
processing loop spins without ever reaching the end of the folder. The
replacement advances the cursor *before* returning the miss, and remembers the
file: upstream leaves it in a log line, and a page that silently went missing is
worse for the user than an error.

`resr`: with the `max` tiler `process_tiles` answers a lack of video memory with
half the tile (`MaxTileSize.split`) and then asks for the starting size again, so
it retries the very tile that did not fit, forever. The replacement remembers the
size it went down to, for this image and every next one, and gives up when there
is nothing left to halve.

`apply()` is idempotent and called once from `server.create_app()`. Keep the
patches here, next to their explanation and their tests, so each can be dropped
the day upstream fixes it.
"""

from __future__ import annotations

import logging
import os

from pepeline import ImgFormat, buff_read
from reline.nodes.folder_reader.node import ImageIterator
from reline.static import ImageFile
from resr.tiling import MaxTileSize

from .errors import Code, RunError, explain
from .postprocess import natural_key

logger = logging.getLogger("uvicorn.error")

_PATCHED_MARKER = "__reline_ws_patched__"
_UNREADABLE = "_reline_ws_unreadable"

#: `resr` overlaps its tiles by 32 px on either side, and a tile that is all overlap
#: is a bare `assert` there: a usable one is larger than this
TILE_OVERLAP = 64


def _next_skipping_broken(self: ImageIterator) -> ImageFile | None:
    if self.current >= self.end:
        raise StopIteration
    file_path = self.image_paths[self.current]
    commonprefix = os.path.commonprefix([self.dir_path, file_path])
    dirpath = os.path.dirname(os.path.relpath(file_path, commonprefix))
    basename, _ = os.path.splitext(os.path.basename(file_path))
    self.current += 1
    try:
        # not `read`: it maps the file, and a disk that goes away then kills the whole process
        with open(file_path, "rb") as file:
            data = buff_read(file.read(), self.mode, ImgFormat.F32)
    except BaseException as exc:
        # A disk or a folder that went away fails every next file the same way: a run that
        # "skipped" half a book over it must not finish as if those pages were broken
        if isinstance(exc, OSError):
            if explain(exc).code is Code.STORAGE_LOST:
                raise
            os.stat(os.path.dirname(file_path))
        name = os.path.relpath(file_path, self.dir_path)
        logger.warning("%s skipped, not readable as an image: %s", name, exc)
        self.__dict__.setdefault(_UNREADABLE, []).append(name)
        return None
    return ImageFile(data, basename, dirpath)


def _split_for_good(self: MaxTileSize, tile_size: tuple[int, int]) -> tuple[int, int]:
    size = max(tile_size) // 2
    if size <= TILE_OVERLAP:
        raise RunError(
            Code.OUT_OF_MEMORY, "out of memory (cuda): not even a small tile fits", device="cuda"
        )
    logger.info("upscale: out of video memory, going on with tiles of %d px", size)
    # `starting_tile_size` never asks for more than this
    self.tile_size = size
    return size, size


def apply() -> bool:
    """Install the fixes once; returns True when they were actually applied."""
    if getattr(ImageIterator.__next__, _PATCHED_MARKER, False):
        return False
    setattr(_next_skipping_broken, _PATCHED_MARKER, True)
    ImageIterator.__next__ = _next_skipping_broken
    MaxTileSize.split = _split_for_good
    return True


def unreadable_files(images: object) -> list[str]:
    """Files a folder reader could not decode so far, relative to its folder."""
    return sorted(getattr(images, _UNREADABLE, ()), key=natural_key)
