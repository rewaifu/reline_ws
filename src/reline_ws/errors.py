"""Failures with a name: what broke, where, and what a client can say about it.

The pipeline is third-party code in worker threads, and it fails in every style
there is: a bare `BaseException` (`reline` without CUDA), a Rust panic that is
not an `Exception` either (`pepeline` writing to a full disk), a `KeyError` whose
whole text is `'nope'`, an exception with no text at all. The first two slip past
`except Exception` — a run then never sent its `done` and the server stayed busy
until a restart. The other two reached the user as noise.

So nothing leaves a worker thread the way it was raised. `located` turns it into a
`RunError`: a stable `code` the client translates, the `params` its text needs,
`at` — which node, which image — and the original exception as the cause, for
whoever has to fix it. WS_API.md has the table of codes.
"""

from __future__ import annotations

import asyncio
import errno
import os
import re
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from typing import Any, TypeVar

T = TypeVar("T")

#: a longer traceback keeps its tail: the last lines are the ones that name the cause
MAX_DETAIL = 8000
#: how many file names an error or a warning lists; `count` carries the rest
MAX_NAMES = 5
#: the same where every name matters: pages to replace, deleted files
MAX_FILES = 1000


class Code(str, Enum):
    """Everything the runner can name. The values are the wire contract — a client
    picks its text by them — so a code may be added but never renamed."""

    # -- the config ------------------------------------------------------
    EMPTY_PIPELINE = "empty_pipeline"
    NO_READER = "no_reader"
    NO_WRITER = "no_writer"
    EXTRA_READER = "extra_reader"
    EXTRA_WRITER = "extra_writer"
    UNKNOWN_NODE = "unknown_node"
    BAD_OPTIONS = "bad_options"
    CLEAN_REFUSED = "clean_refused"
    SAME_FOLDER = "same_folder"

    # -- files and folders -----------------------------------------------
    PATH_NOT_SET = "path_not_set"
    PATH_NOT_FOUND = "path_not_found"
    PATH_CONFLICT = "path_conflict"
    NO_PERMISSION = "no_permission"
    DISK_FULL = "disk_full"
    STORAGE_LOST = "storage_lost"
    DRIVE_NOT_MOUNTED = "drive_not_mounted"
    NO_IMAGES = "no_images"
    IMAGES_UNREADABLE = "images_unreadable"

    # -- models and downloads --------------------------------------------
    MODEL_NOT_SET = "model_not_set"
    MODEL_NOT_FOUND = "model_not_found"
    MODEL_INVALID = "model_invalid"
    MODEL_UNSUPPORTED = "model_unsupported"
    DOWNLOAD_REFUSED = "download_refused"
    DOWNLOAD_UNREACHABLE = "download_unreachable"
    DOWNLOAD_INCOMPLETE = "download_incomplete"
    DOWNLOAD_NOT_MODEL = "download_not_model"

    # -- archives --------------------------------------------------------
    ARCHIVE_INVALID = "archive_invalid"
    ARCHIVE_TOOL_MISSING = "archive_tool_missing"
    ARCHIVE_FOLDER_EXISTS = "archive_folder_exists"

    # -- the machine -----------------------------------------------------
    CUDA_UNAVAILABLE = "cuda_unavailable"
    CUDA_ERROR = "cuda_error"
    OUT_OF_MEMORY = "out_of_memory"

    # -- none of the above -----------------------------------------------
    NODE_FAILED = "node_failed"
    INTERNAL = "internal"

    # -- refused requests (`error` frames) -------------------------------
    BUSY = "busy"
    ALREADY_RUNNING = "already_running"
    INVALID_CONFIG = "invalid_config"
    INVALID_REQUEST = "invalid_request"
    INVALID_FRAME = "invalid_frame"
    UNKNOWN_METHOD = "unknown_method"
    UNKNOWN_RUN = "unknown_run"
    NO_ACTIVE_RUN = "no_active_run"
    PRESETS_OFF = "presets_off"
    MODELS_UNAVAILABLE = "models_unavailable"

    # -- warnings, the run goes on (`warning`, `done.warnings`) ----------
    OUTPUT_EXISTS = "output_exists"
    ARCHIVE_BESIDE = "archive_beside"
    ARCHIVES_SAME_NAME = "archives_same_name"
    PAGES_SAME_NAME = "pages_same_name"
    PAGES_READY = "pages_ready"
    FILES_SKIPPED = "files_skipped"
    IMAGES_SKIPPED = "images_skipped"
    CLEAN_INCOMPLETE = "clean_incomplete"
    FILES_DELETED = "files_deleted"
    PSD_SKIPPED = "psd_skipped"
    PSD_NONE = "psd_none"


class RunError(Exception):
    """A failure the runner can explain. `str()` is the English sentence that goes
    to the log and to clients that know no codes."""

    def __init__(self, code: Code, message: str, **params: Any) -> None:
        super().__init__(message)
        self.code = code
        #: values for the client's own text
        self.params = _known(params)
        #: where it happened, filled in by `located`: `section`, `index`, `node`,
        #: `image`, `done`, `total`
        self.at: dict[str, Any] = {}

    def payload(self) -> dict[str, Any]:
        """The `failure` map of a `done` or `error` frame."""
        payload: dict[str, Any] = {"code": self.code.value}
        if self.params:
            payload["params"] = self.params
        if self.at:
            payload["at"] = self.at
        # an error the runner raised itself says it all; a traceback is worth
        # sending only when there is somebody else's exception behind it
        if self.__cause__ is not None:
            payload["detail"] = trace_of(self.__cause__)
        return payload

    def line(self) -> str:
        """The message with its place: `no permission: /data/out (nodes[3] folder_writer,
        image ch01/003, 12/200 done)`. For the log and for clients that know no codes."""
        where: list[str] = []
        if "section" in self.at:
            where.append(f"{self.at['section']}[{self.at.get('index')}] {self.at.get('node')}")
        if "image" in self.at:
            where.append(f"image {self.at['image']}")
        if "total" in self.at:
            where.append(f"{self.at.get('done', 0)}/{self.at['total']} done")
        return f"{self} ({', '.join(where)})" if where else str(self)


def _known(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def reason_of(exc: BaseException) -> str:
    """One line for a person: the text alone may be `'nope'`, or nothing."""
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def raised_in(exc: BaseException, package: str) -> bool:
    """Did `package` have a hand in it? Tells a library's own trouble from a wrong
    option when both come out as a plain `ValueError`."""
    folder = f"{os.sep}{package}{os.sep}"
    return any(folder in frame.filename for frame in traceback.extract_tb(exc.__traceback__))


def trace_of(exc: BaseException) -> str:
    text = "".join(traceback.format_exception(exc)).strip()
    return text if len(text) <= MAX_DETAIL else f"…\n{text[-MAX_DETAIL:]}"


#: what the system refused, by errno (`getattr`: not every platform has them all)
_BY_ERRNO = {
    errno.ENOSPC: Code.DISK_FULL,
    getattr(errno, "EDQUOT", errno.ENOSPC): Code.DISK_FULL,
    errno.EACCES: Code.NO_PERMISSION,
    errno.EPERM: Code.NO_PERMISSION,
    errno.EROFS: Code.NO_PERMISSION,
    errno.ENOENT: Code.PATH_NOT_FOUND,
    errno.ENOTDIR: Code.PATH_CONFLICT,
    errno.EISDIR: Code.PATH_CONFLICT,
    errno.EEXIST: Code.PATH_CONFLICT,
    # a mount that went away: Google Drive, a network share, a USB disk
    errno.EIO: Code.STORAGE_LOST,
    errno.ENODEV: Code.STORAGE_LOST,
    errno.ENOTCONN: Code.STORAGE_LOST,
    errno.ECONNABORTED: Code.STORAGE_LOST,
    errno.ETIMEDOUT: Code.STORAGE_LOST,
    getattr(errno, "ESTALE", errno.EIO): Code.STORAGE_LOST,
}
#: a failed write in `pepeline` is a Rust error printed for a debugger, with the same
#: number inside: `Os { code: 13, kind: PermissionDenied, … }` or `… (os error 28)`
_RUST_NUMBER = re.compile(r"\bOs \{ code: (\d+)|\(os error (\d+)\)")

_IO_MESSAGES = {
    Code.DISK_FULL: "no space left on the disk",
    Code.NO_PERMISSION: "no permission",
    Code.PATH_NOT_FOUND: "path does not exist",
    Code.PATH_CONFLICT: "a file is where a folder should be, or the other way round",
    Code.STORAGE_LOST: "the disk does not answer",
}

#: a driver or a GPU this torch build cannot work with; lack of memory is told apart first
_GPU_BROKEN = re.compile(r"CUDA error|cuda runtime error|cuDNN|no kernel image", re.IGNORECASE)


def _io_code(exc: BaseException) -> Code | None:
    if isinstance(exc, OSError):
        return _BY_ERRNO.get(exc.errno) if exc.errno is not None else None
    found = _RUST_NUMBER.search(str(exc))
    if found is None:
        return None
    number = int(found[1] or found[2])
    # Windows numbers its errors its own way; given one as `winerror`, `OSError`
    # translates it to an errno there and ignores it everywhere else
    return _BY_ERRNO.get(OSError(number, "", None, number).errno)


def _short_of_memory(exc: BaseException) -> str | None:
    """`cuda` or `cpu` — whose memory ran out — or None when it is not that."""
    if isinstance(exc, MemoryError):
        return "cpu"
    text = str(exc).lower()
    # torch's own class goes by name: this module must not pull torch in
    if type(exc).__name__ == "OutOfMemoryError" or ("cuda" in text and "out of memory" in text):
        return "cuda"
    if "defaultcpuallocator" in text:
        return "cpu"
    # `resr` catches it and raises a ValueError of its own: "Splits not supported…"
    return _short_of_memory(exc.__context__) if exc.__context__ is not None else None


def explain(
    exc: BaseException, *, fallback: Code = Code.INTERNAL, path: str | None = None
) -> RunError:
    """The `RunError` for whatever was raised, which stays its cause.

    `fallback` says what the caller was doing, for an exception that names no
    cause of its own; `path` is what it was working on, for a system error that
    carries no file name (Rust's never do).
    """
    if isinstance(exc, RunError):
        return exc
    error = _name(exc, fallback, path)
    error.__cause__ = exc
    return error


def _name(exc: BaseException, fallback: Code, path: str | None) -> RunError:
    code = _io_code(exc)
    if code is not None:
        named = getattr(exc, "filename", None)
        where = named if isinstance(named, str) else path
        message = _IO_MESSAGES[code]
        return RunError(code, f"{message}: {where}" if where else message, path=where)
    device = _short_of_memory(exc)
    if device is not None:
        return RunError(Code.OUT_OF_MEMORY, f"out of memory ({device})", device=device)
    reason = reason_of(exc)
    if isinstance(exc, RuntimeError) and _GPU_BROKEN.search(reason):
        return RunError(Code.CUDA_ERROR, f"the GPU failed: {reason}", reason=reason)
    return RunError(fallback, reason, reason=reason, path=path)


@contextmanager
def located(
    *, fallback: Code = Code.INTERNAL, path: str | None = None, **at: Any
) -> Iterator[None]:
    """Whatever leaves this block leaves it as a `RunError` that knows where it was.

    For code in a worker thread only: it takes `BaseException`, and around an
    `await` that would also swallow the cancellation of the task.
    """
    try:
        yield
    except BaseException as exc:
        error = explain(exc, fallback=fallback, path=path)
        # the innermost block knows best, an outer one only fills the gaps
        error.at = {**_known(at), **error.at}
        if error is exc:
            raise
        raise error from exc


async def in_worker(
    work: Callable[..., T],
    *args: Any,
    fallback: Code = Code.INTERNAL,
    path: str | None = None,
    **at: Any,
) -> T:
    """`asyncio.to_thread` for work that may fail in any style: what comes back is
    a result or a `RunError`, never a bare `BaseException` the caller's `except
    Exception` would let through."""

    def guarded() -> T:
        with located(fallback=fallback, path=path, **at):
            return work(*args)

    return await asyncio.to_thread(guarded)


def abandon(task: asyncio.Task[Any]) -> None:
    """Stop waiting for a worker of a cancelled run. A thread cannot be killed, so
    it may still fail later; nobody awaits it then, and asyncio would report that
    as `Task exception was never retrieved` long after the run is over."""
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
