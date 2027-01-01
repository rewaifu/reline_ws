"""Envelope protocol for the `/run` WebSocket (see WS_API.md).

One frame = one MessagePack map `{m, id, d}`. This module owns the vocabulary
and the (de)serialization, so no other module needs to know msgpack details.

Payloads are real MessagePack structures: nested maps/arrays/strings/ints go
over the wire natively, nothing is pre-serialized to a JSON string.
"""

from __future__ import annotations

from typing import Any, cast

import msgpack

#: An editor that needs a higher number starts no run here and asks to update the
#: runner. When to raise it: `version` in WS_API.md
PROTOCOL_VERSION = 1

# client -> server
M_VERSION = "version"
M_START = "start"
M_STOP = "stop"
M_ECHO = "echo"
M_LS = "ls"
M_STATUS = "status"
M_ATTACH = "attach"
M_CONFIG_LIST = "config_list"
M_CONFIG_READ = "config_read"
M_CONFIG_DELETE = "config_delete"
M_CONFIG_WRITE = "config_write"
M_MODELS = "models"

# server -> client
E_VERSION = "version"
E_ACCEPTED = "accepted"
E_PROGRESS = "progress"
E_WARNING = "warning"
E_DONE = "done"
E_ERROR = "error"
E_OK = "ok"
E_ECHO = "echo"
E_LS = "ls"
E_STATUS = "status"
E_ATTACHED = "attached"
E_CONFIG_LIST = "config_list"
E_CONFIG_READ = "config_read"
E_CONFIG_WRITE = "config_write"
E_MODELS = "models"

class FrameError(ValueError):
    """A frame that could not be decoded as an envelope."""


def pack(message: dict[str, Any]) -> bytes:
    """Serialize one envelope. `use_bin_type` keeps str as msgpack str (not
    the pre-1.0 raw type), matching `unpack`'s `raw=False`.

    File names come from the disk, and on Linux one that is not UTF-8 (an archive
    packed on a Japanese Windows) reaches Python with surrogates in it. A `?` in
    a name is better than a frame that cannot be sent at all."""
    return cast(bytes, msgpack.packb(message, use_bin_type=True, unicode_errors="replace"))


def unpack(frame: bytes) -> dict[str, Any]:
    """Decode one envelope; raises FrameError on anything that is not a map."""
    try:
        message = msgpack.unpackb(frame, raw=False, strict_map_key=False)
    except Exception as exc:
        raise FrameError(str(exc) or "not a msgpack frame") from exc
    if not isinstance(message, dict):
        raise FrameError("frame must be a map")
    return message


def event(method: str, request_id: int, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Server -> client frame. `d` is omitted when there is nothing to say."""
    message: dict[str, Any] = {"m": method, "id": request_id}
    if payload is not None:
        message["d"] = payload
    return message


def error_payload(
    message: str, *, fatal: bool = False, failure: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A refused request. `message` is for people and for clients that know no
    codes; `failure` is the machine-readable side (`errors.RunError.payload`)."""
    payload: dict[str, Any] = {"message": message, "fatal": fatal}
    if failure is not None:
        payload["failure"] = failure
    return payload


def done_payload(
    *,
    ok: bool,
    cancelled: bool = False,
    output: str | None = None,
    error: str | None = None,
    failure: dict[str, Any] | None = None,
    warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The end of a run. `warnings` are all it has sent on the way as `warning`, in the
    same `{code, params, at}` shape as a `failure`."""
    payload: dict[str, Any] = {"ok": ok, "cancelled": cancelled, "error": error}
    if output is not None:
        payload["output"] = output
    if failure is not None:
        payload["failure"] = failure
    if warnings:
        payload["warnings"] = warnings
    return payload


def frame_size(message: dict[str, Any]) -> int:
    """Wire cost of one frame — used by the tests and the size budget."""
    return len(pack(message))
