"""Per-connection state machine for the WS_API.md protocol.

One connection = one request/response channel plus subscriptions to runs.
The receive loop hands frames to `dispatch`, which is a pure routing table:
the handlers live in `handlers/` and every blocking thing they do
(filesystem, network, the pipeline itself) happens in a worker thread or a
task, so the socket keeps answering `echo` while work is in flight.

Runs outlive the connection that started them (`runs.py`): a socket that
dies only unsubscribes its watchers, and the client re-attaches by `run_id`
instead of repeating `start`.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Awaitable, Callable, Generic, Protocol, TypeVar

from .errors import Code, RunError, explain
from .gate import BusyGate
from .handlers import configs, fs, model_db, run
from .modeldb import ModelCatalog
from .protocol import (
    E_ECHO,
    E_ERROR,
    M_ATTACH,
    M_CONFIG_DELETE,
    M_CONFIG_LIST,
    M_CONFIG_READ,
    M_CONFIG_WRITE,
    M_ECHO,
    M_LS,
    M_MODELS,
    M_START,
    M_STATUS,
    M_STOP,
    M_VERSION,
    error_payload,
    event,
    pack,
    unpack,
)
from .pipeline import resolve_path
from .runs import RunRegistry

logger = logging.getLogger("uvicorn.error")

Handler = Callable[["Connection", int, dict[str, Any]], Awaitable[None]]

#: method name -> handler. `echo` is handled inline in `dispatch`: it is the
#: heartbeat and must never queue behind anything else.
ROUTES: dict[str, Handler] = {
    M_VERSION: run.handle_version,
    M_START: run.handle_start,
    M_STOP: run.handle_stop,
    M_STATUS: run.handle_status,
    M_ATTACH: run.handle_attach,
    M_LS: fs.handle_ls,
    M_CONFIG_LIST: configs.handle_list,
    M_CONFIG_READ: configs.handle_read,
    M_CONFIG_DELETE: configs.handle_delete,
    M_CONFIG_WRITE: configs.handle_write,
    M_MODELS: model_db.handle_models,
}


class Socket(Protocol):
    """What a connection needs of a `WebSocket`."""

    async def send_bytes(self, data: bytes, /) -> None: ...

    async def send_json(self, data: Any, /) -> None: ...

    async def close(self) -> None: ...


S = TypeVar("S", bound=Socket)


class Connection(Generic[S]):
    def __init__(
        self,
        ws: S,
        gate: BusyGate,
        *,
        root: str | None = None,
        models_dir: str | None = None,
        registry: RunRegistry | None = None,
        model_db: ModelCatalog | None = None,
        presets_dir: str | None = None,
        json_frames: bool = False,
    ) -> None:
        self.ws = ws
        self.json_frames = json_frames
        self.gate = gate
        #: the server-wide model list (`models` method); None in unit tests
        #: that do not exercise it
        self.model_db = model_db
        #: the server-wide runs; created here when the caller did not hand one
        #: over (unit tests), shared by every connection on a real server
        self.registry = registry if registry is not None else RunRegistry(gate)
        #: launch-time bases (`RELINE_ROOT` / `RELINE_MODELS_DIR`): a run may
        #: override them, but a deployment sets them once and the UI never has
        #: to know where the data lives. `--models weights` under
        #: `--root /data` means `/data/weights`, exactly like a node path.
        self.root: str | None = os.path.abspath(root) if root else None
        self.default_models_dir = (
            resolve_path(models_dir, self.root) if models_dir else None
        )
        self.models_dir: str | None = None
        #: the deployment's presets folder (`RELINE_PRESETS_DIR`): where saved
        #: presets live without the client having to name a path. A `start` that
        #: carries its own `configs` still overrides it.
        self.default_configs_dir: str | None = (
            resolve_path(presets_dir, self.root) if presets_dir else None
        )
        self.configs_dir: str | None = self.default_configs_dir
        #: run_id -> request id: runs this connection watches. Every run event
        #: is delivered with the watching connection's own request id, so two
        #: tabs attached to one run do not share envelope ids.
        self.follow: dict[str, int] = {}
        #: the run this connection started, while it is still active: a second
        #: `start` on the same socket is a user error, not a second job
        self.owned: str | None = None
        self._send_lock = asyncio.Lock()
        #: the socket is gone (closed tab, dropped tunnel). Set by the first
        #: failed write or by `shutdown`; every send after that is a no-op.
        self.closed = False

    # -- transport -------------------------------------------------------

    async def send(self, message: dict[str, Any]) -> bool:
        """One frame; the lock keeps concurrent writers (job events
        next to request replies) from interleaving partial frames.

        Returns False once the socket is gone. A failed write is news about
        the client, not a server error: it marks the connection closed and
        unsubscribes it from every run — the runs themselves keep going
        detached, so a client that dropped its network can `attach` by
        `run_id` and keep watching. `pack` stays outside the guard: a
        serialization bug is still a bug and must not be mistaken for a
        disconnect.
        """
        if self.closed:
            return False
        payload = pack(message)
        async with self._send_lock:
            if self.closed:
                return False
            try:
                if self.json_frames:
                    # a name that is not UTF-8 breaks JSON too: `pack` has replaced it
                    await self.ws.send_json(unpack(payload))
                else:
                    await self.ws.send_bytes(payload)
            except Exception as exc:  # WebSocketDisconnect, ClientDisconnected, OSError
                self.mark_closed(exc)
                return False
        return True

    def mark_closed(self, exc: BaseException | None = None) -> None:
        """The socket is gone: stop sending, stop watching.

        Detaching here and not only in `shutdown` matters because a send is
        often the first thing to notice: the receive loop is parked in
        `receive_bytes` while the job streams progress, so without this a
        dead watcher would accumulate in the run's holder list. The run is
        deliberately NOT cancelled — a sleeping tab is not a stop request.
        """
        if self.closed:
            return
        self.closed = True
        # `owned` stays: a `stop` the client sent before leaving may still be queued
        self.registry.detach(self)
        logger.info(
            "client detached: run continues%s",
            f" (write failed: {type(exc).__name__})" if exc is not None else "",
        )

    async def reply(self, request_id: int, method: str, d: dict[str, Any] | None = None) -> None:
        await self.send(event(method, request_id, d))

    async def refuse(self, request_id: int, error: RunError, **extra: Any) -> None:
        """Answer a request with an `error` frame."""
        payload = error_payload(error.line(), failure=error.payload())
        await self.reply(request_id, E_ERROR, {**payload, **extra})

    # -- run state -------------------------------------------------------

    def resolve_root(self, raw: Any) -> str | None:
        """The base every path of this connection is resolved against.

        Comes from the launch parameters (`RELINE_ROOT`), and optionally from
        `start`/`ls` as an override — once set that way it sticks for the
        connection, so a later `ls` without `root` keeps browsing where the run
        pointed. Absolute from now on, so relative node paths resolve against
        one stable base, and an old config full of absolute paths is left alone.
        """
        if isinstance(raw, str) and raw.strip():
            self.root = os.path.abspath(raw)
        return self.root

    def resolve_models(self, raw: Any) -> str | None:
        """`models` from `start`: where downloads land and upscale models are
        looked up. Resolved like node paths, so `models: "weights"` under
        `root: "/data"` means `/data/weights`. Absent -> the server default,
        which keeps every existing deployment working unchanged.
        """
        if isinstance(raw, str) and raw.strip():
            self.models_dir = resolve_path(raw, self.root)
        return self.models_dir or self.default_models_dir

    def prepare_configs_dir(self, raw: Any) -> None:
        if isinstance(raw, str) and raw:
            self.configs_dir = resolve_path(raw, self.root)
            os.makedirs(self.configs_dir, exist_ok=True)

    async def shutdown(self) -> None:
        """Socket is going away: unsubscribe and close. The run (if any) keeps
        going detached — whoever owned the tab re-attaches by `run_id`."""
        self.mark_closed()
        try:
            await self.ws.close()
        except Exception:
            pass

    # -- routing ---------------------------------------------------------

    async def dispatch(self, message: dict[str, Any]) -> None:
        method = message.get("m")
        raw_id = message.get("id")
        request_id = raw_id if isinstance(raw_id, int) and raw_id >= 0 else 0
        payload = message.get("d")
        d = payload if isinstance(payload, dict) else {}
        if method == M_ECHO:
            await self.reply(request_id, E_ECHO, d)
            return
        # A handler refuses by raising, and the answer goes out under the id of the
        # request it belongs to: under any other the client waits for its timeout.
        try:
            handler = ROUTES.get(str(method))
            if handler is None:
                raise RunError(
                    Code.UNKNOWN_METHOD, f"unknown method {method!r}", method=str(method)
                )
            await handler(self, request_id, d)
        except Exception as exc:
            error = explain(exc)
            if error.code is Code.INTERNAL:
                logger.error("handler failed for %r: %s", method, error, exc_info=exc)
            else:
                logger.info("%s refused [%s]: %s", method, error.code.value, error.line())
            # an older runner sends no `own`, and a client that looks for its run at
            # a new address asks it what it is doing instead
            extra = {"own": False} if error.code is Code.UNKNOWN_RUN else {}
            await self.refuse(request_id, error, **extra)
