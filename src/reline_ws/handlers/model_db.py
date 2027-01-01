"""`models`: the list of downloadable upscale models.

The runner fetches the model database itself (see `modeldb.py`) so that its
reachability is a property of the machine the runner lives on, not of the
browser that happens to open the UI.

Request `d`: `{refresh?: bool}` — ask for a fresh copy instead of waiting for
the TTL (honoured at most every 30 s). Answer: `{files, fetched_at, stale}`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..errors import Code, RunError
from ..modeldb import ModelDbError
from ..protocol import E_MODELS

if TYPE_CHECKING:
    from ..session import Connection


async def handle_models(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    catalog = conn.model_db
    if catalog is None:
        raise _unavailable("it is not configured")
    try:
        answer = await catalog.snapshot(refresh=d.get("refresh") is True)
    except ModelDbError as exc:
        raise _unavailable(str(exc)) from exc
    await conn.reply(request_id, E_MODELS, answer)


def _unavailable(reason: str) -> RunError:
    return RunError(
        Code.MODELS_UNAVAILABLE, f"model database unavailable: {reason}", reason=reason
    )
