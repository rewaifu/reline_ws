"""Config presets: `config_list` / `config_read` / `config_write` / `config_delete`.

Presets live flat inside one folder: the deployment's `RELINE_PRESETS_DIR`
(`--presets-dir`), or the `configs` folder a `start` names. A name is accepted
only when it is a plain file name: anything nested or escaping the folder
(`../`, `/`) is rejected before touching the filesystem. Without a folder
there is nothing to save to: `config_list` says `enabled: false` and the other
methods answer `presets_off`, so a client can tell "no disk here" from "no
presets". What the filesystem refuses is raised as it is: `dispatch` names it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import Code, RunError
from ..pipeline import check_mounted
from ..protocol import E_CONFIG_LIST, E_CONFIG_READ, E_CONFIG_WRITE

if TYPE_CHECKING:
    from ..session import Connection

logger = logging.getLogger("uvicorn.error")

#: a preset is a few KB of JSON; anything near this is not one
MAX_CONFIG_BYTES = 2 * 1024 * 1024
_write_lock = threading.Lock()


def config_path(configs_dir: str | None, name: Any) -> str | None:
    """Absolute path of a preset, or None when the request is not acceptable."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or ".." in name or "\0" in name:
        return None
    if configs_dir is None:
        return None
    return os.path.join(configs_dir, name)


def list_names(configs_dir: str | None) -> list[str]:
    if not configs_dir or not os.path.isdir(configs_dir):
        return []
    with os.scandir(configs_dir) as scan:
        # dotfiles are the writer's own temp files, never presets
        return sorted(
            entry.name for entry in scan if entry.is_file(follow_symlinks=False) and not entry.name.startswith(".")
        )


def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def write_text(path: str, content: str) -> None:
    """Atomic write: the folder is created on demand, the file appears whole or
    not at all (a crash mid-write must not leave half a preset)."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    tmp: str | None = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=".preset-", suffix=".tmp", dir=directory)
        # half an emoji in a name is no UTF-8: it stays the JSON escape it came as
        with os.fdopen(fd, "w", encoding="utf-8", errors="backslashreplace") as handle:
            handle.write(content)
        # mkstemp is private (0600); a preset is a plain file other tools may read
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException as exc:
        if isinstance(exc, OSError):
            # the temp file means nothing to a person: name the folder that would
            # not take it, or the preset that could not be written
            exc.filename = directory if tmp is None else path
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)
        raise


def pipeline_path(editor: Path) -> Path:
    folder = editor.parent / "pipelines"
    if folder.is_symlink():
        raise OSError("pipelines must be a directory, not a symlink")
    return folder / editor.name


def save_config(path: str, content: str) -> None:
    editor = Path(path)
    try:
        data = json.loads(content)
    except (ValueError, RecursionError):
        data = None
    with _write_lock:
        if not (isinstance(data, dict) and "pipeline" in data and data.get("id") == editor.stem
                and (editor.name == "draft.json" or editor.name.startswith("user-"))):
            write_text(path, content)
            return
        pipeline = data.pop("pipeline")
        target = pipeline_path(editor)
        # Publish the editor file last. A partial pair can never run with
        # another revision's paths, even after an interrupted Drive write.
        if isinstance(pipeline, dict):
            text = json.dumps(pipeline, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            data["pipeline_sha256"] = hashlib.sha256(text.encode("utf-8", "backslashreplace")).hexdigest()
            write_text(str(target), text)
        elif pipeline is None:
            data["pipeline_sha256"] = None
        else:
            raise _invalid("pipeline must be a map or null")
        write_text(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        if pipeline is None:
            target.unlink(missing_ok=True)


def delete_config(path: str) -> None:
    editor = Path(path)
    with _write_lock:
        if editor.name == "draft.json" or editor.name.startswith("user-"):
            pipeline_path(editor).unlink(missing_ok=True)
        editor.unlink()


async def _preset_path(conn: "Connection", name: Any) -> str:
    """The file a request is about."""
    if conn.configs_dir is None:
        raise RunError(Code.PRESETS_OFF, "this runner keeps no presets: it has no --presets-dir")
    path = config_path(conn.configs_dir, name)
    if path is None:
        raise _invalid("name must be a plain file name")
    await asyncio.to_thread(check_mounted, path, conn.root)
    return path


def _invalid(reason: str) -> RunError:
    return RunError(Code.INVALID_REQUEST, reason, reason=reason)


async def handle_list(conn: "Connection", request_id: int, _d: dict[str, Any]) -> None:
    if conn.configs_dir is not None:
        await asyncio.to_thread(check_mounted, conn.configs_dir, conn.root)
    names = await asyncio.to_thread(list_names, conn.configs_dir)
    await conn.reply(
        request_id,
        E_CONFIG_LIST,
        {"entries": names, "enabled": conn.configs_dir is not None},
    )


async def handle_read(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    path = await _preset_path(conn, d.get("name"))
    content = await asyncio.to_thread(read_text, path)
    await conn.reply(request_id, E_CONFIG_READ, {"name": d["name"], "content": content})


async def handle_write(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    path = await _preset_path(conn, d.get("name"))
    content = d.get("content")
    if not isinstance(content, str):
        raise _invalid("content must be a string")
    if len(content.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise _invalid("content is too large")
    await asyncio.to_thread(save_config, path, content)
    await conn.reply(request_id, E_CONFIG_WRITE, {"name": d["name"]})


async def handle_delete(conn: "Connection", request_id: int, d: dict[str, Any]) -> None:
    path = await _preset_path(conn, d.get("name"))
    await asyncio.to_thread(delete_config, path)
    await conn.reply(request_id, "ok")
