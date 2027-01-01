"""The read-only preset picker, `/panel`. Only a file from the displayed list can run."""

import asyncio
import hashlib
import json
import os
from pathlib import Path

from fastapi import WebSocket, WebSocketDisconnect

from .errors import RunError
from .handlers.configs import MAX_CONFIG_BYTES, pipeline_path
from .handlers.run import handle_start, handle_status, handle_stop
from .session import Connection


def revision(stat: os.stat_result) -> str:
    return f"{stat.st_ino}:{stat.st_mtime_ns}:{stat.st_size}"


def read_file(path: Path, version: str | None = None) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        stat = os.fstat(fd)
        if (version and revision(stat) != version) or stat.st_size > MAX_CONFIG_BYTES:
            raise ValueError("Конфиг изменился или слишком большой.")
        return handle.read(MAX_CONFIG_BYTES + 1)


def load(path: Path, version: str) -> dict:
    data = json.loads(read_file(path, version))
    if not isinstance(data, dict) or data.get("id") != path.stem:
        raise ValueError("Неверный формат конфига.")
    digest = data.get("pipeline_sha256")
    if isinstance(digest, str):
        try:
            raw = read_file(pipeline_path(path))
            if hashlib.sha256(raw).hexdigest() == digest:
                data["pipeline"] = json.loads(raw)
            else:
                data["pipeline"] = None
        except FileNotFoundError:
            data["pipeline"] = None
    return data


def scan(folder: Path, previous: dict) -> dict:
    files = {}
    if not folder.exists():
        return files
    with os.scandir(folder) as entries:
        for entry in entries:
            name = entry.name
            if name != "draft.json" and not (name.startswith("user-") and name.endswith(".json")):
                continue
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                version = revision(entry.stat(follow_symlinks=False))
                if previous.get(name, {}).get("version") == version and previous[name]["ready"]:
                    files[name] = previous[name]
                    continue
                data = load(Path(entry.path), version)
                title = data.get("name")
                if not isinstance(title, str) or not title.strip():
                    continue
                files[name] = {
                    "name": title,
                    "version": version,
                    "ready": isinstance(data.get("pipeline"), dict),
                }
            except (FileNotFoundError, ValueError, RecursionError):
                continue
            except OSError:
                files[name] = {"name": name, "version": "", "ready": False}
    return files


async def serve_panel(conn: Connection[WebSocket], folder: Path) -> None:
    files = {}
    try:
        while not conn.closed:
            request = await conn.ws.receive_json()
            if not isinstance(request, dict):
                break
            try:
                if request.get("m") == "status":
                    await handle_status(conn, 0, {})
                elif request.get("m") == "stop":
                    # Never let a delayed click cancel a subsequent run.
                    run_id = request.get("run_id")
                    if not isinstance(run_id, str) or not run_id:
                        raise ValueError("Не указан ID запуска.")
                    await handle_stop(conn, 2, {"run_id": run_id})
                    await handle_status(conn, 0, {})
                elif request.get("m") == "list":
                    files = await asyncio.to_thread(scan, folder, files)
                    await conn.reply(0, "list", files)
                elif request.get("m") == "start":
                    name = request.get("file")
                    if (
                        not isinstance(name, str) or name not in files
                        or not files[name]["ready"]
                        or request.get("version") != files[name]["version"]
                    ):
                        await conn.reply(0, "error", {"message": "Конфиг изменился. Выберите его снова."})
                        continue
                    data = await asyncio.to_thread(load, folder / name, files[name]["version"])
                    if not isinstance(data.get("pipeline"), dict):
                        files.pop(name)
                        raise ValueError("Файлы конфига не совпадают. Сохраните его в редакторе.")
                    await handle_start(conn, 1, {"pipeline": data["pipeline"]})
            except RunError as error:
                await conn.refuse(0, error)
            except (OSError, ValueError, KeyError) as exc:
                await conn.reply(0, "error", {"message": str(exc)})
    except (WebSocketDisconnect, ValueError, RuntimeError):
        pass
    finally:
        await conn.shutdown()
