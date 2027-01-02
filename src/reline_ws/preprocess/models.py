"""Model installation for the `download` preprocessor.

`download` resolves an upscale model into `MODELS_DIR`:

* already installed (exact name, then stem match) -> no download, and the
  upscale node is simply repointed at the installed file;
* url points at a model file (one of `MODEL_SUFFIXES`) -> moved there as-is;
* url points at an archive -> extracted, the model file with the matching name
  is found inside and moved to `MODELS_DIR`.

Every upscale node whose `options.model` equals the download name is rewritten
to the installed absolute path, so the pipeline never sees a bare name.

Progress: the streaming copy reports bytes, so the UI can show a real download
bar with speed instead of a frozen stage.

A file gets its real name in `MODELS_DIR` only when it is complete: whatever lies
there under a model name counts as installed on every later run, so half a
download would break the model until somebody deleted it by hand.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlsplit, urlunsplit

from ..errors import Code, RunError, located, reason_of
from ..pipeline import MODEL_SUFFIXES
from .archives import extract

logger = logging.getLogger("uvicorn.error")

#: 1 MiB: big enough for a fast link, small enough to keep `on_bytes` lively
CHUNK_BYTES = 1024 * 1024
#: silence on the wire, not the length of the download
TIMEOUT_S = 120

#: called as (bytes_done, bytes_total | 0) while the file is on the wire
ByteCallback = Callable[[int, int], None]


def find_installed(models_dir: str, name: str) -> str | None:
    """Exact file name first, then a stem match (`4x_a` -> `4x_a.pth`)."""
    if not os.path.isdir(models_dir):
        return None
    stem = Path(name).stem
    fallback: str | None = None
    for dirpath, _dirnames, filenames in os.walk(models_dir):
        for filename in filenames:
            if Path(filename).suffix.lower() not in MODEL_SUFFIXES:
                continue
            if filename == name:
                return os.path.join(dirpath, filename)
            if fallback is None and Path(filename).stem == stem:
                fallback = os.path.join(dirpath, filename)
    return fallback


def find_model_in(root_dir: str, name: str) -> str | None:
    """Inside an extracted archive: the model file whose name (or stem)
    matches the requested model name."""
    stem = Path(name).stem
    fallback: str | None = None
    for dirpath, _dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            full = os.path.join(dirpath, filename)
            if filename == name:
                return full
            if (
                fallback is None
                and Path(filename).stem == stem
                and Path(filename).suffix.lower() in MODEL_SUFFIXES
            ):
                fallback = full
    return fallback


def public_url(url: str) -> str:
    """The link as it may be shown: no password, no query. A signed link is a key,
    and an error ends up in logs and in reports users paste into a chat."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))


def file_name(url: str) -> str:
    """`4x_a.pth` of `https://host/4x_a.pth?download=true`."""
    return Path(unquote(urlsplit(url).path)).name


def download(name: str, url: str, dest: str, on_bytes: ByteCallback | None = None) -> int:
    """Stream the model `name` from `url` into `dest`, reporting bytes; returns the
    file size. Raises when the server refuses, cannot be reached or hangs up early."""
    shown = public_url(url)

    def unreachable(reason: str) -> RunError:
        return RunError(
            Code.DOWNLOAD_UNREACHABLE,
            f"cannot download {name} from {shown}: {reason}",
            model=name,
            url=shown,
            reason=reason,
        )

    # checked here: urllib's own complaint quotes the whole link, query included
    if urlsplit(url).scheme not in ("http", "https", "ftp", "file"):
        raise _not_a_model(name, url, "not a link")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    try:
        response = urllib.request.urlopen(request, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as exc:
        raise RunError(
            Code.DOWNLOAD_REFUSED,
            f"cannot download {name}: {shown} answered {exc.code} {exc.reason}",
            model=name,
            url=shown,
            status=exc.code,
        ) from exc
    except (OSError, HTTPException) as exc:
        # URLError wraps the real one: `gaierror`, a refused connection, a timeout
        cause = getattr(exc, "reason", None)
        reason = reason_of(cause) if isinstance(cause, BaseException) else str(cause or exc)
        raise unreachable(reason) from exc
    written = 0
    with located(path=dest), response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        if on_bytes is not None:
            on_bytes(0, total)
        while True:
            # only the network side: a full disk under `out` is another problem
            try:
                chunk = response.read(CHUNK_BYTES)
            except (OSError, HTTPException) as exc:
                raise unreachable(reason_of(exc)) from exc
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)
            if on_bytes is not None:
                on_bytes(written, total)
    if written < total:
        raise RunError(
            Code.DOWNLOAD_INCOMPLETE,
            f"download of {name} was cut short: {written} of {total} bytes from {shown}",
            model=name,
            url=shown,
            received=written,
            total=total,
        )
    return written


_WEB_PAGE = re.compile(rb"\s*<(!doctype|html|\?xml)", re.IGNORECASE)


def _is_web_page(path: str) -> bool:
    """A link to the page about the file (`…/blob/main/x.pth` on Hugging Face) answers
    200 like any other, and the page would be installed as the model."""
    with open(path, "rb") as file:
        return _WEB_PAGE.match(file.read(512)) is not None


def _not_a_model(name: str, url: str, reason: str) -> RunError:
    shown = public_url(url)
    return RunError(
        Code.DOWNLOAD_NOT_MODEL,
        f"no model {name} at {shown}: {reason}",
        model=name,
        url=shown,
        reason=reason,
    )


#: a stopped run leaves its copy running, the next one waits for it
_PLACING = threading.Lock()


def _place(source: str, models_dir: str) -> str:
    """Move a finished file into the models folder, whole or not at all: the copy
    across disks can fail half way, and `.part` is not a model name."""
    final = os.path.join(models_dir, os.path.basename(source))
    partial = f"{final}.part"
    with _PLACING, located(path=final):
        try:
            shutil.move(source, partial)
            os.replace(partial, final)
        except OSError as exc:
            # `shutil` names the file it was reading, and it is the models folder that failed
            del exc.filename
            raise
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    return final


def install_model(
    models_dir: str,
    name: str,
    url: str | None,
    on_bytes: ByteCallback | None = None,
) -> str:
    """Make sure `name` exists in `models_dir`; returns the installed path."""
    installed = find_installed(models_dir, name)
    if installed is not None:
        logger.info("download: %s already installed at %s, skipping", name, installed)
        return installed
    if not url:
        raise RunError(
            Code.MODEL_NOT_FOUND,
            f"model {name} is not in {models_dir} and there is no link to download it from",
            model=name,
            folder=models_dir,
        )
    os.makedirs(models_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reline_dl_") as tmp:
        dest = os.path.join(tmp, file_name(url) or name)
        download(name, url, dest, on_bytes)
        if _is_web_page(dest):
            raise _not_a_model(name, url, "the link opens a web page")
        if Path(dest).suffix.lower() in MODEL_SUFFIXES:
            return _place(dest, models_dir)
        # archive (or unknown payload): extract and hunt for the model file
        outdir = os.path.join(tmp, "extracted")
        try:
            extract(dest, outdir)
        except RunError as exc:
            if exc.code is not Code.ARCHIVE_INVALID:
                raise
            # its path is a temporary file: the user only knows the link
            raise _not_a_model(name, url, "neither a model nor an archive") from exc.__cause__
        found = find_model_in(outdir, name)
        if found is None:
            raise _not_a_model(name, url, "no such model in the archive")
        final = _place(found, models_dir)
        logger.info("download: %s extracted from %s -> %s", name, public_url(url), final)
        return final


def rewrite_upscale_models(nodes: list[dict], name: str, path: str) -> int:
    """Point every upscale node asking for `name` at the installed file."""
    count = 0
    for item in nodes:
        if not isinstance(item, dict):
            continue
        options = item.get("options")
        if isinstance(options, dict) and item.get("type") == "upscale" and options.get("model") == name:
            options["model"] = path
            count += 1
    return count


def normalize_options(options: Any) -> dict[str, Any]:
    return options if isinstance(options, dict) else {}
