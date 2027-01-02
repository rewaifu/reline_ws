# reline_ws

WebSocket runner for [reline](https://github.com/rewaifu/reline) image pipelines.
A client (the [reline-web](https://github.com/rewaifu/reline_web) UI) sends a
pipeline config and receives a stream of detailed progress events until the run
is done, cancelled or failed.

The wire protocol is specified in the frontend repository: **`WS_API.md`**.

## Google Colab

Откройте [Reline.ipynb](Reline.ipynb) в Colab и запустите ячейку.
Токен Krot уже указан в блокноте. Ячейка загружает ветку `v2`.
Ссылка на редактор даёт доступ к запущенному серверу и файлам, держите её в секрете.

В `Мой диск/Reline/configs` редактор записывает `user-*.json` (пресеты)
и `draft.json` (последние правки). Для каждого валидного конфига появляется
второй файл с тем же именем в `pipelines/`, готовый для `start.pipeline`.
При открытии редактор показывает черновик. Стек из браузера остаётся, только если
в нём есть правки новее, которых ещё нет ни на одном диске. Открытая вкладка, пока
она на экране, проверяет список пользовательских пресетов каждые 5 секунд.
Встроенные пресеты остаются в редакторе. Для старых пресетов один раз откройте
редактор по ссылке из ячейки. Конфиги с ошибками нужно исправить там же.
Панель `/panel` обновляется каждые 2 секунды и запускает сохранённый `pipeline`.
Если в папке результата уже есть файлы, новые сохраняются рядом, в `output_1`, а с
галочкой «Пропускать готовые страницы» в ту же папку добавляются недостающие.
Клиентские хуки `prepare` и `beforeRun` при запуске из панели не выполняются.

Если процесс сервера или туннеля завершается, ячейка запускает его снова
с задержкой от 1 до 30 секунд. При падении сервера прерванное задание нужно
запустить заново. Логи: `/content/uvicorn.log`, `/content/krot.log`.
Остановка ячейки или отключение среды Colab завершает работу.

## Install and run

```bash
uv venv
uv pip install -e .
.venv/bin/python app.py --root /data --models weights   # or plain uvicorn:
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
```

`uv sync` instead of the first two lines installs exactly the versions in `uv.lock`;
`uv pip install -e .` takes the newest ones that fit.

Launch parameters — where this machine reads and writes:

| Flag        | Environment          | Default           | Meaning                                                          |
| ----------- | -------------------- | ----------------- | ---------------------------------------------------------------- |
| `--root`    | `RELINE_ROOT`        | *(unset)*         | existing folder, the base for every relative path in a config    |
| `--models`  | `RELINE_MODELS_DIR`  | `/content/models` | where `download` installs models and installed ones are searched |
| `--host`    | `RELINE_HOST`        | `0.0.0.0`         | interface to bind                                                |
| `--port`    | `RELINE_PORT`        | `8000`            | port to bind                                                     |
| `--cache-dir` | `RELINE_CACHE_DIR` | `~/.cache/reline_ws` | where the runner keeps what it fetched for clients (the model list) |
| *(env only)* | `RELINE_MODELS_DB_URL` | `https://mdb.yor.ovh/v1/files` | the model database address; empty = no network, serve the disk copy only |
| `--presets-dir` | `RELINE_PRESETS_DIR` | *(unset)* | folder for the presets saved in the UI (relative = under `--root`); unset = the runner stores none |
| `--ws-ping-timeout` | `RELINE_WS_PING_TIMEOUT` | `60` | seconds a WebSocket may ignore the server's ping before it is closed (uvicorn's own default is 20) |
| *(env only)* | `RELINE_CORS_ORIGINS` | `*` | origins allowed to read `GET /health` from a browser |
| `--no-proxy-headers` | —           | off               | ignore `X-Forwarded-*` instead of trusting a local proxy         |

`GET /health` reports them back (`"root"`, `"models"`, `"presets"`, and `"model_db"` — how
many models are known, when they were fetched, the last error), so which folder
a deployment is using is one curl away. `"env"` adds what it runs on: versions of
Python, torch, reline, pepeline, resselt, and whether there is a GPU.

One run at a time across all connections (GPU-bound work): a second `start`
answers `error {"worker busy"}`.

## When something fails

A failure must neither hang the runner nor reach the user as noise like `'nope'`. Whatever a
worker thread raises leaves it as an `errors.RunError`, and the client gets it as `failure` in the
`done` (a run) or `error` (a request) frame:

| Field    | What it is                                                                                   |
| -------- | -------------------------------------------------------------------------------------------- |
| `code`   | a stable name (`no_permission`, `cuda_unavailable`, `model_invalid`…): the UI translates it and says what to do |
| `params` | what that text needs: the folder, the model, the HTTP status                                 |
| `at`     | the node — numbered as in the config the user sees, switched-off ones included — the image, how far the run got |
| `detail` | the original traceback                                                                       |
| `env`    | the same as on `/health` (runs only)                                                         |

The table of codes is in `WS_API.md`. The log says the same in one line, with the traceback under it:

```
INFO:     runs on version 0.2.0, python 3.14.10, platform macOS-26.6-arm64, reline 1.5.3, …, device cpu
INFO:     run 5f0a2c51d7be started: folder_reader > upscale > folder_writer | cleandir
ERROR:    run 5f0a2c51d7be failed after 3.1s [no_permission]: no permission: /data/out (nodes[2] folder_writer, image ch01/003, 2/40 done)
```

What does not stop the run — pages nobody could read, files `cleandir` could not remove, PSDs that
did not work out — is sent as it happens, a `warning` frame in the same shape. `done.warnings` has
them all once more.

Two rules for whoever changes this code:

* call third-party code through `errors.in_worker` / `errors.located`, never under a bare
  `except Exception`: `reline` without CUDA raises a plain `BaseException`, and a Rust panic in
  `pepeline` (a full disk, a folder without write permission) is not an `Exception` either. Both used
  to end the job without a `done` and leave the server `busy` until a restart;
* a new code goes to `errors.Code`, to the table in `WS_API.md` and, as text, to the UI. One that is
  already out is never renamed: older clients know it by name.

What is refused before anything runs: an upscale this machine may not do (before its model is
downloaded), an empty path (joined onto `--root` it would *be* the root), a preprocessor this version
does not know, a chain without a reader or a writer, two of either in a row, a writer above the
first reader, a path under a root that is not there (most likely its disk is not mounted), a reader
folder that is not there (unless an archive or an earlier writer makes it), an output folder that is
the folder of the images, however the two paths are written, and `cleandir` on a folder that holds
the root, the models, the saved presets or the images the run is about to read (links are followed).

An output folder that has files in it and is not emptied by `cleandir` is left alone: the result goes
to the first free of `output_1`, `output_2`…, and the user gets a warning. Two are written into as
they are: the root itself, and the folder of a writer with `skip_ready`, which makes only the pages
that are not there yet. Reading and unpacking a folder skip whatever the same config writes inside
it, the numbered folders included.

Everything else that can refuse a run — not one image that opens, no folder of PSD sources, an
unknown option, a broken model, an output folder that cannot be made — comes after the downloads and
the unpacking but before `cleandir`, wherever the config puts it. A refused run leaves the previous
result where it was and makes no output folders; a model it has downloaded and an archive it has
unpacked stay. A wrong value of an option may show only on the first image, when the folder is
already emptied.

## Presets

With `RELINE_PRESETS_DIR` set, the presets a user saves in the UI are kept as files in that folder
(`config_list` / `config_read` / `config_write` / `config_delete`, see `WS_API.md`): one JSON file
per preset, written atomically, the folder created on the first write. The stack on the screen is
kept there too, as `draft.json`, and what of each file can be run goes to `pipelines/`. Without the
folder `config_list` answers `enabled: false` and the UI says the runner stores nothing. While the
folder of `RELINE_ROOT` is missing (its disk is not mounted), all four answer `drive_not_mounted`.

## Keeping the event loop free

A blocked event loop answers nothing — no `echo`, no `ls`, no new connection — and a client cannot
tell it from a dead server, so it drops the socket exactly when a run starts. Everything heavy
(building the pipeline, which loads the models; reading, processing, writing images; unpacking
archives) therefore runs in worker threads. If something still blocks the loop for more than three
seconds the log says so (`event loop was blocked for N s`) — that line names the bug.

## Model list

The list of downloadable upscale models comes from the model database
(`https://mdb.yor.ovh/v1/files`). The **runner** fetches it, not the browser: whether
that address is reachable depends on where the machine lives, and that should be a
property of the deployment, not of whoever opens the UI.

* at launch the last good copy is read from `<cache dir>/models-db.json` and a
  refresh starts in the background (startup never waits for the database);
* every good answer is written to disk atomically, so a restart without a network
  still has a list;
* the `models` method answers `{files, fetched_at, stale}`. A copy older than 10
  minutes is refreshed first; `{"refresh": true}` asks for a fresh one (honoured at
  most every 30 s); when the database cannot be reached the old copy is served with
  `stale: true`, and with no copy at all the answer is an `error`.

## Path bases

A deployment sets its bases once, at launch; the UI only has to know the
address. A client *may* still override either one per run.

| Field     | Sent by       | Meaning                                                                    |
| --------- | ------------- | -------------------------------------------------------------------------- |
| `root`    | `start`, `ls` | base for every node path, the configs folder and a relative `models`; remembered per connection |
| `models`  | `start`       | folder downloads land in and installed models are searched in               |
| `configs` | `start`       | folder behind `config_list/read/delete`                                     |

Rules, in one place (`pipeline.resolve_path`, `session.py`):

- absent → paths are used exactly as written, which keeps every existing config
  (absolute paths) working;
- absolute, or already under `root` → left untouched, so re-running a resolved
  config never doubles the base;
- otherwise → `join(root, path)`, so a portable config can say `"path": "src"`
  and run from any folder.

`models` is the second base: a relative value (`--models weights` under
`--root /data`) means `/data/weights`, and the per-run `models` field behaves the
same way. Nothing about paths is mandatory.

An upscale node is resolved the same way, with one distinction: the wire format
has no `is_own_model` flag, so `pipeline.looks_like_model_path` decides. A bare
name (`4x_fake`) is a download request and waits for its `download`
preprocessor; a path or a file name with a model extension is resolved against
`root` (an absolute mount path from an old config is left as it is).

## Behind a proxy (the 502 hunt)

The client speaks WebSocket; a proxy in front must pass the upgrade through and
must not buffer or time out mid-run. In order:

1. **Is the origin alive?** `curl -i http://127.0.0.1:8000/health` on the
   server. `200 {"ok": true, "version": …}` means the app is up. A `502` (or a
   refused connection) for *every* path — `/health` included — cannot come from
   this app: the process is down, or the proxy dials the wrong port/host. A
   plain `GET /run` answers `404`: the route accepts only the WebSocket upgrade.
2. **Why did it die?** the uvicorn log is the only witness (a missing
   `reline`/`torch`, a `download` preprocessor with a dead URL, an OOM kill, or
   a notebook/container session that ended — that last one looks exactly like a
   502 on every path).
3. **Is it listening where the proxy dials?** `ss -ltnp | grep 8000`.
   `--host 127.0.0.1` is invisible from another container; use `0.0.0.0` and
   start with `--proxy-headers --forwarded-allow-ips='*'` when a proxy is in
   front.
4. **Does the proxy upgrade?** nginx:
   ```nginx
   location /run {
       proxy_pass http://127.0.0.1:8000;
       proxy_http_version 1.1;
       proxy_set_header Upgrade $http_upgrade;
       proxy_set_header Connection "upgrade";
       proxy_read_timeout 3600s;   # a run may be longer than the 60 s default
       proxy_buffering off;
   }
   ```

   Apache 2.4.47+:

   ```apache
   ProxyPass /run ws://127.0.0.1:8000/run upgrade=websocket
   ProxyPassReverse /run ws://127.0.0.1:8000/run
   ```

   Without the upgrade bits the handshake fails while `/health` keeps working —
   the two probes together say whether to look at the process or at the proxy.

The client sends `echo` every 5 s and gives up after 45 s of silence, so any
idle timeout the proxy applies is reset by traffic.

### When the tab goes away

A client that vanishes mid-run (closed tab, dropped tunnel, restarted proxy) is
an ordinary event, not a crash. The first failed write unsubscribes the
connection; the run keeps going detached and keeps the busy gate. The log gets
one line and nothing else:

```
INFO:     client detached: run continues (write failed: WebSocketDisconnect)
```

No `run … failed` line — a dead socket is not a broken pipeline — and no
`done` frame to a socket nobody is reading. The last 100 outcomes are kept, so a
client that dropped at 99 % can still read its own via `status {run_id}`. A
reconnect is `status` → `attach {run_id}`.

A client that dropped before `accepted` does not know whether its `start` got
through, and repeats it. To make that safe it numbers the run itself
(`start {pipeline, run_id}`): a number the runner knows starts nothing, the answer
is `accepted` and then the frames of that run — or its `done` at once when it is
over. Without a number a repeat is a new run, and while the old one lives it earns
`worker busy {run_id}` naming the run to attach to. A *real* failure on a live socket is still loud:
traceback in the log, `done {ok: false, error, failure}` on the wire.

### Reading the public answer

Two commands, one on the server and one outside, place the fault:

```bash
# on the server
curl -s -o /dev/null -w 'local %{http_code}\n' http://127.0.0.1:8000/health
# from anywhere
curl -s -o /dev/null -w 'public %{http_code}\n' https://<host>/health
```

| local | public | meaning |
| --- | --- | --- |
| refused | — | uvicorn is not running; read its log (import error, OOM, dead session) |
| 200 | `404` with a short text body from the *tunnel* itself | the tunnel is no longer registered for that host — it was restarted or its session ended, so the hostname is gone. Start the tunnel again (a quick tunnel hands out a **new** hostname: update the address in the UI) |
| 200 | `502` / `504` | the tunnel is up, its origin is not: wrong port, `127.0.0.1` instead of `0.0.0.0`, or a dead process on the other side |
| 200 | `200` on `/health`, WebSocket still fails | only the upgrade path is broken — see the proxy config above |

Note that a `404` from the tunnel is not the app's `404`: FastAPI answers a
plain `GET /run` with its own `{"detail":"Not Found"}` JSON, while a dead
hostname answers a short `text/plain` line without JSON.

## Layout

```
app.py                     uvicorn entry point (thin shim over the package)
colab.py, colab.html       the notebook: server, tunnel and the page with the panel
src/reline_ws/
  server.py                FastAPI app, the `/run` and `/panel` endpoints
  panel.py                 `/panel`: lists the saved configs and runs one of them
  session.py               per-connection state + method routing table
  modeldb.py               the model list: fetch, disk copy, refresh rules
  runs.py                  server-wide run registry (attach/status, 5-min retain)
  protocol.py              envelope `{m, id, d}`: pack/unpack, payload builders
  errors.py                named failures: codes, classification, `in_worker`
  environment.py           versions and device, for `/health` and failed runs
  progress.py              bar windows, stage/rate/ETA accounting, throttling
  pipeline.py              config split, node plan, the image loop
  postprocess.py           PSD pass over a writer's output
  preprocess/
    __init__.py            orchestration + progress of the preprocess section
    models.py              model install / download / archive search
    archives.py            patool extraction (recursive, safe ordering)
  handlers/
    run.py                 version / start / stop / status / attach and the run job
    fs.py                  ls (path autocompletion)
    configs.py             config_list / config_read / config_delete
    model_db.py            models (the model list)
  gate.py                  the exclusive-run gate
  patches.py               fixes for upstream bugs (see below)
tests/                     script tests, `python tests/run.py`
```

Every module owns one concern: `protocol` never touches a socket, `session`
never does filesystem work, handlers never compute percentages, and the
pipeline never knows how the bar is drawn.

## Tests

```bash
.venv/bin/python tests/run.py            # everything (no pytest needed)
.venv/bin/python tests/test_progress.py  # one file
```

`test_e2e_ws.py` starts a real uvicorn server, runs a real
`folder_reader → level → folder_writer` pipeline over a WebSocket and checks the
frames the UI consumes — including the invariant that a failed run never ends
in a successful `done`.

## Efficiency notes

Findings of the review that shaped the code:

* **One thread hop per image, not per node.** The old loop called
  `asyncio.to_thread` for every (image, node) pair; a 6-node pipeline over 1000
  images paid 5000 handoffs. A group now runs in one worker call, with the
  worker measuring each node so the progress frame can still name the node that
  actually costs time.
* **The reader stays lazy.** `len(iterator)` gives the image count without
  decoding a file, so `total` (and therefore the ETA) is known before the first
  image is processed.
* **`ls` uses one `os.scandir` pass** (entry type comes from the dirent, no
  stat per name) and runs in a worker thread, so a slow network path cannot
  stall the socket — `echo` is answered on time even during a lookup.
* **Progress frames are throttled** to 5/s with a monotone percent, which caps
  the stream at well under 1 KiB/s no matter how many images a run has.
* **Binary payloads keep their types.** The pipeline config travels as a
  MessagePack structure (it used to be a JSON string inside the frame, i.e.
  double-encoded); the config is ~30% smaller on the wire and the server no
  longer parses JSON for every start.
* **The busy flag is released in a `finally`.** It used to leak: an exception
  in the job (or a client that vanished mid-run) left the server permanently
  "busy" until a restart — first any exception, later still the ones that are
  not an `Exception` (see [When something fails](#when-something-fails)).
* **A failed run can no longer report success.** The old job sent `error` and
  then `done {ok: true}`, which made the UI replace the error it had just shown.
* **Disabled nodes are not executed.** The UI marks them with `meta.disabled`;
  the runner now honours it (before, a switched-off node still ran).
* **A run that cannot write is refused, not reported green.** A chain with no
  writer (or with its only writer switched off) used to read and process every
  image and then send `done {ok: true}` while nothing reached the disk — the
  report behind this fix was "I press start and nothing happens". Now the run
  fails up front with `pipeline has no writer: nothing would be written`, the
  same way for a chain with no reader and for an entirely empty config.
* **A reader folder that is not mounted is named.** Upstream `_scandir` logs
  the `OSError` and returns an empty list, so a path visible in the UI but
  missing on the runner finished with zero images and a green `done`. The
  folder is checked at the start and after unpacking (it may come out of an
  archive) and the error carries the resolved path.
* **Only files with the extension of an image are read.** Upstream tries every file of
  the folder: one page with three text files was counted as "0 / 4", and a large archive
  next to the pages was read as a whole only to be given up. The other files are named in
  a `files_skipped` warning.
* **Zero images is a failure.** If every reader of a pipeline comes up empty —
  no files, or none that can be read — the run ends with `no_images` or
  `images_unreadable` instead of a success over nothing.
* **Downloads report bytes and speed** through a streaming copy, so a 300 MB
  model shows real progress instead of a frozen stage. A model gets its name in
  the models folder only when all of it is there: a download that was cut short
  used to count as installed on every later run.

## Upstream patches

`patches.py` replaces two methods that kept a run from ever ending. They are applied
once by `server.create_app()` and covered by the tests; each can go away when
upstream fixes it.

* `reline`, `ImageIterator.__next__`: the cursor does not advance when a file fails
  to decode, so `next()` returns `None` forever and the loop spins on one broken
  image. The patch also remembers those files, so the run can name the pages it had
  to skip.
* `resr`, `MaxTileSize.split`: with the `max` tiler a lack of video memory halves
  the tile, and the next attempt starts from the full size again — forever. The
  patch keeps the smaller size, for this image and every next one, and fails the run
  with `out_of_memory` when there is nothing left to halve.
