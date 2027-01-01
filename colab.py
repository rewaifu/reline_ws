"""Google Colab entry point. Run from the checkout with %run colab.py."""

import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from google.colab import drive, output, userdata  # pyright: ignore[reportMissingImports]
from IPython.display import HTML, display  # pyright: ignore[reportMissingImports]


def supervise(commands):
    """Keep the same public address across restarts. Never replay a run."""
    children = {}
    delay = {key: 1 for key in commands}
    retry = {key: 0.0 for key in commands}
    started = {}
    try:
        while True:
            now = time.monotonic()
            for key, (command, log, options) in commands.items():
                proc = children.get(key)
                if proc is not None:
                    if proc.poll() is None:
                        continue
                    if now - started[key] > 60:
                        delay[key] = 1
                    print(f"Exit {proc.returncode}; retry in {delay[key]}s", file=log, flush=True)
                    del children[key]
                    retry[key] = now + delay[key]
                    delay[key] = min(30, delay[key] * 2)
                if now >= retry[key]:
                    children[key] = subprocess.Popen(
                        command, stdout=log, stderr=subprocess.STDOUT, **options,
                    )
                    started[key] = now
            time.sleep(1)
    finally:
        for proc in reversed(children.values()):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    drive.mount("/content/drive")
    root = Path(__file__).resolve().parent
    name = secrets.token_hex(8)
    host = f"{name}.kuma.pics"
    hosts = Path("/etc/hosts")
    lines = [line for line in hosts.read_text().splitlines() if not line.endswith(" # reline-colab")]
    for domain in ("krot.kuma.pics", "front.kuma.pics", host):
        lines.append(f"46.8.113.45 {domain} # reline-colab")
    hosts.write_text("\n".join(lines) + "\n")

    krot = Path("/content/krot")
    subprocess.run([
        "wget", "-q", "-O", krot,
        "https://github.com/umzi2/krot_fork/releases/download/v1.0.1/krot",
    ], check=True)
    krot.chmod(0o700)
    token = globals().get("KROT_ADMIN_TOKEN") or userdata.get("KROT_ADMIN_TOKEN")
    init = subprocess.run(
        [krot, "init", "--server", "krot.kuma.pics", "--admin-token", token],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if init.returncode:
        raise RuntimeError(f"krot init: код {init.returncode}. Проверьте KROT_ADMIN_TOKEN.")
    subprocess.run(["uv", "pip", "install", "--system", "--prerelease", "disallow", "-e", root], check=True)

    env = dict(os.environ, RELINE_ROOT="/content/drive/MyDrive", RELINE_PRESETS_DIR="Reline/configs")
    try:
        with urlopen("http://127.0.0.1:8000/health", timeout=1):
            raise RuntimeError("Порт 8000 уже занят. Остановите предыдущий запуск.")
    except URLError:
        pass
    with open("/content/uvicorn.log", "w") as server_log, open("/content/krot.log", "w") as tunnel_log:
        try:
            output.clear()
            panel = (root / "colab.html").read_text(encoding="utf-8")
            display(HTML(panel.replace("__HOST__", host).replace("__NODE_ID__", name)))
            supervise({
                "server": (
                    [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
                    server_log, {"cwd": root, "env": env},
                ),
                "tunnel": ([krot, "http", "8000", "--name", name], tunnel_log, {}),
            })
        except KeyboardInterrupt:
            output.clear()
            print("Колаб остановлен. Для новой ссылки снова запустите ячейку.")


if __name__ == "__main__":
    main()
