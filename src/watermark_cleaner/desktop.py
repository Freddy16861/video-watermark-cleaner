"""Fremover as a desktop app: the local service runs in this process and its page is shown in
a native window (WebView2, built into Windows 10/11). Closing the window stops everything.

Started by Fremover.exe in the release (runtime\\pythonw.exe -m watermark_cleaner.desktop), or
from source with `python -m watermark_cleaner.desktop`. A second start brings the open window
to the front instead of starting another copy.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.request
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import paths

STATE_DIR = paths.PROJECT_ROOT / ".local-server"
LOCK_FILE = STATE_DIR / "desktop.lock"
INFO_FILE = STATE_DIR / "desktop.json"
LOG_FILE = STATE_DIR / "desktop.log"
PREFERRED_PORT = 8615
APP_ID = "Freddy.Fremover"
LOGGER = logging.getLogger("fremover.desktop")

LOADING = """<!doctype html><html><head><meta charset="utf-8"><style>
:root{color-scheme:light dark}
html,body{height:100%;margin:0}
body{display:grid;place-items:center;background:#f5f5f0;color:#202a27;
     font-family:"Segoe UI","Microsoft YaHei",sans-serif}
@media (prefers-color-scheme:dark){body{background:#111816;color:#e9eee8}.mark{color:#9ad7ad}}
.box{text-align:center}.mark{font-size:44px;font-weight:700;color:#206747;letter-spacing:-1px}
p{margin:10px 0 0;font-size:14px;opacity:.7}
</style></head><body><div class="box"><div class="mark">F. Fremover</div>
<p id="t">Starting…</p></div>
<script>if((navigator.language||"").toLowerCase().startsWith("zh"))document.getElementById("t").textContent="正在启动…";</script>
</body></html>"""


def _setup_logging() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    if sys.stdout is None or sys.stderr is None:   # pythonw: no console, keep stray prints in the log
        stream = open(LOG_FILE.with_suffix(".out.log"), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream


def _message(text: str) -> None:
    """A Windows message box: the only way to tell the user something before the window exists."""
    LOGGER.error(text)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "Fremover", 0x10)
    else:
        print(text, file=sys.stderr)


# -- one copy at a time ----------------------------------------------------------------------

def _take_lock():
    """Hold an exclusive lock for the life of the process; None if another copy holds it."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK_FILE, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _show_running_copy() -> bool:
    try:
        port = json.loads(INFO_FILE.read_text(encoding="utf-8"))["port"]
        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/desktop/show", data=b"", method="POST")
        urllib.request.urlopen(request, timeout=5).close()
        return True
    except Exception:  # noqa: BLE001 - the other copy may still be starting
        return False


def _free_port() -> int:
    for port in (PREFERRED_PORT, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return sock.getsockname()[1]
    raise RuntimeError("no free port")


# -- the app -----------------------------------------------------------------------------------

def run() -> int:
    _setup_logging()
    lock = _take_lock()
    if lock is None:
        for _ in range(20):   # the other copy may still be starting its service
            if _show_running_copy():
                return 0
            time.sleep(0.5)
        _message("Fremover 已经在运行。\nFremover is already running.")
        return 0

    if sys.platform == "win32":   # own taskbar button and icon instead of Python's
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)

    import uvicorn
    import webview

    from .i18n import tr
    import importlib

    web = importlib.import_module(".web.app", __package__)   # the module; web/__init__ exports the FastAPI object as "app"

    port = _free_port()
    config = uvicorn.Config(web.app, host="127.0.0.1", port=port, log_config=None, access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="uvicorn", daemon=True)
    thread.start()
    INFO_FILE.write_text(json.dumps({"pid": os.getpid(), "port": port}), encoding="utf-8")
    LOGGER.info("service on port %s", port)

    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    window = webview.create_window("Fremover", html=LOADING, width=1320, height=900, min_size=(860, 600),
                                   background_color="#f5f5f0", text_select=True)

    def show() -> None:
        window.restore()
        window.show()
        window.on_top = True
        window.on_top = False

    web.DESKTOP_SHOW = show

    def closing() -> bool:
        if web.JOBS.busy():
            return window.create_confirmation_dialog(
                "Fremover", tr("还有去水印任务没完成，关闭窗口会中止它们。确定关闭吗？"))
        return True

    window.events.closing += closing

    def load_when_ready() -> None:
        url = f"http://127.0.0.1:{port}/"
        deadline = time.monotonic() + 120
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.1)
        if not server.started:
            _message(f"Fremover 的本地服务没能启动，日志：{LOG_FILE}\n"
                     f"The local service didn't start. Log: {LOG_FILE}")
            window.destroy()
            return
        window.load_url(url)

    icon = paths.PROJECT_ROOT / "fremover.ico"   # the release; from source: scripts/assets
    if not icon.is_file():
        icon = paths.PROJECT_ROOT / "scripts" / "assets" / "fremover.ico"
    storage = paths.USER_DATA_DIR / "webview"   # keeps the page's preferences between runs
    storage.mkdir(parents=True, exist_ok=True)
    webview.start(load_when_ready, gui="edgechromium", private_mode=False, storage_path=str(storage),
                  icon=str(icon) if icon.is_file() else None)

    LOGGER.info("window closed, stopping")
    server.should_exit = True
    thread.join(timeout=10)
    INFO_FILE.unlink(missing_ok=True)
    return 0


def main() -> int:
    try:
        return run()
    except Exception as exc:  # noqa: BLE001 - pythonw has nowhere else to report it
        logging.getLogger("fremover.desktop").exception("desktop start failed")
        _message(f"Fremover 启动失败：{exc}\n日志：{LOG_FILE}\n\nFremover failed to start: {exc}")
        return 1


if __name__ == "__main__":
    code = main()
    sys.stdout and sys.stdout.flush()
    os._exit(code)   # don't wait for job threads still running when the window was closed
