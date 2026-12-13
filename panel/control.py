"""Proxy client and process supervision for the panel.

The panel never touches llama-server directly. It reads and writes the proxy
at 127.0.0.1:8090 and starts or stops that proxy when asked.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import psutil

HOST = "127.0.0.1"
PORT = 8090
BASE = f"http://{HOST}:{PORT}"

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008


@dataclass
class Result:
    ok: bool
    data: dict | None = None
    error: str | None = None
    code: str | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def proxy_script() -> Path:
    return repo_root() / "tools" / "llama-autostart.mjs"


class ProxyClient:
    def __init__(self, timeout: float = 4.0):
        self.timeout = timeout
        self._child: subprocess.Popen | None = None
        self._start_lock = threading.Lock()

    # -- HTTP ------------------------------------------------------------

    def _request(self, path: str, method: str = "GET", payload: dict | None = None, timeout: float | None = None):
        url = f"{BASE}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
            body = response.read().decode("utf-8", "replace")
        return json.loads(body) if body else {}

    def state(self) -> Result:
        try:
            return Result(True, self._request("/control/state"))
        except urllib.error.HTTPError as error:
            return Result(False, error=f"proxy returned {error.code}")
        except Exception as error:
            return Result(False, error=_short(error))

    def healthy(self, timeout: float = 1.5) -> bool:
        try:
            payload = self._request("/health", timeout=timeout)
            return payload.get("status") == "ok" and payload.get("proxy") is True
        except Exception:
            return False

    def load(self, model_id: str, force: bool = False) -> Result:
        suffix = "?force=1" if force else ""
        try:
            return Result(
                True, self._request(f"/control/load{suffix}", "POST", {"model": model_id}, timeout=1200)
            )
        except urllib.error.HTTPError as error:
            return Result(
                False,
                error=_http_message(error),
                code="busy" if error.code == 409 else None,
            )
        except Exception as error:
            return Result(False, error=_short(error))

    def set_backend(self, name: str) -> Result:
        try:
            return Result(
                True, self._request("/control/backend", "POST", {"backend": name}, timeout=10)
            )
        except urllib.error.HTTPError as error:
            return Result(False, error=_http_message(error))
        except Exception as error:
            return Result(False, error=_short(error))

    def unload(self, force: bool = False) -> Result:
        suffix = "?force=1" if force else ""
        try:
            return Result(True, self._request(f"/control/unload{suffix}", "POST", {}, timeout=180))
        except urllib.error.HTTPError as error:
            return Result(False, error=_http_message(error))
        except Exception as error:
            return Result(False, error=_short(error))

    def log(self, lines: int = 200) -> str:
        try:
            return self._request(f"/control/log?lines={lines}").get("text", "")
        except Exception as error:
            return f"(log unavailable: {_short(error)})"

    def key(self) -> dict:
        try:
            return self._request("/control/key")
        except Exception:
            return {"key": None, "file": None}

    # -- supervision -----------------------------------------------------

    def port_owner(self) -> str | None:
        """'proxy', 'foreign', or None when nothing answers on the port."""
        try:
            payload = self._request("/health", timeout=1.5)
        except urllib.error.HTTPError:
            return "foreign"
        except Exception:
            return None
        return "proxy" if payload.get("proxy") is True else "foreign"

    def start(self) -> Result:
        with self._start_lock:
            return self._start_locked()

    def _start_locked(self) -> Result:
        if self.healthy():
            return Result(True, {"already": True})
        owner = self.port_owner()
        if owner == "foreign":
            return Result(
                False,
                error="port 8090 is used by another program. Close it, then press Start proxy.",
            )
        node = shutil.which("node")
        if not node:
            return Result(False, error="node was not found on PATH")
        script = proxy_script()
        if not script.exists():
            return Result(False, error=f"proxy script missing: {script}")
        log_path = repo_root() / "logs" / "panel-proxy.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(log_path, "a", encoding="utf-8")
        try:
            self._child = subprocess.Popen(
                [node, str(script)],
                cwd=str(repo_root()),
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW | DETACHED_PROCESS,
                close_fds=True,
            )
        except Exception as error:
            return Result(False, error=_short(error))
        finally:
            handle.close()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.healthy():
                return Result(True, {"started": True})
            time.sleep(0.4)
        return Result(False, error="the proxy did not answer within 30 seconds")

    def stop(self) -> Result:
        try:
            self._request("/shutdown", "POST", {}, timeout=5)
        except Exception:
            pass
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if not self.healthy(0.8):
                return Result(True, {"stopped": True})
            time.sleep(0.4)
        return Result(False, error="the proxy is still running; check its terminal window")


def runtime_info(state: dict | None) -> dict:
    """Process and system memory that the proxy does not report."""
    info = {"systemTotalGiB": None, "systemAvailableGiB": None, "childRssGiB": None, "childCpuPct": None}
    try:
        memory = psutil.virtual_memory()
        info["systemTotalGiB"] = memory.total / 2**30
        info["systemAvailableGiB"] = memory.available / 2**30
    except Exception:
        pass
    pid = (state or {}).get("childPid")
    if pid:
        try:
            process = psutil.Process(pid)
            info["childRssGiB"] = process.memory_info().rss / 2**30
            info["childCpuPct"] = process.cpu_percent(interval=None)
        except Exception:
            pass
    return info


def _http_message(error: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(error.read().decode("utf-8", "replace"))
        message = body.get("error", {}).get("message")
        if message:
            return message
    except Exception:
        pass
    return f"proxy returned {error.code}"


def _short(error: Exception) -> str:
    text = str(error)
    if isinstance(error, urllib.error.URLError):
        reason = getattr(error, "reason", None)
        if reason:
            text = str(reason)
    return text or error.__class__.__name__


def find_llama_pids() -> list[int]:
    """Orphan llama-server processes, used to confirm a clean shutdown."""
    pids = []
    for process in psutil.process_iter(["name"]):
        try:
            if (process.info.get("name") or "").lower().startswith("llama-server"):
                pids.append(process.pid)
        except Exception:
            continue
    return pids


STARTUP_NAME = "llama-panel.cmd"


def startup_dir() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def startup_path() -> Path:
    return startup_dir() / STARTUP_NAME


def startup_enabled() -> bool:
    return startup_path().exists()


def set_startup(enabled: bool) -> Result:
    target = startup_path()
    try:
        if enabled:
            target.parent.mkdir(parents=True, exist_ok=True)
            root = repo_root()
            target.write_text(
                "@echo off\r\n"
                f'cd /d "{root}"\r\n'
                'start "" pythonw -m panel\r\n',
                encoding="utf-8",
            )
        elif target.exists():
            target.unlink()
        return Result(True, {"enabled": enabled})
    except Exception as error:
        return Result(False, error=_short(error))

