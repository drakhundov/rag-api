"""
Entry point of the search API (ragsuite.api).

    uv run rag-server [run]   # in the foreground (Ctrl+C stops it)
    uv run rag-server start   # in the background
    uv run rag-server status
    uv run rag-server stop

Host and port come from SERVER in `config.json`; the background server's PID file lives in RUN_DIR.
Like every entry point, the server logs to its own `LOGS_DIR/<date>_<time>.log`, uvicorn included.
"""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import uvicorn

from app_bootstrap import init_logs, setup_langsmith
from ragsuite.api import create_app
from ragsuite.core.config import load_conf

logger: logging.Logger = logging.getLogger(__name__)


def _pid_file() -> Path:
    with load_conf() as conf:
        return conf.paths.run_dir / "server.pid"


def _latest_log() -> Path | None:
    """The newest per-run log (init_logs names them <date>_<time>.log)."""
    with load_conf() as conf:
        logs = sorted(conf.paths.logs_dir.glob("????????_??????.log"))
    return logs[-1] if logs else None


def _url() -> str:
    with load_conf() as conf:
        return f"http://{conf.server.host}:{conf.server.port}"


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)  # Signal 0 only checks that the process exists.
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # Exists, but belongs to another user.
    return True


def _running_pid() -> int | None:
    """The background server's PID, or None; a PID file left by a dead process is removed."""
    pid_file = _pid_file()
    if not pid_file.is_file():
        return None
    pid = int(pid_file.read_text().strip())
    if _is_alive(pid):
        return pid
    pid_file.unlink()
    return None


def _is_healthy() -> bool:
    try:
        return httpx.get(f"{_url()}/health", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def run():
    """Serves the API in this process until it is interrupted."""
    init_logs()
    setup_langsmith()
    with load_conf() as conf:
        host, port = conf.server.host, conf.server.port
    logger.info("Serving the API on %s:%d", host, port)
    print(f"Serving the API at {_url()}. Press Ctrl+C to stop.")
    # log_config=None: uvicorn configures no handlers of its own, so its startup, shutdown and
    # access lines propagate to the root logger, i.e. into this run's log file.
    uvicorn.run(create_app(), host=host, port=port, log_config=None)


def start():
    """Starts `run` as a detached process and waits until it answers /health."""
    if (pid := _running_pid()) is not None:
        print(f"Server is already running (pid {pid}) at {_url()}")
        return
    with load_conf() as conf:
        proj_dir = conf.paths.proj_dir
        timeout = conf.server.wait_timeout_seconds
    pid_file = _pid_file()
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    # A new session, so the server outlives this command and the terminal's Ctrl+C. Its output
    # is discarded: everything worth keeping goes through logging into its own log file.
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run"],
        cwd=proj_dir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    pid_file.write_text(str(proc.pid))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pid_file.unlink(missing_ok=True)
            sys.exit(f"Server exited during startup (code {proc.returncode}); see {_latest_log()}")
        if _is_healthy():
            print(f"Server running at {_url()} (pid {proc.pid}); log: {_latest_log()}")
            return
        time.sleep(0.5)
    print(f"Server started (pid {proc.pid}) but isn't answering at {_url()} after {timeout} s; "
          f"see {_latest_log()}")


def stop():
    if (pid := _running_pid()) is None:
        print("Server is not running")
        return
    os.kill(pid, signal.SIGTERM)  # uvicorn shuts down gracefully on SIGTERM.
    with load_conf() as conf:
        deadline = time.monotonic() + conf.server.wait_timeout_seconds
    while _is_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    if _is_alive(pid):
        sys.exit(f"Server (pid {pid}) didn't stop; kill it with: kill -9 {pid}")
    _pid_file().unlink(missing_ok=True)
    print(f"Server stopped (pid {pid})")


def status():
    if (pid := _running_pid()) is None:
        print("Server is not running")
        return
    health = "healthy" if _is_healthy() else "not answering /health"
    print(f"Server running (pid {pid}) at {_url()}: {health}")


def main():
    """`rag-server`."""
    commands = {"run": run, "start": start, "stop": stop, "status": status}
    parser = argparse.ArgumentParser(description="Run the ragsuite search API.")
    parser.add_argument("command", nargs="?", choices=commands, default="run",
                        help="run in the foreground (default), or start/stop/status a background server")
    commands[parser.parse_args().command]()


if __name__ == "__main__":
    main()
