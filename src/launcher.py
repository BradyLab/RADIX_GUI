"""Desktop launcher logic: start the Streamlit server without a console window.

Used by ``radix_launcher.pyw`` (what the desktop icon runs). Kept importable and
free of GUI code so the pieces can be unit-tested.

The installer writes ``%LOCALAPPDATA%\\RADIX\\config.json`` with the data folder
the user chose; the launcher turns it into the ``RADIX_DATA_DIR`` environment
variable that ``GUI.py`` reads for its default.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from src.config import DATA_DIR_ENV, MODEL_DIR_ENV

PREFERRED_PORT = 8501
CONFIG_ENV = "RADIX_CONFIG"  # overrides the config.json location (tests)
STARTUP_TIMEOUT_S = 120
LOCK_PORT = 8599  # held by the running launcher; a 2nd launch fails to bind it


def app_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def state_dir() -> Path:
    """Per-user folder for config.json and logs (outside the install folder)."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".radix")
    return Path(base) / "RADIX"


def config_path() -> Path:
    override = os.environ.get(CONFIG_ENV, "").strip()
    return Path(override) if override else state_dir() / "config.json"


def read_config(path: Path | None = None) -> dict:
    """Return the installer's config, or {} if missing/unreadable.

    Inno Setup writes the file in the system ANSI code page, so fall back to that
    when it isn't valid UTF-8 (e.g. an accented character in a username).
    """
    try:
        raw = (path or config_path()).read_bytes()
    except OSError:
        return {}
    for encoding in ("utf-8-sig", "mbcs" if sys.platform == "win32" else "latin-1"):
        try:
            data = json.loads(raw.decode(encoding))
            return data if isinstance(data, dict) else {}
        except UnicodeDecodeError, ValueError:
            continue
    return {}


def default_data_dir_fallback() -> Path:
    return Path.home() / "Documents" / "RADIX" / "data"


def build_env(config: dict, base_env: dict | None = None) -> dict:
    """Environment for the Streamlit child process."""
    env = dict(os.environ if base_env is None else base_env)
    data_dir = str(config.get("data_dir", "")).strip() or str(default_data_dir_fallback())
    env[DATA_DIR_ENV] = data_dir
    # Absolute, so the model is found regardless of the working directory.
    env.setdefault(MODEL_DIR_ENV, str(app_dir() / "model"))
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    return env


def ensure_data_dir(env: dict) -> Path:
    """Create the data folder on first run so the GUI never starts on a missing path."""
    path = Path(env[DATA_DIR_ENV])
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # the GUI shows its own guidance for an unusable folder
    return path


def acquire_instance_lock(port: int = LOCK_PORT) -> socket.socket | None:
    """Bind a localhost port for the life of this process; None if already held.

    Unlike a lock file this vanishes automatically if the launcher is killed.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
    except OSError:
        sock.close()
        return None
    return sock


def health_ok(port: int, timeout: float = 1.0) -> bool:
    """True if a Streamlit server answers its health endpoint on this port."""
    try:
        url = f"http://127.0.0.1:{port}/_stcore/health"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except OSError, ValueError:
        return False


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def pick_port(preferred: int = PREFERRED_PORT) -> int:
    """The preferred port if free, else any free port the OS hands out."""
    if port_free(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def streamlit_command(port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_dir() / "GUI.py"),
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--browser.gatherUsageStats",
        "false",
    ]


def _bind_to_job(proc: subprocess.Popen) -> None:
    """Windows: tie the child's lifetime to this process via a kill-on-close job.

    If the launcher is killed (Task Manager, logoff) the OS then also ends the
    server and its subprocesses, so nothing is left running invisibly.
    """
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_uint64)
            for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")
        ]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", _Basic),
            ("Io", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        return
    info = _Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle)))  # noqa: SLF001
    _JOBS.append(job)  # keep the handle open for the life of this process


_JOBS: list = []


def start_server(port: int, env: dict, log_path: Path) -> subprocess.Popen:
    """Start Streamlit with no console window, logging to ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")  # noqa: SIM115 - handed to the child process
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        streamlit_command(port),
        cwd=str(app_dir()),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        creationflags=flags,
    )
    _bind_to_job(proc)
    return proc


def wait_until_ready(port: int, proc: subprocess.Popen, timeout: float = STARTUP_TIMEOUT_S) -> bool:
    """Poll until the server is healthy; False if it exits or times out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        if health_ok(port):
            return True
        time.sleep(0.5)
    return False


def stop_server(proc: subprocess.Popen) -> None:
    """Terminate the server and anything it spawned (predict.py subprocesses)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
