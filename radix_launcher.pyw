"""RADIX desktop launcher (what the desktop icon runs; .pyw = no console window).

Starts the Streamlit server in the background, opens the browser, and shows a
small window. Closing that window (or pressing Quit) stops the server, so
nothing keeps running invisibly. Launching again while RADIX is already running
just reopens the browser tab.
"""

import json
import sys
import threading
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import launcher  # noqa: E402

LOG_NAME = "radix.log"
RUNNING_NAME = "running.json"  # {"port": N}; lets a 2nd launch reuse the server


def _url(port: int) -> str:
    return f"http://localhost:{port}"


def _already_running() -> int | None:
    try:
        port = int(json.loads((launcher.state_dir() / RUNNING_NAME).read_text())["port"])
    except OSError, ValueError, KeyError, TypeError:
        return None
    return port if launcher.health_ok(port) else None


def _wait_for_running(timeout: float = launcher.STARTUP_TIMEOUT_S) -> int | None:
    """A 2nd launch while the 1st is still starting: wait for its server to be up."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        port = _already_running()
        if port:
            return port
        time.sleep(0.5)
    return None


def main() -> int:
    lock = launcher.acquire_instance_lock()
    if lock is None:  # RADIX is already running (or still starting): just open it
        running = _wait_for_running()
        if running:
            webbrowser.open(_url(running))
        return 0

    config = launcher.read_config()
    env = launcher.build_env(config)
    launcher.ensure_data_dir(env)
    state = launcher.state_dir()
    log_path = state / LOG_NAME
    port = launcher.pick_port()
    proc = launcher.start_server(port, env, log_path)

    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError:  # no tkinter: run headless until the server exits
        if launcher.wait_until_ready(port, proc):
            webbrowser.open(_url(port))
            proc.wait()
        return 0

    root = tk.Tk()
    root.title("RADIX")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=16)
    frame.pack()
    status = tk.StringVar(value="Starting RADIX… (first start can take a minute)")
    ttk.Label(frame, textvariable=status, wraplength=320).pack(anchor="w")
    buttons = ttk.Frame(frame)
    buttons.pack(fill="x", pady=(12, 0))
    open_btn = ttk.Button(
        buttons, text="Open RADIX", state="disabled", command=lambda: webbrowser.open(_url(port))
    )
    open_btn.pack(side="left")

    def quit_app() -> None:
        launcher.stop_server(proc)
        try:
            (state / RUNNING_NAME).unlink()
        except OSError:
            pass
        root.destroy()

    ttk.Button(buttons, text="Quit RADIX", command=quit_app).pack(side="right")
    root.protocol("WM_DELETE_WINDOW", quit_app)

    def boot() -> None:
        ok = launcher.wait_until_ready(port, proc)

        def done() -> None:
            if ok:
                state.mkdir(parents=True, exist_ok=True)
                (state / RUNNING_NAME).write_text(json.dumps({"port": port}))
                status.set("RADIX is running in your browser.\nClose this window to quit RADIX.")
                open_btn.config(state="normal")
                webbrowser.open(_url(port))
            else:
                status.set(f"RADIX failed to start. See the log:\n{log_path}")

        root.after(0, done)

    threading.Thread(target=boot, daemon=True).start()
    root.mainloop()
    launcher.stop_server(proc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
