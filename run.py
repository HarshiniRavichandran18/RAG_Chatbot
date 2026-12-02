"""
Unified Application Launcher.

Starts the FastAPI backend server in a clean subprocess, waits until /health
responds, and launches the Gradio frontend UI on localhost.
"""

import subprocess
import sys
import time

import gradio as gr
import requests

from backend.config import BACKEND_HOST, BACKEND_PORT, FRONTEND_PORT
from frontend.app import build_ui


def _wait_for_backend(proc: subprocess.Popen, timeout_sec: int = 45) -> None:
    url = f"http://{BACKEND_HOST}:{BACKEND_PORT}/health"
    session = requests.Session()
    session.trust_env = False
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Backend process exited early with code {proc.returncode}."
            )
        try:
            resp = session.get(url, timeout=1)
            if resp.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Backend server did not become healthy at {url}")


def main() -> None:
    print(f"Starting FastAPI backend at http://{BACKEND_HOST}:{BACKEND_PORT} ...")
    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.api:app",
            "--host",
            BACKEND_HOST,
            "--port",
            str(BACKEND_PORT),
        ]
    )

    try:
        _wait_for_backend(backend_proc)
        print(
            f"Backend ready! Launching Gradio frontend at http://127.0.0.1:{FRONTEND_PORT} ..."
        )
        ui = build_ui()
        ui.launch(
            server_name="127.0.0.1",
            server_port=FRONTEND_PORT,
            theme=gr.themes.Soft(),
            show_error=True,
        )
    finally:
        backend_proc.terminate()
        try:
            backend_proc.wait(timeout=5)
        except Exception:
            backend_proc.kill()


if __name__ == "__main__":
    main()
