"""Local demo launcher. Run with --check for a browser-free smoke test."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser

import requests

ROOT = Path(__file__).resolve().parent
REV = "476a07cb076398331b1dbdfa1706cc2560f5b325"
HOST = "127.0.0.1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def models():
    print("[3/4] Checking trained models...", flush=True)
    files = json.loads((ROOT / "application/model_sha256.json").read_text())
    for name, expected in files.items():
        dest = ROOT / "local_models" / name
        if dest.exists():
            if digest(dest) != expected:
                raise RuntimeError(f"Unexpected model file: {dest}. Back it up and move it before retrying.")
            continue
        print("Downloading", name, flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        url = f"https://huggingface.co/canaus821/IntentBot/resolve/{REV}/{name}"
        with requests.get(url, stream=True, timeout=(30, 240)) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        if digest(tmp) != expected:
            raise RuntimeError(f"Download verification failed for {name}. Retry the launcher.")
        tmp.rename(dest)


def port(preferred):
    with socket.socket() as s:
        try:
            s.bind((HOST, preferred))
        except OSError:
            s.bind((HOST, 0))
        return s.getsockname()[1]


def wait_ready(process, url):
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError(f"Startup failed for {url}. See messages above.")
        try:
            response = requests.get(url, timeout=2)
            if response.ok:
                return response
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Startup timed out: {url}")


def main():
    os.chdir(ROOT)
    models()
    if "--models-only" in sys.argv:
        return
    hosted = "--hosted" in sys.argv
    if hosted:
        # Shared demos only use the visitor's explicit session connection.
        for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
            os.environ.pop(name, None)
        os.environ["INTENTBOT_HOSTED"] = "1"
    print("[4/4] Starting IntentBot...", flush=True)
    api, ui = (8000, 7860) if hosted else (port(8000), port(8501))
    base, page = f"http://{HOST}:{api}", f"http://{HOST}:{ui}"
    os.environ.update(INTENTBOT_API_URL=base, HF_HUB_OFFLINE="1", NO_PROXY=HOST + ",localhost")
    processes = []
    try:
        processes.append(subprocess.Popen([sys.executable, "-m", "uvicorn",
            "application.main:app", "--host", HOST, "--port", str(api)]))
        health = wait_ready(processes[0], base + "/health").json()
        if health["status"] != "ok":
            raise RuntimeError(health["errors"])
        processes.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run",
            "application/app.py", "--server.address", "0.0.0.0" if hosted else HOST, "--server.port", str(ui),
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
            "--theme.base", "light", "--theme.primaryColor", "#D95787"]))
        wait_ready(processes[1], page + "/_stcore/health")
        if "--check" in sys.argv:
            result = requests.post(base + "/chat", json={"text": "What is 7 x 7?",
                "model": "adaptive"}, timeout=30).json()
            if "49" not in result["reply"] or result["predicted_intent"] != "calculator":
                raise RuntimeError(result)
            print("PASS: both models loaded, UI ready, calculator returned 49.")
            return
        print(f"Open {page} | Keep this window open. Press Ctrl+C to stop.", flush=True)
        if not hosted:
            webbrowser.open(page)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        raise RuntimeError("A service stopped unexpectedly.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in reversed(processes):
            if p.poll() is None:
                p.terminate()
            p.wait()


if __name__ == "__main__":
    main()
