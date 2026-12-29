"""Start the three local servers, open an index, and stop only these children."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

BUILD = Path(__file__).resolve().parents[2]
BASE = BUILD.parent
sys.path.insert(0, str(BUILD / "app/launcher"))
from common import APPS, environment, interpreter, try_lock


def stop_server(child):
    if child.poll() is not None:
        return
    if os.name == "nt":
        # The Windows venv executable can be a redirector. Stop only its
        # matching Streamlit server, leaving independent analysis jobs alone.
        import psutil
        try:
            for process in psutil.Process(child.pid).children():
                if process.cmdline()[1:] == list(child.args[1:]):
                    process.terminate()
                    return
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            if child.poll() is not None:
                return
    child.terminate()


def launch(name, entry, children):
    for attempt in range(3):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        command = [interpreter(BUILD, name), "-m", "streamlit", "run", entry,
                   "--server.address=127.0.0.1", f"--server.port={port}",
                   "--server.headless=true", "--server.fileWatcherType=none",
                   "--browser.gatherUsageStats=false"]
        proc = subprocess.Popen(command, cwd=BUILD / "app" / name,
                                env=environment(BUILD, BASE / "data", name),
                                stdin=subprocess.DEVNULL)
        children.append(proc)
        for _ in range(150):
            time.sleep(0.2)
            if proc.poll() is not None:
                break
            try:
                with urlopen(url + "_stcore/health", timeout=1) as response:
                    if response.read() == b"ok" and proc.poll() is None:
                        return url
            except OSError:
                pass
        if proc.poll() is None:
            raise TimeoutError(f"{name} did not become ready. Close the apps and retry Install.")
    raise RuntimeError(f"Could not start {name}. Run Install to check your copy.")


def home(links):
    template = (BUILD / "app/launcher/home.html").read_text(encoding="utf-8")
    for name, url in links.items():
        template = template.replace("{{" + name + "}}", url)
    path = BUILD / "home.html"
    path.write_text(template, encoding="utf-8")
    return path


def main(smoke=False):
    lock = (BASE / "launcher.lock").open("a")
    if not try_lock(lock):
        if (BUILD / "home.html").exists() and not smoke:
            webbrowser.open((BUILD / "home.html").as_uri())
        else:
            print("Setup or startup already in progress. Please wait.")
        return
    children = []
    try:
        links = {}
        for name, (_, entry, display) in APPS.items():
            links[name] = launch(name, entry, children)
            print(display, links[name], flush=True)
        path = home(links)
        if not smoke:
            print("Open", path.as_uri())
            webbrowser.open(path.as_uri())
            key = "Enter" if os.name == "nt" else "Return"
            input(f"Save your work and stop any active runs, then press {key} here to close all three apps. ")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        (BUILD / "home.html").unlink(missing_ok=True)
        for child in children:
            stop_server(child)
        for child in children:
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main("--smoke" in sys.argv)
