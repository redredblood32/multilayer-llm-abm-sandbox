"""Verify a fresh Windows installation created by Windows/Check.cmd."""
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "launcher"))
from common import APPS, active_build, interpreter


def verify_build(base):
    build = active_build(base)
    if not build or not interpreter(build, "sim").samefile(sys.executable):
        raise RuntimeError("The active build and the test interpreter differ.")
    links = {f"{app}/llm API": f"settings/{app}" for app in APPS}
    links.update({"reflection_engine/Reflection_result": "reflection",
                  "presim/pre_simulation_projects": "projects",
                  "sim/runtime_data": "sim", "runtime_data": "runtime"})
    for folder, target in links.items():
        link = build / "app" / folder
        if not link.is_junction() or not link.samefile(base / "data" / target):
            raise RuntimeError(f"Check the data folder for {folder}.")
    return build


def check_startup(output, build):
    addresses = re.findall(r"^(\S+) http://127\.0\.0\.1:(\d+)/\s*$", output, re.M)
    if sorted(name for name, _ in addresses) != sorted(app[2] for app in APPS.values()):
        raise RuntimeError("The launcher did not report all three servers.")
    if (build / "home.html").exists():
        raise RuntimeError("The launcher left its home page open.")
    for name, port in addresses:
        with socket.socket() as sock:
            sock.settimeout(2)
            if sock.connect_ex(("127.0.0.1", int(port))) == 0:
                raise RuntimeError(f"{name} is still running.")


def main():
    base = Path(os.environ["LLM_ABM_HOME"]).resolve()
    if os.name != "nt" or not re.fullmatch(r"abm-check-\d+-\d+", base.name):
        raise SystemExit("Run Windows\\Check.cmd to create a temporary installation.")
    build = verify_build(base)
    cmd = [str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe"), "/d", "/c"]
    subprocess.run([*cmd, r"Windows\Install.cmd", "--batch"], cwd=ROOT, check=True)
    if verify_build(base) != build:
        raise RuntimeError("Repeat installation replaced the verified build.")
    smoke = subprocess.run([*cmd, r"Windows\Start.cmd", "--smoke"], cwd=ROOT,
                           stdout=subprocess.PIPE, encoding="utf-8", errors="replace")
    print(smoke.stdout, flush=True)
    smoke.check_returncode()
    check_startup(smoke.stdout, build)
    return subprocess.call([sys.executable, "-I", "-B", "-X", "utf8", "tools/run_tests.py",
                            "--build", str(build), "--prepare"], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
