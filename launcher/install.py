"""Build in a new directory, test there, then atomically change the active build."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "launcher"))
from common import APPS, WINDOWS, activate, active_build, default_home, environment, interpreter, try_lock

BASE = Path(os.environ.get("LLM_ABM_HOME") or default_home()).resolve()
MANIFEST = SRC / "launcher/files.sha256"


def files(root):
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe package file: {name}. Extract a complete copy.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"File changed: {name}. Wait for sync or extract a fresh copy.")
        yield path


def prepare(build):
    application = build / "app"
    for src in files(SRC):
        dst = application / src.relative_to(SRC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    list(files(application))
    (build / "tokens").mkdir()
    cache = os.environ.get("TIKTOKEN_CACHE_DIR")
    if cache:
        for token in ("9b5ad71b2ce5302211f9c61530b329a4922fc6a4", "fb374d419588a4632f3f557e76b4b70aebbca790"):
            source = Path(cache) / token
            if source.is_file():
                shutil.copyfile(source, build / "tokens" / token)
    (build / "source.sha256").write_bytes(MANIFEST.read_bytes())


def verify(build, name, install):
    version, entry, display = APPS[name]
    folder = build / "app" / name
    python = interpreter(build, name)
    env = environment(build, BASE / "data", name)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    env.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1")
    def run(*cmd, timeout=1800):
        subprocess.run(cmd, check=True, cwd=folder, env=env, timeout=timeout)
    if install:
        print(f"Installing {display} with Python {version}…", flush=True)
        executable = f"python{version}"
        if WINDOWS:
            from windows_setup import python_executable
            executable = python_executable(version)
        run(executable, "-I", "-m", "venv", python.parents[1])
        pip = [python, "-I", "-m", "pip", "install", "--quiet", "--no-compile"]
        run(*pip, "--upgrade", "pip>=24", "setuptools>=77")
        target = "windows-amd64" if WINDOWS else f"macos-{platform.machine()}"
        lock = build / "app/requirements/locks" / f"{name}-{target}.txt"
        if WINDOWS and not lock.is_file():
            raise FileNotFoundError(lock)
        run(*pip, "-r", "requirements.txt", *(["-c", lock] if lock.is_file() else []))
    print(f"Checking {display}…", flush=True)
    run(python, "-I", "-m", "pip", "check")
    run(python, "-c", "import tiktoken; [tiktoken.get_encoding(k) for k in ('cl100k_base','o200k_base')]", timeout=150)
    # Check page behaviour against a disposable copy. Some pages create
    # default stores on first view, even before a user has configured them.
    with tempfile.TemporaryDirectory(dir=build) as scratch:
        trial = Path(scratch)
        for src in files(build / "app"):
            dst = trial / src.relative_to(build)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        trial_env = environment(trial, trial / "data", name)
        for key in ("PYTHONPATH", "PRE_SIMULATION_PROJECT_ROOT",
                    "SIMULATION_CONTINUATION_STORE_ROOT", "SIMULATION_ARTIFACT_RUNTIME_ROOT"):
            env[key] = trial_env[key]
        env["HOME"] = str(trial)
        if WINDOWS:
            env["USERPROFILE"] = env["HOME"]
            env["LOCALAPPDATA"] = str(trial / "Local")
            env["APPDATA"] = str(trial / "Roaming")
        folder = trial / "app" / name
        run(python, trial / "app/launcher/check.py", entry, timeout=210)


def link_data(build):
    links = [(f"{name}/llm API", f"settings/{name}") for name in APPS]
    links += [("reflection_engine/Reflection_result", "reflection"),
              ("presim/pre_simulation_projects", "projects"),
              ("sim/runtime_data", "sim"), ("runtime_data", "runtime")]
    for name, target in links:
        dest = BASE / "data" / target
        dest.mkdir(parents=True, exist_ok=True)
        path = build / "app" / name
        if path.exists():
            if any(path.iterdir()):
                raise RuntimeError(f"Unexpected files during setup in {name}. Previous installation retained.")
            path.rmdir()
        if WINDOWS:
            from windows_setup import junction
            junction(path, dest)
        else:
            path.symlink_to(dest, target_is_directory=True)


def main():
    if BASE.is_relative_to(SRC):
        raise ValueError("Choose a local application directory outside the distribution.")
    if WINDOWS:
        from windows_setup import check_location
        check_location(BASE)
    BASE.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (BASE / "launcher.lock").open("a")
    if not try_lock(lock):
        raise SystemExit("Close the running launcher or wait for the other installation to finish.")
    list(files(SRC))
    old = active_build(BASE)
    if old and (old / "source.sha256").is_file() and (old / "source.sha256").read_bytes() == MANIFEST.read_bytes():
        try:
            list(files(old / "app"))
            for name in APPS:
                verify(old, name, False)
            print("Installation verified. Double-click Start.")
            return
        except (ValueError, OSError, subprocess.SubprocessError):
            print("Verification failed. Preparing a replacement.")
    needed = 10 if WINDOWS else 5
    if shutil.disk_usage(BASE).free < needed * 1024**3:
        raise SystemExit(f"Free at least {needed} GB on the local drive, then run Install again.")
    build = Path(tempfile.mkdtemp(prefix="build-", dir=BASE))
    prepare(build)
    for name in APPS:
        verify(build, name, True)
    link_data(build)
    activate(BASE, build)
    print("Installation complete. Double-click Start.")


if __name__ == "__main__":
    main()
