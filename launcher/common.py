"""Shared paths and mutual exclusion for one local installation."""
import os
from pathlib import Path
import re
import tempfile

APPS = {
    "presim": ("3.10", "pre_simulation_system.py", "Pre-Simulation"),
    "sim": ("3.13", "sim_entry.py", "Simulation"),
    "reflection_engine": ("3.13", "Reflection_engine_UI/app.py", "Reflection"),
}
WINDOWS = os.name == "nt"


def default_home():
    if WINDOWS:
        return Path(os.environ["LOCALAPPDATA"]) / "LLM-ABM"
    return Path.home() / "Library/Application Support/LLM-ABM"


def active_build(base):
    if not WINDOWS:
        link = base / "current"
        return link.resolve() if link.is_symlink() else None
    pointer = base / "current.txt"
    if not pointer.is_file():
        return None
    name = pointer.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"build-[a-z0-9_]+", name):
        return None
    build = base / name
    return build if build.is_dir() and build.resolve() == base.resolve() / name else None


def activate(base, build):
    """Only replace the small pointer after all environments pass verification."""
    if not WINDOWS:
        link = base / (build.name + ".ready")
        link.symlink_to(build, target_is_directory=True)
        os.replace(link, base / "current")
        return
    with tempfile.NamedTemporaryFile(dir=base, delete=False) as pending:
        pending.write(build.name.encode("ascii"))
        pending.flush()
        os.fsync(pending.fileno())
    try:
        os.replace(pending.name, base / "current.txt")
    finally:
        Path(pending.name).unlink(missing_ok=True)


def try_lock(handle):
    """Hold this lock until the installer or launcher closes the handle."""
    if WINDOWS:
        import errno
        import msvcrt
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            return False
    else:
        import fcntl
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def interpreter(build, name):
    return build / "environments" / name / ("Scripts/python.exe" if WINDOWS else "bin/python")


def environment(build, data, name):
    root = build / "app"
    env = dict(os.environ,
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(map(str, [root, root / name])),
               SIMULATION_ARTIFACT_RUNTIME_ROOT=str(data / "runtime"),
               PRE_SIMULATION_PROJECT_ROOT=str(data / "projects"),
               SIMULATION_CONTINUATION_STORE_ROOT=str(data / "continuations"),
               TIKTOKEN_CACHE_DIR=str(build / "tokens"),
               STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    if WINDOWS:
        env["PYTHONUTF8"] = "1"
    return env
