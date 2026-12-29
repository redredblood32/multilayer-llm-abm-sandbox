"""Detach the numerical process and identify its exact invocation on recovery."""
import os
import subprocess
import sys
from pathlib import Path
from threading import Thread

import psutil

from shared_json_io import platform_io

MODULE = "reflection_engine.rule_distillation_system.headless_worker.worker"
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS",
                 "OPENBLAS_DEFAULT_NUM_THREADS", "OMP_THREAD_LIMIT")


def launch(workspace, job_id, attempt_id, log):
    env = os.environ.copy()
    env.update(dict.fromkeys(THREAD_LIMITS, "1"))
    with log.open("ab") as output:
        child = platform_io.launch_worker(
            [sys.executable, "-m", MODULE, str(workspace), job_id, attempt_id],
            cwd=Path(__file__).resolve().parents[3], env=env, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, close_fds=True, **platform_io.detached_process_options())
    # Reap the child while this client is alive; client exit never waits for it.
    Thread(target=child.wait, daemon=True, name="distillation-reaper").start()
    return child


def identity(pid):
    return dict(pid=pid, created=psutil.Process(pid).create_time())


def liveness(worker, workspace, job_id, attempt_id):
    try:
        proc = psutil.Process(worker["pid"])
        if proc.create_time() != worker["created"] or proc.status() == psutil.STATUS_ZOMBIE:
            return "dead"
        expected = ["-m", MODULE, str(workspace), job_id, attempt_id]
        return "alive" if proc.cmdline()[-len(expected):] == expected else "dead"
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return "dead"
    except (psutil.AccessDenied, OSError):
        return "unknown"


def legacy_owner(workspace, job_id):
    """Older active pointers only saved a job ID. Inspect local Python workers."""
    unknown = False
    for proc in psutil.process_iter(["name"] if os.name == "nt" else ["name", "uids"]):
        name = proc.info["name"]
        uids = proc.info.get("uids")
        if (uids and uids.real != os.getuid()) or (name and "python" not in name.lower()):
            continue
        try:
            args = proc.cmdline()
            if args[-5:-1] == ["-m", MODULE, str(workspace), job_id]:
                return dict(attempt_id=args[-1], worker=identity(proc.pid))
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except (psutil.AccessDenied, OSError):
            unknown = True
    if unknown:
        raise PermissionError("Cannot verify ownership of the legacy distillation slot")
    return None


def kill_verified(worker, workspace, job_id, attempt_id):
    """psutil's kill additionally checks PID reuse immediately before signalling."""
    proc = psutil.Process(worker["pid"])
    if proc.create_time() != worker["created"]:
        return
    ownership = liveness(worker, workspace, job_id, attempt_id)
    if ownership == "unknown":
        raise PermissionError("Cannot verify distillation worker identity")
    if ownership == "alive":
        proc.kill()
