"""Detached launch and verified liveness for Reflection workers."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import psutil

from shared_json_io import platform_io

from .models import ReflectionWorkerIdentity


WORKER_MODULE = "reflection_engine.Reflection_engine_main.headless_worker.worker"


@dataclass(frozen=True, slots=True)
class LivenessResult:
    status: Literal["alive", "dead", "unknown"]
    reason: str


def current_host_boot_time() -> float:
    try:
        return float(psutil.boot_time())
    except (psutil.AccessDenied, PermissionError, OSError):
        return float(time.time() - time.monotonic())


def launch_reflection_worker(
    *,
    run_dir: str | Path,
    repo_root: str | Path,
    log_path: str | Path,
):
    absolute_run_dir = Path(run_dir).resolve()
    command = [
        sys.executable,
        "-u",
        "-m",
        WORKER_MODULE,
        "--run-dir",
        str(absolute_run_dir),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("ab", buffering=0) as log_handle:
        return platform_io.launch_worker(
            command,
            cwd=str(Path(repo_root).resolve()),
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=(os.name != "nt"),
            creationflags=creationflags,
        )


def reflection_worker_liveness(
    identity: ReflectionWorkerIdentity,
    *,
    run_dir: str | Path,
) -> LivenessResult:
    try:
        process = psutil.Process(identity.pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return LivenessResult("dead", "zombie")
        if abs(float(process.create_time()) - identity.process_create_time) > 0.01:
            return LivenessResult("dead", "process_creation_time_mismatch")
        command = process.cmdline()
        if WORKER_MODULE not in command or str(Path(run_dir).resolve()) not in command:
            return LivenessResult("dead", "worker_command_mismatch")
        if not process.is_running():
            return LivenessResult("dead", "process_not_running")
        return LivenessResult("alive", "verified")
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return LivenessResult("dead", "process_missing")
    except (psutil.AccessDenied, OSError) as error:
        return LivenessResult("unknown", type(error).__name__)


__all__ = [
    "LivenessResult",
    "WORKER_MODULE",
    "current_host_boot_time",
    "launch_reflection_worker",
    "reflection_worker_liveness",
]
