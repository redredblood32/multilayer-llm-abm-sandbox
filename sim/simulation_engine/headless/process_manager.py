"""Detached launch and verified process identity for Simulation workers."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import psutil

from shared_json_io import platform_io

from .models import SimulationWorkerIdentity


WORKER_MODULE = "simulation_engine.headless.worker"


@dataclass(frozen=True, slots=True)
class LivenessResult:
    status: Literal["alive", "dead", "unknown"]
    reason: str


def current_host_id() -> str:
    return socket.gethostname()


def current_host_boot_time() -> float:
    try:
        return float(psutil.boot_time())
    except (psutil.AccessDenied, PermissionError, OSError):
        return float(time.time() - time.monotonic())


def launch_simulation_worker(
    *,
    run_dir: str | Path,
    repo_root: str | Path,
    log_path: str | Path,
) -> subprocess.Popen[bytes]:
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
    resolved_repo_root = Path(repo_root).resolve()
    package_root = (
        resolved_repo_root
        if (resolved_repo_root / "simulation_engine").is_dir()
        else resolved_repo_root / "sim"
    )
    environment = os.environ.copy()
    inherited_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (str(package_root), inherited_pythonpath)
        if value
    )
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("ab", buffering=0) as log_handle:
        return platform_io.launch_worker(
            command,
            cwd=str(resolved_repo_root),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=(os.name != "nt"),
            creationflags=creationflags,
        )


def simulation_worker_liveness(
    identity: SimulationWorkerIdentity,
    *,
    run_dir: str | Path,
) -> LivenessResult:
    try:
        if identity.host_id is not None and identity.host_id != current_host_id():
            return LivenessResult("unknown", "different_host")
        if abs(current_host_boot_time() - identity.host_boot_time) > 1.0:
            return LivenessResult("dead", "host_boot_time_mismatch")
        process = psutil.Process(identity.pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return LivenessResult("dead", "zombie")
        if abs(float(process.create_time()) - identity.process_create_time) > 0.01:
            return LivenessResult("dead", "process_creation_time_mismatch")
        command = process.cmdline()
        expected_run_dir = str(Path(run_dir).resolve())
        if WORKER_MODULE not in command or expected_run_dir not in command:
            return LivenessResult("dead", "worker_command_mismatch")
        if not process.is_running():
            return LivenessResult("dead", "process_not_running")
        return LivenessResult("alive", "verified")
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return LivenessResult("dead", "process_missing")
    except (psutil.AccessDenied, OSError) as exc:
        return LivenessResult("unknown", type(exc).__name__)


__all__ = [
    "LivenessResult",
    "WORKER_MODULE",
    "current_host_boot_time",
    "launch_simulation_worker",
    "simulation_worker_liveness",
]
