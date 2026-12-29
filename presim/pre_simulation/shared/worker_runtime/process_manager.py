"""Detached process launch and verified worker liveness."""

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

from .models import WorkerIdentity


@dataclass(frozen=True, slots=True)
class LivenessResult:
    status: Literal["alive", "dead", "unknown"]
    reason: str


def current_host_boot_time() -> float:
    """Capture a boot epoch, or an approximate timestamp when sysctl is denied."""
    try:
        return float(psutil.boot_time())
    except (psutil.AccessDenied, PermissionError, OSError):
        return float(time.time() - time.monotonic())


def launch_detached_worker(
    *,
    module: str,
    run_dir: str | Path,
    cwd: str | Path,
    log_path: str | Path,
) -> subprocess.Popen[bytes]:
    absolute_run_dir = Path(run_dir).resolve()
    command = [
        sys.executable,
        "-u",
        "-m",
        module,
        "--run-dir",
        str(absolute_run_dir),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    log_target = Path(log_path)
    log_target.parent.mkdir(parents=True, exist_ok=True)
    with log_target.open("ab", buffering=0) as log_handle:
        return platform_io.launch_worker(
            command,
            cwd=str(Path(cwd).resolve()),
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=(os.name != "nt"),
            creationflags=creationflags,
        )


def worker_liveness(
    identity: WorkerIdentity,
    *,
    expected_module: str,
    run_dir: str | Path,
) -> LivenessResult:
    try:
        # The capture fallback excludes macOS sleep on some hosts. It cannot
        # prove a different boot from an identity captured outside the sandbox.
        # Denied authoritative inspection must remain unknown, never dead.
        try:
            current_boot = float(psutil.boot_time())
        except (psutil.AccessDenied, OSError) as exc:
            # A missing PID is still independent proof of death. An existing
            # PID with an unverifiable boot retains ownership.
            psutil.Process(identity.pid)
            return LivenessResult("unknown", type(exc).__name__)
        if abs(current_boot - identity.host_boot_time) > 1.0:
            return LivenessResult("dead", "host_boot_time_mismatch")
        process = psutil.Process(identity.pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return LivenessResult("dead", "zombie")
        if abs(float(process.create_time()) - identity.process_create_time) > 0.01:
            return LivenessResult("dead", "process_creation_time_mismatch")
        command = process.cmdline()
        expected_run_dir = str(Path(run_dir).resolve())
        if expected_module not in command or expected_run_dir not in command:
            return LivenessResult("dead", "worker_command_mismatch")
        if not process.is_running():
            return LivenessResult("dead", "process_not_running")
        return LivenessResult("alive", "verified")
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return LivenessResult("dead", "process_missing")
    except (psutil.AccessDenied, OSError) as exc:
        return LivenessResult("unknown", type(exc).__name__)
