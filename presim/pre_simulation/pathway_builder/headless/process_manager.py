"""Pathway-facing detached process helpers."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import psutil

from pre_simulation.shared.worker_runtime.process_manager import (
    LivenessResult,
    current_host_boot_time,
    launch_detached_worker,
    worker_liveness,
)

from .models import PathwayWorkerIdentity


WORKER_MODULE = "pre_simulation.pathway_builder.headless.worker"


def launch_pathway_worker(
    *, run_dir: str | Path, cwd: str | Path, log_path: str | Path
):
    return launch_detached_worker(
        module=WORKER_MODULE,
        run_dir=run_dir,
        cwd=cwd,
        log_path=log_path,
    )


def pathway_worker_liveness(
    identity: PathwayWorkerIdentity, *, run_dir: str | Path
) -> LivenessResult:
    return worker_liveness(
        identity,  # type: ignore[arg-type] - the helper is intentionally structural.
        expected_module=WORKER_MODULE,
        run_dir=run_dir,
    )


def signal_pathway_worker(identity: PathwayWorkerIdentity, *, run_dir: Path) -> None:
    """Verify the process before publishing a pause marker or sending SIGTERM."""
    process = psutil.Process(identity.pid)
    if process.create_time() != identity.process_create_time:
        raise RuntimeError("Pathway worker PID has been reused")
    verified = pathway_worker_liveness(identity, run_dir=run_dir)
    if verified.status != "alive":
        raise RuntimeError(f"Cannot verify Pathway worker: {verified.reason}")
    command = process.cmdline()
    if command[1:] != ["-u", "-m", WORKER_MODULE, "--run-dir", str(run_dir.resolve())]:
        raise RuntimeError("Pathway worker launch arguments do not match")
    # psutil checks the original handle for PID reuse before delivering SIGTERM.
    # Windows SIGTERM kills the process. Its worker reads the verified marker instead.
    if os.name != "nt":
        process.send_signal(signal.SIGTERM)


__all__ = [
    "WORKER_MODULE",
    "current_host_boot_time",
    "launch_pathway_worker",
    "pathway_worker_liveness",
]
