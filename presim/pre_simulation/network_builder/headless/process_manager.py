"""Network-facing detached process and structural liveness helpers."""

from __future__ import annotations

from pathlib import Path

from pre_simulation.shared.worker_runtime.process_manager import (
    LivenessResult,
    current_host_boot_time,
    launch_detached_worker,
    worker_liveness,
)

from .models import NetworkWorkerIdentity


WORKER_MODULE = "pre_simulation.network_builder.headless.worker"


def launch_network_worker(*, run_dir: str | Path, cwd: str | Path, log_path: str | Path):
    return launch_detached_worker(
        module=WORKER_MODULE, run_dir=run_dir, cwd=cwd, log_path=log_path
    )


def network_worker_liveness(
    identity: NetworkWorkerIdentity, *, run_dir: str | Path
) -> LivenessResult:
    return worker_liveness(
        identity,  # type: ignore[arg-type] - helper intentionally uses structural identity.
        expected_module=WORKER_MODULE,
        run_dir=run_dir,
    )


__all__ = [
    "WORKER_MODULE",
    "current_host_boot_time",
    "launch_network_worker",
    "network_worker_liveness",
]
