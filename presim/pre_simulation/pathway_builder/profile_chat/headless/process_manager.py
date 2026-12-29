"""Detached launch and verified liveness for profile-chat workers."""

from __future__ import annotations

from pathlib import Path

from pre_simulation.shared.worker_runtime.process_manager import (
    LivenessResult,
    current_host_boot_time,
    launch_detached_worker,
    worker_liveness,
)

from .models import ProfileChatWorkerIdentity


WORKER_MODULE = "pre_simulation.pathway_builder.profile_chat.headless.worker"


def launch_profile_chat_worker(
    *, run_dir: str | Path, cwd: str | Path, log_path: str | Path
):
    return launch_detached_worker(
        module=WORKER_MODULE,
        run_dir=run_dir,
        cwd=cwd,
        log_path=log_path,
    )


def profile_chat_worker_liveness(
    identity: ProfileChatWorkerIdentity,
    *,
    run_dir: str | Path,
) -> LivenessResult:
    return worker_liveness(
        identity,  # type: ignore[arg-type] - low-level identity is structural.
        expected_module=WORKER_MODULE,
        run_dir=run_dir,
    )


__all__ = [
    "WORKER_MODULE",
    "current_host_boot_time",
    "launch_profile_chat_worker",
    "profile_chat_worker_liveness",
]
