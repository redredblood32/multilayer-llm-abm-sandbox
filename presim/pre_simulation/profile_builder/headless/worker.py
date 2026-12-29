"""Detached Profile worker process entry point."""

from __future__ import annotations

import argparse
import os
import signal
import threading
from pathlib import Path
from typing import Any

import psutil

from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.models import Heartbeat, WorkerIdentity
from pre_simulation.shared.worker_runtime.process_manager import current_host_boot_time
from pre_simulation.shared.worker_runtime.run_store import RunStore, utc_now_iso

from .runner import ControlledWorkerShutdown, run_profile_batch, safe_error


WORKER_EXIT_SCHEMA = "profile_headless_worker_exit.v1"


def _release(
    project_store: PreSimulationProjectStore,
    payload: dict[str, Any],
    *,
    status: str,
    phase: str,
    error: str | None,
    publication_fingerprint: str | None,
) -> None:
    project_store.release_execution(
        str(payload["project_id"]),
        str(payload["execution_token"]),
        run_id=str(payload["run_id"]),
        worker_instance_id=str(payload["worker_instance_id"]),
        status=status,
        phase=phase,
        last_error=error,
        resumable=False,
        publication_fingerprint=publication_fingerprint,
    )


def run_profile_worker(run_dir: Path) -> None:
    run_store = RunStore(run_dir)
    initial_state = run_store.read_state()
    payload = run_store.read_input(
        expected_fingerprint=initial_state.input_fingerprint
    )
    if (
        payload.get("run_id") != initial_state.run_id
        or payload.get("worker_instance_id") != initial_state.worker_instance_id
    ):
        raise RuntimeError("Worker input identity does not match state")

    project_store = PreSimulationProjectStore(payload["project_store_root"])
    process = psutil.Process(os.getpid())
    identity = WorkerIdentity(
        run_id=initial_state.run_id,
        worker_instance_id=initial_state.worker_instance_id,
        pid=os.getpid(),
        process_create_time=float(process.create_time()),
        host_boot_time=current_host_boot_time(),
    )
    run_store.update_state(
        status="starting",
        phase="initializing",
        worker_identity=identity,
    )

    stop_heartbeat = threading.Event()
    stop_requested = threading.Event()

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        stop_requested.set()

    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)

    def _heartbeat_loop() -> None:
        while not stop_heartbeat.is_set():
            try:
                run_store.write_heartbeat(
                    Heartbeat(identity, utc_now_iso()).to_dict()
                )
            except OSError:
                pass
            stop_heartbeat.wait(2.0)

    heartbeat = threading.Thread(
        target=_heartbeat_loop,
        name="profile-worker-heartbeat",
        daemon=True,
    )
    heartbeat.start()
    status = "failed"
    phase = "initializing"
    error: str | None = None
    publication_fingerprint: str | None = None
    controlled = False
    try:
        project_store.attach_worker(
            str(payload["project_id"]),
            token=str(payload["execution_token"]),
            run_id=identity.run_id,
            worker_instance_id=identity.worker_instance_id,
            pid=identity.pid,
            process_create_time=identity.process_create_time,
            host_boot_time=identity.host_boot_time,
        )
        outcome = run_profile_batch(
            run_store=run_store,
            input_payload=payload,
            project_store=project_store,
            shutdown_requested=stop_requested.is_set,
        )
        status = outcome.status
        phase = outcome.phase
        publication_fingerprint = outcome.publication_fingerprint
        controlled = True
    except BaseException as exc:
        error = safe_error(exc)
        phase = run_store.read_state().phase
        try:
            state = run_store.read_state()
            if not state.is_terminal:
                state = run_store.update_state(
                    status="failed",
                    phase=phase,
                    pending_decision=None,
                    error={
                        "type": (
                            "controlled_shutdown"
                            if isinstance(exc, ControlledWorkerShutdown)
                            else type(exc).__name__
                        ),
                        "message": error,
                    },
                )
            status = state.status
        except Exception:
            status = "failed"
        controlled = True
    finally:
        try:
            _release(
                project_store,
                payload,
                status=status,
                phase=phase,
                error=error,
                publication_fingerprint=publication_fingerprint,
            )
        except Exception as release_exc:
            if error is None:
                error = f"Project lock release failed: {safe_error(release_exc)}"
        stop_heartbeat.set()
        heartbeat.join(timeout=3.0)
        run_store.write_worker_exit(
            {
                "schema_version": WORKER_EXIT_SCHEMA,
                "run_id": identity.run_id,
                "worker_instance_id": identity.worker_instance_id,
                "status": status,
                "phase": phase,
                "controlled": controlled,
                "error": error,
                "exited_at": utc_now_iso(),
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one detached Profile build")
    parser.add_argument("--run-dir", required=True, type=Path)
    arguments = parser.parse_args(argv)
    run_profile_worker(arguments.run_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
