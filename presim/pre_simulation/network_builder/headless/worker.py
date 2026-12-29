"""Detached entry point for one Network-owned worker attempt."""

from __future__ import annotations

import argparse
import os
import signal
import threading
from pathlib import Path
from typing import Any

import psutil

from pre_simulation.network_builder.runtime.execution_runtime import (
    ControlledNetworkShutdown,
    safe_error,
)
from pre_simulation.network_builder.runtime.progress_projection import terminal_snapshot
from pre_simulation.shared.project_manager import PreSimulationProjectStore

from .models import NetworkWorkerIdentity
from .process_manager import current_host_boot_time
from .run_store import NetworkRunStore, utc_now_iso
from .runner import failure_snapshot, finalize_cancelled, run_network_build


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
        run_id=str(payload["attempt_id"]),
        worker_instance_id=str(payload["worker_instance_id"]),
        status=status,
        phase=phase,
        last_error=error,
        resumable=False,
        publication_fingerprint=publication_fingerprint,
    )


def _write_failure_result(
    run_store: NetworkRunStore,
    *,
    error_payload: dict[str, Any],
) -> None:
    state = run_store.read_state()
    run_store.write_result(
        {
            "attempt_id": state.attempt_id,
            "project_id": state.project_id,
            "status": "failed",
            "publication": None,
            "error": error_payload,
            "paths": {
                "package_manifest": str(run_store.package_manifest_path),
                "review_result": str(run_store.review_result_path),
                "unified_network": str(run_store.unified_network_path),
                "run_report": str(run_store.run_report_path),
            },
        }
    )


def run_network_worker(run_dir: str | Path) -> None:
    run_store = NetworkRunStore(run_dir)
    initial_state = run_store.read_state()
    payload = run_store.read_input(expected_fingerprint=initial_state.input_fingerprint)
    if (
        payload.get("attempt_id") != initial_state.attempt_id
        or payload.get("project_id") != initial_state.project_id
        or payload.get("worker_instance_id") != initial_state.worker_instance_id
    ):
        raise RuntimeError("Network worker input identity does not match state")

    project_store = PreSimulationProjectStore(payload["project_store_root"])
    process = psutil.Process(os.getpid())
    identity = NetworkWorkerIdentity(
        attempt_id=initial_state.attempt_id,
        worker_instance_id=initial_state.worker_instance_id,
        pid=os.getpid(),
        process_create_time=float(process.create_time()),
        host_boot_time=current_host_boot_time(),
    )
    run_store.update_state(
        status="starting", phase="loading_population", worker_identity=identity
    )

    stop_heartbeat = threading.Event()
    stop_requested = threading.Event()

    def request_shutdown(_signum: int, _frame: Any) -> None:
        stop_requested.set()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    def heartbeat_loop() -> None:
        while not stop_heartbeat.is_set():
            try:
                run_store.write_heartbeat(identity)
            except OSError:
                pass
            stop_heartbeat.wait(2.0)

    heartbeat = threading.Thread(
        target=heartbeat_loop, name="network-worker-heartbeat", daemon=True
    )
    heartbeat.start()
    status = "failed"
    phase = "loading_population"
    error: str | None = None
    publication_fingerprint: str | None = None
    controlled = False
    try:
        project_store.attach_worker(
            str(payload["project_id"]),
            token=str(payload["execution_token"]),
            run_id=identity.attempt_id,
            worker_instance_id=identity.worker_instance_id,
            pid=identity.pid,
            process_create_time=identity.process_create_time,
            host_boot_time=identity.host_boot_time,
        )
        outcome = run_network_build(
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
        try:
            current = run_store.read_state()
            phase = current.phase
            if not current.is_terminal:
                if isinstance(exc, ControlledNetworkShutdown) and phase != "publishing":
                    outcome = finalize_cancelled(run_store, message=error)
                    status, phase = outcome.status, outcome.phase
                else:
                    publication_failure = phase == "publishing"
                    message = failure_snapshot(exc, publication=publication_failure)
                    error_payload = {
                        "type": type(exc).__name__,
                        "message": error,
                    }
                    _write_failure_result(run_store, error_payload=error_payload)
                    current = run_store.update_state(
                        status="failed",
                        phase=phase,
                        latest_snapshot=terminal_snapshot(
                            current.latest_snapshot,
                            state="error",
                            label=message["label"],
                            description=message["description"],
                        ),
                        error=error_payload,
                    )
                    status = current.status
            else:
                status = current.status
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
                "attempt_id": identity.attempt_id,
                "worker_instance_id": identity.worker_instance_id,
                "status": status,
                "phase": phase,
                "controlled": controlled,
                "resumable": False,
                "error": error,
                "exited_at": utc_now_iso(),
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one detached Network build")
    parser.add_argument("--run-dir", required=True, type=Path)
    arguments = parser.parse_args(argv)
    run_network_worker(arguments.run_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
