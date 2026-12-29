"""Detached entry point for one Pathway-owned worker attempt."""

from __future__ import annotations

import argparse
import os
import signal
import threading
from pathlib import Path
from typing import Any

import psutil

from pre_simulation.pathway_builder.checkpoints.runtime import (
    MemoryPathwayRunRepository,
)
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.project_manager.pathway_adapter import (
    UnifiedPathwayProjectStore,
)

from .models import PathwayWorkerIdentity
from .process_manager import current_host_boot_time
from .run_store import PathwayRunStore, utc_now_iso
from .request_previews import PathwayRequestPreviewObserver
from .runner import (
    ControlledPathwayWorkerShutdown,
    attempt_is_resumable,
    run_pathway_batch,
    safe_error,
)


def _release(
    project_store: PreSimulationProjectStore,
    payload: dict[str, Any],
    *,
    status: str,
    phase: str,
    error: str | None,
    resumable: bool,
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
        resumable=resumable,
        publication_fingerprint=publication_fingerprint,
    )


def _interrupt_domain_checkpoint(
    project_store: PreSimulationProjectStore,
    payload: dict[str, Any],
    error: str,
) -> None:
    try:
        repository = MemoryPathwayRunRepository(
            UnifiedPathwayProjectStore(
                project_store, str(payload["project_id"])
            )
        )
        repository.interrupt(str(payload["project_id"]), error)
    except (OSError, TypeError, ValueError, RuntimeError):
        pass


def run_pathway_worker(run_dir: str | Path) -> None:
    run_store = PathwayRunStore(run_dir)
    initial_state = run_store.read_state()
    payload = run_store.read_input(
        expected_fingerprint=initial_state.input_fingerprint
    )
    if (
        payload.get("attempt_id") != initial_state.attempt_id
        or payload.get("pathway_batch_id") != initial_state.pathway_batch_id
        or payload.get("worker_instance_id") != initial_state.worker_instance_id
    ):
        raise RuntimeError("Pathway worker input identity does not match state")

    project_store = PreSimulationProjectStore(payload["project_store_root"])
    process = psutil.Process(os.getpid())
    identity = PathwayWorkerIdentity(
        attempt_id=initial_state.attempt_id,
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

    def request_shutdown(_signum: int, _frame: Any) -> None:
        stop_requested.set()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    def shutdown_requested() -> bool:
        if stop_requested.is_set():
            return True
        if os.name != "nt" or not run_store.pause_path.is_file():
            return False
        from pre_simulation.shared.worker_runtime.atomic_io import read_json_object
        try:
            marker = read_json_object(run_store.pause_path)
        except (ValueError, OSError):
            return False
        return (marker.get("command") == "pause" and marker.get("delivery") == "sent"
                and marker.get("project_id") == initial_state.project_id
                and marker.get("attempt_id") == identity.attempt_id
                and marker.get("worker_instance_id") == identity.worker_instance_id
                and marker.get("worker_identity") == identity.to_dict())

    def heartbeat_loop() -> None:
        while not stop_heartbeat.is_set():
            try:
                run_store.write_heartbeat(identity)
            except OSError:
                pass
            stop_heartbeat.wait(2.0)

    heartbeat = threading.Thread(
        target=heartbeat_loop,
        name="pathway-worker-heartbeat",
        daemon=True,
    )
    heartbeat.start()
    status = "failed"
    phase = "initializing"
    error: str | None = None
    resumable = False
    publication_fingerprint: str | None = None
    controlled = False
    request_payload = dict(payload.get("request") or {})
    descriptors = [
        request_payload.get("pathway_builder_llm_descriptor") or {},
        request_payload.get("algo2_llm_descriptor") or {},
        *(request_payload.get("llm_task_descriptors") or {}).values(),
    ]
    preview_pool_size = max(
        [int((descriptor or {}).get("concurrent_requests", 1) or 1) for descriptor in descriptors]
        or [1]
    )
    request_observer = PathwayRequestPreviewObserver(
        run_store.run_dir,
        attempt_id=identity.attempt_id,
        pool_size=preview_pool_size,
    )
    request_observer.start()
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
        outcome = run_pathway_batch(
            run_store=run_store,
            input_payload=payload,
            project_store=project_store,
            shutdown_requested=shutdown_requested,
            request_observer=request_observer,
        )
        status = outcome.status
        phase = outcome.phase
        resumable = outcome.resumable
        publication_fingerprint = outcome.publication_fingerprint
        controlled = True
    except BaseException as exc:
        error = safe_error(exc)
        try:
            current = run_store.read_state()
            phase = current.phase
            if not current.is_terminal:
                _interrupt_domain_checkpoint(project_store, payload, error)
                resumable = attempt_is_resumable(
                    project_store=project_store,
                    project_id=str(payload["project_id"]),
                    batch_id=str(payload["pathway_batch_id"]),
                )
                current = run_store.update_state(
                    status="failed",
                    phase=phase,
                    pending_confirmation=None,
                    error={
                        "type": (
                            "controlled_shutdown"
                            if isinstance(exc, ControlledPathwayWorkerShutdown)
                            else type(exc).__name__
                        ),
                        "message": error,
                    },
                    resumable=resumable,
                )
            status = current.status
        except Exception:
            status = "failed"
        controlled = True
    finally:
        request_observer.stop()
        request_observer.wait(0.5)
        try:
            _release(
                project_store,
                payload,
                status=status,
                phase=phase,
                error=error,
                resumable=resumable,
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
                "resumable": resumable,
                "error": error,
                "exited_at": utc_now_iso(),
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one detached Pathway build")
    parser.add_argument("--run-dir", required=True, type=Path)
    arguments = parser.parse_args(argv)
    run_pathway_worker(arguments.run_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run_pathway_worker"]
