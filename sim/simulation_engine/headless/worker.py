"""Detached Simulation worker process entrypoint."""

from __future__ import annotations

import _thread
import argparse
import os
import signal
import threading
import time
from pathlib import Path

import psutil

from .models import SimulationWorkerIdentity
from .process_manager import current_host_boot_time, current_host_id
from .progress import SimulationLogProgressObserver
from .run_store import SimulationRunStore, utc_now_iso
from .runner import run_simulation_attempt, safe_error
from .response_preview import ResponsePreviewWriter
from simulation_engine.llm.response_preview_context import preview_sink


def _signal_interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt("Simulation worker interrupted")


def run_simulation_worker(run_dir: str | Path) -> None:
    run_store = SimulationRunStore(run_dir)
    initial = run_store.read_state()
    payload = run_store.read_input(expected_fingerprint=initial.input_fingerprint)
    if (
        payload.get("attempt_id") != initial.attempt_id
        or payload.get("project_id") != initial.project_id
        or payload.get("worker_instance_id") != initial.worker_instance_id
    ):
        raise RuntimeError("Simulation worker input identity does not match state")
    process = psutil.Process(os.getpid())
    identity = SimulationWorkerIdentity(
        attempt_id=initial.attempt_id,
        worker_instance_id=initial.worker_instance_id,
        pid=os.getpid(),
        process_create_time=float(process.create_time()),
        host_boot_time=current_host_boot_time(),
        host_id=current_host_id(),
    )
    run_store.attach_worker_identity(identity)
    progress_observer: SimulationLogProgressObserver | None = None
    try:
        progress_observer = SimulationLogProgressObserver(
            run_store,
            payload["step_0_plan"],
        )
        progress_observer.start()
    except Exception:
        progress_observer = None
    stop = threading.Event()
    cancel_interrupt_sent = threading.Event()

    def control_loop() -> None:
        next_heartbeat = 0.0
        while not stop.wait(0.25):
            now = time.monotonic()
            if now >= next_heartbeat:
                try:
                    run_store.write_heartbeat(identity)
                except Exception:
                    pass
                next_heartbeat = now + 2.0
            if run_store.cancellation_requested() and not cancel_interrupt_sent.is_set():
                cancel_interrupt_sent.set()
                _thread.interrupt_main()

    run_store.write_heartbeat(identity)
    control = threading.Thread(
        target=control_loop,
        name="simulation-worker-control",
        daemon=True,
    )
    control.start()
    exit_error: str | None = None
    preview_writer = None
    preview_token = None
    try:
        preview_writer = ResponsePreviewWriter(
            run_store.run_dir, project_id=initial.project_id, attempt_id=initial.attempt_id,
        )
        preview_writer.start()
        preview_token = preview_sink.set(preview_writer.submit)
    except Exception:
        pass
    try:
        run_simulation_attempt(run_store, worker_identity=identity)
    except BaseException as exc:
        # Normal runner failures are durably handled inside runner.py. This
        # protects only failures before that recovery boundary can be entered.
        exit_error = safe_error(exc)
    finally:
        if preview_token is not None:
            preview_sink.reset(preview_token)
        if preview_writer is not None:
            preview_writer.stop()
        stop.set()
        control.join(timeout=3)
        if progress_observer is not None:
            try:
                progress_observer.stop(timeout=3)
            except Exception:
                pass
        try:
            final_state = run_store.read_state()
            final_status = final_state.status
        except Exception as exc:
            final_status = "unknown"
            exit_error = exit_error or safe_error(exc)
        run_store.write_worker_exit(
            {
                "schema_version": "simulation_worker_exit.v1",
                **identity.to_dict(),
                "status": final_status,
                "error": exit_error,
                "exited_at": utc_now_iso(),
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one detached Simulation attempt")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _signal_interrupt)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _signal_interrupt)
    run_simulation_worker(Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
