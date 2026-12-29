"""Detached Reflection measurement worker entrypoint."""

from __future__ import annotations

import argparse
import os
import signal
import threading
import time
from pathlib import Path

import psutil

from .models import ReflectionWorkerIdentity
from .process_manager import current_host_boot_time
from .run_store import ReflectionAttemptStore, ReflectionWorkerRegistry, utc_now_iso
from .runner import run_reflection_attempt, safe_error


_signal_requested = threading.Event()


def _request_signal_cancel(_signum: int, _frame: object) -> None:
    _signal_requested.set()


def run_worker(run_dir: str | Path) -> None:
    store = ReflectionAttemptStore(run_dir)
    initial = store.read_state()
    payload = store.read_input(expected_fingerprint=initial.input_fingerprint)
    expected = initial.handle.to_dict()
    if any(payload.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Reflection worker input identity does not match state")

    process = psutil.Process(os.getpid())
    identity = ReflectionWorkerIdentity(
        execution_id=initial.execution_id,
        attempt_id=initial.attempt_id,
        worker_instance_id=initial.worker_instance_id,
        pid=os.getpid(),
        process_create_time=float(process.create_time()),
        host_boot_time=current_host_boot_time(),
    )
    attached = store.attach_worker_identity(identity)
    identity = attached.worker_identity or identity
    stop = threading.Event()

    def control_loop() -> None:
        next_heartbeat = 0.0
        signal_committed = False
        while not stop.wait(0.25):
            now = time.monotonic()
            if now >= next_heartbeat:
                try:
                    store.write_heartbeat(identity)
                except Exception:
                    pass
                next_heartbeat = now + 2.0
            if _signal_requested.is_set() and not signal_committed:
                try:
                    store.request_cancel()
                except Exception:
                    pass
                signal_committed = True

    store.write_heartbeat(identity)
    control = threading.Thread(
        target=control_loop,
        name="reflection-worker-control",
        daemon=True,
    )
    control.start()
    exit_error: str | None = None
    try:
        run_reflection_attempt(store)
    except BaseException as error:
        exit_error = safe_error(error)
        try:
            state = store.read_state()
            if not state.is_terminal:
                store.finish(
                    status="failed",
                    phase="failed",
                    error={
                        "code": "worker_bootstrap_failed",
                        "message": exit_error,
                        "recoverable": True,
                    },
                )
        except Exception:
            pass
    finally:
        stop.set()
        control.join(timeout=3)
        try:
            final_state = store.read_state()
            final_status = final_state.status
        except Exception as error:
            final_status = "unknown"
            exit_error = exit_error or safe_error(error)
            final_state = None
        try:
            store.write_worker_exit(
                {
                    "schema_version": "reflection_measurement_worker_exit.v1",
                    **identity.to_dict(),
                    "status": final_status,
                    "error": exit_error,
                    "exited_at": utc_now_iso(),
                }
            )
        finally:
            if final_state is not None and final_state.is_terminal:
                registry = ReflectionWorkerRegistry(payload["base_dir"])
                with registry.control_lock():
                    registry.clear_active_unlocked(final_state.handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one detached Reflection measurement attempt"
    )
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _request_signal_cancel)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _request_signal_cancel)
    run_worker(Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
