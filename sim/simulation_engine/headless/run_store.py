"""Filesystem ownership for one detached Simulation worker attempt."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from filelock import FileLock

from .atomic_io import (
    append_jsonl,
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)
from .models import (
    CONTINUATION_HANDOFF_STATUSES,
    SimulationProgressSnapshot,
    SimulationRunState,
    SimulationWorkerIdentity,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class SimulationRunStoreError(RuntimeError):
    pass


def _validate_operation(body: Mapping[str, Any]) -> None:
    if body.get("output_layout") not in {None, "attempt.v1"}:
        raise SimulationRunStoreError("Unsupported Simulation output layout")
    if body.get("operation", "simulate") not in {"simulate", "finalize_only"}:
        raise SimulationRunStoreError("Unsupported Simulation worker operation")
    if body.get("operation") == "finalize_only":
        source = body.get("source_attempt_id")
        if (body.get("output_layout") != "attempt.v1" or not isinstance(source, str)
                or source in {".", ".."} or re.fullmatch(r"[A-Za-z0-9._-]+", source) is None):
            raise SimulationRunStoreError("Invalid finalization source")


class SimulationRunStore:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.input_path = self.run_dir / "input.json"
        self.state_path = self.run_dir / "state.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.worker_exit_path = self.run_dir / "worker_exit.json"
        self.result_path = self.run_dir / "result.json"
        self.worker_log_path = self.run_dir / "worker.log"
        self.progress_path = self.run_dir / "progress" / "simulation.jsonl"
        self.progress_snapshot_path = self.run_dir / "progress" / "current.json"
        self.control_dir = self.run_dir / "control"
        self.cancel_path = self.control_dir / "cancel.json"
        self.pause_path = self.control_dir / "pause.json"
        self.locks_dir = self.run_dir / "locks"
        self.control_lock_path = self.locks_dir / "control.lock"
        self.finalize_lock_path = self.locks_dir / "finalize.lock"
        self.progress_lock_path = self.locks_dir / "progress.lock"
        self.recovery_dir = self.run_dir / "recovery"
        self.recovery_manifest_path = self.recovery_dir / "pre_attempt_manifest.json"
        self.recovery_files_dir = self.recovery_dir / "pre_attempt_files"
        for directory in (
            self.run_dir,
            self.progress_path.parent,
            self.control_dir,
            self.locks_dir,
            self.recovery_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def control_lock(self) -> Iterator[None]:
        with FileLock(str(self.control_lock_path), timeout=30):
            yield

    @contextmanager
    def finalize_lock(self, *, timeout: float = 30) -> Iterator[None]:
        with FileLock(str(self.finalize_lock_path), timeout=timeout):
            yield

    @contextmanager
    def progress_lock(self, *, timeout: float = 30) -> Iterator[None]:
        with FileLock(str(self.progress_lock_path), timeout=timeout):
            yield

    def create_input(self, payload: Mapping[str, Any]) -> str:
        if self.input_path.exists():
            raise SimulationRunStoreError("input.json already exists")
        body = dict(payload)
        if body.get("schema_version") != "simulation_worker_input.v1":
            raise SimulationRunStoreError("Unsupported Simulation worker input schema")
        _validate_operation(body)
        step_0_plan = body.get("step_0_plan")
        if not isinstance(step_0_plan, Mapping):
            raise SimulationRunStoreError("worker input requires a step_0_plan object")
        body.pop("input_fingerprint", None)
        body.pop("envelope_fingerprint", None)
        fingerprint = json_fingerprint(step_0_plan)
        body["input_fingerprint"] = fingerprint
        body["envelope_fingerprint"] = json_fingerprint(body)
        atomic_write_json(self.input_path, body)
        return fingerprint

    def read_input(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        payload = read_json_object(self.input_path)
        _validate_operation(payload)
        if payload.get("schema_version") != "simulation_worker_input.v1":
            raise SimulationRunStoreError("Unsupported Simulation worker input schema")
        step_0_plan = payload.get("step_0_plan")
        if not isinstance(step_0_plan, dict):
            raise SimulationRunStoreError("worker input step_0_plan is invalid")
        expected_envelope_fingerprint = payload.get("envelope_fingerprint")
        envelope_body = dict(payload)
        envelope_body.pop("envelope_fingerprint", None)
        if expected_envelope_fingerprint != json_fingerprint(envelope_body):
            raise SimulationRunStoreError("worker input envelope fingerprint is invalid")
        observed = json_fingerprint(step_0_plan)
        if payload.get("input_fingerprint") != observed:
            raise SimulationRunStoreError("worker input fingerprint is invalid")
        if expected_fingerprint is not None and observed != expected_fingerprint:
            raise SimulationRunStoreError("worker input fingerprint mismatch")
        return payload

    def create_state(self, state: SimulationRunState) -> SimulationRunState:
        if self.state_path.exists():
            raise SimulationRunStoreError("state.json already exists")
        SimulationRunState.from_dict(state.to_dict())
        atomic_write_json(self.state_path, state.to_dict())
        return state

    def read_state(self) -> SimulationRunState:
        return SimulationRunState.from_dict(read_json_object(self.state_path))

    def _write_state_locked(
        self,
        state: SimulationRunState,
        changes: Mapping[str, Any],
    ) -> SimulationRunState:
        if state.is_terminal:
            raise SimulationRunStoreError("terminal Simulation worker state is immutable")
        next_status = str(changes.get("status", state.status))
        allowed = {
            "queued": {
                "queued", "starting", "cancelling", "failed", "cancelled",
                "paused", "waiting_provider", "needs_attention", "interrupted",
            },
            "starting": {
                "starting", "running", "cancelling", "failed", "cancelled",
                "paused", "waiting_provider", "needs_attention", "interrupted",
            },
            "running": {
                "running", "cancelling", "completed", "failed", "cancelled",
                "paused", "waiting_provider", "needs_attention", "interrupted",
            },
            "cancelling": {"cancelling", "cancelled", "failed"},
            # Continuation handoff states: no worker executes; the logical
            # run continues through a linked attempt or terminates here.
            "paused": {"paused", "continued", "cancelled", "failed"},
            "waiting_provider": {"waiting_provider", "continued", "cancelled", "failed"},
            "needs_attention": {"needs_attention", "continued", "cancelled", "failed"},
            "interrupted": {"interrupted", "continued", "cancelled", "failed"},
        }
        if next_status not in allowed.get(state.status, set()):
            raise SimulationRunStoreError(
                f"invalid Simulation state transition: {state.status} -> {next_status}"
            )
        next_state = replace(
            state,
            **dict(changes),
            revision=state.revision + 1,
            updated_at=utc_now_iso(),
        )
        SimulationRunState.from_dict(next_state.to_dict())
        atomic_write_json(self.state_path, next_state.to_dict())
        return next_state

    def update_state(self, **changes: Any) -> SimulationRunState:
        with self.control_lock():
            return self._write_state_locked(self.read_state(), changes)

    def attach_worker_identity(
        self, identity: SimulationWorkerIdentity
    ) -> SimulationRunState:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state
            if (
                identity.attempt_id != state.attempt_id
                or identity.worker_instance_id != state.worker_instance_id
            ):
                raise SimulationRunStoreError("worker identity does not match the attempt")
            changes: dict[str, Any] = {"worker_identity": identity}
            if state.status == "queued":
                changes.update(
                    status="starting",
                    phase="starting",
                    started_at=state.started_at or utc_now_iso(),
                )
            return self._write_state_locked(state, changes)

    def record_progress(
        self,
        event: str,
        *,
        state_changes: Mapping[str, Any] | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> tuple[SimulationRunState, dict[str, Any]]:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state, {}
            sequence = state.committed_sequence + 1
            envelope = {
                "schema_version": "simulation_worker_progress.v1",
                "attempt_id": state.attempt_id,
                "sequence": sequence,
                "event": str(event),
                "created_at": utc_now_iso(),
                "detail": dict(detail or {}),
            }
            append_jsonl(self.progress_path, envelope)
            changes = dict(state_changes or {})
            changes["committed_sequence"] = sequence
            next_state = self._write_state_locked(state, changes)
            return next_state, envelope

    def read_progress(self, *, after_sequence: int = 0) -> list[dict[str, Any]]:
        if not self.progress_path.is_file():
            return []
        committed = self.read_state().committed_sequence
        raw_lines = self.progress_path.read_bytes().splitlines()
        rows: list[dict[str, Any]] = []
        for index, raw_line in enumerate(raw_lines):
            if not raw_line.strip():
                continue
            try:
                payload = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if index == len(raw_lines) - 1:
                    break
                raise SimulationRunStoreError("progress log contains invalid committed JSON")
            if not isinstance(payload, dict):
                raise SimulationRunStoreError("progress row must be an object")
            sequence = payload.get("sequence")
            if isinstance(sequence, bool) or not isinstance(sequence, int):
                raise SimulationRunStoreError("progress sequence is invalid")
            if after_sequence < sequence <= committed:
                rows.append(payload)
        return rows

    def read_progress_snapshot(self) -> SimulationProgressSnapshot | None:
        if not self.progress_snapshot_path.is_file():
            return None
        snapshot = SimulationProgressSnapshot.from_dict(
            read_json_object(self.progress_snapshot_path)
        )
        state = self.read_state()
        if (
            snapshot.attempt_id != state.attempt_id
            or snapshot.worker_instance_id != state.worker_instance_id
            or snapshot.input_fingerprint != state.input_fingerprint
        ):
            raise SimulationRunStoreError(
                "Simulation progress snapshot identity mismatch"
            )
        return snapshot

    def mutate_progress_snapshot(
        self,
        initial: SimulationProgressSnapshot,
        mutator: Callable[
            [SimulationProgressSnapshot], SimulationProgressSnapshot
        ],
    ) -> SimulationProgressSnapshot:
        with self.progress_lock():
            existed = self.progress_snapshot_path.is_file()
            current = self.read_progress_snapshot() if existed else initial
            projected = mutator(current)
            if not isinstance(projected, SimulationProgressSnapshot):
                raise SimulationRunStoreError(
                    "Simulation progress mutator returned an invalid snapshot"
                )
            state = self.read_state()
            if (
                projected.attempt_id != state.attempt_id
                or projected.worker_instance_id != state.worker_instance_id
                or projected.input_fingerprint != state.input_fingerprint
            ):
                raise SimulationRunStoreError(
                    "Simulation progress write identity mismatch"
                )
            SimulationProgressSnapshot.from_dict(projected.to_dict())
            if not existed or projected != current:
                if existed and projected.revision <= current.revision:
                    raise SimulationRunStoreError(
                        "Simulation progress revision must advance"
                    )
                atomic_write_json(self.progress_snapshot_path, projected.to_dict())
            return projected

    def write_heartbeat(self, identity: SimulationWorkerIdentity) -> None:
        atomic_write_json(
            self.heartbeat_path,
            {
                "schema_version": "simulation_worker_heartbeat.v1",
                **identity.to_dict(),
                "heartbeat_at": utc_now_iso(),
            },
        )

    def request_cancel(self, *, attempt_id: str) -> bool:
        with self.control_lock():
            state = self.read_state()
            if state.attempt_id != str(attempt_id):
                raise SimulationRunStoreError("cancellation attempt identity mismatch")
            if (state.is_terminal or state.phase in {"verifying", "publishing", "completed"}
                    or self.read_input().get("operation") == "finalize_only"):
                return False
            if self.cancel_path.exists():
                return True
            atomic_write_json(
                self.cancel_path,
                {
                    "schema_version": "simulation_worker_command.v1",
                    "command": "cancel",
                    "attempt_id": state.attempt_id,
                    "created_at": utc_now_iso(),
                },
            )
            if state.status in CONTINUATION_HANDOFF_STATUSES:
                # No worker is executing: the cancellation is committed
                # immediately instead of waiting for a cooperative interrupt.
                self._write_state_locked(
                    state,
                    {
                        "status": "cancelled",
                        "phase": "cancelled",
                        "cancellation_requested": True,
                        "finished_at": utc_now_iso(),
                        "error": {
                            "type": "cancelled",
                            "message": "Simulation cancelled while paused.",
                        },
                    },
                )
                return True
            self._write_state_locked(
                state,
                {"status": "cancelling", "phase": "cancelling", "cancellation_requested": True},
            )
            return True

    def request_pause(self, *, attempt_id: str) -> bool:
        """Request a cooperative durable pause.

        The request is recorded immediately (UI shows *Pausing*); the worker
        acknowledges by committing its cursor and transitioning to
        ``paused`` at the next restorable boundary. A forced stop is never a
        graceful-pause acknowledgement — an unacknowledged request yields
        *Interrupted* under reconciliation.
        """
        with self.control_lock():
            state = self.read_state()
            if state.attempt_id != str(attempt_id):
                raise SimulationRunStoreError("pause attempt identity mismatch")
            if state.is_terminal or state.phase in {"verifying", "publishing", "completed"}:
                return False
            if (self.read_input().get("operation") == "finalize_only"
                    or not self.read_input().get("continuation")
                    or state.status in CONTINUATION_HANDOFF_STATUSES):
                return False
            if self.pause_path.exists():
                return True
            atomic_write_json(
                self.pause_path,
                {
                    "schema_version": "simulation_worker_command.v1",
                    "command": "pause",
                    "attempt_id": state.attempt_id,
                    "created_at": utc_now_iso(),
                },
            )
            self._write_state_locked(
                state,
                {"phase": "pausing", "pause_requested": True},
            )
            return True

    def pause_requested(self) -> bool:
        if not self.pause_path.is_file():
            return False
        try:
            payload = read_json_object(self.pause_path)
            state = self.read_state()
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return False
        return (
            payload.get("schema_version") == "simulation_worker_command.v1"
            and payload.get("command") == "pause"
            and payload.get("attempt_id") == state.attempt_id
        )

    def cancellation_requested(self) -> bool:
        if not self.cancel_path.is_file():
            return False
        try:
            payload = read_json_object(self.cancel_path)
            state = self.read_state()
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return False
        return (
            payload.get("schema_version") == "simulation_worker_command.v1"
            and payload.get("command") == "cancel"
            and payload.get("attempt_id") == state.attempt_id
        )

    def write_result(self, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        if body.get("schema_version") != "simulation_worker_result.v1":
            raise SimulationRunStoreError("Unsupported Simulation worker result schema")
        if body.get("status") not in {"completed", "failed", "cancelled"}:
            raise SimulationRunStoreError("Simulation worker result must be terminal")
        if self.result_path.exists():
            if read_json_object(self.result_path) != body:
                raise SimulationRunStoreError("result.json is write-once")
            return
        atomic_write_json(self.result_path, body)

    def write_worker_exit(self, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        if self.worker_exit_path.exists():
            return
        atomic_write_json(self.worker_exit_path, body)


__all__ = [
    "SimulationRunStore",
    "SimulationRunStoreError",
    "utc_now_iso",
]
