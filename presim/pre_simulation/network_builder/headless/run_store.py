"""Crash-consistent filesystem ownership for one Network attempt."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from filelock import FileLock

from pre_simulation.shared.worker_runtime.atomic_io import (
    append_jsonl,
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)

from .models import CANCELLABLE_PHASES, NetworkRunState, NetworkWorkerIdentity, TERMINAL_STATUSES


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class NetworkRunStoreError(RuntimeError):
    pass


class NetworkRunStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir).resolve()
        self.input_path = self.run_dir / "input.json"
        self.state_path = self.run_dir / "state.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.worker_exit_path = self.run_dir / "worker_exit.json"
        self.result_path = self.run_dir / "result.json"
        self.worker_log_path = self.run_dir / "worker.log"
        self.progress_dir = self.run_dir / "progress"
        self.progress_path = self.progress_dir / "network.jsonl"
        self.control_dir = self.run_dir / "control"
        self.cancel_path = self.control_dir / "cancel.json"
        self.locks_dir = self.run_dir / "locks"
        self.control_lock_path = self.locks_dir / "control.lock"
        self.finalize_lock_path = self.locks_dir / "finalize.lock"
        self.artifacts_dir = self.run_dir / "artifacts"
        self.package_manifest_path = self.artifacts_dir / "package_manifest.json"
        self.review_result_path = self.artifacts_dir / "review_result.json.gz"
        self.unified_network_path = self.artifacts_dir / "unified_network.json.gz"
        self.run_report_path = self.artifacts_dir / "run_report.json.gz"

    def create_layout(self) -> None:
        for directory in (
            self.run_dir,
            self.progress_dir,
            self.control_dir,
            self.locks_dir,
            self.artifacts_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.progress_path.touch(exist_ok=True)
        self.worker_log_path.touch(exist_ok=True)

    @contextmanager
    def control_lock(self) -> Iterator[None]:
        with FileLock(str(self.control_lock_path), timeout=30):
            yield

    @contextmanager
    def finalize_lock(self, *, timeout: float = 30) -> Iterator[None]:
        with FileLock(str(self.finalize_lock_path), timeout=timeout):
            yield

    def create_input(self, payload: Mapping[str, Any]) -> str:
        self.create_layout()
        if self.input_path.exists():
            raise NetworkRunStoreError("input.json is immutable and already exists")
        body = dict(payload)
        required = {
            "attempt_id", "project_id", "project_store_root", "worker_instance_id",
            "execution_token", "request", "created_at",
        }
        missing = sorted(required - set(body))
        if missing:
            raise NetworkRunStoreError(
                f"Network worker input is missing fields: {', '.join(missing)}"
            )
        fingerprint = json_fingerprint(body)
        atomic_write_json(self.input_path, body)
        return fingerprint

    def read_input(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        payload = read_json_object(self.input_path)
        if expected_fingerprint is not None and json_fingerprint(payload) != expected_fingerprint:
            raise NetworkRunStoreError("Network worker input fingerprint mismatch")
        return payload

    def create_state(self, state: NetworkRunState) -> NetworkRunState:
        if self.state_path.exists():
            raise NetworkRunStoreError("state.json already exists")
        NetworkRunState.from_dict(state.to_dict())
        atomic_write_json(self.state_path, state.to_dict())
        return state

    def read_state(self) -> NetworkRunState:
        return NetworkRunState.from_dict(read_json_object(self.state_path))

    def _write_state_locked(
        self, prior: NetworkRunState, changes: Mapping[str, Any]
    ) -> NetworkRunState:
        if prior.is_terminal:
            raise NetworkRunStoreError("terminal Network worker state is immutable")
        next_status = str(changes.get("status", prior.status))
        allowed = {
            "queued": {"queued", "starting", "failed", "cancelled"},
            "starting": {"starting", "running", "failed", "cancelled"},
            "running": {"running", "completed", "failed", "cancelled"},
        }
        if next_status not in allowed.get(prior.status, set()):
            raise NetworkRunStoreError(
                f"invalid Network lifecycle transition {prior.status!r} -> {next_status!r}"
            )
        now = utc_now_iso()
        next_state = replace(
            prior,
            **dict(changes),
            revision=prior.revision + 1,
            updated_at=now,
            started_at=prior.started_at or (now if next_status in {"starting", "running"} else None),
            finished_at=now if next_status in TERMINAL_STATUSES else prior.finished_at,
        )
        NetworkRunState.from_dict(next_state.to_dict())
        atomic_write_json(self.state_path, next_state.to_dict())
        return next_state

    def update_state(self, **changes: Any) -> NetworkRunState:
        with self.control_lock():
            return self._write_state_locked(self.read_state(), changes)

    def attach_identity(self, identity: NetworkWorkerIdentity) -> NetworkRunState:
        """Record launch identity without regressing a fast worker's lifecycle."""
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state
            changes: dict[str, Any] = {"worker_identity": identity}
            if state.status == "queued":
                changes.update({"status": "starting", "phase": "loading_population"})
            return self._write_state_locked(state, changes)

    def append_progress(
        self,
        *,
        phase: str,
        event: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        state_changes: Mapping[str, Any] | None = None,
    ) -> tuple[NetworkRunState, dict[str, Any]]:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                raise NetworkRunStoreError("cannot append progress to a terminal attempt")
            sequence = state.committed_sequence + 1
            envelope = {
                "sequence": sequence,
                "phase": str(phase),
                "event": dict(event),
                "snapshot": dict(snapshot),
                "created_at": utc_now_iso(),
            }
            # Commit row first; state.committed_sequence makes it authoritative.
            append_jsonl(self.progress_path, envelope)
            changes = dict(state_changes or {})
            changes.update(
                {
                    "phase": str(phase),
                    "latest_snapshot": dict(snapshot),
                    "committed_sequence": sequence,
                }
            )
            return self._write_state_locked(state, changes), envelope

    def read_progress(self, *, after_sequence: int = 0) -> list[dict[str, Any]]:
        committed = self.read_state().committed_sequence
        if committed <= int(after_sequence):
            return []
        rows: list[dict[str, Any]] = []
        try:
            with self.progress_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    sequence = payload.get("sequence")
                    if isinstance(sequence, int) and int(after_sequence) < sequence <= committed:
                        rows.append(payload)
        except FileNotFoundError:
            return []
        return rows

    def write_heartbeat(self, identity: NetworkWorkerIdentity) -> None:
        atomic_write_json(
            self.heartbeat_path,
            {**identity.to_dict(), "heartbeat_at": utc_now_iso()},
        )

    def request_cancel(self, *, attempt_id: str) -> bool:
        with self.control_lock():
            state = self.read_state()
            if state.attempt_id != str(attempt_id):
                raise NetworkRunStoreError("cancellation attempt identity mismatch")
            if (
                state.is_terminal
                or state.phase not in CANCELLABLE_PHASES
                or self.cancel_path.exists()
            ):
                return False
            atomic_write_json(
                self.cancel_path,
                {
                    "command": "cancel",
                    "attempt_id": state.attempt_id,
                    "created_at": utc_now_iso(),
                },
            )
            self._write_state_locked(state, {"cancellation_requested": True})
            return True

    def cancellation_requested(self) -> bool:
        if not self.cancel_path.is_file():
            return False
        payload = read_json_object(self.cancel_path)
        return (
            payload.get("command") == "cancel"
            and payload.get("attempt_id") == self.read_state().attempt_id
        )

    def begin_publishing(self, *, snapshot: Mapping[str, Any]) -> NetworkRunState:
        """Atomically close cancellation and enter the publication boundary."""
        with self.control_lock():
            state = self.read_state()
            if self.cancel_path.is_file():
                raise NetworkRunStoreError("Network cancellation requested")
            return self._write_state_locked(
                state,
                {"status": "running", "phase": "publishing", "latest_snapshot": dict(snapshot)},
            )

    def write_result(self, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        required = {"attempt_id", "project_id", "status", "paths"}
        missing = sorted(required - set(body))
        if missing:
            raise NetworkRunStoreError(
                f"Network result is missing fields: {', '.join(missing)}"
            )
        if str(body.get("status")) not in TERMINAL_STATUSES:
            raise NetworkRunStoreError("Network result status must be terminal")
        if self.result_path.exists():
            if read_json_object(self.result_path) != body:
                raise NetworkRunStoreError("result.json is write-once")
            return
        atomic_write_json(self.result_path, body)

    def write_worker_exit(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.worker_exit_path, dict(payload))


__all__ = ["NetworkRunStore", "NetworkRunStoreError", "utc_now_iso"]
