"""Filesystem contract for one detached local run."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from filelock import FileLock

from .atomic_io import (
    append_jsonl,
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)
from .models import (
    NONTERMINAL_STATUSES,
    TERMINAL_STATUSES,
    Heartbeat,
    RunState,
    WorkerCommand,
    WorkerResult,
)


INPUT_SCHEMA = "profile_headless_input.v1"
PROGRESS_SCHEMA = "pre_simulation_worker_progress.v1"


class RunStoreError(RuntimeError):
    pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir).resolve()
        self.input_path = self.run_dir / "input.json"
        self.state_path = self.run_dir / "state.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.worker_exit_path = self.run_dir / "worker_exit.json"
        self.result_path = self.run_dir / "result.json"
        self.worker_log_path = self.run_dir / "worker.log"
        self.control_dir = self.run_dir / "control"
        self.decisions_dir = self.control_dir / "decisions"
        self.cancel_path = self.control_dir / "cancel.json"
        self.progress_dir = self.run_dir / "progress"
        self.locks_dir = self.run_dir / "locks"
        self.control_lock_path = self.locks_dir / "control.lock"
        self.finalize_lock_path = self.locks_dir / "finalize.lock"

    def create_layout(self) -> None:
        for directory in (
            self.run_dir,
            self.control_dir,
            self.decisions_dir,
            self.progress_dir,
            self.locks_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        for phase in ("stage1", "stage2", "builder"):
            (self.progress_dir / f"{phase}.jsonl").touch(exist_ok=True)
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
            raise RunStoreError("input.json is immutable and already exists")
        body = dict(payload)
        if body.get("schema_version") != INPUT_SCHEMA:
            raise RunStoreError("Unsupported headless input schema")
        fingerprint = json_fingerprint(body)
        atomic_write_json(self.input_path, body)
        return fingerprint

    def read_input(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        payload = read_json_object(self.input_path)
        if payload.get("schema_version") != INPUT_SCHEMA:
            raise RunStoreError("Unsupported headless input schema")
        actual = json_fingerprint(payload)
        if expected_fingerprint is not None and actual != expected_fingerprint:
            raise RunStoreError("Headless input fingerprint mismatch")
        return payload

    def create_state(self, state: RunState) -> RunState:
        if self.state_path.exists():
            raise RunStoreError("state.json already exists")
        RunState.from_dict(state.to_dict())
        atomic_write_json(self.state_path, state.to_dict())
        return state

    def read_state(self) -> RunState:
        return RunState.from_dict(read_json_object(self.state_path))

    def _write_state_locked(self, prior: RunState, changes: Mapping[str, Any]) -> RunState:
        if prior.is_terminal:
            raise RunStoreError("Terminal run state is immutable")
        next_status = str(changes.get("status", prior.status))
        allowed = {
            "queued": {"queued", "starting", "failed", "cancelled"},
            "starting": {"starting", "running", "failed", "cancelled"},
            "running": {"running", "waiting", "completed", "failed", "cancelled"},
            "waiting": {"waiting", "running", "failed", "cancelled"},
        }
        if next_status not in allowed.get(prior.status, set()):
            raise RunStoreError(
                f"Invalid lifecycle transition {prior.status!r} -> {next_status!r}"
            )
        now = utc_now_iso()
        next_state = replace(
            prior,
            **dict(changes),
            revision=prior.revision + 1,
            updated_at=now,
            started_at=(
                prior.started_at
                or (now if next_status in {"starting", "running", "waiting"} else None)
            ),
            finished_at=(now if next_status in TERMINAL_STATUSES else prior.finished_at),
        )
        RunState.from_dict(next_state.to_dict())
        atomic_write_json(self.state_path, next_state.to_dict())
        return next_state

    def update_state(self, **changes: Any) -> RunState:
        with self.control_lock():
            return self._write_state_locked(self.read_state(), changes)

    def append_progress(
        self,
        phase: str,
        *,
        order_id: str | None,
        scheduler_event: str | None,
        controller_phase: str | None,
        snapshot: Mapping[str, Any],
        state_changes: Mapping[str, Any] | None = None,
    ) -> tuple[RunState, dict[str, Any]]:
        if phase not in {"stage1", "stage2", "builder"}:
            raise RunStoreError(f"Invalid progress phase: {phase}")
        with self.control_lock():
            state = self.read_state()
            if state.status not in NONTERMINAL_STATUSES:
                raise RunStoreError("Cannot append progress to a terminal run")
            sequence = state.committed_sequences[phase] + 1
            envelope = {
                "schema_version": PROGRESS_SCHEMA,
                "sequence": sequence,
                "phase": phase,
                "order_id": order_id,
                "scheduler_event": scheduler_event,
                "controller_phase": controller_phase,
                "snapshot": dict(snapshot),
                "created_at": utc_now_iso(),
            }
            append_jsonl(self.progress_dir / f"{phase}.jsonl", envelope)
            sequences = dict(state.committed_sequences)
            sequences[phase] = sequence
            changes = dict(state_changes or {})
            changes.update(
                {
                    "committed_sequences": sequences,
                    "latest_snapshot": dict(snapshot),
                    "active_order_id": order_id,
                }
            )
            return self._write_state_locked(state, changes), envelope

    def read_progress(self, phase: str, *, after_sequence: int = 0) -> list[dict[str, Any]]:
        state = self.read_state()
        committed = state.committed_sequences.get(phase, 0)
        if committed <= after_sequence:
            return []
        path = self.progress_dir / f"{phase}.jsonl"
        rows: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    sequence = payload.get("sequence")
                    if (
                        isinstance(sequence, int)
                        and after_sequence < sequence <= committed
                    ):
                        rows.append(payload)
        except FileNotFoundError:
            return []
        return rows

    def write_heartbeat(self, payload: Mapping[str, Any]) -> None:
        heartbeat = Heartbeat.from_dict(payload)
        atomic_write_json(self.heartbeat_path, heartbeat.to_dict())

    def request_cancel(self, *, run_id: str) -> bool:
        with self.control_lock():
            state = self.read_state()
            if state.run_id != run_id:
                raise RunStoreError("Cancellation run identity mismatch")
            if state.is_terminal or self.cancel_path.exists():
                return False
            command = WorkerCommand(
                command="cancel",
                run_id=run_id,
                created_at=utc_now_iso(),
            )
            atomic_write_json(self.cancel_path, command.to_dict())
            self._write_state_locked(state, {"cancellation_requested": True})
            return True

    def cancellation_requested(self) -> bool:
        if not self.cancel_path.is_file():
            return False
        command = WorkerCommand.from_dict(read_json_object(self.cancel_path))
        return command.run_id == self.read_state().run_id

    def decision_path(self, decision_id: str) -> Path:
        safe = "".join(
            character
            for character in str(decision_id)
            if character.isalnum() or character in "-_."
        )
        if safe != str(decision_id) or not safe:
            raise RunStoreError("Unsafe decision identity")
        return self.decisions_dir / f"{safe}.json"

    def submit_decision(
        self,
        *,
        run_id: str,
        decision_id: str,
        accepted: bool,
        expected_revision: int,
    ) -> bool:
        with self.control_lock():
            state = self.read_state()
            pending = state.pending_decision or {}
            path = self.decision_path(decision_id)
            if path.exists():
                return False
            if self.cancel_path.exists():
                return False
            if (
                state.run_id != run_id
                or state.status != "waiting"
                or pending.get("decision_id") != decision_id
                or state.revision != expected_revision
            ):
                return False
            command = WorkerCommand(
                command="stage1_extension_decision",
                run_id=run_id,
                decision_id=decision_id,
                accepted=bool(accepted),
                expected_revision=expected_revision,
                created_at=utc_now_iso(),
            )
            atomic_write_json(path, command.to_dict())
            return True

    def read_pending_command(self, decision_id: str) -> tuple[str, bool | None] | None:
        # Cancellation has deterministic precedence over a simultaneous decision.
        if self.cancellation_requested():
            return ("cancel", None)
        path = self.decision_path(decision_id)
        if not path.is_file():
            return None
        payload = WorkerCommand.from_dict(read_json_object(path))
        state = self.read_state()
        if (
            payload.run_id != state.run_id
            or payload.decision_id != decision_id
        ):
            return None
        return ("decision", bool(payload.accepted))

    def write_result(self, payload: Mapping[str, Any]) -> None:
        result = WorkerResult.from_dict(payload)
        normalized = result.to_dict()
        if self.result_path.exists():
            existing = read_json_object(self.result_path)
            if existing != normalized:
                raise RunStoreError("result.json is write-once")
            return
        atomic_write_json(self.result_path, normalized)

    def write_worker_exit(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.worker_exit_path, dict(payload))
