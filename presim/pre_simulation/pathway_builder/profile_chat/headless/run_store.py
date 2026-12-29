"""Crash-consistent filesystem ownership for one profile-chat attempt."""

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

from .models import ProfileChatRunState, ProfileChatWorkerIdentity


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ProfileChatRunStoreError(RuntimeError):
    pass


class ProfileChatRunStore:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.input_path = self.run_dir / "input.json"
        self.state_path = self.run_dir / "state.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.candidate_path = self.run_dir / "candidate_conversation.json"
        self.result_path = self.run_dir / "result.json"
        self.worker_exit_path = self.run_dir / "worker_exit.json"
        self.worker_log_path = self.run_dir / "worker.log"
        self.progress_path = self.run_dir / "progress" / "chat.jsonl"
        self.cancel_path = self.run_dir / "control" / "cancel.json"
        self.locks_dir = self.run_dir / "locks"
        self.control_lock_path = self.locks_dir / "control.lock"
        self.finalize_lock_path = self.locks_dir / "finalize.lock"
        for directory in (
            self.run_dir,
            self.progress_path.parent,
            self.cancel_path.parent,
            self.locks_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def control_lock(self, *, timeout: float = 30) -> Iterator[None]:
        with FileLock(str(self.control_lock_path), timeout=timeout):
            yield

    @contextmanager
    def finalize_lock(self, *, timeout: float = 30) -> Iterator[None]:
        with FileLock(str(self.finalize_lock_path), timeout=timeout):
            yield

    def create_input(self, payload: Mapping[str, Any]) -> str:
        if self.input_path.exists():
            raise ProfileChatRunStoreError("input.json already exists")
        body = dict(payload)
        if body.get("schema_version") != "pathway_profile_chat_worker_input.v1":
            raise ProfileChatRunStoreError("Unsupported profile-chat input schema")
        request = body.get("request")
        if not isinstance(request, Mapping):
            raise ProfileChatRunStoreError("worker input requires request")
        body.pop("input_fingerprint", None)
        body.pop("envelope_fingerprint", None)
        input_fingerprint = json_fingerprint(request)
        body["input_fingerprint"] = input_fingerprint
        body["envelope_fingerprint"] = json_fingerprint(body)
        atomic_write_json(self.input_path, body)
        return input_fingerprint

    def read_input(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        body = read_json_object(self.input_path)
        if body.get("schema_version") != "pathway_profile_chat_worker_input.v1":
            raise ProfileChatRunStoreError("Unsupported profile-chat input schema")
        request = body.get("request")
        if not isinstance(request, dict):
            raise ProfileChatRunStoreError("worker request is invalid")
        expected_envelope = body.get("envelope_fingerprint")
        envelope = dict(body)
        envelope.pop("envelope_fingerprint", None)
        if expected_envelope != json_fingerprint(envelope):
            raise ProfileChatRunStoreError("worker input envelope was modified")
        observed = json_fingerprint(request)
        if body.get("input_fingerprint") != observed:
            raise ProfileChatRunStoreError("worker input fingerprint is invalid")
        if expected_fingerprint is not None and observed != expected_fingerprint:
            raise ProfileChatRunStoreError("worker input fingerprint mismatch")
        return body

    def create_state(self, state: ProfileChatRunState) -> ProfileChatRunState:
        if self.state_path.exists():
            raise ProfileChatRunStoreError("state.json already exists")
        ProfileChatRunState.from_dict(state.to_dict())
        atomic_write_json(self.state_path, state.to_dict())
        return state

    def read_state(self) -> ProfileChatRunState:
        return ProfileChatRunState.from_dict(read_json_object(self.state_path))

    def _write_state_locked(
        self,
        state: ProfileChatRunState,
        changes: Mapping[str, Any],
    ) -> ProfileChatRunState:
        if state.is_terminal:
            raise ProfileChatRunStoreError("terminal profile-chat state is immutable")
        next_status = str(changes.get("status", state.status))
        allowed = {
            "queued": {
                "queued",
                "starting",
                "running",
                "cancelling",
                "failed",
                "cancelled",
            },
            "starting": {
                "starting",
                "running",
                "cancelling",
                "failed",
                "cancelled",
            },
            "running": {
                "running",
                "cancelling",
                "completed",
                "failed",
                "cancelled",
            },
            "cancelling": {"cancelling", "cancelled", "failed"},
        }
        if next_status not in allowed.get(state.status, set()):
            raise ProfileChatRunStoreError(
                f"invalid profile-chat transition: {state.status} -> {next_status}"
            )
        next_state = replace(
            state,
            **dict(changes),
            revision=state.revision + 1,
            updated_at=utc_now_iso(),
        )
        ProfileChatRunState.from_dict(next_state.to_dict())
        atomic_write_json(self.state_path, next_state.to_dict())
        return next_state

    def update_state(self, **changes: Any) -> ProfileChatRunState:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state
            return self._write_state_locked(state, changes)

    def attach_worker_identity(
        self, identity: ProfileChatWorkerIdentity
    ) -> ProfileChatRunState:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state
            if (
                identity.attempt_id != state.attempt_id
                or identity.worker_instance_id != state.worker_instance_id
            ):
                raise ProfileChatRunStoreError("worker identity mismatch")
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
    ) -> tuple[ProfileChatRunState, dict[str, Any]]:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state, {}
            sequence = state.committed_sequence + 1
            envelope = {
                "schema_version": "pathway_profile_chat_worker_progress.v1",
                "operation_id": state.operation_id,
                "attempt_id": state.attempt_id,
                "conversation_id": state.conversation_id,
                "sequence": sequence,
                "event": str(event),
                "recorded_at": utc_now_iso(),
                "detail": dict(detail or {}),
            }
            append_jsonl(self.progress_path, envelope)
            changes = dict(state_changes or {})
            changes["committed_sequence"] = sequence
            return self._write_state_locked(state, changes), envelope

    def read_progress(self, *, after_sequence: int = 0) -> list[dict[str, Any]]:
        if not self.progress_path.is_file():
            return []
        committed = self.read_state().committed_sequence
        output: list[dict[str, Any]] = []
        with self.progress_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                sequence = payload.get("sequence")
                if (
                    isinstance(sequence, int)
                    and not isinstance(sequence, bool)
                    and after_sequence < sequence <= committed
                ):
                    output.append(payload)
        return output

    def write_heartbeat(self, identity: ProfileChatWorkerIdentity) -> None:
        state = self.read_state()
        if state.is_terminal:
            return
        if (
            identity.attempt_id != state.attempt_id
            or identity.worker_instance_id != state.worker_instance_id
        ):
            raise ProfileChatRunStoreError("heartbeat identity mismatch")
        atomic_write_json(
            self.heartbeat_path,
            {
                "schema_version": "pathway_profile_chat_worker_heartbeat.v1",
                **identity.to_dict(),
                "heartbeat_at": utc_now_iso(),
                "state_revision": state.revision,
                "status": state.status,
                "phase": state.phase,
            },
        )

    def write_candidate(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.candidate_path, dict(payload))

    def read_candidate(self) -> dict[str, Any] | None:
        return (
            read_json_object(self.candidate_path)
            if self.candidate_path.is_file()
            else None
        )

    def write_result(self, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        if self.result_path.exists():
            if read_json_object(self.result_path) != body:
                raise ProfileChatRunStoreError("terminal result is immutable")
            return
        atomic_write_json(self.result_path, body)

    def write_worker_exit(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.worker_exit_path, dict(payload))

    def request_cancel(self, *, attempt_id: str) -> bool:
        with self.control_lock():
            state = self.read_state()
            if state.attempt_id != str(attempt_id):
                raise ProfileChatRunStoreError("cancel attempt identity mismatch")
            if state.is_terminal:
                return False
            if not self.cancel_path.exists():
                atomic_write_json(
                    self.cancel_path,
                    {
                        "schema_version": "pathway_profile_chat_cancel.v1",
                        "operation_id": state.operation_id,
                        "attempt_id": state.attempt_id,
                        "requested_at": utc_now_iso(),
                    },
                )
            if state.status != "cancelling":
                self._write_state_locked(
                    state,
                    {
                        "status": "cancelling",
                        "phase": "cancelling",
                        "cancellation_requested": True,
                    },
                )
            return True

    def cancellation_requested(self) -> bool:
        return self.cancel_path.is_file()


__all__ = [
    "ProfileChatRunStore",
    "ProfileChatRunStoreError",
    "utc_now_iso",
]
