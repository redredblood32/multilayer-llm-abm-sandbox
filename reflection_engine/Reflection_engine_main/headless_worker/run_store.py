"""Crash-consistent filesystem store for detached Reflection attempts."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from shared_json_io import platform_io

from .atomic_io import (
    append_jsonl,
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)

from reflection_engine.Reflection_engine_main.reflection_execution_control import (
    ReflectionCancellationRequested,
)

from .models import (
    ACTIVE_SCHEMA,
    CANCEL_SCHEMA,
    HEARTBEAT_SCHEMA,
    INPUT_SCHEMA,
    NONTERMINAL_STATUSES,
    PROGRESS_SCHEMA,
    RESULT_SCHEMA,
    TERMINAL_STATUSES,
    ReflectionAttemptHandle,
    ReflectionWorkerIdentity,
    ReflectionWorkerState,
)


_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9._-]+")
_SECRET_KEY = re.compile(
    r"(?i)^(?:api[_-]?key|apikey|authorization|credential|password|secret|"
    r"access[_-]?token|refresh[_-]?token|private[_-]?key|bearer)$"
)
_SECRET_VALUE = re.compile(
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}\b|\bsk-[A-Za-z0-9._-]{8,}\b"
)


class ReflectionWorkerStoreError(RuntimeError):
    """A durable worker runtime contract was unavailable or invalid."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_component(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text or _SAFE_COMPONENT.fullmatch(text) is None:
        raise ReflectionWorkerStoreError(f"Unsafe {label}")
    return text


def _assert_credential_free(value: Any, *, path: str = "input") -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            normalized = key.casefold().replace("-", "_")
            if normalized != "api_key_status" and _SECRET_KEY.fullmatch(normalized):
                raise ReflectionWorkerStoreError(
                    f"Credential field is not allowed in {path}.{key}"
                )
            _assert_credential_free(child, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_credential_free(child, path=f"{path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_VALUE.search(value):
        raise ReflectionWorkerStoreError(
            f"Credential material is not allowed in {path}"
        )


@contextmanager
def _advisory_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        platform_io.lock(handle)
        try:
            yield
        finally:
            platform_io.unlock(handle)


class ReflectionAttemptStore:
    """Own every supplemental file for one detached attempt."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.input_path = self.run_dir / "input.json"
        self.state_path = self.run_dir / "state.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.result_path = self.run_dir / "result.json"
        self.worker_exit_path = self.run_dir / "worker_exit.json"
        self.worker_log_path = self.run_dir / "worker.log"
        self.progress_path = self.run_dir / "progress" / "reflection.jsonl"
        self.cancel_path = self.run_dir / "control" / "cancel.json"
        self.control_lock_path = self.run_dir / "locks" / "control.lock"
        self.finalize_lock_path = self.run_dir / "locks" / "finalize.lock"

    def create_layout(self) -> None:
        for path in (
            self.run_dir,
            self.progress_path.parent,
            self.cancel_path.parent,
            self.control_lock_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.progress_path.touch(exist_ok=True)
        self.worker_log_path.touch(exist_ok=True)

    @contextmanager
    def control_lock(self) -> Iterator[None]:
        with _advisory_lock(self.control_lock_path):
            yield

    @contextmanager
    def finalize_lock(self) -> Iterator[None]:
        with _advisory_lock(self.finalize_lock_path):
            yield

    def create_input(self, payload: Mapping[str, Any]) -> str:
        self.create_layout()
        if self.input_path.exists():
            raise ReflectionWorkerStoreError("input.json is immutable")
        body = dict(payload)
        if body.get("schema_version") != INPUT_SCHEMA:
            raise ReflectionWorkerStoreError("Unsupported Reflection worker input")
        _assert_credential_free(body)
        fingerprint = json_fingerprint(body)
        atomic_write_json(self.input_path, body)
        return fingerprint

    def read_input(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        payload = read_json_object(self.input_path)
        if payload.get("schema_version") != INPUT_SCHEMA:
            raise ReflectionWorkerStoreError("Unsupported Reflection worker input")
        _assert_credential_free(payload)
        if expected_fingerprint is not None and json_fingerprint(payload) != expected_fingerprint:
            raise ReflectionWorkerStoreError("Reflection worker input fingerprint changed")
        return payload

    def create_state(self, state: ReflectionWorkerState) -> ReflectionWorkerState:
        if self.state_path.exists():
            raise ReflectionWorkerStoreError("state.json already exists")
        ReflectionWorkerState.from_dict(state.to_dict())
        atomic_write_json(self.state_path, state.to_dict())
        return state

    def read_state(self) -> ReflectionWorkerState:
        return ReflectionWorkerState.from_dict(read_json_object(self.state_path))

    def _write_state_locked(
        self,
        prior: ReflectionWorkerState,
        changes: Mapping[str, Any],
        *,
        allow_terminal_rewrite: bool = False,
    ) -> ReflectionWorkerState:
        if prior.is_terminal and not allow_terminal_rewrite:
            raise ReflectionWorkerStoreError("Terminal Reflection worker state is immutable")
        next_status = str(changes.get("status", prior.status))
        allowed = {
            "queued": {
                "queued",
                "starting",
                "running",
                "completed",
                "failed",
                "cancelled",
            },
            "starting": {
                "starting",
                "running",
                "completed",
                "failed",
                "cancelled",
            },
            "running": {"running", "completed", "failed", "cancelled"},
        }
        if not prior.is_terminal and next_status not in allowed.get(prior.status, set()):
            raise ReflectionWorkerStoreError(
                f"Invalid Reflection worker transition {prior.status!r} -> {next_status!r}"
            )
        now = utc_now_iso()
        next_state = replace(
            prior,
            **dict(changes),
            revision=prior.revision + 1,
            updated_at=now,
            started_at=(
                prior.started_at
                or (now if next_status in {"starting", "running"} else None)
            ),
            finished_at=(now if next_status in TERMINAL_STATUSES else prior.finished_at),
        )
        ReflectionWorkerState.from_dict(next_state.to_dict())
        atomic_write_json(self.state_path, next_state.to_dict())
        return next_state

    def update_state(self, **changes: Any) -> ReflectionWorkerState:
        with self.control_lock():
            return self._write_state_locked(self.read_state(), changes)

    def attach_worker_identity(
        self,
        identity: ReflectionWorkerIdentity,
    ) -> ReflectionWorkerState:
        with self.control_lock():
            state = self.read_state()
            if state.handle != ReflectionAttemptHandle(
                identity.execution_id,
                identity.attempt_id,
                identity.worker_instance_id,
            ):
                raise ReflectionWorkerStoreError("Worker identity does not match attempt")
            if state.worker_identity is not None:
                existing = state.worker_identity
                same_process = (
                    existing.execution_id == identity.execution_id
                    and existing.attempt_id == identity.attempt_id
                    and existing.worker_instance_id == identity.worker_instance_id
                    and existing.pid == identity.pid
                    and abs(
                        existing.process_create_time - identity.process_create_time
                    )
                    <= 0.01
                )
                if not same_process:
                    raise ReflectionWorkerStoreError("Another process owns this attempt")
                return state
            if state.is_terminal:
                return state
            return self._write_state_locked(
                state,
                {"worker_identity": identity, "status": "starting", "phase": "launching"},
            )

    def append_progress(
        self,
        event: Mapping[str, Any],
        *,
        progress_snapshot: Mapping[str, Any],
        phase: str,
        counts: Mapping[str, int],
    ) -> tuple[ReflectionWorkerState, dict[str, Any]]:
        with self.control_lock():
            state = self.read_state()
            if state.status not in NONTERMINAL_STATUSES:
                raise ReflectionWorkerStoreError("Cannot append progress to terminal attempt")
            sequence = state.committed_sequence + 1
            envelope = {
                "schema_version": PROGRESS_SCHEMA,
                "execution_id": state.execution_id,
                "attempt_id": state.attempt_id,
                "worker_instance_id": state.worker_instance_id,
                "sequence": sequence,
                "phase": str(phase),
                "event": dict(event),
                "progress_snapshot": dict(progress_snapshot),
                "created_at": utc_now_iso(),
            }
            append_jsonl(self.progress_path, envelope)
            merged_counts = dict(state.counts)
            for key, value in counts.items():
                normalized = max(0, int(value))
                merged_counts[str(key)] = max(
                    normalized,
                    int(merged_counts.get(str(key), 0) or 0),
                )
            next_state = self._write_state_locked(
                state,
                {
                    "status": "running",
                    "phase": str(phase),
                    "committed_sequence": sequence,
                    "progress_snapshot": dict(progress_snapshot),
                    "counts": merged_counts,
                },
            )
            return next_state, envelope

    def read_progress(self, *, after_sequence: int = 0) -> list[dict[str, Any]]:
        state = self.read_state()
        committed = state.committed_sequence
        if committed <= after_sequence or not self.progress_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        with self.progress_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    break
                sequence = payload.get("sequence")
                if (
                    payload.get("schema_version") != PROGRESS_SCHEMA
                    or isinstance(sequence, bool)
                    or not isinstance(sequence, int)
                ):
                    break
                if sequence > committed:
                    break
                if sequence > after_sequence:
                    rows.append(payload)
        return rows

    def write_heartbeat(self, identity: ReflectionWorkerIdentity) -> None:
        state = self.read_state()
        if state.worker_identity != identity or state.is_terminal:
            return
        atomic_write_json(
            self.heartbeat_path,
            {
                "schema_version": HEARTBEAT_SCHEMA,
                **identity.to_dict(),
                "heartbeat_at": utc_now_iso(),
            },
        )

    def read_heartbeat(self) -> dict[str, Any] | None:
        if not self.heartbeat_path.is_file():
            return None
        payload = read_json_object(self.heartbeat_path)
        if payload.get("schema_version") != HEARTBEAT_SCHEMA:
            raise ReflectionWorkerStoreError("Unsupported heartbeat schema")
        return payload

    def cancellation_requested(self) -> bool:
        return self.cancel_path.is_file()

    def request_cancel(self) -> tuple[bool, str, ReflectionWorkerState]:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return False, "terminal", state
            if state.publication_closed:
                return False, "publication_started", state
            if not self.cancel_path.exists():
                atomic_write_json(
                    self.cancel_path,
                    {
                        "schema_version": CANCEL_SCHEMA,
                        **state.handle.to_dict(),
                        "requested_at": utc_now_iso(),
                        "reason": "user_requested",
                    },
                )
            if state.cancellation_requested:
                return True, "already_requested", state
            state = self._write_state_locked(
                state,
                {"cancellation_requested": True},
            )
            return True, "accepted", state

    def begin_publication(self) -> ReflectionWorkerState:
        with self.control_lock():
            state = self.read_state()
            if self.cancel_path.exists() or state.cancellation_requested:
                raise ReflectionCancellationRequested("Cancellation won publication fence")
            if state.is_terminal:
                raise ReflectionWorkerStoreError("Terminal attempt cannot publish")
            return self._write_state_locked(
                state,
                {"publication_closed": True, "phase": "publishing"},
            )

    def write_result(self, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        if body.get("schema_version") != RESULT_SCHEMA:
            raise ReflectionWorkerStoreError("Unsupported Reflection worker result")
        atomic_write_json(self.result_path, body)

    def finish(
        self,
        *,
        status: str,
        phase: str,
        error: Mapping[str, Any] | None = None,
        result_reference: Mapping[str, Any] | None = None,
        progress_snapshot: Mapping[str, Any] | None = None,
    ) -> ReflectionWorkerState:
        if status not in TERMINAL_STATUSES:
            raise ReflectionWorkerStoreError("finish requires a terminal status")
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                return state
            changes: dict[str, Any] = {
                "status": status,
                "phase": phase,
                "error": dict(error) if error is not None else None,
                "result_reference": (
                    dict(result_reference) if result_reference is not None else None
                ),
            }
            if progress_snapshot is not None:
                changes["progress_snapshot"] = dict(progress_snapshot)
            return self._write_state_locked(state, changes)

    def write_worker_exit(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.worker_exit_path, dict(payload))


class ReflectionWorkerRegistry:
    """Resolve attempt directories and guard the one global active pointer."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.runtime_dir = self.base_dir / "reflection_worker_runtime"
        self.active_path = self.runtime_dir / "active_attempt.json"
        self.control_lock_path = self.runtime_dir / "control.lock"

    @contextmanager
    def control_lock(self) -> Iterator[None]:
        with _advisory_lock(self.control_lock_path):
            yield

    def attempt_dir(self, execution_id: str, attempt_id: str) -> Path:
        execution_id = _safe_component(execution_id, "execution_id")
        attempt_id = _safe_component(attempt_id, "attempt_id")
        return (
            self.base_dir
            / f"run_{execution_id}"
            / "measurement_execution"
            / "runtime"
            / "attempts"
            / attempt_id
        )

    def attempt_store(self, execution_id: str, attempt_id: str) -> ReflectionAttemptStore:
        return ReflectionAttemptStore(self.attempt_dir(execution_id, attempt_id))

    def read_active_unlocked(self) -> ReflectionAttemptHandle | None:
        if not self.active_path.is_file():
            return None
        try:
            payload = read_json_object(self.active_path)
            if payload.get("schema_version") != ACTIVE_SCHEMA:
                return None
            return ReflectionAttemptHandle.from_dict(payload)
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def read_active(self) -> ReflectionAttemptHandle | None:
        with self.control_lock():
            return self.read_active_unlocked()

    def write_active_unlocked(self, handle: ReflectionAttemptHandle) -> None:
        atomic_write_json(
            self.active_path,
            {
                "schema_version": ACTIVE_SCHEMA,
                **handle.to_dict(),
                "updated_at": utc_now_iso(),
            },
        )

    def clear_active_unlocked(self, handle: ReflectionAttemptHandle) -> bool:
        current = self.read_active_unlocked()
        if current != handle:
            return False
        self.active_path.unlink(missing_ok=True)
        try:
            descriptor = os.open(self.runtime_dir, os.O_RDONLY)
        except OSError:
            return True
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return True

    def latest_attempt(self, execution_id: str) -> ReflectionAttemptHandle | None:
        attempts_dir = self.attempt_dir(execution_id, "placeholder").parent
        if not attempts_dir.is_dir():
            return None
        candidates = sorted(
            (path for path in attempts_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            try:
                return ReflectionAttemptStore(path).read_state().handle
            except (OSError, ValueError, ReflectionWorkerStoreError):
                continue
        return None


__all__ = [
    "ReflectionAttemptStore",
    "ReflectionCancellationRequested",
    "ReflectionWorkerRegistry",
    "ReflectionWorkerStoreError",
    "utc_now_iso",
]
