"""Filesystem ownership for one detached Pathway worker attempt."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from filelock import FileLock

from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import (
    LEGACY_RESUME_TOKEN_LIMIT,
    validate_resume_max_tokens,
)
from pre_simulation.shared.worker_runtime.atomic_io import (
    append_jsonl,
    atomic_write_json,
    json_fingerprint,
    read_json_object,
)

from .models import PathwayRunState, PathwayWorkerIdentity, TERMINAL_STATUSES


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PathwayRunStoreError(RuntimeError):
    pass


class PathwayRunStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir).resolve()
        self.input_path = self.run_dir / "input.json"
        self.state_path = self.run_dir / "state.json"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.worker_exit_path = self.run_dir / "worker_exit.json"
        self.result_path = self.run_dir / "result.json"
        self.worker_log_path = self.run_dir / "worker.log"
        self.progress_dir = self.run_dir / "progress"
        self.progress_path = self.progress_dir / "pathway.jsonl"
        self.control_dir = self.run_dir / "control"
        self.confirmations_dir = self.control_dir / "confirmations"
        self.pause_path = self.control_dir / "pause.json"
        self.cancel_path = self.control_dir / "cancel.json"
        self.resume_override_path = self.control_dir / "resume_override.json"
        self.locks_dir = self.run_dir / "locks"
        self.control_lock_path = self.locks_dir / "control.lock"
        self.finalize_lock_path = self.locks_dir / "finalize.lock"

    def create_layout(self) -> None:
        for directory in (
            self.run_dir,
            self.progress_dir,
            self.control_dir,
            self.confirmations_dir,
            self.locks_dir,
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
            raise PathwayRunStoreError("input.json is immutable and already exists")
        body = dict(payload)
        required = {
            "attempt_id",
            "pathway_batch_id",
            "project_id",
            "project_store_root",
            "worker_instance_id",
            "execution_token",
            "request",
            "created_at",
        }
        missing = sorted(required - set(body))
        if missing:
            raise PathwayRunStoreError(
                f"Pathway worker input is missing fields: {', '.join(missing)}"
            )
        fingerprint = json_fingerprint(body)
        atomic_write_json(self.input_path, body)
        return fingerprint

    def read_input(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        payload = read_json_object(self.input_path)
        actual = json_fingerprint(payload)
        if expected_fingerprint is not None and actual != expected_fingerprint:
            raise PathwayRunStoreError("Pathway worker input fingerprint mismatch")
        return payload

    def _validate_resume_tokens(self, value: Any, state: PathwayRunState) -> None:
        descriptor = {}
        # Frozen inputs include the full population. Only load one if the
        # requested size actually needs a model-specific ceiling.
        if type(value) is int and value > LEGACY_RESUME_TOKEN_LIMIT:
            request = self.read_input(expected_fingerprint=state.input_fingerprint)["request"]
            task_descriptors = request.get("llm_task_descriptors") or {}
            descriptor = request.get("algo2_llm_descriptor") or task_descriptors.get("redundancy_adjudicator") or {}
        validate_resume_max_tokens(value, descriptor)

    def write_resume_override(
        self,
        *,
        attempt_id: str,
        task: str,
        request_kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist a credential-free override for the next resume attempt."""
        with self.control_lock():
            state = self.read_state()
            if state.attempt_id != str(attempt_id):
                raise PathwayRunStoreError("resume override attempt identity mismatch")
            if state.status != "failed" or not state.resumable:
                raise PathwayRunStoreError(
                    "resume overrides require a failed, resumable Pathway attempt"
                )
            if self.pause_path.exists() and (state.error or {}).get("type") == "controlled_shutdown":
                raise PathwayRunStoreError("A paused run resumes with its frozen settings")
            if str(task) != "redundancy_adjudicator":
                raise PathwayRunStoreError("unsupported Pathway resume override task")
            clean_kwargs = dict(request_kwargs or {})
            if set(clean_kwargs) != {"max_tokens"}:
                raise PathwayRunStoreError(
                    "similarity-review resume overrides may only set max_tokens"
                )
            max_tokens = clean_kwargs.get("max_tokens")
            self._validate_resume_tokens(max_tokens, state)
            body = {
                "schema_version": "pathway_resume_override.v1",
                "command": "resume_override",
                "attempt_id": state.attempt_id,
                "llm_task_request_kwargs": {
                    "redundancy_adjudicator": {"max_tokens": max_tokens}
                },
                "updated_at": utc_now_iso(),
            }
            atomic_write_json(self.resume_override_path, body)
            return body

    def read_resume_override(self) -> dict[str, Any] | None:
        if not self.resume_override_path.is_file():
            return None
        payload = read_json_object(self.resume_override_path)
        state = self.read_state()
        if (
            payload.get("schema_version") != "pathway_resume_override.v1"
            or payload.get("command") != "resume_override"
            or payload.get("attempt_id") != state.attempt_id
        ):
            raise PathwayRunStoreError("invalid Pathway resume override")
        tasks = payload.get("llm_task_request_kwargs")
        if not isinstance(tasks, Mapping):
            raise PathwayRunStoreError("invalid Pathway resume override tasks")
        similarity = tasks.get("redundancy_adjudicator")
        if not isinstance(similarity, Mapping) or set(similarity) != {"max_tokens"}:
            raise PathwayRunStoreError("invalid similarity-review resume override")
        max_tokens = similarity.get("max_tokens")
        try:
            self._validate_resume_tokens(max_tokens, state)
        except ValueError as exc:
            raise PathwayRunStoreError("invalid max_tokens resume override") from exc
        return dict(payload)

    def create_state(self, state: PathwayRunState) -> PathwayRunState:
        if self.state_path.exists():
            raise PathwayRunStoreError("state.json already exists")
        PathwayRunState.from_dict(state.to_dict())
        atomic_write_json(self.state_path, state.to_dict())
        return state

    def read_state(self) -> PathwayRunState:
        return PathwayRunState.from_dict(read_json_object(self.state_path))

    def _write_state_locked(
        self, prior: PathwayRunState, changes: Mapping[str, Any]
    ) -> PathwayRunState:
        if prior.is_terminal:
            raise PathwayRunStoreError("terminal Pathway worker state is immutable")
        next_status = str(changes.get("status", prior.status))
        allowed = {
            "queued": {"queued", "starting", "failed", "cancelled"},
            "starting": {"starting", "running", "failed", "cancelled"},
            "running": {"running", "waiting", "completed", "failed", "cancelled"},
            "waiting": {"waiting", "running", "failed", "cancelled"},
        }
        if next_status not in allowed.get(prior.status, set()):
            raise PathwayRunStoreError(
                f"invalid Pathway lifecycle transition {prior.status!r} -> {next_status!r}"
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
        PathwayRunState.from_dict(next_state.to_dict())
        atomic_write_json(self.state_path, next_state.to_dict())
        return next_state

    def update_state(self, **changes: Any) -> PathwayRunState:
        with self.control_lock():
            return self._write_state_locked(self.read_state(), changes)

    def append_progress(
        self,
        *,
        phase: str,
        active_order_id: str | None,
        snapshot: Mapping[str, Any],
        order_summaries: list[dict[str, Any]] | None = None,
        state_changes: Mapping[str, Any] | None = None,
    ) -> tuple[PathwayRunState, dict[str, Any]]:
        with self.control_lock():
            state = self.read_state()
            if state.is_terminal:
                raise PathwayRunStoreError("cannot append progress to a terminal attempt")
            sequence = state.committed_sequence + 1
            envelope = {
                "sequence": sequence,
                "phase": str(phase),
                "active_order_id": active_order_id,
                "snapshot": dict(snapshot),
                "created_at": utc_now_iso(),
            }
            append_jsonl(self.progress_path, envelope)
            changes = dict(state_changes or {})
            changes.update(
                {
                    "phase": str(phase),
                    "active_order_id": active_order_id,
                    "latest_snapshot": dict(snapshot),
                    "committed_sequence": sequence,
                }
            )
            if order_summaries is not None:
                changes["order_summaries"] = list(order_summaries)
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
                    if (
                        isinstance(sequence, int)
                        and int(after_sequence) < sequence <= committed
                    ):
                        rows.append(payload)
        except FileNotFoundError:
            return []
        return rows

    def write_heartbeat(self, identity: PathwayWorkerIdentity) -> None:
        atomic_write_json(
            self.heartbeat_path,
            {**identity.to_dict(), "heartbeat_at": utc_now_iso()},
        )

    def request_cancel(self, *, attempt_id: str) -> bool:
        with self.control_lock():
            state = self.read_state()
            if state.attempt_id != str(attempt_id):
                raise PathwayRunStoreError("cancellation attempt identity mismatch")
            if self.pause_path.exists():
                raise PathwayRunStoreError("Pause already requested")
            if state.is_terminal or self.cancel_path.exists():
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

    def confirmation_path(self, confirmation_id: str) -> Path:
        clean = "".join(
            character
            for character in str(confirmation_id)
            if character.isalnum() or character in "-_."
        )
        if not clean or clean != str(confirmation_id):
            raise PathwayRunStoreError("unsafe classifier confirmation identity")
        return self.confirmations_dir / f"{clean}.json"

    def submit_classifier_confirmation(
        self,
        *,
        attempt_id: str,
        confirmation_id: str,
        expected_revision: int,
    ) -> bool:
        with self.control_lock():
            state = self.read_state()
            pending = state.pending_confirmation or {}
            path = self.confirmation_path(confirmation_id)
            if path.exists() or self.cancel_path.exists() or self.pause_path.exists():
                return False
            if (
                state.attempt_id != str(attempt_id)
                or state.status != "waiting"
                or pending.get("kind") not in {None, "classifier_workload"}
                or pending.get("confirmation_id") != str(confirmation_id)
                or state.revision != int(expected_revision)
            ):
                return False
            atomic_write_json(
                path,
                {
                    "command": "confirm_classifier_workload",
                    "attempt_id": state.attempt_id,
                    "confirmation_id": str(confirmation_id),
                    "expected_revision": int(expected_revision),
                    "created_at": utc_now_iso(),
                },
            )
            return True

    def submit_activation_confirmation(
        self,
        *,
        attempt_id: str,
        confirmation_id: str,
        expected_revision: int,
    ) -> bool:
        """Authorize a prevalidated staged batch to replace fixed outputs."""
        with self.control_lock():
            state = self.read_state()
            pending = state.pending_confirmation or {}
            path = self.confirmation_path(confirmation_id)
            if path.exists() or self.cancel_path.exists() or self.pause_path.exists():
                return False
            if (
                state.attempt_id != str(attempt_id)
                or state.status != "waiting"
                or pending.get("kind") != "publication_activation"
                or pending.get("confirmation_id") != str(confirmation_id)
                or state.revision != int(expected_revision)
            ):
                return False
            atomic_write_json(
                path,
                {
                    "command": "confirm_publication_activation",
                    "attempt_id": state.attempt_id,
                    "confirmation_id": str(confirmation_id),
                    "expected_revision": int(expected_revision),
                    "created_at": utc_now_iso(),
                },
            )
            return True

    def confirmation_submitted(self, confirmation_id: str) -> bool:
        return self.confirmation_path(confirmation_id).is_file()

    def read_pending_confirmation(self, confirmation_id: str) -> bool:
        if self.cancellation_requested():
            return False
        path = self.confirmation_path(confirmation_id)
        if not path.is_file():
            return False
        payload = read_json_object(path)
        state = self.read_state()
        return (
            payload.get("command") == "confirm_classifier_workload"
            and payload.get("attempt_id") == state.attempt_id
            and payload.get("confirmation_id") == str(confirmation_id)
        )

    def read_activation_confirmation(self, confirmation_id: str) -> bool:
        if self.cancellation_requested():
            return False
        path = self.confirmation_path(confirmation_id)
        if not path.is_file():
            return False
        payload = read_json_object(path)
        state = self.read_state()
        return (
            payload.get("command") == "confirm_publication_activation"
            and payload.get("attempt_id") == state.attempt_id
            and payload.get("confirmation_id") == str(confirmation_id)
        )

    def write_result(self, payload: Mapping[str, Any]) -> None:
        body = dict(payload)
        required = {"attempt_id", "pathway_batch_id", "status", "batch", "paths"}
        missing = sorted(required - set(body))
        if missing:
            raise PathwayRunStoreError(
                f"Pathway result is missing fields: {', '.join(missing)}"
            )
        if str(body.get("status")) not in TERMINAL_STATUSES:
            raise PathwayRunStoreError("Pathway result status must be terminal")
        if self.result_path.exists():
            if read_json_object(self.result_path) != body:
                raise PathwayRunStoreError("result.json is write-once")
            return
        atomic_write_json(self.result_path, body)

    def write_worker_exit(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.worker_exit_path, dict(payload))


__all__ = ["PathwayRunStore", "PathwayRunStoreError", "utc_now_iso"]
