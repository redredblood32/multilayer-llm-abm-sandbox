"""Reflection-owned immutable contracts for detached measurement attempts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping


STATE_SCHEMA = "reflection_measurement_worker_state.v1"
INPUT_SCHEMA = "reflection_measurement_worker_input.v1"
HEARTBEAT_SCHEMA = "reflection_measurement_worker_heartbeat.v1"
PROGRESS_SCHEMA = "reflection_measurement_worker_progress.v1"
RESULT_SCHEMA = "reflection_measurement_worker_result.v1"
CANCEL_SCHEMA = "reflection_measurement_worker_cancel.v1"
ACTIVE_SCHEMA = "reflection_measurement_active_attempt.v1"

LIFECYCLE_STATUSES = frozenset(
    {"queued", "starting", "running", "completed", "failed", "cancelled"}
)
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
NONTERMINAL_STATUSES = LIFECYCLE_STATUSES - TERMINAL_STATUSES


def _required(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} must be non-empty")
    return text


@dataclass(frozen=True, slots=True)
class ReflectionAttemptHandle:
    execution_id: str
    attempt_id: str
    worker_instance_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "execution_id": self.execution_id,
            "attempt_id": self.attempt_id,
            "worker_instance_id": self.worker_instance_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReflectionAttemptHandle":
        return cls(
            execution_id=_required(payload.get("execution_id"), "execution_id"),
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
        )


@dataclass(frozen=True, slots=True)
class ReflectionWorkerIdentity:
    execution_id: str
    attempt_id: str
    worker_instance_id: str
    pid: int
    process_create_time: float
    host_boot_time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "attempt_id": self.attempt_id,
            "worker_instance_id": self.worker_instance_id,
            "pid": self.pid,
            "process_create_time": self.process_create_time,
            "host_boot_time": self.host_boot_time,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReflectionWorkerIdentity":
        pid = payload.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
            raise ValueError("worker pid must be a positive integer")
        return cls(
            execution_id=_required(payload.get("execution_id"), "execution_id"),
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            pid=pid,
            process_create_time=float(payload.get("process_create_time")),
            host_boot_time=float(payload.get("host_boot_time")),
        )


@dataclass(frozen=True, slots=True)
class ReflectionWorkerState:
    execution_id: str
    attempt_id: str
    worker_instance_id: str
    input_fingerprint: str
    revision: int
    committed_sequence: int
    status: str
    phase: str
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    worker_identity: ReflectionWorkerIdentity | None = None
    progress_snapshot: dict[str, Any] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    publication_closed: bool = False
    cancellation_requested: bool = False
    resumes_attempt_id: str | None = None
    error: dict[str, Any] | None = None
    result_reference: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def handle(self) -> ReflectionAttemptHandle:
        return ReflectionAttemptHandle(
            self.execution_id, self.attempt_id, self.worker_instance_id
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA,
            "execution_id": self.execution_id,
            "attempt_id": self.attempt_id,
            "worker_instance_id": self.worker_instance_id,
            "input_fingerprint": self.input_fingerprint,
            "revision": self.revision,
            "committed_sequence": self.committed_sequence,
            "status": self.status,
            "phase": self.phase,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "worker_identity": (
                self.worker_identity.to_dict() if self.worker_identity else None
            ),
            "progress_snapshot": deepcopy(self.progress_snapshot),
            "counts": dict(self.counts),
            "publication_closed": self.publication_closed,
            "cancellation_requested": self.cancellation_requested,
            "resumes_attempt_id": self.resumes_attempt_id,
            "error": deepcopy(self.error),
            "result_reference": deepcopy(self.result_reference),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReflectionWorkerState":
        if payload.get("schema_version") != STATE_SCHEMA:
            raise ValueError("Unsupported Reflection worker state schema")
        status = str(payload.get("status") or "")
        if status not in LIFECYCLE_STATUSES:
            raise ValueError(f"Invalid Reflection worker status: {status}")
        revision = payload.get("revision")
        sequence = payload.get("committed_sequence")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("state revision must be a non-negative integer")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("committed sequence must be a non-negative integer")
        counts = payload.get("counts") or {}
        if not isinstance(counts, Mapping) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counts.values()
        ):
            raise ValueError("worker counts must be non-negative integers")
        identity = payload.get("worker_identity")
        progress = payload.get("progress_snapshot") or {}
        if not isinstance(progress, Mapping):
            raise ValueError("progress_snapshot must be an object")
        return cls(
            execution_id=_required(payload.get("execution_id"), "execution_id"),
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            input_fingerprint=_required(
                payload.get("input_fingerprint"), "input_fingerprint"
            ),
            revision=revision,
            committed_sequence=sequence,
            status=status,
            phase=_required(payload.get("phase"), "phase"),
            created_at=_required(payload.get("created_at"), "created_at"),
            updated_at=_required(payload.get("updated_at"), "updated_at"),
            started_at=str(payload["started_at"]) if payload.get("started_at") else None,
            finished_at=(
                str(payload["finished_at"]) if payload.get("finished_at") else None
            ),
            worker_identity=(
                ReflectionWorkerIdentity.from_dict(identity)
                if isinstance(identity, Mapping)
                else None
            ),
            progress_snapshot=deepcopy(dict(progress)),
            counts={str(key): int(value) for key, value in counts.items()},
            publication_closed=bool(payload.get("publication_closed", False)),
            cancellation_requested=bool(
                payload.get("cancellation_requested", False)
            ),
            resumes_attempt_id=(
                str(payload["resumes_attempt_id"])
                if payload.get("resumes_attempt_id")
                else None
            ),
            error=(
                deepcopy(dict(payload["error"]))
                if isinstance(payload.get("error"), Mapping)
                else None
            ),
            result_reference=(
                deepcopy(dict(payload["result_reference"]))
                if isinstance(payload.get("result_reference"), Mapping)
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class CancelResult:
    accepted: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ReflectionAttemptView:
    handle: ReflectionAttemptHandle
    state: ReflectionWorkerState
    progress_events: tuple[dict[str, Any], ...]
    heartbeat_at: str | None
    health: Literal["healthy", "stale", "dead", "unknown", "terminal", "starting"]
    health_reason: str


__all__ = [
    "ACTIVE_SCHEMA",
    "CANCEL_SCHEMA",
    "HEARTBEAT_SCHEMA",
    "INPUT_SCHEMA",
    "LIFECYCLE_STATUSES",
    "NONTERMINAL_STATUSES",
    "PROGRESS_SCHEMA",
    "RESULT_SCHEMA",
    "STATE_SCHEMA",
    "TERMINAL_STATUSES",
    "CancelResult",
    "ReflectionAttemptHandle",
    "ReflectionAttemptView",
    "ReflectionWorkerIdentity",
    "ReflectionWorkerState",
]
