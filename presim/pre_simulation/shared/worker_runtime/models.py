"""Validated durable contracts for local headless runs."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping


RUN_STATE_SCHEMA = "pre_simulation_worker_state.v1"
HEARTBEAT_SCHEMA = "pre_simulation_worker_heartbeat.v1"
LIFECYCLE_STATUSES = frozenset(
    {"queued", "starting", "running", "waiting", "completed", "failed", "cancelled"}
)
NONTERMINAL_STATUSES = frozenset({"queued", "starting", "running", "waiting"})
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
PROGRESS_PHASES = ("stage1", "stage2", "builder")


def _required_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} must be non-empty")
    return text


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


@dataclass(frozen=True, slots=True)
class WorkerIdentity:
    run_id: str
    worker_instance_id: str
    pid: int
    process_create_time: float
    host_boot_time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "worker_instance_id": self.worker_instance_id,
            "pid": self.pid,
            "process_create_time": self.process_create_time,
            "host_boot_time": self.host_boot_time,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorkerIdentity":
        pid = payload.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
            raise ValueError("worker pid must be a positive integer")
        return cls(
            run_id=_required_text(payload.get("run_id"), "run_id"),
            worker_instance_id=_required_text(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            pid=pid,
            process_create_time=float(payload.get("process_create_time")),
            host_boot_time=float(payload.get("host_boot_time")),
        )


@dataclass(frozen=True, slots=True)
class Heartbeat:
    identity: WorkerIdentity
    heartbeat_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": HEARTBEAT_SCHEMA,
            **self.identity.to_dict(),
            "heartbeat_at": self.heartbeat_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Heartbeat":
        if payload.get("schema_version") != HEARTBEAT_SCHEMA:
            raise ValueError("Unsupported worker heartbeat schema")
        return cls(
            identity=WorkerIdentity.from_dict(payload),
            heartbeat_at=_required_text(payload.get("heartbeat_at"), "heartbeat_at"),
        )


@dataclass(frozen=True, slots=True)
class WorkerCommand:
    command: str
    run_id: str
    created_at: str
    decision_id: str | None = None
    accepted: bool | None = None
    expected_revision: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": "pre_simulation_worker_command.v1",
            "command": self.command,
            "run_id": self.run_id,
            "created_at": self.created_at,
        }
        if self.decision_id is not None:
            payload.update(
                {
                    "decision_id": self.decision_id,
                    "accepted": bool(self.accepted),
                    "expected_revision": self.expected_revision,
                }
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorkerCommand":
        if payload.get("schema_version") != "pre_simulation_worker_command.v1":
            raise ValueError("Unsupported worker command schema")
        command = str(payload.get("command") or "")
        if command not in {"cancel", "stage1_extension_decision"}:
            raise ValueError("Unsupported worker command")
        decision_id = payload.get("decision_id")
        expected_revision = payload.get("expected_revision")
        if command == "stage1_extension_decision":
            if not decision_id:
                raise ValueError("Decision command requires decision_id")
            if (
                isinstance(expected_revision, bool)
                or not isinstance(expected_revision, int)
                or expected_revision < 0
            ):
                raise ValueError("Decision command has invalid expected_revision")
            if not isinstance(payload.get("accepted"), bool):
                raise ValueError("Decision command requires a boolean accepted value")
        return cls(
            command=command,
            run_id=_required_text(payload.get("run_id"), "run_id"),
            created_at=_required_text(payload.get("created_at"), "created_at"),
            decision_id=str(decision_id) if decision_id is not None else None,
            accepted=(
                bool(payload.get("accepted"))
                if command == "stage1_extension_decision"
                else None
            ),
            expected_revision=(
                int(expected_revision)
                if command == "stage1_extension_decision"
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class WorkerResult:
    schema_version: str
    run_id: str
    status: str
    batch: dict[str, Any]
    publication: dict[str, Any] | None
    paths: dict[str, Any]
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "status": self.status,
            "batch": _copy(self.batch),
            "publication": _copy(self.publication),
            "paths": _copy(self.paths),
            **_copy(self.extras),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorkerResult":
        status = str(payload.get("status") or "")
        if status not in TERMINAL_STATUSES:
            raise ValueError("Worker result status must be terminal")
        batch = payload.get("batch")
        paths = payload.get("paths")
        publication = payload.get("publication")
        if not isinstance(batch, Mapping) or not isinstance(paths, Mapping):
            raise ValueError("Worker result requires batch and paths objects")
        if publication is not None and not isinstance(publication, Mapping):
            raise ValueError("Worker result publication must be an object or null")
        known = {"schema_version", "run_id", "status", "batch", "publication", "paths"}
        return cls(
            schema_version=_required_text(payload.get("schema_version"), "schema_version"),
            run_id=_required_text(payload.get("run_id"), "run_id"),
            status=status,
            batch=_copy(dict(batch)),
            publication=_copy(dict(publication)) if publication is not None else None,
            paths=_copy(dict(paths)),
            extras={key: _copy(value) for key, value in payload.items() if key not in known},
        )


@dataclass(frozen=True, slots=True)
class RunState:
    run_id: str
    project_id: str
    worker_instance_id: str
    input_fingerprint: str
    revision: int
    status: str
    phase: str
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    worker_identity: WorkerIdentity | None = None
    active_order_id: str | None = None
    order_summaries: list[dict[str, Any]] = field(default_factory=list)
    latest_snapshot: dict[str, Any] | None = None
    committed_sequences: dict[str, int] = field(
        default_factory=lambda: {phase: 0 for phase in PROGRESS_PHASES}
    )
    pending_decision: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cancellation_requested: bool = False

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RUN_STATE_SCHEMA,
            "run_id": self.run_id,
            "project_id": self.project_id,
            "worker_instance_id": self.worker_instance_id,
            "input_fingerprint": self.input_fingerprint,
            "revision": self.revision,
            "status": self.status,
            "phase": self.phase,
            "worker_identity": (
                self.worker_identity.to_dict() if self.worker_identity else None
            ),
            "active_order_id": self.active_order_id,
            "order_summaries": _copy(self.order_summaries),
            "latest_snapshot": _copy(self.latest_snapshot),
            "committed_sequences": dict(self.committed_sequences),
            "pending_decision": _copy(self.pending_decision),
            "error": _copy(self.error),
            "cancellation_requested": self.cancellation_requested,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunState":
        if payload.get("schema_version") != RUN_STATE_SCHEMA:
            raise ValueError("Unsupported worker state schema")
        revision = payload.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("state revision must be a non-negative integer")
        status = str(payload.get("status") or "")
        if status not in LIFECYCLE_STATUSES:
            raise ValueError(f"Invalid run lifecycle status: {status}")
        committed = payload.get("committed_sequences") or {}
        if not isinstance(committed, Mapping):
            raise ValueError("committed_sequences must be an object")
        normalized_sequences: dict[str, int] = {}
        for phase in PROGRESS_PHASES:
            value = committed.get(phase, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid committed sequence for {phase}")
            normalized_sequences[phase] = value
        identity_payload = payload.get("worker_identity")
        order_summaries = payload.get("order_summaries") or []
        if not isinstance(order_summaries, list):
            raise ValueError("order_summaries must be an array")
        return cls(
            run_id=_required_text(payload.get("run_id"), "run_id"),
            project_id=_required_text(payload.get("project_id"), "project_id"),
            worker_instance_id=_required_text(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            input_fingerprint=_required_text(
                payload.get("input_fingerprint"), "input_fingerprint"
            ),
            revision=revision,
            status=status,
            phase=_required_text(payload.get("phase"), "phase"),
            created_at=_required_text(payload.get("created_at"), "created_at"),
            updated_at=_required_text(payload.get("updated_at"), "updated_at"),
            started_at=(str(payload["started_at"]) if payload.get("started_at") else None),
            finished_at=(
                str(payload["finished_at"]) if payload.get("finished_at") else None
            ),
            worker_identity=(
                WorkerIdentity.from_dict(identity_payload)
                if isinstance(identity_payload, Mapping)
                else None
            ),
            active_order_id=(
                str(payload["active_order_id"])
                if payload.get("active_order_id") is not None
                else None
            ),
            order_summaries=_copy(order_summaries),
            latest_snapshot=(
                _copy(payload["latest_snapshot"])
                if isinstance(payload.get("latest_snapshot"), Mapping)
                else None
            ),
            committed_sequences=normalized_sequences,
            pending_decision=(
                _copy(payload["pending_decision"])
                if isinstance(payload.get("pending_decision"), Mapping)
                else None
            ),
            error=(
                _copy(payload["error"])
                if isinstance(payload.get("error"), Mapping)
                else None
            ),
            cancellation_requested=bool(payload.get("cancellation_requested", False)),
        )
