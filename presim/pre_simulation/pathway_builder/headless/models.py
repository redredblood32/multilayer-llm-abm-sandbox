"""Pathway-owned contracts for detached worker attempts.

These records are an internal execution projection.  They intentionally do not
share Profile Builder's worker models or introduce a cross-builder schema.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping


LIFECYCLE_STATUSES = frozenset(
    {"queued", "starting", "running", "waiting", "completed", "failed", "cancelled"}
)
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _required_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} must be non-empty")
    return text


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


@dataclass(frozen=True, slots=True)
class PathwayWorkerIdentity:
    attempt_id: str
    worker_instance_id: str
    pid: int
    process_create_time: float
    host_boot_time: float

    @property
    def run_id(self) -> str:
        """Expose the low-level process helper's expected identity name."""
        return self.attempt_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "worker_instance_id": self.worker_instance_id,
            "pid": self.pid,
            "process_create_time": self.process_create_time,
            "host_boot_time": self.host_boot_time,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PathwayWorkerIdentity":
        pid = payload.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
            raise ValueError("worker pid must be a positive integer")
        return cls(
            attempt_id=_required_text(payload.get("attempt_id"), "attempt_id"),
            worker_instance_id=_required_text(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            pid=pid,
            process_create_time=float(payload.get("process_create_time")),
            host_boot_time=float(payload.get("host_boot_time")),
        )


@dataclass(frozen=True, slots=True)
class PathwayRunState:
    attempt_id: str
    pathway_batch_id: str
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
    worker_identity: PathwayWorkerIdentity | None = None
    active_order_id: str | None = None
    order_summaries: list[dict[str, Any]] = field(default_factory=list)
    latest_snapshot: dict[str, Any] | None = None
    committed_sequence: int = 0
    pending_confirmation: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cancellation_requested: bool = False
    resumable: bool = False
    resumes_attempt_id: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "pathway_batch_id": self.pathway_batch_id,
            "project_id": self.project_id,
            "worker_instance_id": self.worker_instance_id,
            "input_fingerprint": self.input_fingerprint,
            "revision": self.revision,
            "status": self.status,
            "phase": self.phase,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "worker_identity": (
                self.worker_identity.to_dict() if self.worker_identity else None
            ),
            "active_order_id": self.active_order_id,
            "order_summaries": _copy(self.order_summaries),
            "latest_snapshot": _copy(self.latest_snapshot),
            "committed_sequence": self.committed_sequence,
            "pending_confirmation": _copy(self.pending_confirmation),
            "error": _copy(self.error),
            "cancellation_requested": self.cancellation_requested,
            "resumable": self.resumable,
            "resumes_attempt_id": self.resumes_attempt_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PathwayRunState":
        revision = payload.get("revision")
        sequence = payload.get("committed_sequence", 0)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("state revision must be a non-negative integer")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("committed_sequence must be a non-negative integer")
        status = str(payload.get("status") or "")
        if status not in LIFECYCLE_STATUSES:
            raise ValueError(f"invalid Pathway worker status: {status}")
        identity = payload.get("worker_identity")
        order_summaries = payload.get("order_summaries") or []
        if not isinstance(order_summaries, list):
            raise ValueError("order_summaries must be an array")
        return cls(
            attempt_id=_required_text(payload.get("attempt_id"), "attempt_id"),
            pathway_batch_id=_required_text(
                payload.get("pathway_batch_id"), "pathway_batch_id"
            ),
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
                PathwayWorkerIdentity.from_dict(identity)
                if isinstance(identity, Mapping)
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
            committed_sequence=sequence,
            pending_confirmation=(
                _copy(payload["pending_confirmation"])
                if isinstance(payload.get("pending_confirmation"), Mapping)
                else None
            ),
            error=(
                _copy(payload["error"])
                if isinstance(payload.get("error"), Mapping)
                else None
            ),
            cancellation_requested=bool(payload.get("cancellation_requested", False)),
            resumable=bool(payload.get("resumable", False)),
            resumes_attempt_id=(
                str(payload["resumes_attempt_id"])
                if payload.get("resumes_attempt_id")
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class PathwayRunView:
    state: PathwayRunState
    input_payload: dict[str, Any]
    progress: list[dict[str, Any]]
    result: dict[str, Any] | None
    heartbeat: dict[str, Any] | None
    health: str
    health_reason: str
    cancel_submitted: bool
    confirmation_submitted: bool
    pause_status: str | None = None


@dataclass(frozen=True, slots=True)
class PathwayRunRequest:
    """Complete frozen input for a new Pathway order batch."""

    orders: list[dict[str, Any]]
    catalog: dict[str, Any]
    source_run_id: str | None
    source_profiles: list[dict[str, Any]]
    source_manifest: dict[str, Any]
    pathway_builder_llm_descriptor: dict[str, Any]
    algo2_llm_descriptor: dict[str, Any]
    llm_task_descriptors: dict[str, Any]
    shared_algo2_settings: dict[str, Any]
    require_activation_confirmation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "orders": _copy(self.orders),
            "catalog": _copy(self.catalog),
            "source_run_id": self.source_run_id,
            "source_profiles": _copy(self.source_profiles),
            "source_manifest": _copy(self.source_manifest),
            "pathway_builder_llm_descriptor": _copy(
                self.pathway_builder_llm_descriptor
            ),
            "algo2_llm_descriptor": _copy(self.algo2_llm_descriptor),
            "llm_task_descriptors": _copy(self.llm_task_descriptors),
            "shared_algo2_settings": _copy(self.shared_algo2_settings),
            "require_activation_confirmation": bool(
                self.require_activation_confirmation
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PathwayRunRequest":
        required_objects = (
            "catalog",
            "source_manifest",
            "pathway_builder_llm_descriptor",
            "algo2_llm_descriptor",
            "llm_task_descriptors",
            "shared_algo2_settings",
        )
        for name in required_objects:
            if not isinstance(payload.get(name), Mapping):
                raise ValueError(f"{name} must be an object")
        orders = payload.get("orders")
        profiles = payload.get("source_profiles")
        if not isinstance(orders, list) or not orders:
            raise ValueError("orders must be a non-empty array")
        if not isinstance(profiles, list) or not profiles:
            raise ValueError("source_profiles must be a non-empty array")
        require_activation_confirmation = payload.get(
            "require_activation_confirmation", False
        )
        if not isinstance(require_activation_confirmation, bool):
            raise ValueError("require_activation_confirmation must be a boolean")
        return cls(
            orders=_copy(orders),
            catalog=_copy(payload["catalog"]),
            source_run_id=(
                str(payload["source_run_id"])
                if payload.get("source_run_id")
                else None
            ),
            source_profiles=_copy(profiles),
            source_manifest=_copy(payload["source_manifest"]),
            pathway_builder_llm_descriptor=_copy(
                payload["pathway_builder_llm_descriptor"]
            ),
            algo2_llm_descriptor=_copy(payload["algo2_llm_descriptor"]),
            llm_task_descriptors=_copy(payload["llm_task_descriptors"]),
            shared_algo2_settings=_copy(payload["shared_algo2_settings"]),
            require_activation_confirmation=require_activation_confirmation,
        )


__all__ = [
    "LIFECYCLE_STATUSES",
    "TERMINAL_STATUSES",
    "PathwayRunState",
    "PathwayRunView",
    "PathwayRunRequest",
    "PathwayWorkerIdentity",
]
