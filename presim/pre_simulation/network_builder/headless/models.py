"""Network-owned immutable contracts for detached worker attempts."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping


LIFECYCLE_STATUSES = frozenset(
    {"queued", "starting", "running", "completed", "failed", "cancelled"}
)
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
CANCELLABLE_PHASES = frozenset(
    {
        "launching",
        "loading_population",
        "applying_settings",
        "isolated_execution",
        "inter_layer_execution",
        "packaging",
    }
)


def _required(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} must be non-empty")
    return text


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


@dataclass(frozen=True, slots=True)
class NetworkWorkerIdentity:
    attempt_id: str
    worker_instance_id: str
    pid: int
    process_create_time: float
    host_boot_time: float

    @property
    def run_id(self) -> str:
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
    def from_dict(cls, payload: Mapping[str, Any]) -> "NetworkWorkerIdentity":
        pid = payload.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
            raise ValueError("worker pid must be a positive integer")
        return cls(
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            pid=pid,
            process_create_time=float(payload.get("process_create_time")),
            host_boot_time=float(payload.get("host_boot_time")),
        )


@dataclass(frozen=True, slots=True)
class NetworkRunRequest:
    """Complete credential-free input frozen before detached launch."""

    source_manifest: dict[str, Any]
    design: dict[str, Any]
    source: dict[str, Any]
    llm_descriptor: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_manifest": _copy(self.source_manifest),
            "design": _copy(self.design),
            "source": _copy(self.source),
            "llm_descriptor": _copy(self.llm_descriptor),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "NetworkRunRequest":
        for name in ("source_manifest", "design", "source"):
            if not isinstance(payload.get(name), Mapping):
                raise ValueError(f"{name} must be an object")
        descriptor = payload.get("llm_descriptor")
        if descriptor is not None and not isinstance(descriptor, Mapping):
            raise ValueError("llm_descriptor must be an object or null")
        return cls(
            source_manifest=_copy(payload["source_manifest"]),
            design=_copy(payload["design"]),
            source=_copy(payload["source"]),
            llm_descriptor=_copy(descriptor),
        )


@dataclass(frozen=True, slots=True)
class NetworkRunState:
    attempt_id: str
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
    worker_identity: NetworkWorkerIdentity | None = None
    latest_snapshot: dict[str, Any] | None = None
    committed_sequence: int = 0
    error: dict[str, Any] | None = None
    cancellation_requested: bool = False
    retries_attempt_id: str | None = None
    publication: dict[str, Any] | None = None
    package_manifest: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "network_worker_state.v1",
            "attempt_id": self.attempt_id,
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
            "worker_identity": self.worker_identity.to_dict() if self.worker_identity else None,
            "latest_snapshot": _copy(self.latest_snapshot),
            "committed_sequence": self.committed_sequence,
            "error": _copy(self.error),
            "cancellation_requested": self.cancellation_requested,
            "retries_attempt_id": self.retries_attempt_id,
            "publication": _copy(self.publication),
            "package_manifest": _copy(self.package_manifest),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "NetworkRunState":
        if payload.get("schema_version") != "network_worker_state.v1":
            raise ValueError("Unsupported Network worker state schema")
        status = str(payload.get("status") or "")
        if status not in LIFECYCLE_STATUSES:
            raise ValueError(f"invalid Network worker status: {status}")
        revision = payload.get("revision")
        sequence = payload.get("committed_sequence", 0)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("state revision must be a non-negative integer")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("committed_sequence must be a non-negative integer")
        identity = payload.get("worker_identity")
        return cls(
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            project_id=_required(payload.get("project_id"), "project_id"),
            worker_instance_id=_required(payload.get("worker_instance_id"), "worker_instance_id"),
            input_fingerprint=_required(payload.get("input_fingerprint"), "input_fingerprint"),
            revision=revision,
            status=status,
            phase=_required(payload.get("phase"), "phase"),
            created_at=_required(payload.get("created_at"), "created_at"),
            updated_at=_required(payload.get("updated_at"), "updated_at"),
            started_at=str(payload["started_at"]) if payload.get("started_at") else None,
            finished_at=str(payload["finished_at"]) if payload.get("finished_at") else None,
            worker_identity=(
                NetworkWorkerIdentity.from_dict(identity)
                if isinstance(identity, Mapping)
                else None
            ),
            latest_snapshot=_copy(payload["latest_snapshot"]) if isinstance(payload.get("latest_snapshot"), Mapping) else None,
            committed_sequence=sequence,
            error=_copy(payload["error"]) if isinstance(payload.get("error"), Mapping) else None,
            cancellation_requested=bool(payload.get("cancellation_requested", False)),
            retries_attempt_id=str(payload["retries_attempt_id"]) if payload.get("retries_attempt_id") else None,
            publication=_copy(payload["publication"]) if isinstance(payload.get("publication"), Mapping) else None,
            package_manifest=_copy(payload["package_manifest"]) if isinstance(payload.get("package_manifest"), Mapping) else None,
        )


@dataclass(frozen=True, slots=True)
class NetworkRunView:
    state: NetworkRunState
    input_payload: dict[str, Any]
    progress: list[dict[str, Any]]
    result: dict[str, Any] | None
    heartbeat: dict[str, Any] | None
    health: str
    health_reason: str
    cancel_submitted: bool


__all__ = [
    "CANCELLABLE_PHASES",
    "LIFECYCLE_STATUSES",
    "NetworkRunRequest",
    "NetworkRunState",
    "NetworkRunView",
    "NetworkWorkerIdentity",
    "TERMINAL_STATUSES",
]
