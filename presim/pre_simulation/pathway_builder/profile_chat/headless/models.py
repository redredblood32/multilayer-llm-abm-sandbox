"""Profile-chat-owned immutable request, state, identity, and view contracts."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

from pre_simulation.pathway_builder.profile_chat.models import (
    validate_profile_chat_conversation,
)


LIFECYCLE_STATUSES = frozenset(
    {
        "queued",
        "starting",
        "running",
        "cancelling",
        "completed",
        "failed",
        "cancelled",
    }
)
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
REQUEST_MODES = frozenset({"turn", "retry", "cancel_failed"})


def _required(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} must be non-empty")
    return text


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


@dataclass(frozen=True, slots=True)
class ProfileChatWorkerIdentity:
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
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "ProfileChatWorkerIdentity":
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
class ProfileChatRunRequest:
    project_id: str
    conversation_id: str
    completed_run_id: str
    agent_id: str
    source_profile_fingerprint: str
    conversation_snapshot: dict[str, Any]
    source_conversation_fingerprint: str
    frozen_profile: dict[str, Any]
    variable_names: list[str]
    pathways: list[dict[str, Any]]
    prompt: str
    memory_enabled: bool
    planner_descriptor: dict[str, Any]
    decomposition_descriptor: dict[str, Any]
    chat_descriptor: dict[str, Any]
    embedding_settings: dict[str, Any]
    mode: str = "turn"

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "conversation_id": self.conversation_id,
            "completed_run_id": self.completed_run_id,
            "agent_id": self.agent_id,
            "source_profile_fingerprint": self.source_profile_fingerprint,
            "conversation_snapshot": _copy(self.conversation_snapshot),
            "source_conversation_fingerprint": self.source_conversation_fingerprint,
            "frozen_profile": _copy(self.frozen_profile),
            "variable_names": list(self.variable_names),
            "pathways": _copy(self.pathways),
            "prompt": self.prompt,
            "memory_enabled": self.memory_enabled,
            "planner_descriptor": _copy(self.planner_descriptor),
            "decomposition_descriptor": _copy(self.decomposition_descriptor),
            "chat_descriptor": _copy(self.chat_descriptor),
            "embedding_settings": _copy(self.embedding_settings),
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProfileChatRunRequest":
        mode = str(payload.get("mode") or "turn")
        if mode not in REQUEST_MODES:
            raise ValueError(f"Unsupported profile-chat request mode: {mode}")
        conversation = validate_profile_chat_conversation(
            payload.get("conversation_snapshot")  # type: ignore[arg-type]
        )
        profile = payload.get("frozen_profile")
        variable_names = payload.get("variable_names")
        pathways = payload.get("pathways")
        if not isinstance(profile, Mapping):
            raise ValueError("frozen_profile must be an object")
        if not isinstance(variable_names, list) or not all(
            isinstance(item, str) and item.strip() for item in variable_names
        ):
            raise ValueError("variable_names must be a string array")
        if not isinstance(pathways, list) or not all(
            isinstance(item, Mapping) for item in pathways
        ):
            raise ValueError("pathways must be an object array")
        descriptor_names = (
            "planner_descriptor",
            "decomposition_descriptor",
            "chat_descriptor",
            "embedding_settings",
        )
        for name in descriptor_names:
            if not isinstance(payload.get(name), Mapping):
                raise ValueError(f"{name} must be an object")
        project_id = _required(payload.get("project_id"), "project_id")
        conversation_id = _required(
            payload.get("conversation_id"), "conversation_id"
        )
        completed_run_id = _required(
            payload.get("completed_run_id"), "completed_run_id"
        )
        agent_id = _required(payload.get("agent_id"), "agent_id")
        source_profile_fingerprint = _required(
            payload.get("source_profile_fingerprint"),
            "source_profile_fingerprint",
        )
        for key, expected in {
            "project_id": project_id,
            "conversation_id": conversation_id,
            "completed_run_id": completed_run_id,
            "agent_id": agent_id,
            "source_profile_fingerprint": source_profile_fingerprint,
        }.items():
            if conversation.get(key) != expected:
                raise ValueError(f"Conversation request identity mismatch: {key}")
        prompt = str(payload.get("prompt") or "").strip()
        if mode == "turn" and not prompt:
            raise ValueError("A new profile-chat turn requires a prompt")
        return cls(
            project_id=project_id,
            conversation_id=conversation_id,
            completed_run_id=completed_run_id,
            agent_id=agent_id,
            source_profile_fingerprint=source_profile_fingerprint,
            conversation_snapshot=conversation,
            source_conversation_fingerprint=_required(
                payload.get("source_conversation_fingerprint"),
                "source_conversation_fingerprint",
            ),
            frozen_profile=_copy(dict(profile)),
            variable_names=[str(item) for item in variable_names],
            pathways=[_copy(dict(item)) for item in pathways],
            prompt=prompt,
            memory_enabled=bool(payload.get("memory_enabled", True)),
            planner_descriptor=_copy(dict(payload["planner_descriptor"])),
            decomposition_descriptor=_copy(
                dict(payload["decomposition_descriptor"])
            ),
            chat_descriptor=_copy(dict(payload["chat_descriptor"])),
            embedding_settings=_copy(dict(payload["embedding_settings"])),
            mode=mode,
        )


@dataclass(frozen=True, slots=True)
class ProfileChatRunState:
    conversation_id: str
    operation_id: str
    attempt_id: str
    project_id: str
    worker_instance_id: str
    input_fingerprint: str
    revision: int
    status: str
    phase: str
    current_task: dict[str, Any] | None
    committed_sequence: int
    checkpoint_fingerprint: str
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    worker_identity: ProfileChatWorkerIdentity | None = None
    error: dict[str, Any] | None = None
    cancellation_requested: bool = False
    resumable: bool = False
    retries_attempt_id: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "pathway_profile_chat_worker_state.v1",
            "conversation_id": self.conversation_id,
            "operation_id": self.operation_id,
            "attempt_id": self.attempt_id,
            "project_id": self.project_id,
            "worker_instance_id": self.worker_instance_id,
            "input_fingerprint": self.input_fingerprint,
            "revision": self.revision,
            "status": self.status,
            "phase": self.phase,
            "current_task": _copy(self.current_task),
            "committed_sequence": self.committed_sequence,
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "worker_identity": (
                self.worker_identity.to_dict() if self.worker_identity else None
            ),
            "error": _copy(self.error),
            "cancellation_requested": self.cancellation_requested,
            "resumable": self.resumable,
            "retries_attempt_id": self.retries_attempt_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProfileChatRunState":
        if payload.get("schema_version") != "pathway_profile_chat_worker_state.v1":
            raise ValueError("Unsupported profile-chat worker state schema")
        status = str(payload.get("status") or "")
        if status not in LIFECYCLE_STATUSES:
            raise ValueError(f"Invalid profile-chat lifecycle status: {status}")
        revision = payload.get("revision")
        sequence = payload.get("committed_sequence")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("revision must be non-negative")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("committed_sequence must be non-negative")
        identity = payload.get("worker_identity")
        current_task = payload.get("current_task")
        error = payload.get("error")
        return cls(
            conversation_id=_required(
                payload.get("conversation_id"), "conversation_id"
            ),
            operation_id=_required(payload.get("operation_id"), "operation_id"),
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            project_id=_required(payload.get("project_id"), "project_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            input_fingerprint=_required(
                payload.get("input_fingerprint"), "input_fingerprint"
            ),
            revision=revision,
            status=status,
            phase=_required(payload.get("phase"), "phase"),
            current_task=(
                _copy(dict(current_task)) if isinstance(current_task, Mapping) else None
            ),
            committed_sequence=sequence,
            checkpoint_fingerprint=_required(
                payload.get("checkpoint_fingerprint"),
                "checkpoint_fingerprint",
            ),
            created_at=_required(payload.get("created_at"), "created_at"),
            updated_at=_required(payload.get("updated_at"), "updated_at"),
            started_at=(str(payload["started_at"]) if payload.get("started_at") else None),
            finished_at=(
                str(payload["finished_at"]) if payload.get("finished_at") else None
            ),
            worker_identity=(
                ProfileChatWorkerIdentity.from_dict(identity)
                if isinstance(identity, Mapping)
                else None
            ),
            error=_copy(dict(error)) if isinstance(error, Mapping) else None,
            cancellation_requested=bool(
                payload.get("cancellation_requested", False)
            ),
            resumable=bool(payload.get("resumable", False)),
            retries_attempt_id=(
                str(payload["retries_attempt_id"])
                if payload.get("retries_attempt_id")
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class ProfileChatRunView:
    state: ProfileChatRunState
    progress: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    heartbeat: dict[str, Any] | None = None
    health: str = "unknown"
    health_reason: str = "unknown"
    cancel_submitted: bool = False


__all__ = [
    "LIFECYCLE_STATUSES",
    "REQUEST_MODES",
    "TERMINAL_STATUSES",
    "ProfileChatRunRequest",
    "ProfileChatRunState",
    "ProfileChatRunView",
    "ProfileChatWorkerIdentity",
]
