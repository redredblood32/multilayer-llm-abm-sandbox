"""Simulation-owned immutable contracts for detached worker attempts."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping


LIFECYCLE_STATUSES = frozenset(
    {
        "queued",
        "starting",
        "running",
        "cancelling",
        "paused",
        "waiting_provider",
        "needs_attention",
        "interrupted",
        "completed",
        "failed",
        "cancelled",
        "continued",
    }
)
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "continued"})
# Continuation handoff states: non-terminal (the logical run can continue via
# a linked attempt or be cancelled), but no worker process is executing.
CONTINUATION_HANDOFF_STATUSES = frozenset(
    {"paused", "waiting_provider", "needs_attention", "interrupted"}
)
NONTERMINAL_STATUSES = LIFECYCLE_STATUSES - TERMINAL_STATUSES
PROGRESS_PHASES = frozenset(
    {
        "preparing_worker",
        "preparing_output",
        "preparing_processor",
        "running",
        "verifying_output",
        "publishing_output",
        "cancelling",
        "completed",
        "failed",
        "cancelled",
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
class SimulationWorkerIdentity:
    attempt_id: str
    worker_instance_id: str
    pid: int
    process_create_time: float
    host_boot_time: float
    host_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "worker_instance_id": self.worker_instance_id,
            "pid": self.pid,
            "process_create_time": self.process_create_time,
            "host_boot_time": self.host_boot_time,
            "host_id": self.host_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SimulationWorkerIdentity":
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
            host_id=str(payload["host_id"]) if payload.get("host_id") else None,
        )


@dataclass(frozen=True, slots=True)
class SimulationRunState:
    attempt_id: str
    project_id: str
    run_id: str
    worker_instance_id: str
    input_fingerprint: str
    revision: int
    status: str
    phase: str
    committed_sequence: int
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    worker_identity: SimulationWorkerIdentity | None = None
    cancellation_requested: bool = False
    pause_requested: bool = False
    retries_attempt_id: str | None = None
    error: dict[str, Any] | None = None
    output_manifest: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "simulation_worker_state.v1",
            "attempt_id": self.attempt_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "worker_instance_id": self.worker_instance_id,
            "input_fingerprint": self.input_fingerprint,
            "revision": self.revision,
            "status": self.status,
            "phase": self.phase,
            "committed_sequence": self.committed_sequence,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "worker_identity": (
                self.worker_identity.to_dict() if self.worker_identity else None
            ),
            "cancellation_requested": self.cancellation_requested,
            "pause_requested": self.pause_requested,
            "retries_attempt_id": self.retries_attempt_id,
            "error": _copy(self.error),
            "output_manifest": _copy(self.output_manifest),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SimulationRunState":
        if payload.get("schema_version") != "simulation_worker_state.v1":
            raise ValueError("Unsupported Simulation worker state schema")
        status = str(payload.get("status") or "")
        if status not in LIFECYCLE_STATUSES:
            raise ValueError(f"invalid Simulation worker status: {status}")
        revision = payload.get("revision")
        sequence = payload.get("committed_sequence")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("state revision must be a non-negative integer")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("committed_sequence must be a non-negative integer")
        identity = payload.get("worker_identity")
        return cls(
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            project_id=_required(payload.get("project_id"), "project_id"),
            run_id=_required(payload.get("run_id"), "run_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            input_fingerprint=_required(
                payload.get("input_fingerprint"), "input_fingerprint"
            ),
            revision=revision,
            status=status,
            phase=_required(payload.get("phase"), "phase"),
            committed_sequence=sequence,
            created_at=_required(payload.get("created_at"), "created_at"),
            updated_at=_required(payload.get("updated_at"), "updated_at"),
            started_at=(str(payload["started_at"]) if payload.get("started_at") else None),
            finished_at=(str(payload["finished_at"]) if payload.get("finished_at") else None),
            worker_identity=(
                SimulationWorkerIdentity.from_dict(identity)
                if isinstance(identity, Mapping)
                else None
            ),
            cancellation_requested=bool(payload.get("cancellation_requested", False)),
            pause_requested=bool(payload.get("pause_requested", False)),
            retries_attempt_id=(
                str(payload["retries_attempt_id"])
                if payload.get("retries_attempt_id")
                else None
            ),
            error=(
                _copy(dict(payload["error"]))
                if isinstance(payload.get("error"), Mapping)
                else None
            ),
            output_manifest=(
                _copy(dict(payload["output_manifest"]))
                if isinstance(payload.get("output_manifest"), Mapping)
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class SimulationProgressElement:
    element_type: str
    element_name: str
    element_id: str
    # Structure running this element; empty outside structure sections.
    structure_id: str = ""

    def to_dict(self) -> dict[str, str]:
        payload = {
            "element_type": self.element_type,
            "element_name": self.element_name,
            "element_id": self.element_id,
        }
        if self.structure_id:
            payload["structure_id"] = self.structure_id
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SimulationProgressElement":
        element_type = _required(payload.get("element_type"), "element_type")
        if element_type not in {"Agent", "Generator"}:
            raise ValueError("progress element_type must be Agent or Generator")
        return cls(
            element_type=element_type,
            element_name=_required(payload.get("element_name"), "element_name"),
            element_id=_required(payload.get("element_id"), "element_id"),
            structure_id=str(payload.get("structure_id") or "").strip(),
        )


@dataclass(frozen=True, slots=True)
class SimulationProgressSnapshot:
    attempt_id: str
    worker_instance_id: str
    input_fingerprint: str
    revision: int
    phase: str
    active_minor_key: str | None
    completed_minor_keys: tuple[str, ...]
    decision_point: int
    decision_points_total: int
    ticks_per_decision_point: int
    agent_position: int
    agent_total: int
    generator_position: int
    generator_total: int
    active_elements: tuple[SimulationProgressElement, ...]
    source_log_offset: int
    updated_at: str
    active_agents_at_dp: int | None = None
    agents_total: int | None = None
    active_generators_at_dp: int | None = None
    dp_work_completed: int = 0
    dp_work_total: int | None = None
    completed_dp_work_unit_keys: tuple[str, ...] = ()
    excluded_dp_work_unit_keys: tuple[str, ...] = ()
    schema_version: str = "simulation_progress_snapshot.v2"

    @property
    def current_element(self) -> SimulationProgressElement | None:
        return self.active_elements[-1] if self.active_elements else None

    @property
    def has_authoritative_dp_metrics(self) -> bool:
        return (
            self.schema_version == "simulation_progress_snapshot.v2"
            and self.active_agents_at_dp is not None
            and self.agents_total is not None
            and self.active_generators_at_dp is not None
            and self.dp_work_total is not None
        )

    @property
    def decision_point_progress_percent(self) -> int | None:
        if not self.has_authoritative_dp_metrics or self.dp_work_total is None:
            return None
        if self.dp_work_total == 0:
            return 100
        completed = min(max(0, self.dp_work_completed), self.dp_work_total)
        percent = min(
            100,
            max(0, (completed * 100 + self.dp_work_total // 2) // self.dp_work_total),
        )
        # 100% only once every unit is done (e.g. 301/302 would round up).
        return percent if completed == self.dp_work_total else min(percent, 99)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "attempt_id": self.attempt_id,
            "worker_instance_id": self.worker_instance_id,
            "input_fingerprint": self.input_fingerprint,
            "revision": self.revision,
            "phase": self.phase,
            "active_minor_key": self.active_minor_key,
            "completed_minor_keys": list(self.completed_minor_keys),
            "decision_point": self.decision_point,
            "decision_points_total": self.decision_points_total,
            "ticks_per_decision_point": self.ticks_per_decision_point,
            "active_elements": [item.to_dict() for item in self.active_elements],
            "source_log_offset": self.source_log_offset,
            "updated_at": self.updated_at,
        }
        if self.schema_version == "simulation_progress_snapshot.v1":
            payload.update(
                agent_position=self.agent_position,
                agent_total=self.agent_total,
                generator_position=self.generator_position,
                generator_total=self.generator_total,
            )
            return payload
        if self.schema_version != "simulation_progress_snapshot.v2":
            raise ValueError("Unsupported Simulation progress snapshot schema")
        payload.update(
            active_agents_at_dp=self.active_agents_at_dp,
            agents_total=self.agents_total,
            active_generators_at_dp=self.active_generators_at_dp,
            dp_work_completed=self.dp_work_completed,
            dp_work_total=self.dp_work_total,
            completed_dp_work_unit_keys=list(self.completed_dp_work_unit_keys),
            excluded_dp_work_unit_keys=list(self.excluded_dp_work_unit_keys),
        )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SimulationProgressSnapshot":
        schema_version = payload.get("schema_version")
        if schema_version not in {
            "simulation_progress_snapshot.v1",
            "simulation_progress_snapshot.v2",
        }:
            raise ValueError("Unsupported Simulation progress snapshot schema")

        def non_negative_int(name: str) -> int:
            value = payload.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            return value

        revision = non_negative_int("revision")
        decision_point = non_negative_int("decision_point")
        decision_points_total = non_negative_int("decision_points_total")
        ticks_per_decision_point = non_negative_int("ticks_per_decision_point")
        if schema_version == "simulation_progress_snapshot.v1":
            agent_position = non_negative_int("agent_position")
            agent_total = non_negative_int("agent_total")
            generator_position = non_negative_int("generator_position")
            generator_total = non_negative_int("generator_total")
        else:
            agent_position = 0
            agent_total = 0
            generator_position = 0
            generator_total = 0
        source_log_offset = non_negative_int("source_log_offset")
        if decision_point > decision_points_total:
            raise ValueError("decision_point exceeds decision_points_total")
        if agent_position > agent_total:
            raise ValueError("agent_position exceeds agent_total")
        if generator_position > generator_total:
            raise ValueError("generator_position exceeds generator_total")
        phase = _required(payload.get("phase"), "phase")
        if phase not in PROGRESS_PHASES:
            raise ValueError(f"invalid Simulation progress phase: {phase}")
        raw_completed = payload.get("completed_minor_keys", [])
        if not isinstance(raw_completed, list):
            raise ValueError("completed_minor_keys must be a list")
        raw_elements = payload.get("active_elements", [])
        if not isinstance(raw_elements, list):
            raise ValueError("active_elements must be a list")
        active_agents_at_dp: int | None = None
        agents_total: int | None = None
        active_generators_at_dp: int | None = None
        dp_work_completed = 0
        dp_work_total: int | None = None
        completed_dp_work_unit_keys: tuple[str, ...] = ()
        excluded_dp_work_unit_keys: tuple[str, ...] = ()
        if schema_version == "simulation_progress_snapshot.v2":

            def optional_non_negative_int(name: str) -> int | None:
                value = payload.get(name)
                if value is None:
                    return None
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ValueError(
                        f"{name} must be null or a non-negative integer"
                    )
                return value

            active_agents_at_dp = optional_non_negative_int("active_agents_at_dp")
            agents_total = optional_non_negative_int("agents_total")
            active_generators_at_dp = optional_non_negative_int(
                "active_generators_at_dp"
            )
            dp_work_completed = non_negative_int("dp_work_completed")
            dp_work_total = optional_non_negative_int("dp_work_total")
            if (
                active_agents_at_dp is not None
                and agents_total is not None
                and active_agents_at_dp > agents_total
            ):
                raise ValueError("active_agents_at_dp exceeds agents_total")
            if dp_work_total is not None and dp_work_completed > dp_work_total:
                raise ValueError("dp_work_completed exceeds dp_work_total")
            raw_completed_units = payload.get("completed_dp_work_unit_keys", [])
            raw_excluded_units = payload.get("excluded_dp_work_unit_keys", [])
            if not isinstance(raw_completed_units, list):
                raise ValueError("completed_dp_work_unit_keys must be a list")
            if not isinstance(raw_excluded_units, list):
                raise ValueError("excluded_dp_work_unit_keys must be a list")
            completed_dp_work_unit_keys = tuple(
                str(key) for key in raw_completed_units
            )
            excluded_dp_work_unit_keys = tuple(
                str(key) for key in raw_excluded_units
            )
            if len(set(completed_dp_work_unit_keys)) != len(
                completed_dp_work_unit_keys
            ):
                raise ValueError("completed_dp_work_unit_keys must be unique")
            if len(set(excluded_dp_work_unit_keys)) != len(
                excluded_dp_work_unit_keys
            ):
                raise ValueError("excluded_dp_work_unit_keys must be unique")
            if set(completed_dp_work_unit_keys) & set(excluded_dp_work_unit_keys):
                raise ValueError("completed and excluded DP work units must not overlap")
        active_minor = payload.get("active_minor_key")
        return cls(
            attempt_id=_required(payload.get("attempt_id"), "attempt_id"),
            worker_instance_id=_required(
                payload.get("worker_instance_id"), "worker_instance_id"
            ),
            input_fingerprint=_required(
                payload.get("input_fingerprint"), "input_fingerprint"
            ),
            revision=revision,
            phase=phase,
            active_minor_key=(str(active_minor) if active_minor is not None else None),
            completed_minor_keys=tuple(str(key) for key in raw_completed),
            decision_point=decision_point,
            decision_points_total=decision_points_total,
            ticks_per_decision_point=ticks_per_decision_point,
            agent_position=agent_position,
            agent_total=agent_total,
            generator_position=generator_position,
            generator_total=generator_total,
            active_elements=tuple(
                SimulationProgressElement.from_dict(item)
                for item in raw_elements
                if isinstance(item, Mapping)
            ),
            source_log_offset=source_log_offset,
            updated_at=_required(payload.get("updated_at"), "updated_at"),
            active_agents_at_dp=active_agents_at_dp,
            agents_total=agents_total,
            active_generators_at_dp=active_generators_at_dp,
            dp_work_completed=dp_work_completed,
            dp_work_total=dp_work_total,
            completed_dp_work_unit_keys=completed_dp_work_unit_keys,
            excluded_dp_work_unit_keys=excluded_dp_work_unit_keys,
            schema_version=str(schema_version),
        )


@dataclass(frozen=True, slots=True)
class SimulationRunView:
    state: SimulationRunState
    progress: list[dict[str, Any]] = field(default_factory=list)
    progress_snapshot: SimulationProgressSnapshot | None = None
    result: dict[str, Any] | None = None
    heartbeat: dict[str, Any] | None = None
    health: str = "unknown"
    health_reason: str = "unknown"
    cancel_submitted: bool = False
    finalization_available: bool = False
    report_available: bool = False
    operation: str = "simulate"
    continuation: dict[str, Any] | None = None


__all__ = [
    "CONTINUATION_HANDOFF_STATUSES",
    "LIFECYCLE_STATUSES",
    "NONTERMINAL_STATUSES",
    "PROGRESS_PHASES",
    "SimulationProgressElement",
    "SimulationProgressSnapshot",
    "SimulationRunState",
    "SimulationRunView",
    "SimulationWorkerIdentity",
    "TERMINAL_STATUSES",
]
