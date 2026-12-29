"""Parallel structures for the Simulation processor.

A *structure* is a persistent local orchestrator around live element objects
that the processor already owns. Step 0 declares structures under the
optional top-level ``structures`` registry and schedules them together through
``structure_section`` steps in ``run_config.execution_plan``.

This module holds the parts that do not need the processor itself:

* Step 0 parsing and validation (membership, sections, peer rules),
* the persistent :class:`Structure` object and its visit identity,
* the run-wide :class:`ProviderCapacityController` that bounds in-flight
  provider calls,
* the :class:`SectionScheduler` that runs each participating structure in its
  own live execution context while granting exactly one engine turn at a time,
* the delivery guard consulted by ``Docking_procedure``.

Engine operations (prompt preparation, response application, tools, memory,
docking, lifecycle and snapshot work) always run while the context holds the
single engine turn. A context gives the turn up only while it waits for a
provider reply, and takes it back before the reply reaches the element code
that requested it. Plans without ``structures`` never touch this module at run
time.
"""

from __future__ import annotations

import contextvars
import copy
import math
import threading
import time
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from simulation_engine.runtime.conditional_execution_scheduler import (
    ConditionalExecutionScheduler,
)

DEFAULT_MAX_IN_FLIGHT_LLM_CALLS = 2
# Per-provider admission ceilings applied on top of the requested run limit.
# OpenRouter may use the full requested limit; Ollama is capped at 4 per run;
# every other provider keeps the default of 2.
OPENROUTER_PROVIDER = "openrouter"
OLLAMA_PROVIDER = "ollama"
OLLAMA_MAX_IN_FLIGHT = 4
OTHER_PROVIDER_MAX_IN_FLIGHT = DEFAULT_MAX_IN_FLIGHT_LLM_CALLS

STRUCTURE_SECTION_STEP_TYPE = "structure_section"
STRUCTURE_LOCAL_STEP_TYPES = frozenset({"element_cycle", "abm_push"})
OUTSIDE_OWNER = "Outside"
_RESERVED_STRUCTURE_IDS = frozenset({"outside"})

_STRUCTURE_EXECUTION_POLICY_VALUES = {
    "engine_updates": {"sequential"},
    "llm_calls": {"parallel_across_structures"},
    "reply_order": {"ready_with_dependencies"},
    "barrier": {"structure_section"},
}
_STRUCTURE_EXECUTION_KEYS = set(_STRUCTURE_EXECUTION_POLICY_VALUES) | {
    "max_in_flight_llm_calls",
}

ATTENTION_STATUSES = frozenset({"ready", "response_ready", "completion_ready", "error_ready"})
WAITING_OR_TERMINAL_STATUSES = frozenset(
    {"idle", "waiting_llm", "waiting_dependency", "finished", "paused", "failed"}
)


class StructureConfigError(ValueError):
    """A Step 0 structure definition, section or concurrency setting is invalid."""


class StructureSectionFailure(RuntimeError):
    """A section could not reach its join; the outer plan must not continue.

    The processor re-raises this from ``_execute_step`` instead of converting it
    into a recorded step failure, so neither the next Outside step nor the next
    section can start.
    """

    def __init__(self, message: str, detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.detail = dict(detail or {})


class _SectionAbort(BaseException):
    """Unwinds a peer context after another participant stopped the section."""


# --------------------------------------------------------------------------
# Typed identities


def element_identity_key(value: Any) -> tuple[str, Any]:
    """Typed identity used across the processor (int 1 and str "1" differ)."""
    value_type = type(value)
    return (f"{value_type.__module__}.{value_type.__qualname__}", value)


def normalize_provider_name(provider: Any) -> str:
    text = str(provider or "").strip().casefold()
    if not text:
        return "unknown"
    if text.startswith(OLLAMA_PROVIDER):
        return OLLAMA_PROVIDER
    if text.startswith(OPENROUTER_PROVIDER):
        return OPENROUTER_PROVIDER
    return text


# --------------------------------------------------------------------------
# Step 0 parsing


def parse_max_in_flight_llm_calls(structure_execution: Any) -> int:
    """Read ``run_config.structure_execution.max_in_flight_llm_calls``.

    Omitted (or ``null``) means the default of 2. Only positive integers are
    accepted; Booleans, floats (including ``6.0``), strings, zero and negative
    values raise :class:`StructureConfigError`.
    """
    if structure_execution is None:
        return DEFAULT_MAX_IN_FLIGHT_LLM_CALLS
    if not isinstance(structure_execution, Mapping):
        raise StructureConfigError(
            "run_config.structure_execution must be an object when provided"
        )
    unknown = set(structure_execution) - _STRUCTURE_EXECUTION_KEYS
    if unknown:
        raise StructureConfigError(
            "run_config.structure_execution contains unsupported keys: "
            + ", ".join(sorted(map(str, unknown)))
        )
    for key, allowed in _STRUCTURE_EXECUTION_POLICY_VALUES.items():
        if key in structure_execution and structure_execution[key] not in allowed:
            raise StructureConfigError(
                f"run_config.structure_execution.{key} must be one of "
                f"{sorted(allowed)}; got {structure_execution[key]!r}"
            )
    value = structure_execution.get("max_in_flight_llm_calls")
    if value is None:
        return DEFAULT_MAX_IN_FLIGHT_LLM_CALLS
    if isinstance(value, bool) or not isinstance(value, int):
        raise StructureConfigError(
            "run_config.structure_execution.max_in_flight_llm_calls must be a "
            f"positive integer; got {value!r} ({type(value).__name__})"
        )
    if value <= 0:
        raise StructureConfigError(
            "run_config.structure_execution.max_in_flight_llm_calls must be a "
            f"positive integer; got {value!r}"
        )
    return int(value)


@dataclass(frozen=True)
class StructureDefinition:
    """One authored structure: membership and its local plan (immutable)."""

    structure_id: str
    name: str
    initial_active: bool
    element_ids: tuple[Any, ...]
    execution_plan: tuple[dict[str, Any], ...]
    conditional_execution: dict[str, Any]

    def plan(self) -> dict[str, Any]:
        """Deep copy of the authored local plan (regular steps + conditional flows)."""
        return {
            "execution_plan": copy.deepcopy(list(self.execution_plan)),
            "conditional_execution": copy.deepcopy(self.conditional_execution),
        }


@dataclass(frozen=True)
class SectionDefinition:
    step_id: str
    step_index: int
    structure_ids: tuple[str, ...]


@dataclass
class StructurePlan:
    """Validated structure registry, sections and ownership index."""

    structures: dict[str, StructureDefinition]
    sections: tuple[SectionDefinition, ...]
    owner_by_identity: dict[tuple[str, Any], str]
    max_in_flight_llm_calls: int
    raw_structure_execution: dict[str, Any] | None = None
    schedulers: dict[str, ConditionalExecutionScheduler] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return bool(self.structures)

    def owner_of(self, element_id: Any) -> str:
        try:
            return self.owner_by_identity.get(element_identity_key(element_id), OUTSIDE_OWNER)
        except TypeError:
            return OUTSIDE_OWNER

    def members(self, structure_id: str) -> tuple[Any, ...]:
        return self.structures[structure_id].element_ids

    def peers_of(self, structure_id: str, section: SectionDefinition) -> tuple[str, ...]:
        return tuple(sid for sid in section.structure_ids if sid != structure_id)

    def peer_pairs(self) -> set[frozenset[str]]:
        pairs: set[frozenset[str]] = set()
        for section in self.sections:
            for left in section.structure_ids:
                for right in section.structure_ids:
                    if left != right:
                        pairs.add(frozenset((left, right)))
        return pairs

    def summary(self) -> dict[str, Any]:
        return {
            "structures": {
                sid: {
                    "name": definition.name,
                    "initial_active": definition.initial_active,
                    "element_ids": list(definition.element_ids),
                    "local_steps": [step["step_id"] for step in definition.execution_plan],
                    "conditional_flows": [
                        flow.flow_id for flow in self.schedulers[sid].flows
                    ] if sid in self.schedulers else [],
                }
                for sid, definition in self.structures.items()
            },
            "sections": [
                {
                    "step_id": section.step_id,
                    "step_index": section.step_index,
                    "structure_ids": list(section.structure_ids),
                }
                for section in self.sections
            ],
            "max_in_flight_llm_calls": self.max_in_flight_llm_calls,
        }


def _clean_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StructureConfigError(f"{label} must be a non-empty string")
    return value.strip()


def normalize_section_step(step: dict[str, Any], *, step_id: str) -> dict[str, Any]:
    """Normalize one outer ``structure_section`` step (identity checks only)."""
    raw_ids = step.get("structure_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise StructureConfigError(
            f"structure_section {step_id!r} structure_ids must be a non-empty list"
        )
    seen: set[str] = set()
    normalized: list[str] = []
    for position, raw in enumerate(raw_ids, start=1):
        sid = _clean_id(raw, f"structure_section {step_id!r} structure_ids[{position}]")
        if sid in seen:
            raise StructureConfigError(
                f"structure_section {step_id!r} lists structure {sid!r} more than once"
            )
        seen.add(sid)
        normalized.append(sid)
    unknown_keys = set(step) - {"step_id", "type", "structure_ids"}
    if unknown_keys:
        raise StructureConfigError(
            f"structure_section {step_id!r} has unsupported keys: "
            + ", ".join(sorted(map(str, unknown_keys)))
        )
    return {**step, "structure_ids": normalized}


def build_structure_plan(
    *,
    raw_structures: Any,
    outer_plan: Sequence[Mapping[str, Any]],
    element_descriptors: Sequence[Mapping[str, Any]],
    structure_execution: Any,
    normalize_local_step: Callable[[dict[str, Any], str, int], dict[str, Any]],
    network_config: Any = None,
    agent_type_normalizer: Callable[[Any], Any] | None = None,
    outer_conditional_scheduler: ConditionalExecutionScheduler | None = None,
) -> StructurePlan:
    """Parse and validate the Step 0 structure registry against the outer plan.

    ``normalize_local_step(raw_step, structure_id, position)`` reuses the
    processor's own step normalization for local plans. Validation covers
    exclusive membership, section references, duplicate peers, local step IDs,
    the disjoint Agent-type rule within each parallel group, configured routes
    between peers, conditional targets, and outer-step ownership.
    """
    max_in_flight = parse_max_in_flight_llm_calls(structure_execution)
    raw_execution = (
        dict(structure_execution) if isinstance(structure_execution, Mapping) else None
    )
    section_steps = [
        (index, step) for index, step in enumerate(outer_plan, start=1)
        if step.get("type") == STRUCTURE_SECTION_STEP_TYPE
    ]
    if raw_structures is None:
        if section_steps:
            raise StructureConfigError(
                f"structure_section {section_steps[0][1].get('step_id')!r} requires a "
                "top-level 'structures' registry"
            )
        return StructurePlan({}, (), {}, max_in_flight, raw_execution)
    if not isinstance(raw_structures, Mapping):
        raise StructureConfigError("'structures' must be an object keyed by structure ID")

    descriptors_by_identity: dict[tuple[str, Any], Mapping[str, Any]] = {}
    for descriptor in element_descriptors:
        if isinstance(descriptor, Mapping) and "id" in descriptor:
            descriptors_by_identity[element_identity_key(descriptor["id"])] = descriptor

    owner_by_identity: dict[tuple[str, Any], str] = {}
    definitions: dict[str, StructureDefinition] = {}
    raw_local_plans: dict[str, list[Any]] = {}
    for raw_id, raw_definition in raw_structures.items():
        sid = _clean_id(raw_id, "Structure ID")
        if sid.casefold() in _RESERVED_STRUCTURE_IDS:
            raise StructureConfigError(f"Structure ID {sid!r} is reserved")
        if sid in definitions:
            raise StructureConfigError(f"Duplicate structure ID after normalization: {sid!r}")
        if not isinstance(raw_definition, Mapping):
            raise StructureConfigError(f"Structure {sid!r} must be an object")
        name = raw_definition.get("name", sid)
        if not isinstance(name, str) or not name.strip():
            raise StructureConfigError(f"Structure {sid!r} name must be a non-empty string")
        initial_active = raw_definition.get("initial_active", True)
        if not isinstance(initial_active, bool):
            raise StructureConfigError(f"Structure {sid!r} initial_active must be a Boolean")
        raw_members = raw_definition.get("element_ids")
        if not isinstance(raw_members, list) or not raw_members:
            raise StructureConfigError(f"Structure {sid!r} element_ids must be a non-empty list")
        members: list[Any] = []
        member_keys: set[tuple[str, Any]] = set()
        for position, element_id in enumerate(raw_members, start=1):
            try:
                key = element_identity_key(element_id)
                hash(key)
            except TypeError as exc:
                raise StructureConfigError(
                    f"Structure {sid!r} element_ids[{position}] is not a hashable element ID"
                ) from exc
            if key not in descriptors_by_identity:
                raise StructureConfigError(
                    f"Structure {sid!r} references unknown typed element ID {element_id!r}"
                )
            if key in member_keys:
                raise StructureConfigError(
                    f"Structure {sid!r} lists element {element_id!r} more than once"
                )
            existing_owner = owner_by_identity.get(key)
            if existing_owner is not None:
                raise StructureConfigError(
                    f"Element {element_id!r} is owned by both {existing_owner!r} and {sid!r}; "
                    "membership is exclusive"
                )
            owner_by_identity[key] = sid
            member_keys.add(key)
            members.append(element_id)
        raw_plan = raw_definition.get("execution_plan", [])
        if raw_plan is None:
            raw_plan = []
        if not isinstance(raw_plan, list):
            raise StructureConfigError(f"Structure {sid!r} execution_plan must be a list")
        raw_local_plans[sid] = raw_plan
        conditional = raw_definition.get("conditional_execution", {"flows": []})
        if conditional is None:
            conditional = {"flows": []}
        if not isinstance(conditional, Mapping):
            raise StructureConfigError(
                f"Structure {sid!r} conditional_execution must be an object"
            )
        unknown_keys = set(raw_definition) - {
            "name", "initial_active", "element_ids", "execution_plan", "conditional_execution",
        }
        if unknown_keys:
            raise StructureConfigError(
                f"Structure {sid!r} has unsupported keys: " + ", ".join(sorted(map(str, unknown_keys)))
            )
        definitions[sid] = StructureDefinition(
            structure_id=sid,
            name=name.strip(),
            initial_active=initial_active,
            element_ids=tuple(members),
            execution_plan=(),
            conditional_execution=copy.deepcopy(dict(conditional)),
        )

    # Local plans: existing step vocabulary, IDs unique within the plan,
    # explicit targets owned by the structure itself.
    for sid, raw_plan in raw_local_plans.items():
        normalized_steps: list[dict[str, Any]] = []
        seen_step_ids: set[str] = set()
        for position, raw_step in enumerate(raw_plan, start=1):
            if not isinstance(raw_step, dict):
                raise StructureConfigError(
                    f"Structure {sid!r} execution_plan[{position}] must be a step object"
                )
            step_type = str(raw_step.get("type", "")).strip()
            if step_type not in STRUCTURE_LOCAL_STEP_TYPES:
                raise StructureConfigError(
                    f"Structure {sid!r} step {raw_step.get('step_id', position)!r} has type "
                    f"{step_type!r}; local plans support "
                    + ", ".join(sorted(STRUCTURE_LOCAL_STEP_TYPES))
                )
            step = normalize_local_step(dict(raw_step), sid, position)
            step_id = step["step_id"]
            if step_id in seen_step_ids:
                raise StructureConfigError(
                    f"Structure {sid!r} has duplicate local step_id {step_id!r}"
                )
            seen_step_ids.add(step_id)
            for element_id in step.get("element_ids") or ():
                if owner_by_identity.get(element_identity_key(element_id)) != sid:
                    raise StructureConfigError(
                        f"Structure {sid!r} step {step_id!r} targets element {element_id!r} "
                        f"owned by {owner_of_label(owner_by_identity, element_id)}; regular "
                        "steps may only target the structure's own members"
                    )
            normalized_steps.append(step)
        definition = definitions[sid]
        definitions[sid] = StructureDefinition(
            structure_id=definition.structure_id,
            name=definition.name,
            initial_active=definition.initial_active,
            element_ids=definition.element_ids,
            execution_plan=tuple(normalized_steps),
            conditional_execution=definition.conditional_execution,
        )

    # Sections reference known structures; peers are distinct.
    sections: list[SectionDefinition] = []
    for index, step in section_steps:
        step_id = str(step.get("step_id"))
        ids = tuple(step.get("structure_ids") or ())
        for sid in ids:
            if sid not in definitions:
                raise StructureConfigError(
                    f"structure_section {step_id!r} references unknown structure {sid!r}"
                )
        sections.append(SectionDefinition(step_id=step_id, step_index=index, structure_ids=ids))

    plan = StructurePlan(
        structures=definitions,
        sections=tuple(sections),
        owner_by_identity=owner_by_identity,
        max_in_flight_llm_calls=max_in_flight,
        raw_structure_execution=raw_execution,
    )

    normalizer = agent_type_normalizer or (lambda value: (str(value).strip().casefold() or None) if value is not None else None)

    def agent_types_of(sid: str) -> dict[Any, list[Any]]:
        types: dict[Any, list[Any]] = {}
        for element_id in definitions[sid].element_ids:
            descriptor = descriptors_by_identity[element_identity_key(element_id)]
            if str(descriptor.get("type", "")).strip().casefold() != "agent":
                continue
            agent_type = normalizer(descriptor.get("agent_type"))
            if agent_type is None:
                continue
            types.setdefault(agent_type, []).append(element_id)
        return types

    # Agent types are exclusive within each parallel group.
    for section in sections:
        claimed: dict[Any, str] = {}
        for sid in section.structure_ids:
            for agent_type, element_ids in agent_types_of(sid).items():
                other = claimed.get(agent_type)
                if other is not None and other != sid:
                    raise StructureConfigError(
                        f"structure_section {section.step_id!r}: Agent type {agent_type!r} is used "
                        f"by both {other!r} and {sid!r} (elements {element_ids!r}); peers must "
                        "have disjoint Agent types"
                    )
                claimed[agent_type] = sid

    peer_pairs = plan.peer_pairs()

    # Configured network routes may not connect peers directly.
    for source_id, target_id, label in _configured_routes(network_config):
        left = plan.owner_of(source_id)
        right = plan.owner_of(target_id)
        if left != right and frozenset((left, right)) in peer_pairs:
            raise StructureConfigError(
                f"Configured route {label} connects {source_id!r} ({left}) and {target_id!r} "
                f"({right}); direct interaction between peer structures is prohibited"
            )

    # Conditional flows: targets are the structure's own members or Outside;
    # selectors may not name a peer's Agent type.
    for sid, definition in definitions.items():
        try:
            scheduler = ConditionalExecutionScheduler(definition.conditional_execution)
        except ValueError as exc:
            raise StructureConfigError(f"Structure {sid!r} conditional_execution: {exc}") from exc
        plan.schedulers[sid] = scheduler
        peers = {
            other for pair in peer_pairs if sid in pair for other in pair if other != sid
        }
        peer_types: dict[Any, str] = {}
        for peer in peers:
            for agent_type in agent_types_of(peer):
                peer_types[agent_type] = peer
        for flow in scheduler.flows:
            for stage in flow.stages:
                explicit = list(stage.agent_ids)
                if stage.generator_id is not None:
                    explicit.append(stage.generator_id)
                for target in explicit:
                    key = element_identity_key(target)
                    if key not in descriptors_by_identity:
                        raise StructureConfigError(
                            f"Structure {sid!r} flow {flow.flow_id!r} stage {stage.stage_index} "
                            f"references unknown element {target!r}"
                        )
                    owner = plan.owner_of(target)
                    if owner in peers:
                        raise StructureConfigError(
                            f"Structure {sid!r} flow {flow.flow_id!r} stage {stage.stage_index} "
                            f"directly triggers {target!r} owned by peer {owner!r}"
                        )
                    if owner not in (sid, OUTSIDE_OWNER):
                        raise StructureConfigError(
                            f"Structure {sid!r} flow {flow.flow_id!r} stage {stage.stage_index} "
                            f"targets {target!r} owned by {owner!r}; conditional stages may target "
                            "the structure's own members or Outside elements"
                        )
                if stage.agent_type is not None:
                    stage_type = normalizer(stage.agent_type)
                    if stage_type in peer_types:
                        raise StructureConfigError(
                            f"Structure {sid!r} flow {flow.flow_id!r} stage {stage.stage_index} "
                            f"selects Agent type {stage.agent_type!r} owned by peer "
                            f"{peer_types[stage_type]!r}"
                        )

    # Outer conditional flows stay outside: they may not trigger members.
    if outer_conditional_scheduler is not None:
        for flow in outer_conditional_scheduler.flows:
            for stage in flow.stages:
                explicit = list(stage.agent_ids)
                if stage.generator_id is not None:
                    explicit.append(stage.generator_id)
                for target in explicit:
                    owner = plan.owner_of(target)
                    if owner != OUTSIDE_OWNER:
                        raise StructureConfigError(
                            f"run_config conditional flow {flow.flow_id!r} stage "
                            f"{stage.stage_index} targets {target!r} owned by {owner!r}; "
                            "outer flows may only target Outside elements"
                        )

    # Outer regular steps target Outside elements only.
    for step in outer_plan:
        if step.get("type") not in ("element_cycle", "abm_push"):
            continue
        for element_id in step.get("element_ids") or ():
            owner = plan.owner_of(element_id)
            if owner != OUTSIDE_OWNER:
                raise StructureConfigError(
                    f"Outer step {step.get('step_id')!r} targets {element_id!r} owned by "
                    f"{owner!r}; schedule it inside that structure's plan"
                )
    return plan


def owner_of_label(owner_by_identity: Mapping[tuple[str, Any], str], element_id: Any) -> str:
    return repr(owner_by_identity.get(element_identity_key(element_id), OUTSIDE_OWNER))


def _configured_routes(network_config: Any) -> Iterator[tuple[Any, Any, str]]:
    """Yield (source, target, label) for every configured element connection."""
    if not isinstance(network_config, Mapping):
        return
    batch = network_config.get("signaling_payload_batch")
    if not isinstance(batch, list):
        return
    for position, task in enumerate(batch, start=1):
        if not isinstance(task, Mapping):
            continue
        source = task.get("element_id")
        connections = task.get("element_connections")
        if source is None or not isinstance(connections, list):
            continue
        for connection in connections:
            if not isinstance(connection, Mapping) or connection.get("element_id") is None:
                continue
            yield source, connection["element_id"], f"signaling_payload_batch[{position}]"


# --------------------------------------------------------------------------
# Runtime objects


@dataclass(frozen=True)
class VisitIdentity:
    """One visit of one structure: DP, tick, outer section occurrence, structure."""

    decision_point: int
    tick: int
    section_step_id: str
    section_step_index: int
    section_occurrence: int
    structure_id: str

    @property
    def section_key(self) -> str:
        return (
            f"dp{self.decision_point}/t{self.tick}/{self.section_step_id}"
            f"@{self.section_step_index}#{self.section_occurrence}"
        )

    @property
    def key(self) -> str:
        return f"{self.section_key}/{self.structure_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_point": self.decision_point,
            "tick": self.tick,
            "section_step_id": self.section_step_id,
            "section_step_index": self.section_step_index,
            "section_occurrence": self.section_occurrence,
            "structure_id": self.structure_id,
            "visit_key": self.key,
        }


def initial_structure_state(active: bool) -> dict[str, Any]:
    return {
        "active": bool(active),
        "status": "idle",
        "decision_point": None,
        "tick": None,
        "section_step_id": None,
        "section_occurrence": None,
        "visit_key": None,
        "local_step_id": None,
        "operation_cursor": None,
        "pending_request_id": None,
        "error": None,
        "visits_completed": 0,
    }


class StructureSnapshotAccess:
    """Per-structure view of the shared ABM and network snapshot services.

    The structure gets no additional visibility: pushes go through the shared
    ABM with each element's existing access level, restricted to members.
    """

    def __init__(self, *, structure_id: str, member_ids: Sequence[Any],
                 abm_getter: Callable[[], Any], network_getter: Callable[[], Any]) -> None:
        self.structure_id = structure_id
        self._member_keys = {element_identity_key(element_id) for element_id in member_ids}
        self._member_ids = tuple(member_ids)
        self._abm_getter = abm_getter
        self._network_getter = network_getter

    @property
    def abm(self) -> Any:
        return self._abm_getter()

    @property
    def network(self) -> Any:
        return self._network_getter()

    def owns(self, element_id: Any) -> bool:
        return element_identity_key(element_id) in self._member_keys

    def access_level(self, element_id: Any) -> Any:
        abm = self.abm
        levels = getattr(abm, "access_level", {}) if abm is not None else {}
        return levels.get(element_id)

    def push_abm_snapshots(self, element_ids: Iterable[Any] | None, *, decision_point: int,
                           tick: int) -> dict[Any, Any]:
        abm = self.abm
        if abm is None:
            return {}
        if element_ids is None:
            levels = getattr(abm, "access_level", {}) or {}
            targets = [element_id for element_id in self._member_ids if element_id in levels]
        else:
            targets = list(element_ids)
            for element_id in targets:
                if not self.owns(element_id):
                    raise StructureConfigError(
                        f"Structure {self.structure_id!r} cannot push a snapshot to "
                        f"non-member {element_id!r}"
                    )
        return abm.push_ABM_snapshots_to_elements(
            element_ids=targets, decision_point=decision_point, tick=tick,
        )


class Structure:
    """Persistent local orchestrator around existing live element objects.

    ``elements`` holds references to the processor's own element objects (the
    global registry and the structure share the same instances), ``plan`` is
    the immutable authored local plan, and ``state`` is the mutable,
    serializable scheduling progress. Element memory stays with its element.
    """

    def __init__(
        self,
        definition: StructureDefinition,
        *,
        elements: Mapping[Any, Any],
        snapshot_access: StructureSnapshotAccess,
        conditional_scheduler: ConditionalExecutionScheduler,
    ) -> None:
        self.id = definition.structure_id
        self.name = definition.name
        self.definition = definition
        self.elements: dict[Any, Any] = dict(elements)
        self.plan = definition.plan()
        self.snapshot_access = snapshot_access
        self.conditional_scheduler = conditional_scheduler
        self.state: dict[str, Any] = initial_structure_state(definition.initial_active)

    def attention_required(self) -> bool:
        """Whether the processor has eligible work for this structure now (read-only)."""
        return self.state.get("status") in ATTENTION_STATUSES

    @property
    def active(self) -> bool:
        return bool(self.state.get("active"))

    def begin_visit(self, visit: VisitIdentity) -> None:
        current = self.state.get("visit_key")
        status = self.state.get("status")
        if current is not None and current != visit.key and status not in ("idle", "finished", "failed", "paused"):
            raise StructureSectionFailure(
                f"Structure {self.id!r} is still running visit {current!r}",
                {"structure_id": self.id, "requested_visit": visit.key},
            )
        self.state.update(
            status="ready",
            decision_point=visit.decision_point,
            tick=visit.tick,
            section_step_id=visit.section_step_id,
            section_occurrence=visit.section_occurrence,
            visit_key=visit.key,
            local_step_id=None,
            operation_cursor=None,
            pending_request_id=None,
            error=None,
        )

    def finish_visit(self) -> None:
        self.state.update(status="finished", local_step_id=None, operation_cursor=None,
                          pending_request_id=None)
        self.state["visits_completed"] = int(self.state.get("visits_completed") or 0) + 1

    def export_state(self) -> dict[str, Any]:
        return dict(self.state)

    def import_state(self, state: Mapping[str, Any]) -> None:
        restored = initial_structure_state(self.definition.initial_active)
        restored.update({key: state[key] for key in restored if key in state})
        self.state = restored


# --------------------------------------------------------------------------
# Delivery guard (consulted by Docking_procedure)


@dataclass(frozen=True)
class DeliveryPolicy:
    structure_id: str
    section_step_id: str
    prohibited: frozenset[tuple[str, Any]]
    owner_of: Callable[[Any], str]


_DELIVERY_POLICY: contextvars.ContextVar[DeliveryPolicy | None] = contextvars.ContextVar(
    "simulation_structure_delivery_policy", default=None
)


def delivery_violation(receiver_id: Any) -> dict[str, Any] | None:
    """Return a rejection record when the active visit may not deliver here."""
    policy = _DELIVERY_POLICY.get()
    if policy is None:
        return None
    try:
        key = element_identity_key(receiver_id)
        hash(key)
    except TypeError:
        return None
    if key in policy.prohibited:
        return {
            "reason": "peer_delivery_prohibited",
            "structure_id": policy.structure_id,
            "receiver_owner": policy.owner_of(receiver_id),
            "section_step_id": policy.section_step_id,
        }
    return None


# --------------------------------------------------------------------------
# Provider capacity


@dataclass
class SlotTicket:
    """Handle for one admitted attempt.

    A caller that handles an attempt's failure itself (the continuation
    ledger) marks it ``failed`` so the release is still counted as an error
    release. A ticket handed to a transport thread (``handed_off``) is
    released by that thread when the transport really returns, never by the
    caller that stopped waiting for it, so an abandoned attempt keeps its
    capacity until it ends.
    """

    failed: bool = False
    provider: str = ""
    released: bool = False
    handed_off: bool = False
    controller: "ProviderCapacityController | None" = None

    def release(self, *, failed: bool = False) -> None:
        if self.controller is not None:
            self.controller.release(self, failed=failed)


class ProviderCapacityController:
    """Run-wide admission limit for simultaneous provider requests.

    The requested limit bounds the run's total in-flight calls across
    structures, model roles and conditional branches. OpenRouter may use the
    whole requested limit, Ollama never exceeds 4, and other providers keep the
    default of 2. A slot is held for exactly one transport attempt and is
    released when that attempt ends, including on errors.
    """

    def __init__(self, requested: int = DEFAULT_MAX_IN_FLIGHT_LLM_CALLS, *,
                 provider_ceilings: Mapping[str, int] | None = None,
                 default_provider_ceiling: int = OTHER_PROVIDER_MAX_IN_FLIGHT) -> None:
        if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
            raise StructureConfigError("Requested LLM capacity must be a positive integer")
        self.requested = int(requested)
        self.provider_ceilings = {
            OPENROUTER_PROVIDER: math.inf,
            OLLAMA_PROVIDER: OLLAMA_MAX_IN_FLIGHT,
            **{normalize_provider_name(k): v for k, v in (provider_ceilings or {}).items()},
        }
        self.default_provider_ceiling = default_provider_ceiling
        self._cv = threading.Condition()
        self._in_flight = 0
        self._by_provider: dict[str, int] = {}
        self.peak_in_flight = 0
        self.peak_by_provider: dict[str, int] = {}
        self.admitted = 0
        self.waited = 0
        self.released = 0
        self.released_after_error = 0
        self.timeline: list[tuple[float, str, str, int]] = []
        self.record_timeline = False

    def effective_limit(self, provider: Any) -> int:
        name = normalize_provider_name(provider)
        ceiling = self.provider_ceilings.get(name, self.default_provider_ceiling)
        return int(min(self.requested, ceiling))

    def _admissible(self, provider: str) -> bool:
        return (
            self._in_flight < self.requested
            and self._by_provider.get(provider, 0) < self.effective_limit(provider)
        )

    def acquire(self, provider: Any, *, abort: Callable[[], bool] | None = None,
                check: Callable[[], None] | None = None,
                reserve: Callable[[Mapping[str, Any]], None] | None = None) -> SlotTicket:
        """Wait for and take one slot.

        ``abort`` (section cancellation) and ``check`` (raises, e.g. on a run
        pause) are evaluated under the controller lock immediately before
        admission, also when a slot is free at once or frees up while the
        caller waits, so a call cancelled or paused while queued is never
        admitted.
        """
        name = normalize_provider_name(provider)
        with self._cv:
            counted = False
            while True:
                if abort is not None and abort():
                    raise _SectionAbort()
                if check is not None:
                    check()
                if self._admissible(name):
                    break
                if not counted:
                    counted = True
                    self.waited += 1
                    if self.record_timeline:
                        self.timeline.append((time.monotonic(), "wait", name, self._in_flight))
                self._cv.wait(0.05)
            # Reserve durably under the same admission lock. A rejection or a
            # process death before commit must not count a queued request.
            in_flight = self._in_flight + 1
            provider_in_flight = self._by_provider.get(name, 0) + 1
            peak = max(self.peak_in_flight, in_flight)
            provider_peak = max(self.peak_by_provider.get(name, 0), provider_in_flight)
            if reserve is not None:
                evidence = self.export_counters()
                evidence["admitted"] += 1
                evidence["peak_in_flight"] = peak
                evidence["peak_by_provider"][name] = provider_peak
                reserve(evidence)
            self._in_flight = in_flight
            self._by_provider[name] = provider_in_flight
            self.admitted += 1
            self.peak_in_flight = peak
            self.peak_by_provider[name] = provider_peak
            if self.record_timeline:
                self.timeline.append((time.monotonic(), "admit", name, self._in_flight))
        return SlotTicket(provider=name, controller=self)

    def release(self, ticket: SlotTicket, *, failed: bool = False) -> None:
        """Return a slot (idempotent)."""
        with self._cv:
            if ticket.released:
                return
            ticket.released = True
            ticket.failed = ticket.failed or failed
            self._in_flight -= 1
            self._by_provider[ticket.provider] -= 1
            self.released += 1
            if ticket.failed:
                self.released_after_error += 1
            if self.record_timeline:
                self.timeline.append((time.monotonic(), "release", ticket.provider, self._in_flight))
            self._cv.notify_all()

    @contextmanager
    def slot(self, provider: Any, *, abort: Callable[[], bool] | None = None,
             check: Callable[[], None] | None = None,
             reserve: Callable[[Mapping[str, Any]], None] | None = None) -> Iterator[SlotTicket]:
        ticket = self.acquire(provider, abort=abort, check=check, reserve=reserve)
        try:
            yield ticket
        except BaseException:
            ticket.failed = True
            raise
        finally:
            if not ticket.handed_off:
                self.release(ticket)

    @property
    def in_flight(self) -> int:
        with self._cv:
            return self._in_flight

    _COUNTERS = ("peak_in_flight", "admitted", "waited", "released", "released_after_error")

    def export_counters(self) -> dict[str, Any]:
        """Cumulative run counters for a continuation snapshot (taken between
        sections, so nothing is in flight)."""
        with self._cv:
            return {**{name: int(getattr(self, name)) for name in self._COUNTERS},
                    "peak_by_provider": dict(self.peak_by_provider)}

    def import_counters(self, counters: Mapping[str, Any]) -> None:
        """Restore cumulative counters so Continue reports the whole run."""
        with self._cv:
            for name in self._COUNTERS:
                setattr(self, name, int(counters.get(name, 0)))
            self.peak_by_provider = {str(k): int(v) for k, v in
                                     (counters.get("peak_by_provider") or {}).items()}

    def diagnostics(self) -> dict[str, Any]:
        with self._cv:
            providers = sorted(set(self.peak_by_provider) | {OPENROUTER_PROVIDER, OLLAMA_PROVIDER})
            return {
                "requested_max_in_flight_llm_calls": self.requested,
                "effective_provider_limits": {name: self.effective_limit(name) for name in providers},
                "default_provider_limit": int(min(self.requested, self.default_provider_ceiling)),
                "peak_in_flight": self.peak_in_flight,
                "peak_in_flight_by_provider": dict(self.peak_by_provider),
                "admitted_calls": self.admitted,
                "calls_that_waited_for_capacity": self.waited,
                "released_after_error": self.released_after_error,
            }


def gated_provider_call(function: Callable[[], Any], provider: Any,
                        capacity: ProviderCapacityController | None, *, label: str) -> Any:
    """Run one legacy (non-continuation) provider request under the run-wide
    capacity limit. Inside a structure lane the engine turn is given back for
    the whole wait, including the wait for a capacity slot."""

    context = current_execution_context()

    def call() -> Any:
        if capacity is None:
            return function()
        with capacity.slot(provider, abort=context.aborting if context is not None else None):
            return function()

    if context is None:
        return call()

    def wait_for_call() -> Any:
        future = context.start_transport(call)
        context.wait_for_transport(future)
        return future.result()

    return context.provider_wait(wait_for_call, label=label)


def wrap_role_for_structures(role: str, base_callable: Any,
                             capacity_getter: Callable[[], ProviderCapacityController | None]) -> Any:
    """Gate a legacy (non-continuation) role callable at its provider wait."""

    provider = getattr(base_callable, "provider_name", None) or getattr(
        getattr(base_callable, "continuation_transport", None), "provider_name", None)

    def gated(*args: Any, **kwargs: Any) -> Any:
        return gated_provider_call(lambda: base_callable(*args, **kwargs), provider,
                                   capacity_getter(), label=f"{role}")

    for attribute in ("provider_client", "provider_name", "model_name", "continuation_transport",
                      "__name__", "__doc__"):
        if hasattr(base_callable, attribute):
            try:
                setattr(gated, attribute, getattr(base_callable, attribute))
            except (AttributeError, TypeError):
                pass
    setattr(gated, "structure_gate_wrapped", True)
    setattr(gated, "base_callable", base_callable)
    return gated


# --------------------------------------------------------------------------
# Section scheduling


_CURRENT_CONTEXT: contextvars.ContextVar["ExecutionContext | None"] = contextvars.ContextVar(
    "simulation_structure_execution_context", default=None
)


def current_execution_context() -> "ExecutionContext | None":
    return _CURRENT_CONTEXT.get()


class ExecutionContext:
    """One structure's live execution lane for one section visit."""

    def __init__(self, scheduler: "SectionScheduler", structure: Structure, visit: VisitIdentity,
                 order: int) -> None:
        self.scheduler = scheduler
        self.structure = structure
        self.visit = visit
        self.order = order
        self.status = "ready"          # ready | running | waiting_llm | response_ready |
        self.resume_kind = "start"     # waiting_dependency | finished | failed | aborted
        self.waiting_on: tuple[str, Any] | None = None
        self.granted = False
        self.result: Any = None
        self.exception: BaseException | None = None
        self.thread: threading.Thread | None = None
        self.engine_turns = 0
        self.provider_waits = 0
        self.element_holds: dict[tuple[str, Any], int] = {}
        # Effects on shared run-level records (Reflection capture) that must
        # be applied in execution-occurrence order, not completion order:
        # buffered here and applied at the section join in section order.
        self.deferred_effects: deque[Callable[[], None]] = deque()
        self.deferred_tokens: dict[str, Any] = {}

    @property
    def structure_id(self) -> str:
        return self.structure.id

    def aborting(self) -> bool:
        return self.scheduler.aborting

    def start_transport(self, function: Callable[[], Any]) -> Future:
        """Run physical I/O independently so cancellation can unwind the engine stack."""
        scheduler = self.scheduler
        future = Future()

        def dispatch() -> None:
            try:
                future.set_result(function())
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                with scheduler._cv:
                    scheduler._transports.discard(future)
                    scheduler._cv.notify_all()

        with scheduler._cv:
            thread = threading.Thread(target=contextvars.copy_context().run, args=(dispatch,),
                                      name="simulation-provider-dispatch", daemon=True)
            thread.start()
            scheduler._transports.add(future)
        return future

    def wait_for_transport(self, future: Future, timeout: float | None = None) -> bool:
        with self.scheduler._cv:
            # A cooperative pause drains admitted replies into the ledger. Only
            # an external interrupt detaches the owner from physical I/O.
            self.scheduler._cv.wait_for(lambda: self.scheduler._interrupted or future.done(), timeout)
            if self.scheduler._interrupted:
                raise _SectionAbort()
            return future.done()

    def provider_wait(self, function: Callable[[], Any], *, label: str = "llm",
                      request_id: str | None = None) -> Any:
        """Release the engine turn, run ``function`` (the provider wait) and take
        the turn back before returning its value (or raising its error)."""
        return self.scheduler._provider_wait(self, function, label=label, request_id=request_id)

    def acquire_element(self, element_id: Any) -> None:
        self.scheduler._acquire_element(self, element_id)

    def release_element(self, element_id: Any) -> None:
        self.scheduler._release_element(self, element_id)


class SectionScheduler:
    """Grants one engine turn at a time to the live contexts of one section visit.

    Each participant runs its existing local flow in its own thread. A context
    runs only while it holds the turn; it hands the turn back at a provider wait
    and when it finishes. Among ready contexts the stable section order breaks
    ties. With a recorded turn order (Continue), grants follow that order until
    it is exhausted, then live scheduling resumes.
    """

    #: Bound on unwinding the lanes after the scheduler itself is interrupted.
    interrupt_grace_seconds: float = 30.0

    def __init__(
        self,
        *,
        section_key: str,
        participants: Sequence[tuple[Structure, VisitIdentity]],
        run_participant: Callable[[ExecutionContext], Any],
        delivery_policy_for: Callable[[Structure], DeliveryPolicy | None] | None = None,
        replay_turns: Sequence[str] = (),
        record_turn: Callable[[int, str], None] | None = None,
        on_trace: Callable[..., None] | None = None,
        on_replay_change: Callable[[bool], None] | None = None,
    ) -> None:
        self.section_key = section_key
        self.contexts = [
            ExecutionContext(self, structure, visit, order)
            for order, (structure, visit) in enumerate(participants)
        ]
        self._by_id = {ctx.structure_id: ctx for ctx in self.contexts}
        self._run_participant = run_participant
        self._delivery_policy_for = delivery_policy_for
        self._replay = list(replay_turns)
        self._replay_position = 0
        self._record_turn = record_turn
        self._on_trace = on_trace
        self._on_replay_change = on_replay_change
        self._cv = threading.Condition()
        self._holder: ExecutionContext | None = None
        self._busy_elements: dict[tuple[str, Any], ExecutionContext] = {}
        self.aborting = False
        self._interrupted = False
        self._retired = False
        self._transports: set[Future] = set()
        self._failure: BaseException | None = None
        self.turn_sequence: list[str] = []
        self.completion_order: list[str] = []
        self.max_running_engine_operations = 0
        self._running = 0

    # ------------------------------------------------------------ public

    @property
    def replaying(self) -> bool:
        return self._replay_position < len(self._replay)

    def run(self) -> dict[str, Any]:
        if self._on_replay_change is not None:
            self._on_replay_change(self.replaying)
        for ctx in self.contexts:
            thread_context = contextvars.copy_context()
            ctx.thread = threading.Thread(
                target=thread_context.run,
                args=(self._thread_main, ctx),
                name=f"structure-{ctx.structure_id}",
                daemon=True,
            )
        for ctx in self.contexts:
            ctx.thread.start()
        interrupted = False
        try:
            self._schedule()
        except BaseException as exc:
            # The scheduler itself was interrupted (SIGTERM/SIGINT reach the
            # main thread as KeyboardInterrupt). Lanes returning from a
            # provider wait need a turn from this scheduler to leave, so keep
            # granting abort turns until every lane has unwound (bounded).
            interrupted = True
            self._unwind(exc)
            raise
        finally:
            if not interrupted:
                for ctx in self.contexts:
                    ctx.thread.join()
            if self._on_replay_change is not None:
                self._on_replay_change(False)
        if self._failure is not None:
            raise self._failure
        return {ctx.structure_id: ctx.result for ctx in self.contexts}

    # --------------------------------------------------------- scheduling

    def _ready(self, ctx: ExecutionContext) -> bool:
        if ctx.status in ("ready", "response_ready"):
            return True
        if ctx.status == "waiting_dependency":
            return self.aborting or ctx.waiting_on not in self._busy_elements
        return False

    def _unfinished(self) -> list[ExecutionContext]:
        return [ctx for ctx in self.contexts if ctx.status not in ("finished", "failed", "aborted")]

    def _choose(self) -> ExecutionContext | None:
        if self.aborting:
            for ctx in self.contexts:
                if self._ready(ctx):
                    return ctx
            return None
        if self.replaying:
            target = self._by_id.get(self._replay[self._replay_position])
            if target is None or target.status in ("finished", "failed", "aborted"):
                self._fail(StructureSectionFailure(
                    "Recorded engine-turn order diverged from the replayed section",
                    {"section_key": self.section_key, "position": self._replay_position,
                     "recorded": self._replay[self._replay_position]},
                ))
                return None
            return target if self._ready(target) else None
        for ctx in self.contexts:
            if self._ready(ctx):
                return ctx
        return None

    def _fail(self, exc: BaseException) -> None:
        if self._failure is None:
            self._failure = exc
        self.aborting = True
        self._cv.notify_all()

    def _schedule(self) -> None:
        while True:
            with self._cv:
                while True:
                    if not self._unfinished():
                        return
                    candidate = self._choose()
                    if candidate is not None:
                        break
                    if not self.aborting and self._deadlocked():
                        self._fail(StructureSectionFailure(
                            "Structure section cannot progress: every unfinished participant "
                            "waits for an element held by another waiting participant",
                            {"section_key": self.section_key,
                             "waiting": {c.structure_id: repr(c.waiting_on) for c in self._unfinished()}},
                        ))
                        continue
                    self._cv.wait(0.05)
                logged = not self.aborting
                replayed = logged and self.replaying
                sequence = len(self.turn_sequence)
            if logged and not replayed and self._record_turn is not None:
                try:
                    self._record_turn(sequence, candidate.structure_id)
                except BaseException as exc:  # durable log failure stops the section
                    with self._cv:
                        self._fail(exc)
                    continue
            with self._cv:
                if logged:
                    self.turn_sequence.append(candidate.structure_id)
                    if replayed:
                        self._replay_position += 1
                        if not self.replaying and self._on_replay_change is not None:
                            self._on_replay_change(False)
                candidate.granted = True
                candidate.status = "running"
                self._holder = candidate
                self._cv.notify_all()
                while self._holder is candidate:
                    self._cv.wait()

    def _unwind(self, exc: BaseException) -> None:
        """Abort every lane after the scheduler was interrupted.

        Each ready lane (a lane back from its provider wait, or one waiting on
        an element) is granted one turn, in which ``_await_turn`` raises the
        section abort; lanes still queued for capacity leave through the
        admission abort check. Physical I/O may drain until the same deadline.
        Bounded by ``interrupt_grace_seconds``; a
        repeated interrupt while unwinding does not cut it short.
        """
        deadline = time.monotonic() + self.interrupt_grace_seconds
        while True:
            try:
                with self._cv:
                    self._interrupted = True
                    self._fail(exc)
                    while (self._unfinished() or self._transports) and time.monotonic() < deadline:
                        holder = self._holder or next(
                            (ctx for ctx in self.contexts if ctx.granted), None)
                        if holder is None:
                            candidate = self._choose()
                            if candidate is not None:
                                candidate.granted = True
                                candidate.status = "running"
                                self._holder = candidate
                                self._cv.notify_all()
                        self._cv.wait(max(0, deadline - time.monotonic()))
                    self._retired = True
                    self._cv.notify_all()
                return
            except BaseException:  # noqa: BLE001 - repeated signal; keep unwinding
                continue

    def _deadlocked(self) -> bool:
        unfinished = self._unfinished()
        return bool(unfinished) and all(
            ctx.status == "waiting_dependency" and ctx.waiting_on in self._busy_elements
            for ctx in unfinished
        )

    # ------------------------------------------------------- context side

    def _thread_main(self, ctx: ExecutionContext) -> None:
        _CURRENT_CONTEXT.set(ctx)
        if self._delivery_policy_for is not None:
            _DELIVERY_POLICY.set(self._delivery_policy_for(ctx.structure))
        try:
            self._await_turn(ctx)
            ctx.result = self._run_participant(ctx)
            final_status = "finished"
        except _SectionAbort:
            final_status = "aborted"
        except BaseException as exc:  # noqa: BLE001 - every outcome must reach the join
            ctx.exception = exc
            final_status = "failed"
        with self._cv:
            if final_status == "failed":
                self._fail(ctx.exception)
            elif final_status == "finished":
                self.completion_order.append(ctx.structure_id)
            ctx.status = final_status
            if self._holder is ctx:
                self._running = max(0, self._running - 1)
                self._holder = None
            ctx.granted = False
            self._cv.notify_all()

    def _await_turn(self, ctx: ExecutionContext) -> None:
        with self._cv:
            while not ctx.granted:
                if self._retired:
                    raise _SectionAbort()
                self._cv.wait()
            self._running += 1
            self.max_running_engine_operations = max(self.max_running_engine_operations, self._running)
            ctx.engine_turns += 1
            if self.aborting:
                raise _SectionAbort()

    def _release_turn(self, ctx: ExecutionContext, status: str) -> None:
        with self._cv:
            if self._holder is not ctx:
                raise StructureSectionFailure(
                    "A structure context released an engine turn it does not hold",
                    {"structure_id": ctx.structure_id},
                )
            ctx.granted = False
            ctx.status = status
            self._running -= 1
            self._holder = None
            self._cv.notify_all()

    def _provider_wait(self, ctx: ExecutionContext, function: Callable[[], Any], *, label: str,
                       request_id: str | None) -> Any:
        ctx.provider_waits += 1
        ctx.structure.state.update(status="waiting_llm", pending_request_id=request_id,
                                   operation_cursor=label)
        self._release_turn(ctx, "waiting_llm")
        try:
            outcome: tuple[bool, Any] = (True, function())
        except BaseException as exc:  # noqa: BLE001 - re-raised inside the turn
            outcome = (False, exc)
        with self._cv:
            if self._retired:
                raise _SectionAbort()
            ctx.status = "response_ready"
            self._cv.notify_all()
        self._await_turn(ctx)
        ctx.structure.state.update(status="running", pending_request_id=None)
        if outcome[0]:
            return outcome[1]
        raise outcome[1]

    def _acquire_element(self, ctx: ExecutionContext, element_id: Any) -> None:
        key = element_identity_key(element_id)
        with self._cv:
            holder = self._busy_elements.get(key)
            if holder is None or holder is ctx:
                self._busy_elements[key] = ctx
                ctx.element_holds[key] = ctx.element_holds.get(key, 0) + 1
                return
        # Another branch is inside this live element while its call waits.
        ctx.waiting_on = key
        ctx.structure.state.update(status="waiting_dependency", operation_cursor=f"element:{element_id!r}")
        self._release_turn(ctx, "waiting_dependency")
        self._await_turn(ctx)
        with self._cv:
            ctx.waiting_on = None
            if key in self._busy_elements and self._busy_elements[key] is not ctx:
                raise StructureSectionFailure(
                    "Element dependency was granted while still held",
                    {"element_id": repr(element_id)},
                )
            self._busy_elements[key] = ctx
            ctx.element_holds[key] = ctx.element_holds.get(key, 0) + 1
        ctx.structure.state.update(status="running")

    def _release_element(self, ctx: ExecutionContext, element_id: Any) -> None:
        key = element_identity_key(element_id)
        with self._cv:
            count = ctx.element_holds.get(key, 0) - 1
            if count > 0:
                ctx.element_holds[key] = count
                return
            ctx.element_holds.pop(key, None)
            if self._busy_elements.get(key) is ctx:
                del self._busy_elements[key]
            self._cv.notify_all()


_CURRENT_ELEMENT: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "simulation_structure_current_element", default=None
)


def current_element_id() -> Any:
    """Element whose action is executing in this context (innermost)."""
    return _CURRENT_ELEMENT.get()


@contextmanager
def element_execution_guard(element_id: Any, *, executing: bool = True) -> Iterator[None]:
    """Hold a live element for one invocation inside a section context.

    Outside sections this only records the executing element. Inside a
    section, a second lane that needs an element held by another lane waits
    (``waiting_dependency``) and gives the engine turn back meanwhile.
    """
    token = _CURRENT_ELEMENT.set(element_id) if executing else None
    ctx = current_execution_context()
    try:
        if ctx is None:
            yield
            return
        ctx.acquire_element(element_id)
        try:
            yield
        finally:
            ctx.release_element(element_id)
    finally:
        if token is not None:
            _CURRENT_ELEMENT.reset(token)


__all__ = [
    "ATTENTION_STATUSES",
    "DEFAULT_MAX_IN_FLIGHT_LLM_CALLS",
    "DeliveryPolicy",
    "ExecutionContext",
    "OLLAMA_MAX_IN_FLIGHT",
    "OUTSIDE_OWNER",
    "ProviderCapacityController",
    "STRUCTURE_LOCAL_STEP_TYPES",
    "STRUCTURE_SECTION_STEP_TYPE",
    "SectionDefinition",
    "SectionScheduler",
    "Structure",
    "StructureConfigError",
    "StructureDefinition",
    "StructurePlan",
    "StructureSectionFailure",
    "StructureSnapshotAccess",
    "VisitIdentity",
    "build_structure_plan",
    "current_element_id",
    "current_execution_context",
    "delivery_violation",
    "element_execution_guard",
    "element_identity_key",
    "normalize_provider_name",
    "normalize_section_step",
    "parse_max_in_flight_llm_calls",
    "wrap_role_for_structures",
]
