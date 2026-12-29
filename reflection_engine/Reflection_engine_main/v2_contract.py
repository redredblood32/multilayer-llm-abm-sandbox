"""Strict answer-level input contract and deterministic source normalization.

This module owns the deterministic half of ``reflection_signals.v2``:

* answer and comparison identities;
* task/decision-scoped evidence catalogues;
* canonical source identities and typed provenance;
* exact answer-local ``y`` rendering and segment offsets;
* explicit direct carryover edges.

It deliberately performs no semantic source labeling.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from reflection_engine.Reflection_engine_main.table_registry import (
    INPUT_SCHEMA_VERSION,
    TABLE_SCHEMA_VERSION,
)


VALID_STAGES = frozenset({"framing", "narrowing", "decision"})
_CONTRACT_DIR = (
    Path(__file__).resolve().parents[1] / "contracts" / "reflection_signals_v2"
)
_REVISION_FILES = (
    "reflection_signals.v2.schema.json",
    "simulation_reflection_signals.v2.schema.json",
    "simulation_reflection_decision.v2.schema.json",
    "simulation_reflection_capture.v2.schema.json",
    "evidence_families.v2.json",
)
MEMORY_SELF_TYPES = frozenset(
    {
        "self_decision",
        "prior_self_decision",
        "agent_self_decision",
        "decision",
    }
)
MEMORY_SUMMARY_TYPES = frozenset(
    {"summary", "historical_summary", "memory_summary", "consolidated_summary"}
)


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


@lru_cache(maxsize=1)
def _reflection_v2_contract_data() -> dict[str, Any]:
    parsed = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in _CONTRACT_DIR.glob("*.json")
    }
    required = {"contract_manifest.v2.json", *_REVISION_FILES}
    if required - set(parsed):
        raise RuntimeError("Reflection v2 canonical contract directory is incomplete")
    manifest = parsed["contract_manifest.v2.json"]
    expected_files = {
        name: "sha256:" + hashlib.sha256(
            _canonical_json_bytes(parsed[name])
        ).hexdigest()
        for name in _REVISION_FILES
    }
    if manifest.get("files") != expected_files:
        raise RuntimeError("Reflection v2 canonical contract manifest is stale")
    revision_basis = (
        INPUT_SCHEMA_VERSION.encode("utf-8")
        + b"\0"
        + b"\0".join(
            _canonical_json_bytes(parsed[name]) for name in _REVISION_FILES
        )
    )
    revision = "sha256:" + hashlib.sha256(revision_basis).hexdigest()
    if manifest.get("contract_revision") != revision:
        raise RuntimeError("Reflection v2 canonical contract revision is stale")
    accepted = manifest.get("accepted_simulation_producer_revisions")
    if not isinstance(accepted, list) or len(accepted) != len(set(accepted)):
        raise RuntimeError("Accepted Simulation producer revisions are malformed")
    return parsed


def load_reflection_v2_contract_manifest() -> dict[str, Any]:
    return json.loads(
        json.dumps(
            _reflection_v2_contract_data()["contract_manifest.v2.json"],
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def load_evidence_family_registry() -> dict[str, Any]:
    return json.loads(
        json.dumps(
            _reflection_v2_contract_data()["evidence_families.v2.json"],
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def _complete_alias_pattern() -> re.Pattern[str]:
    families = load_evidence_family_registry().get("families", [])
    patterns = [
        f"(?:{str(item['alias_pattern'])[1:-1]})"
        for item in families
        if isinstance(item, Mapping)
    ]
    if len(patterns) != 5:
        raise RuntimeError("Reflection v2 evidence registry must define five families")
    return re.compile("^(?:" + "|".join(patterns) + ")$")


ALIAS_PATTERN = _complete_alias_pattern()


class UnsupportedReflectionSchemaError(ValueError):
    """Raised when a non-v2 upload is offered to the executable v2 pipeline."""


@dataclass
class ResolvedEvidence:
    evidence_ref_id: str
    source_ref_id: str
    alias: str
    raw_family: str
    normalized_family: str
    source_type: str
    canonical_text: str
    authority: str
    source_agent_id: Any
    source_decision_point: int | None
    source_tick: int | None
    temporal_relation: str
    relation_to_current_answer: str
    resolution_status: str
    catalogue_scope: str
    raw: dict[str, Any] = field(default_factory=dict)
    typed: dict[str, Any] = field(default_factory=dict)

    def table_row(self, unit: "AnswerUnit") -> dict[str, Any]:
        return {
            "evidence_ref_id": self.evidence_ref_id,
            "source_ref_id": self.source_ref_id,
            "answer_unit_id": unit.answer_unit_id,
            "decision_context_id": unit.decision_context_id,
            "task_id": unit.task_id,
            "catalogue_scope": self.catalogue_scope,
            "raw_alias": self.alias,
            "raw_family": self.raw_family,
            "normalized_family": self.normalized_family,
            "source_type": self.source_type,
            "canonical_reflection_text": self.canonical_text,
            "source_authority": self.authority,
            "source_agent_id": self.source_agent_id,
            "source_decision_point": self.source_decision_point,
            "source_tick": self.source_tick,
            "relation_to_current_answer": self.relation_to_current_answer,
            "temporal_relation": self.temporal_relation,
            "resolution_status": self.resolution_status,
            **self.typed,
            "table_schema_version": TABLE_SCHEMA_VERSION,
        }


@dataclass
class ChainStep:
    chain_step_id: str
    answer_unit_id: str
    decision_context_id: str
    task_id: str
    answer_slot_id: str
    chain_position: int
    alias: str
    stage: str
    contribution: str
    evidence: ResolvedEvidence
    rendered_segment_text: str
    canonical_y_start: int
    canonical_y_end: int

    def table_row(self) -> dict[str, Any]:
        return {
            "chain_step_id": self.chain_step_id,
            "answer_unit_id": self.answer_unit_id,
            "decision_context_id": self.decision_context_id,
            "task_id": self.task_id,
            "answer_slot_id": self.answer_slot_id,
            "chain_position": self.chain_position,
            "evidence_ref_id": self.evidence.evidence_ref_id,
            "source_ref_id": self.evidence.source_ref_id,
            "raw_alias": self.alias,
            "normalized_family": self.evidence.normalized_family,
            "source_type": self.evidence.source_type,
            "reasoning_stage": self.stage,
            "reasoning_contribution": self.contribution,
            "rendered_segment_text": self.rendered_segment_text,
            "canonical_y_start": self.canonical_y_start,
            "canonical_y_end": self.canonical_y_end,
            "resolution_status": self.evidence.resolution_status,
            "table_schema_version": TABLE_SCHEMA_VERSION,
        }


@dataclass
class AnswerUnit:
    run_id: str
    decision_context_id: str
    answer_unit_id: str
    response_id: str
    comparison_group_id: str | None
    agent_id: Any
    agent_type: str
    decision_point: int
    tick: int
    task_id: str
    task_ordinal: int
    answer_slot_id: str
    kind: str
    title: str
    instruction: str
    task_status: str
    answer_key: Any = None
    answer_label: str = ""
    answer_raw: str = ""
    responder_story: str = ""
    evidence_chain: list[str] = field(default_factory=list)
    reasoning_steps: list[dict[str, str]] = field(default_factory=list)
    status: str = "rejected"
    exclusion_reason: str = ""
    errors: list[str] = field(default_factory=list)
    canonical_y: str = ""
    evidence_catalog: dict[str, list[ResolvedEvidence]] = field(default_factory=dict)
    chain_steps: list[ChainStep] = field(default_factory=list)
    answer_ledger_rows: list[dict[str, Any]] = field(default_factory=list)
    direct_carryover_rows: list[dict[str, Any]] = field(default_factory=list)
    unique_atom_count: int = 0
    vector_status: str = "ineligible"
    source_task: dict[str, Any] = field(default_factory=dict)
    cohort_id: str | None = None
    source_comparison_group_id: str = ""

    @property
    def vector_eligible(self) -> bool:
        return self.status == "ready" and self.unique_atom_count > 0

    def reject(self, reason: str) -> None:
        clean = str(reason or "").strip()
        if clean and clean not in self.errors:
            self.errors.append(clean)
        self.status = "rejected"
        self.exclusion_reason = "; ".join(self.errors)
        self.vector_status = "rejected"

    def response_row(self) -> dict[str, Any]:
        return {
            "response_id": self.response_id,
            "answer_unit_id": self.answer_unit_id,
            "decision_context_id": self.decision_context_id,
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "decision_point": self.decision_point,
            "tick": self.tick,
            "task_id": self.task_id,
            "task_ordinal": self.task_ordinal,
            "answer_slot_id": self.answer_slot_id,
            "comparison_group_id": self.comparison_group_id,
            "cohort_id": self.cohort_id,
            "source_comparison_group_id": self.source_comparison_group_id,
            "task_kind": self.kind,
            "title": self.title,
            "instruction": self.instruction,
            "surface_message": self.canonical_y,
            "answer_key": self.answer_key,
            "answer_label": self.answer_label,
            "answer_raw": self.answer_raw,
            "answer_status": self.status,
            "chain_step_count": len(self.chain_steps),
            "unique_atom_count": self.unique_atom_count,
            "vector_eligibility": self.vector_eligible,
            "vector_status": self.vector_status,
            "exclusion_reason": self.exclusion_reason,
            "pipeline_schema_version": INPUT_SCHEMA_VERSION,
            "table_schema_version": TABLE_SCHEMA_VERSION,
        }


@dataclass
class DecisionContext:
    decision_context_id: str
    agent_id: Any
    agent_type: str
    decision_point: int
    tick: int
    units: list[AnswerUnit] = field(default_factory=list)

    def table_row(self) -> dict[str, Any]:
        statuses = [unit.status for unit in self.units]
        rejected = statuses.count("rejected")
        outcome_only = statuses.count("outcome_only")
        completed = sum(
            unit.task_status == "completed" for unit in self.units
        )
        if rejected == len(statuses) and statuses:
            context_status = "rejected"
        elif rejected:
            context_status = "partial"
        else:
            context_status = "complete"
        return {
            "decision_context_id": self.decision_context_id,
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "decision_point": self.decision_point,
            "tick": self.tick,
            "total_task_answer_count": len(self.units),
            "completed_answer_count": completed,
            "outcome_only_count": outcome_only,
            "rejected_answer_count": rejected,
            "distinct_answer_slot_count": len(
                {unit.answer_slot_id for unit in self.units if unit.answer_slot_id}
            ),
            "context_status": context_status,
            "table_schema_version": TABLE_SCHEMA_VERSION,
        }


@dataclass
class V2RunContext:
    run_id: str
    payload: dict[str, Any]
    decisions: list[DecisionContext]
    answer_units: list[AnswerUnit]
    cohort_plan_applied: bool = False

    @property
    def units_by_id(self) -> dict[str, AnswerUnit]:
        return {unit.answer_unit_id: unit for unit in self.answer_units}


def answer_unit_id(decision_context_id: str, task_id: str) -> str:
    return f"{decision_context_id}::{task_id}"


def comparison_group_id(
    run_id: str,
    decision_point: int,
    tick: int,
    answer_slot_id: str,
) -> str:
    return f"{run_id}::DP{decision_point}::TICK{tick}::{answer_slot_id}"


def chain_step_id(unit_id: str, chain_position: int) -> str:
    return f"{unit_id}::C{chain_position}"


def normalize_v2_payload(payload: dict[str, Any]) -> V2RunContext:
    """Validate a v2 upload and deterministically construct all answer units.

    Structural errors that prevent stable identities reject the upload.
    Answer-specific contract failures reject only the affected answer unit.
    """

    if not isinstance(payload, dict):
        raise ValueError("Uploaded JSON must be an object.")
    schema_version = payload.get("schema_version")
    if schema_version != INPUT_SCHEMA_VERSION:
        raise UnsupportedReflectionSchemaError(
            "Unsupported reflection input schema "
            f"{schema_version!r}; executable reflection requires "
            f"{INPUT_SCHEMA_VERSION!r}. Legacy reflection_stories.v1 input is "
            "read-only and cannot enter the v2 pipeline."
        )
    producer = payload.get("producer")
    if isinstance(producer, Mapping) and producer.get("system") == "simulation_engine":
        revision = str(payload.get("contract_revision") or "").strip()
        accepted = load_reflection_v2_contract_manifest().get(
            "accepted_simulation_producer_revisions",
            [],
        )
        if not revision:
            raise ValueError(
                "Simulation-produced reflection_signals.v2 requires contract_revision."
            )
        if revision not in accepted:
            raise ValueError(
                "Unsupported Simulation reflection contract revision "
                f"{revision!r}; this Reflection runtime does not accept it."
            )

    run_id = _required_text(payload.get("run_id"), "run_id")
    agents = payload.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError("agents must be a non-empty list.")

    decisions: list[DecisionContext] = []
    all_units: list[AnswerUnit] = []
    seen_decision_contexts: set[str] = set()
    seen_answer_units: set[str] = set()

    for raw_agent in agents:
        if not isinstance(raw_agent, dict):
            raise ValueError("Each agent must be an object.")
        agent_id = _required_identity(raw_agent.get("agent_id"), "agent.agent_id")
        agent_type = str(raw_agent.get("agent_type") or "").strip()
        raw_decisions = raw_agent.get("decisions")
        if not isinstance(raw_decisions, list):
            raise ValueError(f"agent {agent_id!r} decisions must be a list.")

        for raw_decision in raw_decisions:
            if not isinstance(raw_decision, dict):
                raise ValueError(f"agent {agent_id!r} decision must be an object.")
            context_id = _required_text(
                raw_decision.get("decision_context_id"),
                f"agent {agent_id!r} decision_context_id",
            )
            if context_id in seen_decision_contexts:
                raise ValueError(f"Duplicate decision_context_id: {context_id!r}.")
            seen_decision_contexts.add(context_id)
            decision_point = _required_int(
                raw_decision.get("decision_point"),
                f"{context_id}.decision_point",
            )
            tick = _required_int(raw_decision.get("tick"), f"{context_id}.tick")
            raw_tasks = raw_decision.get("tasks")
            if not isinstance(raw_tasks, list):
                raise ValueError(f"{context_id}.tasks must be a list.")

            context = DecisionContext(
                decision_context_id=context_id,
                agent_id=agent_id,
                agent_type=agent_type,
                decision_point=decision_point,
                tick=tick,
            )
            for task_index, raw_task in enumerate(raw_tasks, start=1):
                if not isinstance(raw_task, dict):
                    raise ValueError(
                        f"{context_id}.tasks[{task_index - 1}] must be an object."
                    )
                task_id = _required_text(
                    raw_task.get("task_id"),
                    f"{context_id}.tasks[{task_index - 1}].task_id",
                )
                slot_id = _required_text(
                    raw_task.get("answer_slot_id"),
                    f"{context_id}.{task_id}.answer_slot_id",
                )
                ordinal = _required_int(
                    raw_task.get("task_ordinal"),
                    f"{context_id}.{task_id}.task_ordinal",
                )
                if ordinal < 1:
                    raise ValueError(
                        f"{context_id}.{task_id}.task_ordinal must be positive."
                    )
                unit_id = answer_unit_id(context_id, task_id)
                source_group_id = comparison_group_id(
                    run_id, decision_point, tick, slot_id
                )
                unit = AnswerUnit(
                    run_id=run_id,
                    decision_context_id=context_id,
                    answer_unit_id=unit_id,
                    response_id=f"response::{unit_id}",
                    comparison_group_id=source_group_id,
                    agent_id=agent_id,
                    agent_type=agent_type,
                    decision_point=decision_point,
                    tick=tick,
                    task_id=task_id,
                    task_ordinal=ordinal,
                    answer_slot_id=slot_id,
                    kind=str(raw_task.get("kind") or "").strip(),
                    title=str(raw_task.get("title") or "").strip(),
                    instruction=str(raw_task.get("instruction") or "").strip(),
                    task_status=str(raw_task.get("status") or "").strip().lower(),
                    source_task=dict(raw_task),
                    source_comparison_group_id=source_group_id,
                )
                if unit_id in seen_answer_units:
                    raise ValueError(
                        f"Duplicate answer_unit_id {unit_id!r}; task_id values "
                        "must be unique inside a decision context."
                    )
                seen_answer_units.add(unit_id)
                _validate_answer_contract(unit)
                _build_catalogues(unit, raw_agent, raw_decision, raw_task)
                _resolve_answer_chain(unit)
                context.units.append(unit)
                all_units.append(unit)

            _reject_duplicate_slots(context.units)
            decisions.append(context)

    _link_ledger_sources(all_units)
    return V2RunContext(
        run_id=run_id,
        payload=_json_copy(payload),
        decisions=decisions,
        answer_units=all_units,
    )


def _validate_answer_contract(unit: AnswerUnit) -> None:
    task = unit.source_task
    if unit.task_status != "completed":
        unit.reject(f"task status is {unit.task_status or 'missing'}, not completed")
        return

    raw_answer = task.get("answer")
    if not isinstance(raw_answer, dict):
        unit.reject("completed answer requires an answer object")
    else:
        key = raw_answer.get("key")
        if not _valid_answer_key(key):
            unit.reject("completed answer requires a stable non-empty answer.key")
        else:
            unit.answer_key = key.strip() if isinstance(key, str) else key
        raw_text = raw_answer.get("raw")
        if not isinstance(raw_text, str) or not raw_text.strip():
            unit.reject("completed answer requires non-empty answer.raw")
        else:
            unit.answer_raw = raw_text
        label = raw_answer.get("label")
        unit.answer_label = str(label).strip() if label is not None else ""

    responder = task.get("responder")
    if not isinstance(responder, dict):
        unit.reject("completed answer requires a responder object")
        return
    unit.responder_story = str(responder.get("story") or "")

    raw_chain = responder.get("evidence_chain")
    raw_steps = responder.get("reasoning_steps")
    if not isinstance(raw_chain, list):
        unit.reject("responder.evidence_chain must be a list")
        return
    if not isinstance(raw_steps, list):
        unit.reject("responder.reasoning_steps must be a list")
        return
    if len(raw_chain) != len(raw_steps):
        unit.reject("evidence_chain and reasoning_steps must have equal length")
        return

    aliases: list[str] = []
    steps: list[dict[str, str]] = []
    for index, (raw_alias, raw_step) in enumerate(zip(raw_chain, raw_steps), start=1):
        alias = str(raw_alias or "").strip()
        if not ALIAS_PATTERN.fullmatch(alias):
            unit.reject(f"chain item {index} has invalid evidence alias {alias!r}")
            continue
        if alias in aliases:
            unit.reject(f"evidence_chain contains duplicate alias {alias!r}")
        aliases.append(alias)
        if not isinstance(raw_step, dict):
            unit.reject(f"reasoning step {index} must be an object")
            continue
        evidence_id = str(raw_step.get("evidence_id") or "").strip()
        stage = str(raw_step.get("stage") or "").strip().lower()
        contribution = str(raw_step.get("contribution") or "").strip()
        if evidence_id != alias:
            unit.reject(
                f"reasoning step {index} evidence_id does not match chain order"
            )
        if stage not in VALID_STAGES:
            unit.reject(f"reasoning step {index} has invalid stage {stage!r}")
        if not contribution:
            unit.reject(f"reasoning step {index} contribution is required")
        steps.append(
            {
                "evidence_id": evidence_id,
                "stage": stage,
                "contribution": contribution,
            }
        )

    expected_stages: list[str]
    if not aliases:
        expected_stages = []
    elif len(aliases) == 1:
        expected_stages = ["decision"]
    else:
        expected_stages = [
            "framing",
            *(["narrowing"] * max(0, len(aliases) - 2)),
            "decision",
        ]
    actual_stages = [step["stage"] for step in steps]
    if actual_stages != expected_stages:
        unit.reject(
            "reasoning stages must be decision for one item, or "
            "framing/narrowing/decision in chain order"
        )

    unit.evidence_chain = aliases
    unit.reasoning_steps = steps
    if unit.errors:
        return
    if not aliases:
        unit.status = "outcome_only"
        unit.exclusion_reason = "valid answer has an empty evidence chain"
        unit.vector_status = "outcome_only"
    else:
        unit.status = "ready"
        unit.exclusion_reason = ""
        unit.vector_status = "pending_atomic_labeling"


def _build_catalogues(
    unit: AnswerUnit,
    agent: dict[str, Any],
    decision: dict[str, Any],
    task: dict[str, Any],
) -> None:
    memory_items = _catalogue_items(decision.get("memory_view"), "memory_view")
    memory_events = _catalogue_items(decision.get("memory_events"), "memory_events")
    event_by_id = {
        str(item.get("memory_event_id")): item
        for item in memory_events
        if item.get("memory_event_id") is not None
    }
    surroundings = _catalogue_items(decision.get("surroundings"), "surroundings")
    profile_facts = _catalogue_items(task.get("profile_facts"), "profile_facts")
    pathways = _catalogue_items(task.get("pathways"), "pathways")
    ledger = _catalogue_items(task.get("answer_ledger"), "answer_ledger")

    catalogues: dict[str, list[ResolvedEvidence]] = {
        "M": [],
        "SURR": [],
        "V": [],
        "P": [],
        "L": [],
    }

    for index, raw in enumerate(memory_items, start=1):
        item = dict(raw)
        event_id = item.get("memory_event_id")
        if event_id is not None and str(event_id) in event_by_id:
            item = {**event_by_id[str(event_id)], **item}
        catalogues["M"].append(
            _normalize_memory(unit, item, index)
        )
    for index, item in enumerate(surroundings, start=1):
        catalogues["SURR"].append(
            _normalize_surrounding(unit, decision, dict(item), index)
        )
    for index, item in enumerate(profile_facts, start=1):
        catalogues["V"].append(
            _normalize_profile(unit, agent, task, dict(item), index)
        )
    for index, item in enumerate(pathways, start=1):
        catalogues["P"].append(
            _normalize_pathway(unit, agent, task, dict(item), index)
        )
    for index, item in enumerate(ledger, start=1):
        evidence, ledger_row = _normalize_ledger(unit, dict(item), index)
        catalogues["L"].append(evidence)
        unit.answer_ledger_rows.append(ledger_row)
    unit.evidence_catalog = catalogues


def _resolve_answer_chain(unit: AnswerUnit) -> None:
    if unit.status != "ready":
        return

    alias_lookup: dict[str, list[ResolvedEvidence]] = {}
    for evidence in _flatten(unit.evidence_catalog.values()):
        alias_lookup.setdefault(evidence.alias, []).append(evidence)

    resolved: list[tuple[ResolvedEvidence, dict[str, str]]] = []
    for alias, reasoning in zip(unit.evidence_chain, unit.reasoning_steps):
        matches = alias_lookup.get(alias, [])
        if not matches:
            unit.reject(f"unresolved evidence alias {alias!r}")
            continue
        if len(matches) != 1:
            unit.reject(f"evidence alias {alias!r} is ambiguous in local scope")
            continue
        evidence = matches[0]
        if evidence.resolution_status == "missing_canonical_identity":
            unit.reject(
                f"referenced evidence {alias!r} is missing the required "
                "canonical source identity or fingerprint"
            )
            continue
        if evidence.resolution_status != "resolved" or not evidence.canonical_text:
            unit.reject(
                f"referenced evidence {alias!r} has no reflection-safe canonical content"
            )
            continue
        carryover_error = _direct_carryover_provenance_error(evidence)
        if carryover_error:
            unit.reject(
                f"referenced evidence {alias!r} {carryover_error}"
            )
            continue
        resolved.append((evidence, reasoning))

    if unit.errors:
        unit.canonical_y = ""
        unit.chain_steps = []
        return

    segments = [evidence.canonical_text for evidence, _ in resolved]
    unit.canonical_y = "\n\n".join(segments)
    cursor = 0
    for position, ((evidence, reasoning), segment) in enumerate(
        zip(resolved, segments), start=1
    ):
        start = cursor
        end = start + len(segment)
        step = ChainStep(
            chain_step_id=chain_step_id(unit.answer_unit_id, position),
            answer_unit_id=unit.answer_unit_id,
            decision_context_id=unit.decision_context_id,
            task_id=unit.task_id,
            answer_slot_id=unit.answer_slot_id,
            chain_position=position,
            alias=evidence.alias,
            stage=reasoning["stage"],
            contribution=reasoning["contribution"],
            evidence=evidence,
            rendered_segment_text=segment,
            canonical_y_start=start,
            canonical_y_end=end,
        )
        unit.chain_steps.append(step)
        _mark_ledger_use(unit, step)
        edge = _carryover_edge(unit, step)
        if edge is not None:
            unit.direct_carryover_rows.append(edge)
        cursor = end + 2


def _reject_duplicate_slots(units: list[AnswerUnit]) -> None:
    by_slot: dict[str, list[AnswerUnit]] = {}
    for unit in units:
        if unit.task_status != "completed":
            continue
        by_slot.setdefault(unit.answer_slot_id, []).append(unit)
    for slot_id, matches in by_slot.items():
        if len(matches) < 2:
            continue
        for unit in matches:
            unit.reject(
                f"duplicate answer_slot_id {slot_id!r} in one decision context"
            )


def _link_ledger_sources(units: list[AnswerUnit]) -> None:
    lookup = {unit.answer_unit_id: unit for unit in units}
    for unit in units:
        for row in unit.answer_ledger_rows:
            source = lookup.get(str(row.get("source_answer_unit_id") or ""))
            valid_source = (
                source is not None
                and source.decision_context_id == unit.decision_context_id
                and source.task_ordinal < unit.task_ordinal
            )
            if valid_source and source is not None:
                row["availability_status"] = "available"
                row["source_answer_slot_id"] = source.answer_slot_id
                if row.get("source_answer_key") in (None, ""):
                    row["source_answer_key"] = source.answer_key
                if not row.get("source_answer_raw"):
                    row["source_answer_raw"] = source.answer_raw
            else:
                row["availability_status"] = "invalid"
                if row.get("explicit_use"):
                    unit.reject(
                        "referenced answer-ledger source "
                        f"{row.get('source_answer_unit_id')!r} does not resolve "
                        "to an earlier task within the decision context"
                    )
                    unit.direct_carryover_rows = []
            row["table_schema_version"] = TABLE_SCHEMA_VERSION
        for edge in unit.direct_carryover_rows:
            source = lookup.get(str(edge.get("source_answer_unit_id") or ""))
            if source is not None:
                edge["source_answer_slot_id"] = source.answer_slot_id
                edge["source_task_id"] = source.task_id
                edge["source_decision_point"] = source.decision_point
                edge["source_tick"] = source.tick
                if not edge.get("carried_content"):
                    edge["carried_content"] = source.answer_raw


def _normalize_memory(
    unit: AnswerUnit,
    item: dict[str, Any],
    index: int,
) -> ResolvedEvidence:
    alias = catalogue_alias("M", item, index)
    event_type = str(item.get("event_type") or "").strip().lower()
    direction = str(item.get("direction") or "").strip().lower()
    authority = str(item.get("authority") or "").strip()
    event_id = item.get("memory_event_id")
    summary_id = item.get("summary_id")
    source_agent_id = _first(
        item,
        "source_agent_id",
        "source_agent",
        "sender_agent_id",
        "agent_id",
    )
    source_dp = _optional_int(
        _first(item, "decision_point", "source_decision_point", "event_decision_point")
    )
    source_tick = _optional_int(
        _first(item, "tick", "source_tick", "event_tick")
    )

    if summary_id is not None or event_type in MEMORY_SUMMARY_TYPES:
        source_type = "historical_summary"
        relation = "historical_or_undated"
    elif direction in {"outbound", "outgoing", "delivered"} or event_type in {
        "delivery",
        "outbound_delivery",
        "communication_delivery",
    }:
        source_type = "communication_history"
        relation = _temporal_relation(unit, source_dp, source_tick)
    elif direction in {"inbound", "incoming", "received"} or (
        source_agent_id is not None
        and str(source_agent_id) != str(unit.agent_id)
        and event_type not in MEMORY_SELF_TYPES
    ):
        source_type = "other_agent_report"
        relation = _temporal_relation(unit, source_dp, source_tick)
    elif event_type in MEMORY_SELF_TYPES:
        source_type = "prior_self_decision"
        relation = _temporal_relation(unit, source_dp, source_tick)
    else:
        source_type = str(item.get("source_type") or "memory_event").strip()
        relation = _temporal_relation(unit, source_dp, source_tick)

    text = _canonical_memory_text(item, alias)
    if event_id is not None:
        source_ref = f"memory_event::{unit.agent_id}::{event_id}"
    elif summary_id is not None:
        source_ref = f"memory_summary::{unit.agent_id}::{summary_id}"
    else:
        source_ref = f"memory_unstable::{unit.decision_context_id}::{alias}"
    resolution = "resolved" if text and (event_id is not None or summary_id is not None) else (
        "missing_canonical_identity" if text else "missing_content"
    )
    return ResolvedEvidence(
        evidence_ref_id=f"{unit.answer_unit_id}::E::M{index}",
        source_ref_id=source_ref,
        alias=alias,
        raw_family="M",
        normalized_family="memory",
        source_type=source_type,
        canonical_text=text,
        authority=authority,
        source_agent_id=source_agent_id,
        source_decision_point=source_dp,
        source_tick=source_tick,
        temporal_relation=relation,
        relation_to_current_answer=relation,
        resolution_status=resolution,
        catalogue_scope="decision",
        raw=item,
        typed={
            "memory_event_id": event_id,
            "summary_id": summary_id,
            "memory_sequence": item.get("sequence"),
            "memory_event_type": event_type,
            "memory_direction": direction,
            "memory_status": item.get("status"),
            "memory_authority": authority,
        },
    )


def _normalize_surrounding(
    unit: AnswerUnit,
    decision: dict[str, Any],
    item: dict[str, Any],
    index: int,
) -> ResolvedEvidence:
    alias = catalogue_alias("SURR", item, index)
    source = str(item.get("source") or "").strip()
    path = str(item.get("path") or "").strip()
    value_present = "value" in item
    text = ""
    if source and path and value_present:
        text = f"{source} {path}: {_render_scalar(item.get('value'))}"
    snapshot_fingerprint = str(
        _first(
            item,
            "snapshot_fingerprint",
            default=_first(
                decision,
                "snapshot_fingerprint",
                default=_nested_fingerprint(decision.get("snapshot_identity")),
            ),
        )
        or ""
    )
    source_ref = (
        f"surrounding::{snapshot_fingerprint}::{source}::{path}"
        if snapshot_fingerprint
        else f"surrounding_missing_identity::{unit.answer_unit_id}::{index}"
    )
    if not text:
        resolution = "missing_content"
    elif not snapshot_fingerprint:
        resolution = "missing_canonical_identity"
    else:
        resolution = "resolved"
    return ResolvedEvidence(
        evidence_ref_id=f"{unit.answer_unit_id}::E::SURR{index}",
        source_ref_id=source_ref,
        alias=alias,
        raw_family="SURR",
        normalized_family="surroundings",
        source_type=(
            "abm_state" if source.upper() == "ABM" else "network_state"
            if source.lower() == "network"
            else "unknown_state"
        ),
        canonical_text=text,
        authority=str(item.get("authority") or source),
        source_agent_id=item.get("source_agent_id"),
        source_decision_point=unit.decision_point,
        source_tick=unit.tick,
        temporal_relation="current_snapshot",
        relation_to_current_answer="current_snapshot",
        resolution_status=resolution,
        catalogue_scope="decision",
        raw=item,
        typed={
            "surrounding_source": source,
            "surrounding_path": path,
            "surrounding_value": item.get("value"),
            "snapshot_fingerprint": snapshot_fingerprint,
        },
    )


def _normalize_profile(
    unit: AnswerUnit,
    agent: dict[str, Any],
    task: dict[str, Any],
    item: dict[str, Any],
    index: int,
) -> ResolvedEvidence:
    alias = catalogue_alias("V", item, index)
    domain = str(item.get("domain") or item.get("field") or "").strip()
    value_present = "value" in item
    text = f"{domain}: {_render_scalar(item.get('value'))}" if domain and value_present else ""
    profile_fingerprint = str(
        _first(
            item,
            "profile_fingerprint",
            default=_first(
                task,
                "profile_fingerprint",
                default=_first(agent, "profile_fingerprint"),
            ),
        )
        or ""
    )
    source_ref = (
        f"profile::{unit.agent_id}::{profile_fingerprint}::{domain}"
        if profile_fingerprint
        else f"profile_missing_identity::{unit.answer_unit_id}::{index}"
    )
    if not text:
        resolution = "missing_content"
    elif not profile_fingerprint:
        resolution = "missing_canonical_identity"
    else:
        resolution = "resolved"
    return ResolvedEvidence(
        evidence_ref_id=f"{unit.answer_unit_id}::E::V{index}",
        source_ref_id=source_ref,
        alias=alias,
        raw_family="V",
        normalized_family="profile",
        source_type="profile_fact",
        canonical_text=text,
        authority=str(item.get("authority") or "agent_profile"),
        source_agent_id=unit.agent_id,
        source_decision_point=None,
        source_tick=None,
        temporal_relation="current_profile",
        relation_to_current_answer="current_profile",
        resolution_status=resolution,
        catalogue_scope="task",
        raw=item,
        typed={
            "profile_domain": domain,
            "profile_value": item.get("value"),
            "profile_role": item.get("role"),
            "profile_fingerprint": profile_fingerprint,
        },
    )


def _normalize_pathway(
    unit: AnswerUnit,
    agent: dict[str, Any],
    task: dict[str, Any],
    item: dict[str, Any],
    index: int,
) -> ResolvedEvidence:
    pid = item.get("pid")
    alias = catalogue_alias("P", item, index)
    mechanism = str(
        item.get("mechanism") or item.get("reflection_text") or ""
    ).strip()
    package_fingerprint = str(
        _first(
            item,
            "pathway_package_fingerprint",
            "pathway_fingerprint",
            default=_first(
                task,
                "pathway_package_fingerprint",
                default=_first(agent, "pathway_package_fingerprint"),
            ),
        )
        or ""
    )
    has_pid = pid not in (None, "")
    source_ref = (
        f"pathway::{package_fingerprint}::{pid}"
        if package_fingerprint and has_pid
        else f"pathway_missing_identity::{unit.answer_unit_id}::{index}"
    )
    if not mechanism:
        resolution = "missing_content"
    elif not package_fingerprint or not has_pid:
        resolution = "missing_canonical_identity"
    else:
        resolution = "resolved"
    return ResolvedEvidence(
        evidence_ref_id=f"{unit.answer_unit_id}::E::P{index}",
        source_ref_id=source_ref,
        alias=alias,
        raw_family="P",
        normalized_family="pathway",
        source_type="behavioral_pathway",
        canonical_text=mechanism,
        authority=str(item.get("authority") or "pathway_package"),
        source_agent_id=None,
        source_decision_point=None,
        source_tick=None,
        temporal_relation="timeless_mechanism",
        relation_to_current_answer="timeless_mechanism",
        resolution_status=resolution,
        catalogue_scope="task",
        raw=item,
        typed={
            "pathway_pid": pid,
            "pathway_kind": item.get("kind"),
            "pathway_depth": item.get("depth"),
            "pathway_label": item.get("label"),
            "pathway_variables": item.get("variables"),
            "pathway_mechanism": mechanism,
            "pathway_package_fingerprint": package_fingerprint,
        },
    )


def _normalize_ledger(
    unit: AnswerUnit,
    item: dict[str, Any],
    index: int,
) -> tuple[ResolvedEvidence, dict[str, Any]]:
    alias = catalogue_alias("L", item, index)
    source_task_id = str(
        item.get("source_task_id") or item.get("task_id") or ""
    ).strip()
    source_unit_id = str(item.get("source_answer_unit_id") or "").strip()
    if not source_unit_id and source_task_id:
        source_unit_id = answer_unit_id(unit.decision_context_id, source_task_id)
    raw_answer = item.get("answer")
    if isinstance(raw_answer, dict):
        source_key = raw_answer.get("key")
        source_raw = str(raw_answer.get("raw") or raw_answer.get("answer") or "")
    else:
        source_key = item.get("answer_key")
        source_raw = str(
            item.get("answer_raw") or item.get("answer") or ""
        )
    source_slot = str(item.get("source_answer_slot_id") or "").strip()
    source_ref = (
        f"ledger::{unit.decision_context_id}::{source_task_id}"
        if source_task_id
        else f"ledger_unstable::{unit.answer_unit_id}::{index}"
    )
    resolution = "resolved" if alias and source_task_id and source_raw else (
        "missing_explicit_alias" if not alias else "missing_content"
    )
    evidence = ResolvedEvidence(
        evidence_ref_id=f"{unit.answer_unit_id}::E::L{index}",
        source_ref_id=source_ref,
        alias=alias,
        raw_family="L",
        normalized_family="memory",
        source_type="current_decision_answer",
        canonical_text=source_raw,
        authority=str(item.get("authority") or "answer_ledger"),
        source_agent_id=unit.agent_id,
        source_decision_point=unit.decision_point,
        source_tick=unit.tick,
        temporal_relation="same_decision_prior_task",
        relation_to_current_answer="same_decision_prior_task",
        resolution_status=resolution,
        catalogue_scope="task",
        raw=item,
        typed={
            "ledger_source_task_id": source_task_id,
            "ledger_source_answer_unit_id": source_unit_id,
            "ledger_source_answer_slot_id": source_slot,
            "ledger_answer_key": source_key,
            "ledger_answer_raw": source_raw,
        },
    )
    ledger_ref_id = f"{unit.answer_unit_id}::LEDGER::{index}"
    ledger_row = {
        "ledger_ref_id": ledger_ref_id,
        "raw_alias": alias,
        "source_answer_unit_id": source_unit_id,
        "target_answer_unit_id": unit.answer_unit_id,
        "source_task_id": source_task_id,
        "target_task_id": unit.task_id,
        "source_answer_slot_id": source_slot,
        "target_answer_slot_id": unit.answer_slot_id,
        "source_answer_key": source_key,
        "source_answer_raw": source_raw,
        "ledger_position": index,
        "availability_status": "available" if source_task_id and source_raw else "invalid",
        "explicit_use": False,
        "referencing_chain_step_ids": [],
        "table_schema_version": TABLE_SCHEMA_VERSION,
    }
    return evidence, ledger_row


def _mark_ledger_use(unit: AnswerUnit, step: ChainStep) -> None:
    if step.evidence.raw_family != "L":
        return
    for row in unit.answer_ledger_rows:
        if row.get("raw_alias") == step.alias:
            row["explicit_use"] = True
            row.setdefault("referencing_chain_step_ids", []).append(step.chain_step_id)


def _carryover_edge(unit: AnswerUnit, step: ChainStep) -> dict[str, Any] | None:
    evidence = step.evidence
    if evidence.raw_family == "L":
        source_unit_id = str(
            evidence.typed.get("ledger_source_answer_unit_id") or ""
        )
        source_task_id = str(evidence.typed.get("ledger_source_task_id") or "")
        edge_type = "direct_same_decision"
        source_slot = str(
            evidence.typed.get("ledger_source_answer_slot_id") or ""
        )
    elif (
        evidence.raw_family == "M"
        and evidence.source_type == "prior_self_decision"
    ):
        source_unit_id, source_task_id, source_slot = (
            _prior_self_answer_identity(evidence)
        )
        edge_type = "direct_cross_decision"
    else:
        return None

    return {
        "carryover_edge_id": _stable_id(
            "carryover",
            source_unit_id or evidence.source_ref_id,
            unit.answer_unit_id,
            step.chain_step_id,
        ),
        "source_answer_unit_id": source_unit_id,
        "target_answer_unit_id": unit.answer_unit_id,
        "source_answer_slot_id": source_slot,
        "target_answer_slot_id": unit.answer_slot_id,
        "source_task_id": source_task_id,
        "target_task_id": unit.task_id,
        "carryover_type": edge_type,
        "source_decision_point": evidence.source_decision_point,
        "source_tick": evidence.source_tick,
        "target_decision_point": unit.decision_point,
        "target_tick": unit.tick,
        "carried_content": evidence.canonical_text,
        "triggering_alias": step.alias,
        "target_chain_position": step.chain_position,
        "assertion_source": "explicit_chain_tag",
        "certainty": "deterministic_resolution",
        "table_schema_version": TABLE_SCHEMA_VERSION,
    }


def _direct_carryover_provenance_error(
    evidence: ResolvedEvidence,
) -> str:
    if not (
        evidence.raw_family == "M"
        and evidence.source_type == "prior_self_decision"
    ):
        return ""
    source_unit_id, source_task_id, source_slot = (
        _prior_self_answer_identity(evidence)
    )
    missing: list[str] = []
    if not source_unit_id:
        missing.append("source_answer_unit_id")
    if not source_task_id:
        missing.append("source_task_id")
    if not source_slot:
        missing.append("source_answer_slot_id")
    if evidence.source_decision_point is None:
        missing.append("source_decision_point")
    if evidence.source_tick is None:
        missing.append("source_tick")
    if not missing:
        return ""
    return (
        "is missing required prior-self carryover provenance: "
        + ", ".join(missing)
    )


def _prior_self_answer_identity(
    evidence: ResolvedEvidence,
) -> tuple[str, str, str]:
    source_unit_id = str(
        _first(
            evidence.raw,
            "source_answer_unit_id",
            "answer_unit_id",
            default="",
        )
        or ""
    )
    source_task_id = str(
        _first(evidence.raw, "source_task_id", "task_id", default="") or ""
    )
    source_context = str(
        _first(
            evidence.raw,
            "source_decision_context_id",
            "decision_context_id",
            default="",
        )
        or ""
    )
    if not source_unit_id and source_context and source_task_id:
        source_unit_id = answer_unit_id(source_context, source_task_id)
    source_slot = str(
        _first(
            evidence.raw,
            "source_answer_slot_id",
            "answer_slot_id",
            default="",
        )
        or ""
    )
    return source_unit_id, source_task_id, source_slot


def evidence_catalog_rows(context: V2RunContext) -> list[dict[str, Any]]:
    return [
        evidence.table_row(unit)
        for unit in context.answer_units
        for evidence in _flatten(unit.evidence_catalog.values())
    ]


def chain_step_rows(context: V2RunContext) -> list[dict[str, Any]]:
    return [
        step.table_row()
        for unit in context.answer_units
        for step in unit.chain_steps
    ]


def answer_ledger_rows(context: V2RunContext) -> list[dict[str, Any]]:
    return [
        dict(row)
        for unit in context.answer_units
        for row in unit.answer_ledger_rows
    ]


def direct_carryover_rows(context: V2RunContext) -> list[dict[str, Any]]:
    return [
        dict(row)
        for unit in context.answer_units
        for row in unit.direct_carryover_rows
    ]


CATALOGUE_ARRAY_KEYS = ("items", "catalogue", "catalog", "records", "events", "summaries")


def _catalogue_items(value: Any, label: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        raw_items = value
    elif isinstance(value, dict):
        if not value:
            return []
        raw_items = None
        for key in CATALOGUE_ARRAY_KEYS:
            candidate = value.get(key)
            if isinstance(candidate, list):
                raw_items = candidate
                break
        if raw_items is None and all(
            isinstance(item, dict) for item in value.values()
        ):
            raw_items = list(value.values())
        if raw_items is None:
            raise ValueError(f"{label} must be a list or catalogue object.")
    else:
        raise ValueError(f"{label} must be a list or catalogue object.")
    output: list[dict[str, Any]] = []
    for index, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{label} item {index} must be an object.")
        output.append(dict(item))
    return output


def _canonical_memory_text(item: dict[str, Any], alias: str) -> str:
    for key in (
        "reflection_text",
        "canonical_text",
        "content",
        "summary",
        "message",
        "text",
        "prompt_text",
    ):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            text = value.strip()
            if alias:
                text = re.sub(
                    rf"^\[{re.escape(alias)}\]\s*",
                    "",
                    text,
                    count=1,
                )
            return text
    return ""


def _temporal_relation(
    unit: AnswerUnit,
    source_dp: int | None,
    source_tick: int | None,
) -> str:
    if source_dp is None and source_tick is None:
        return "historical_or_undated"
    if source_dp == unit.decision_point and source_tick == unit.tick:
        return "current_decision"
    if source_tick is not None and source_tick < unit.tick:
        return "prior_tick"
    if (
        source_dp is not None
        and source_dp < unit.decision_point
        and (source_tick is None or source_tick <= unit.tick)
    ):
        return "prior_decision"
    return "historical_or_undated"


_CATALOGUE_ALIAS_KEYS = {
    "M": ("memory_id", "evidence_id", "alias", "id"),
    "SURR": ("surrounding_id", "evidence_id", "alias", "id"),
    "V": ("fact_id", "evidence_id", "alias", "id"),
    "P": ("evidence_id", "pathway_id", "alias", "id"),
    "L": ("ledger_id", "ledger_ref", "evidence_id", "alias", "id"),
}


def catalogue_alias(family: str, item: Mapping[str, Any], index: int) -> str:
    """Resolve a local alias using its position in the original catalogue."""
    for key in _CATALOGUE_ALIAS_KEYS[family]:
        value = item.get(key)
        text = str(value or "").strip()
        if text:
            return text
    if family == "L":
        return ""
    if family == "P" and item.get("pid") not in (None, ""):
        return f"P{item['pid']}"
    return f"{family}{index}"


def _valid_answer_key(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    return isinstance(value, str) and bool(value.strip())


def _required_identity(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (dict, list)):
        raise ValueError(f"{label} must be a non-empty scalar identity.")
    if isinstance(value, str):
        value = value.strip()
    if value == "":
        raise ValueError(f"{label} must be a non-empty scalar identity.")
    return value


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return value.strip()


def _required_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer.") from exc


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _render_scalar(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _nested_fingerprint(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("fingerprint", "snapshot_fingerprint", "id"):
            text = str(value.get(key) or "").strip()
            if text:
                return text
    return ""


def _stable_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha256(
        "\x1f".join(str(part) for part in parts).encode("utf-8")
    ).hexdigest()[:24]
    return f"{prefix}::{digest}"


def _first(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _flatten(values: Iterable[Iterable[Any]]) -> list[Any]:
    return [item for group in values for item in group]


def _json_copy(value: Any) -> Any:
    return json.loads(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )


_FAMILY_HANDLERS = {
    "M": _normalize_memory,
    "L": _normalize_ledger,
    "V": _normalize_profile,
    "P": _normalize_pathway,
    "SURR": _normalize_surrounding,
}
_REGISTRY_PREFIXES = {
    str(item["prefix"])
    for item in load_evidence_family_registry().get("families", [])
    if isinstance(item, Mapping) and item.get("prefix")
}
if set(_FAMILY_HANDLERS) != _REGISTRY_PREFIXES:
    raise RuntimeError(
        "Reflection v2 evidence registry and normalizer handlers are not exhaustive"
    )


__all__ = [
    "AnswerUnit",
    "ChainStep",
    "DecisionContext",
    "ResolvedEvidence",
    "UnsupportedReflectionSchemaError",
    "V2RunContext",
    "answer_ledger_rows",
    "answer_unit_id",
    "chain_step_id",
    "chain_step_rows",
    "comparison_group_id",
    "direct_carryover_rows",
    "evidence_catalog_rows",
    "load_evidence_family_registry",
    "load_reflection_v2_contract_manifest",
    "normalize_v2_payload",
]
