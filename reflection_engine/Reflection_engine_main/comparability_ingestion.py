"""Deterministic comparability identity discovery for Simulation observations.

This module is deliberately standalone.  It does not alter the Reflection
upload contract, construct cohorts, or run clustering.  It accepts either a
canonical Simulation ``reflection_signals.v2`` payload or a diagnostic
``simulation_reflection_capture.v2`` containing an assembled candidate and
returns a JSON-compatible comparability index.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import unicodedata
from collections.abc import Mapping
from typing import Any


INDEX_SCHEMA_VERSION = "reflection_comparability_index.v2"
REFLECTION_SCHEMA_VERSION = "reflection_signals.v2"
CAPTURE_SCHEMA_VERSION = "simulation_reflection_capture.v2"
IDENTITY_DIGEST_LENGTH = 24


class ComparabilityIngestionError(ValueError):
    """Raised when stable comparability identities cannot be constructed."""


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ComparabilityIngestionError(
            "Simulation reflection input must be finite JSON"
        ) from exc


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ComparabilityIngestionError(
            "identity signature must be finite JSON"
        ) from exc


def _sha256_hex(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _identity(prefix: str, signature: Mapping[str, Any]) -> tuple[str, str]:
    digest = _sha256_hex(signature)
    return f"{prefix}_{digest[:IDENTITY_DIGEST_LENGTH]}", digest


def normalize_identity_text(
    value: Any,
    *,
    field_name: str,
    casefold: bool = False,
) -> str:
    """Normalize identity-bearing text without applying semantic matching."""

    if not isinstance(value, str):
        raise ComparabilityIngestionError(f"{field_name} must be text")
    normalized = " ".join(unicodedata.normalize("NFKC", value).split())
    if not normalized:
        raise ComparabilityIngestionError(f"{field_name} must be non-empty")
    return normalized.casefold() if casefold else normalized


def _required_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ComparabilityIngestionError(f"{field_name} must be an object")
    return dict(value)


def _required_list(value: Any, field_name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ComparabilityIngestionError(f"{field_name} must be an array")
    return value


def _required_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ComparabilityIngestionError(f"{field_name} must be an integer")
    return value


def _identity_key(value: Any) -> tuple[str, bytes]:
    if value is None or isinstance(value, (Mapping, list, tuple, bool)):
        raise ComparabilityIngestionError("Agent identities must be JSON scalars")
    return type(value).__name__, _canonical_json_bytes(value)


def extract_reflection_payload(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Detach a supported payload and unwrap diagnostic captures explicitly."""

    detached = _json_copy(_required_mapping(payload, "payload"))
    schema_version = detached.get("schema_version")
    if schema_version == REFLECTION_SCHEMA_VERSION:
        return detached, REFLECTION_SCHEMA_VERSION
    if schema_version != CAPTURE_SCHEMA_VERSION:
        raise ComparabilityIngestionError(
            f"unsupported Simulation reflection schema {schema_version!r}"
        )
    candidate = _required_mapping(
        detached.get("candidate_reflection_payload"),
        "candidate_reflection_payload",
    )
    if candidate.get("schema_version") != REFLECTION_SCHEMA_VERSION:
        raise ComparabilityIngestionError(
            "diagnostic capture candidate must use reflection_signals.v2"
        )
    if candidate.get("run_id") != detached.get("run_id"):
        raise ComparabilityIngestionError(
            "diagnostic capture and candidate run IDs do not match"
        )
    if candidate.get("contract_revision") != detached.get("contract_revision"):
        raise ComparabilityIngestionError(
            "diagnostic capture and candidate contract revisions do not match"
        )
    return _json_copy(candidate), CAPTURE_SCHEMA_VERSION


def build_decision_colour_index(
    reflection_payload: Mapping[str, Any],
) -> dict[str, str]:
    """Return the single normalized ABM colour observed for each context."""

    simulation_context = reflection_payload.get("simulation_context")
    if simulation_context is None:
        return {}
    context = _required_mapping(simulation_context, "simulation_context")
    colours: dict[str, str] = {}
    for table_name in ("grid_state_table", "agent_placement_table"):
        rows = context.get(table_name, [])
        if rows is None:
            rows = []
        for index, raw_row in enumerate(
            _required_list(rows, f"simulation_context.{table_name}")
        ):
            row = _required_mapping(
                raw_row, f"simulation_context.{table_name}[{index}]"
            )
            context_id = row.get("decision_context_id")
            colour = row.get("cell_state")
            if context_id is None or colour is None:
                continue
            context_id = normalize_identity_text(
                context_id,
                field_name=f"{table_name}[{index}].decision_context_id",
            )
            normalized_colour = normalize_identity_text(
                str(colour),
                field_name=f"{table_name}[{index}].cell_state",
                casefold=True,
            )
            previous = colours.setdefault(context_id, normalized_colour)
            if previous != normalized_colour:
                raise ComparabilityIngestionError(
                    f"conflicting ABM colours for decision context {context_id!r}"
                )
    return colours


def extract_contacted_before_decision(
    decision: Mapping[str, Any],
    *,
    owner_agent_id: Any,
    known_agent_keys: set[tuple[str, bytes]],
) -> bool:
    """Return whether another known Agent landed an inbound message in time."""

    current_dp = _required_int(
        decision.get("decision_point"), "decision.decision_point"
    )
    current_tick = _required_int(decision.get("tick"), "decision.tick")
    owner_key = _identity_key(owner_agent_id)
    memory_view = decision.get("memory_view", [])
    if memory_view is None:
        memory_view = []
    for index, raw_memory in enumerate(
        _required_list(memory_view, "decision.memory_view")
    ):
        memory = _required_mapping(
            raw_memory, f"decision.memory_view[{index}]"
        )
        direction = str(memory.get("direction") or "").strip().casefold()
        status = str(memory.get("status") or "").strip().casefold()
        if direction != "inbound" or status != "landed":
            continue
        source_agent_id = memory.get("source_agent_id")
        try:
            source_key = _identity_key(source_agent_id)
        except ComparabilityIngestionError:
            continue
        if source_key == owner_key or source_key not in known_agent_keys:
            continue
        source_dp = memory.get("decision_point")
        source_tick = memory.get("tick")
        if (
            isinstance(source_dp, bool)
            or not isinstance(source_dp, int)
            or isinstance(source_tick, bool)
            or not isinstance(source_tick, int)
        ):
            continue
        # Presence in memory_view proves the landed message was available to
        # this invocation. Equal coordinates can occur when the sender docks
        # earlier in execution order within the same runtime DP/tick.
        if (source_dp, source_tick) <= (current_dp, current_tick):
            return True
    return False


def normalize_action_space(value: Any) -> dict[str, Any]:
    """Validate and normalize a route-specific outcome contract."""

    contract = _required_mapping(value, "outcome_contract")
    if set(contract) != {"mode", "options"}:
        raise ComparabilityIngestionError(
            "outcome_contract must contain exactly mode and options"
        )
    mode = normalize_identity_text(
        contract.get("mode"), field_name="outcome_contract.mode", casefold=True
    )
    if mode not in {"catalogue", "open_response"}:
        raise ComparabilityIngestionError(
            "outcome_contract.mode must be catalogue or open_response"
        )
    raw_options = _required_list(
        contract.get("options"), "outcome_contract.options"
    )
    if not raw_options:
        raise ComparabilityIngestionError(
            "outcome_contract.options must be non-empty"
        )
    options: list[dict[str, str]] = []
    identity_options: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for index, raw_option in enumerate(raw_options):
        option = _required_mapping(
            raw_option, f"outcome_contract.options[{index}]"
        )
        if set(option) != {"key", "label"}:
            raise ComparabilityIngestionError(
                f"outcome_contract.options[{index}] must contain key and label"
            )
        key = normalize_identity_text(
            option.get("key"),
            field_name=f"outcome_contract.options[{index}].key",
        )
        label = normalize_identity_text(
            option.get("label"),
            field_name=f"outcome_contract.options[{index}].label",
        )
        if key in seen_keys:
            raise ComparabilityIngestionError(
                f"outcome_contract contains duplicate key {key!r}"
            )
        seen_keys.add(key)
        options.append({"key": key, "label": label})
        identity_options.append({"key": key, "label": label.casefold()})
    return {
        "mode": mode,
        "options": options,
        "identity_signature": {
            "algorithm": "action_space_identity.v1",
            "mode": mode,
            "options": identity_options,
        },
    }


def build_full_task_identity(agent_type: Any) -> dict[str, str]:
    """Build the current one-full-task-family-per-Agent-type identity."""

    display = normalize_identity_text(agent_type, field_name="agent_type")
    normalized = display.casefold()
    signature = {
        "algorithm": "full_task_identity.v1",
        "agent_type": normalized,
    }
    full_task_id, digest = _identity("FT", signature)
    return {
        "full_task_id": full_task_id,
        "signature_sha256": digest,
        "agent_type": normalized,
        "agent_type_label": display,
    }


def _parent_provenance(task: Mapping[str, Any]) -> dict[str, str]:
    slot_id = normalize_identity_text(
        task.get("answer_slot_id"), field_name="task.answer_slot_id"
    )
    basis = _required_mapping(
        task.get("answer_slot_basis"), "task.answer_slot_basis"
    )
    basis_sha256 = normalize_identity_text(
        basis.get("basis_sha256"),
        field_name="task.answer_slot_basis.basis_sha256",
        casefold=True,
    )
    authored_item_id = normalize_identity_text(
        basis.get("authored_item_id"),
        field_name="task.answer_slot_basis.authored_item_id",
    )
    authored_text_sha256 = normalize_identity_text(
        basis.get("authored_text_sha256"),
        field_name="task.answer_slot_basis.authored_text_sha256",
        casefold=True,
    )
    return {
        "source_answer_slot_id": slot_id,
        "source_answer_slot_basis_sha256": basis_sha256,
        "source_authored_item_id": authored_item_id,
        "source_authored_text_sha256": authored_text_sha256,
    }


def _register_catalogue_record(
    catalogue: dict[str, dict[str, Any]],
    identity: str,
    digest: str,
    record: dict[str, Any],
) -> dict[str, Any]:
    existing = catalogue.get(identity)
    if existing is not None:
        if existing.get("signature_sha256") != digest:
            raise ComparabilityIngestionError(
                f"truncated identity collision for {identity}"
            )
        return existing
    catalogue[identity] = record
    return record


def _raw_observation_rows(
    payload: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    set[tuple[str, bytes]],
    int,
    set[str],
]:
    agents = _required_list(payload.get("agents"), "agents")
    if not agents:
        raise ComparabilityIngestionError("agents must be non-empty")
    known_agent_keys: set[tuple[str, bytes]] = set()
    for raw_agent in agents:
        agent = _required_mapping(raw_agent, "agent")
        key = _identity_key(agent.get("agent_id"))
        if key in known_agent_keys:
            raise ComparabilityIngestionError("duplicate Agent identity")
        known_agent_keys.add(key)

    rows: list[dict[str, Any]] = []
    decision_count = 0
    seen_contexts: set[str] = set()
    contacted_contexts: set[str] = set()
    for raw_agent in agents:
        agent = _required_mapping(raw_agent, "agent")
        agent_id = agent.get("agent_id")
        agent_type = normalize_identity_text(
            agent.get("agent_type"), field_name="agent.agent_type"
        )
        decisions = _required_list(agent.get("decisions"), "agent.decisions")
        for raw_decision in decisions:
            decision = _required_mapping(raw_decision, "agent.decision")
            decision_count += 1
            context_id = normalize_identity_text(
                decision.get("decision_context_id"),
                field_name="decision.decision_context_id",
            )
            if context_id in seen_contexts:
                raise ComparabilityIngestionError(
                    f"duplicate decision_context_id {context_id!r}"
                )
            seen_contexts.add(context_id)
            decision_point = _required_int(
                decision.get("decision_point"), "decision.decision_point"
            )
            tick = _required_int(decision.get("tick"), "decision.tick")
            contacted = extract_contacted_before_decision(
                decision,
                owner_agent_id=agent_id,
                known_agent_keys=known_agent_keys,
            )
            if contacted:
                contacted_contexts.add(context_id)
            tasks = _required_list(decision.get("tasks"), "decision.tasks")
            for raw_task in tasks:
                task = _required_mapping(raw_task, "decision.task")
                status = str(task.get("status") or "").strip().casefold()
                if status != "completed":
                    continue
                answer = _required_mapping(task.get("answer"), "task.answer")
                answer_key = answer.get("key")
                if answer_key is None or isinstance(answer_key, (Mapping, list)):
                    raise ComparabilityIngestionError(
                        "completed task answer.key must be a JSON scalar"
                    )
                task_id = normalize_identity_text(
                    task.get("task_id"), field_name="task.task_id"
                )
                task_ordinal = _required_int(
                    task.get("task_ordinal"), "task.task_ordinal"
                )
                rows.append(
                    {
                        "agent_id": _json_copy(agent_id),
                        "agent_type": agent_type,
                        "decision_context_id": context_id,
                        "decision_point": decision_point,
                        "tick": tick,
                        "contacted_before_decision": contacted,
                        "task_id": task_id,
                        "task_ordinal": task_ordinal,
                        "task": task,
                        "answer": {
                            "key": _json_copy(answer_key),
                            "label": str(answer.get("label") or "").strip(),
                        },
                    }
                )
    rows.sort(
        key=lambda row: (
            row["decision_point"],
            row["tick"],
            _identity_key(row["agent_id"]),
            row["decision_context_id"],
            row["task_ordinal"],
            row["task_id"],
        )
    )
    return rows, known_agent_keys, decision_count, contacted_contexts


def build_comparability_index(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build deterministic comparability catalogues and enriched observations."""

    reflection_payload, source_schema = extract_reflection_payload(payload)
    run_id = normalize_identity_text(
        reflection_payload.get("run_id"), field_name="run_id"
    )
    colour_index = build_decision_colour_index(reflection_payload)
    (
        raw_rows,
        known_agent_keys,
        decision_count,
        contacted_contexts,
    ) = _raw_observation_rows(reflection_payload)
    agent_count = len(known_agent_keys)

    full_catalogue: dict[str, dict[str, Any]] = {}
    routed_catalogue: dict[str, dict[str, Any]] = {}
    action_catalogue: dict[str, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []
    seen_observations: set[str] = set()

    for row in raw_rows:
        task = row["task"]
        full_identity = build_full_task_identity(row["agent_type"])
        full_task_id = full_identity["full_task_id"]
        full_record = _register_catalogue_record(
            full_catalogue,
            full_task_id,
            full_identity["signature_sha256"],
            {
                **full_identity,
                "agent_type_labels": set(),
                "source_answer_slot_ids": set(),
                "routed_task_ids": set(),
                "observation_count": 0,
            },
        )
        full_record["agent_type_labels"].add(full_identity["agent_type_label"])

        action = normalize_action_space(task.get("outcome_contract"))
        action_space_id, action_digest = _identity(
            "AS", action["identity_signature"]
        )
        action_record = _register_catalogue_record(
            action_catalogue,
            action_space_id,
            action_digest,
            {
                "action_space_id": action_space_id,
                "signature_sha256": action_digest,
                "algorithm": "action_space_identity.v1",
                "mode": action["mode"],
                "options": action["options"],
                "routed_task_ids": set(),
                "observation_count": 0,
            },
        )
        allowed_answers = {
            option["key"]: option["label"] for option in action["options"]
        }
        answer_key = row["answer"]["key"]
        answer_label = normalize_identity_text(
            row["answer"]["label"], field_name="task.answer.label"
        )
        if (
            not isinstance(answer_key, str)
            or allowed_answers.get(answer_key) != answer_label
        ):
            raise ComparabilityIngestionError(
                "completed task answer must match its routed action space"
            )

        parent = _parent_provenance(task)
        instruction = normalize_identity_text(
            task.get("instruction"),
            field_name="task.instruction",
        )
        task_title = normalize_identity_text(
            task.get("title"),
            field_name="task.title",
        )
        routed_signature = {
            "algorithm": "routed_task_identity.v2",
            "full_task_id": full_task_id,
            **parent,
            "action_space_id": action_space_id,
        }
        routed_task_id, routed_digest = _identity("RT", routed_signature)
        routed_record = _register_catalogue_record(
            routed_catalogue,
            routed_task_id,
            routed_digest,
            {
                "routed_task_id": routed_task_id,
                "signature_sha256": routed_digest,
                "algorithm": "routed_task_identity.v2",
                "full_task_id": full_task_id,
                **parent,
                "action_space_id": action_space_id,
                "task_titles": set(),
                "instruction_variants": set(),
                "observed_colours": set(),
                "observation_count": 0,
            },
        )

        routed_record["task_titles"].add(task_title)
        colour = colour_index.get(row["decision_context_id"])
        routed_record["instruction_variants"].add(instruction)
        if colour is not None:
            routed_record["observed_colours"].add(colour)
        routed_record["observation_count"] += 1
        action_record["routed_task_ids"].add(routed_task_id)
        action_record["observation_count"] += 1
        full_record["source_answer_slot_ids"].add(
            parent["source_answer_slot_id"]
        )
        full_record["routed_task_ids"].add(routed_task_id)
        full_record["observation_count"] += 1

        observation_id = f"{row['decision_context_id']}::{row['task_id']}"
        if observation_id in seen_observations:
            raise ComparabilityIngestionError(
                f"duplicate observation identity {observation_id!r}"
            )
        seen_observations.add(observation_id)
        observations.append(
            {
                "observation_id": observation_id,
                "run_id": run_id,
                "agent_id": row["agent_id"],
                "agent_type": row["agent_type"],
                "decision_context_id": row["decision_context_id"],
                "decision_point": row["decision_point"],
                "tick": row["tick"],
                "abm_colour": colour,
                "contacted_before_decision": row[
                    "contacted_before_decision"
                ],
                "full_task_id": full_task_id,
                "routed_task_id": routed_task_id,
                "action_space_id": action_space_id,
                **parent,
                "task_id": row["task_id"],
                "task_ordinal": row["task_ordinal"],
                "answer": row["answer"],
            }
        )

    for routed_record in routed_catalogue.values():
        titles = sorted(
            routed_record["task_titles"], key=lambda value: value.casefold()
        )
        action_record = action_catalogue[routed_record["action_space_id"]]
        action_labels = " / ".join(
            option["label"] for option in action_record["options"]
        )
        title = titles[0] if titles else routed_record["source_authored_item_id"]
        routed_record["display_label"] = (
            f"{title} [{routed_record['source_authored_item_id']}]"
            f" — {action_labels}"
        )

    def finalize_catalogue(
        catalogue: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        finalized: dict[str, dict[str, Any]] = {}
        for identity in sorted(catalogue):
            record: dict[str, Any] = {}
            for key, value in catalogue[identity].items():
                record[key] = sorted(value) if isinstance(value, set) else value
            finalized[identity] = record
        return finalized

    detected_colours = sorted(
        {row["abm_colour"] for row in observations if row["abm_colour"] is not None}
    )
    return _json_copy(
        {
            "schema_version": INDEX_SCHEMA_VERSION,
            "run_id": run_id,
            "source_schema_version": source_schema,
            "detected_colours": detected_colours,
            "counts": {
                "agent_count": agent_count,
                "full_task_count": len(full_catalogue),
                "routed_task_count": len(routed_catalogue),
                "action_space_count": len(action_catalogue),
                "detected_colour_count": len(detected_colours),
                "decision_context_count": decision_count,
                "observation_count": len(observations),
                "contacted_decision_context_count": len(contacted_contexts),
                "contacted_observation_count": sum(
                    row["contacted_before_decision"] for row in observations
                ),
            },
            "full_task_catalog": finalize_catalogue(full_catalogue),
            "routed_task_catalog": finalize_catalogue(routed_catalogue),
            "action_space_catalog": finalize_catalogue(action_catalogue),
            "observations": observations,
        }
    )


__all__ = [
    "CAPTURE_SCHEMA_VERSION",
    "ComparabilityIngestionError",
    "INDEX_SCHEMA_VERSION",
    "REFLECTION_SCHEMA_VERSION",
    "build_comparability_index",
    "build_decision_colour_index",
    "build_full_task_identity",
    "extract_contacted_before_decision",
    "extract_reflection_payload",
    "normalize_action_space",
    "normalize_identity_text",
]
