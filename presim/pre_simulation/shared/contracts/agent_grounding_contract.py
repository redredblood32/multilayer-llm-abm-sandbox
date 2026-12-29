"""Canonical Agent profile/pathway manifest shared by every pipeline stage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from shared_json_io import atomic_write_json, load_json

from .profile_variable_contract import canonical_profile_variables


MANIFEST_SCHEMA_VERSION = "simulation_agent_grounding_manifest.v1"
PRODUCER_STAGES = {"profile_builder", "memory_pathway"}


class AgentGroundingSchemaError(ValueError):
    """Raised when Agent grounding data is missing or malformed."""


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise AgentGroundingSchemaError(
            f"{label} must be JSON-compatible and must not contain NaN"
        ) from exc


def _required_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise AgentGroundingSchemaError(f"{label} must be a string")
    text = " ".join(value.split())
    if not text:
        raise AgentGroundingSchemaError(f"{label} must be non-empty")
    return text


def normalize_agent_type(value: Any) -> str:
    return _required_text(value, label="Agent agent_type")


def validate_agent_profile(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise AgentGroundingSchemaError(
            "Agent profile must be a non-empty JSON object"
        )
    # Fail on routing metadata inside the canonical profile object.  Pathway
    # Builder relies on this boundary instead of filtering flattened records.
    canonical_profile_variables(value, minimum=1)
    normalized: dict[str, Any] = {}
    seen: set[str] = set()
    for raw_name, raw_value in value.items():
        name = _required_text(raw_name, label="Agent profile variable name")
        key = name.casefold()
        if key in seen:
            raise AgentGroundingSchemaError(
                f"Duplicate Agent profile variable: {name}"
            )
        seen.add(key)
        normalized[name] = _json_copy(
            raw_value, label=f"Agent profile value {name!r}"
        )
    return _json_copy(normalized, label="Agent profile")


def _variables(value: Any, *, record_index: int) -> list[str]:
    if not isinstance(value, list) or not value:
        raise AgentGroundingSchemaError(
            f"Pathway record {record_index} variables must be a non-empty list"
        )
    output: list[str] = []
    seen: set[str] = set()
    for position, raw_value in enumerate(value, start=1):
        variable = _required_text(
            raw_value,
            label=f"Pathway record {record_index} variable {position}",
        )
        key = variable.casefold()
        if key in seen:
            raise AgentGroundingSchemaError(
                f"Pathway record {record_index} variables must be unique"
            )
        seen.add(key)
        output.append(variable)
    return output


def _group_size(value: Any, *, expected: int, record_index: int) -> int:
    if value is None:
        return expected
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise AgentGroundingSchemaError(
            f"Pathway record {record_index} group_size must equal {expected}"
        )
    return expected


def normalize_agent_pathways(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise AgentGroundingSchemaError(
            "Agent pathways must be a JSON array, null, or omitted"
        )
    if not value:
        return None

    output: list[dict[str, Any]] = []
    for record_index, raw_record in enumerate(value, start=1):
        if not isinstance(raw_record, Mapping):
            raise AgentGroundingSchemaError(
                f"Pathway record {record_index} must be a JSON object"
            )
        item = _json_copy(dict(raw_record), label=f"Pathway record {record_index}")

        # Compatibility records are normalized immediately.
        if "pathway" in item or (
            "pid" in item
            and "mechanism" in item
            and "variables" in item
            and "source_var" not in item
        ):
            variables = _variables(item.get("variables"), record_index=record_index)
            mechanism = _required_text(
                item.get("pathway", item.get("mechanism")),
                label=f"Pathway record {record_index} mechanism",
            )
            _group_size(
                item.get("group_size", item.get("depth")),
                expected=len(variables),
                record_index=record_index,
            )
            compatibility_keys = {
                "id",
                "pid",
                "kind",
                "depth",
                "label",
                "variables",
                "pathway",
                "mechanism",
                "group_size",
            }
            metadata = {
                key: metadata_value
                for key, metadata_value in item.items()
                if key not in compatibility_keys
            }
            if "pathway" in item and "id" in item:
                metadata["id"] = item["id"]
            if len(variables) == 2:
                normalized = {
                    "kind": "edge",
                    "source_var": variables[0],
                    "target_var": variables[1],
                    "mechanism": mechanism,
                    "group_size": 2,
                }
            elif len(variables) >= 3:
                normalized = {
                    "kind": "pathway",
                    "variables": variables,
                    "entries": [{"mechanism": mechanism}],
                    "group_size": len(variables),
                }
            else:
                raise AgentGroundingSchemaError(
                    f"Pathway record {record_index} requires at least two variables"
                )
            normalized.update(metadata)
            output.append(normalized)
            continue

        kind = _required_text(
            item.get("kind"), label=f"Pathway record {record_index} kind"
        ).lower()
        if kind == "edge":
            source = _required_text(
                item.get("source_var"),
                label=f"Pathway record {record_index} source_var",
            )
            target = _required_text(
                item.get("target_var"),
                label=f"Pathway record {record_index} target_var",
            )
            if source.casefold() == target.casefold():
                raise AgentGroundingSchemaError(
                    f"Pathway record {record_index} endpoints must differ"
                )
            mechanism = _required_text(
                item.get("mechanism", item.get("reasoning")),
                label=f"Pathway record {record_index} mechanism",
            )
            _group_size(item.get("group_size"), expected=2, record_index=record_index)
            item.update(
                {
                    "kind": "edge",
                    "source_var": source,
                    "target_var": target,
                    "mechanism": mechanism,
                    "group_size": 2,
                }
            )
            output.append(item)
            continue

        if kind != "pathway":
            raise AgentGroundingSchemaError(
                f"Pathway record {record_index} kind must be 'edge' or 'pathway'"
            )
        variables = _variables(item.get("variables"), record_index=record_index)
        if len(variables) < 3:
            raise AgentGroundingSchemaError(
                f"Pathway record {record_index} kind 'pathway' requires at least three variables"
            )
        _group_size(
            item.get("group_size"),
            expected=len(variables),
            record_index=record_index,
        )
        if "entries" not in item and "reasonings" not in item:
            raise AgentGroundingSchemaError(
                f"Pathway record {record_index} requires entries or reasonings"
            )
        if "entries" in item:
            entries = item.get("entries")
            if not isinstance(entries, list) or not entries:
                raise AgentGroundingSchemaError(
                    f"Pathway record {record_index} entries must be non-empty"
                )
            normalized_entries: list[dict[str, Any]] = []
            for entry_index, raw_entry in enumerate(entries, start=1):
                if not isinstance(raw_entry, Mapping):
                    raise AgentGroundingSchemaError(
                        f"Pathway record {record_index} entry {entry_index} must be an object"
                    )
                entry = _json_copy(
                    dict(raw_entry),
                    label=f"Pathway record {record_index} entry {entry_index}",
                )
                mechanism = _required_text(
                    entry.get("mechanism", entry.get("reasoning")),
                    label=f"Pathway record {record_index} entry {entry_index} mechanism",
                )
                entry["mechanism"] = mechanism
                normalized_entries.append(entry)
            item["entries"] = normalized_entries
        if "reasonings" in item:
            reasonings = item.get("reasonings")
            if not isinstance(reasonings, list) or not reasonings:
                raise AgentGroundingSchemaError(
                    f"Pathway record {record_index} reasonings must be non-empty"
                )
            item["reasonings"] = [
                _required_text(
                    reasoning,
                    label=f"Pathway record {record_index} reasoning {position}",
                )
                for position, reasoning in enumerate(reasonings, start=1)
            ]
        item.update(
            {
                "kind": "pathway",
                "variables": variables,
                "group_size": len(variables),
            }
        )
        output.append(item)
    return _json_copy(output, label="Agent pathways")


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def population_fingerprint(agents: list[dict[str, Any]]) -> str:
    basis = [
        {
            "source_profile_id": agent["source_profile_id"],
            "element_id": agent["element_id"],
            "agent_type": agent["agent_type"],
            "profile": agent["profile"],
        }
        for agent in agents
    ]
    return _canonical_hash(basis)


def manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    payload = dict(manifest)
    payload.pop("manifest_fingerprint", None)
    return _canonical_hash(payload)


def normalize_agent_grounding_manifest(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise AgentGroundingSchemaError("Agent grounding manifest must be an object")
    payload = _json_copy(dict(value), label="Agent grounding manifest")
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise AgentGroundingSchemaError(
            f"schema_version must be {MANIFEST_SCHEMA_VERSION!r}"
        )
    run_id = _required_text(payload.get("run_id"), label="run_id")
    producer_stage = _required_text(
        payload.get("producer_stage"), label="producer_stage"
    )
    if producer_stage not in PRODUCER_STAGES:
        raise AgentGroundingSchemaError(
            "producer_stage must be 'profile_builder' or 'memory_pathway'"
        )
    raw_agents = payload.get("agents")
    if not isinstance(raw_agents, list) or not raw_agents:
        raise AgentGroundingSchemaError("agents must be a non-empty array")

    agents: list[dict[str, Any]] = []
    source_ids: set[int] = set()
    element_ids: set[str] = set()
    for index, raw_agent in enumerate(raw_agents):
        if not isinstance(raw_agent, Mapping):
            raise AgentGroundingSchemaError(f"agents[{index}] must be an object")
        source_id = raw_agent.get("source_profile_id")
        if isinstance(source_id, bool) or not isinstance(source_id, int) or source_id < 0:
            raise AgentGroundingSchemaError(
                f"agents[{index}].source_profile_id must be a non-negative integer"
            )
        element_id = _required_text(
            raw_agent.get("element_id"), label=f"agents[{index}].element_id"
        )
        if source_id in source_ids:
            raise AgentGroundingSchemaError(f"Duplicate source_profile_id: {source_id}")
        if element_id in element_ids:
            raise AgentGroundingSchemaError(f"Duplicate element_id: {element_id}")
        source_ids.add(source_id)
        element_ids.add(element_id)
        agents.append(
            {
                "source_profile_id": source_id,
                "element_id": element_id,
                "agent_type": normalize_agent_type(raw_agent.get("agent_type")),
                "profile": validate_agent_profile(raw_agent.get("profile")),
                "pathways": normalize_agent_pathways(raw_agent.get("pathways")),
            }
        )

    actual_population_fingerprint = population_fingerprint(agents)
    supplied_population_fingerprint = payload.get("population_fingerprint")
    if supplied_population_fingerprint not in (None, actual_population_fingerprint):
        raise AgentGroundingSchemaError(
            "population_fingerprint does not match the ordered Agent population"
        )
    source_fingerprint = payload.get("source_manifest_fingerprint")
    if source_fingerprint is not None:
        source_fingerprint = _required_text(
            source_fingerprint, label="source_manifest_fingerprint"
        )
    normalized = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "producer_stage": producer_stage,
        "population_fingerprint": actual_population_fingerprint,
        "source_manifest_fingerprint": source_fingerprint,
        "agents": agents,
    }
    normalized["manifest_fingerprint"] = manifest_fingerprint(normalized)
    supplied_manifest_fingerprint = payload.get("manifest_fingerprint")
    if supplied_manifest_fingerprint not in (None, normalized["manifest_fingerprint"]):
        raise AgentGroundingSchemaError(
            "manifest_fingerprint does not match the manifest content"
        )
    return _json_copy(normalized, label="Agent grounding manifest")


def build_agent_grounding_manifest(
    *, run_id: str, producer_stage: str, agents: list[dict[str, Any]],
    source_manifest_fingerprint: str | None = None,
) -> dict[str, Any]:
    return normalize_agent_grounding_manifest(
        {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "run_id": run_id,
            "producer_stage": producer_stage,
            "source_manifest_fingerprint": source_manifest_fingerprint,
            "agents": agents,
        }
    )


def load_agent_grounding_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    try:
        payload = load_json(manifest_path, expected_type=dict)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        raise AgentGroundingSchemaError(
            f"Failed to read Agent grounding manifest {manifest_path}: {exc}"
        ) from exc
    return normalize_agent_grounding_manifest(payload)


def write_agent_grounding_manifest(path: str | Path, manifest: Any) -> Path:
    normalized = normalize_agent_grounding_manifest(manifest)
    return atomic_write_json(Path(path), normalized).path


__all__ = [
    "AgentGroundingSchemaError",
    "MANIFEST_SCHEMA_VERSION",
    "build_agent_grounding_manifest",
    "load_agent_grounding_manifest",
    "manifest_fingerprint",
    "normalize_agent_grounding_manifest",
    "normalize_agent_pathways",
    "normalize_agent_type",
    "population_fingerprint",
    "validate_agent_profile",
    "write_agent_grounding_manifest",
]
