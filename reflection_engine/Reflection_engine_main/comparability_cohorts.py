"""Deterministic exact-stratification cohorts for Reflection observations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    INDEX_SCHEMA_VERSION,
)


COHORT_SCHEMA_VERSION = "reflection_comparison_cohorts.v1"
COHORT_ID_DIGEST_LENGTH = 24
MINIMUM_OPERATIONAL_OBSERVATION_COUNT = 4

CONTROL_FIELDS = (
    "agent_type",
    "decision_point",
    "abm_colour",
    "contacted_before_decision",
    "routed_task_id",
    "action_space_id",
)

DEFAULT_COMPARABILITY_CONTROLS: dict[str, bool] = {
    "agent_type": True,
    "decision_point": True,
    "abm_colour": True,
    "contacted_before_decision": False,
    "routed_task_id": True,
    "action_space_id": True,
}


class ComparabilityCohortError(ValueError):
    """Raised when a comparability index cannot form auditable cohorts."""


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
        raise ComparabilityCohortError(
            "comparability cohort input must be finite JSON"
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
        raise ComparabilityCohortError(
            "cohort identity signature must be finite JSON"
        ) from exc


def _sha256_hex(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ComparabilityCohortError(f"{field_name} must be non-empty text")
    return value.strip()


def normalize_comparability_controls(
    controls: Mapping[str, Any] | None,
) -> dict[str, bool]:
    """Validate and return the complete six-control Boolean configuration."""

    if controls is None:
        return dict(DEFAULT_COMPARABILITY_CONTROLS)
    if not isinstance(controls, Mapping):
        raise ComparabilityCohortError("controls must be an object")
    actual = set(controls)
    expected = set(CONTROL_FIELDS)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected: " + ", ".join(unexpected))
        raise ComparabilityCohortError(
            "controls must define exactly the six comparability fields ("
            + "; ".join(details)
            + ")"
        )
    output: dict[str, bool] = {}
    for field in CONTROL_FIELDS:
        value = controls[field]
        if not isinstance(value, bool):
            raise ComparabilityCohortError(f"controls.{field} must be Boolean")
        output[field] = value
    return output


def _observed(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return True


def _stable_values(rows: list[dict[str, Any]], field: str) -> list[Any]:
    values: dict[bytes, Any] = {}
    for row in rows:
        value = row.get(field)
        if not _observed(value):
            continue
        values.setdefault(_canonical_json_bytes(value), _json_copy(value))
    return [values[key] for key in sorted(values)]


def _cohort_record(
    cohort_id: str,
    digest: str,
    signature: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    observation_ids = sorted(str(row["observation_id"]) for row in rows)
    agent_tokens = {
        _canonical_json_bytes(row["agent_id"]): _json_copy(row["agent_id"])
        for row in rows
    }
    decision_context_ids = sorted(
        {str(row["decision_context_id"]) for row in rows}
    )
    return {
        "cohort_id": cohort_id,
        "signature_sha256": digest,
        "algorithm": "comparison_cohort_identity.v1",
        "enabled_values": _json_copy(signature["enabled_values"]),
        "observation_count": len(rows),
        "distinct_agent_count": len(agent_tokens),
        "decision_context_count": len(decision_context_ids),
        "operational_size_status": (
            "eligible"
            if len(rows) >= MINIMUM_OPERATIONAL_OBSERVATION_COUNT
            else "insufficient_observations"
        ),
        "observation_ids": observation_ids,
        "agent_ids": [agent_tokens[key] for key in sorted(agent_tokens)],
        "decision_context_ids": decision_context_ids,
        "agent_types": _stable_values(rows, "agent_type"),
        "decision_points": _stable_values(rows, "decision_point"),
        "ticks": _stable_values(rows, "tick"),
        "abm_colours": _stable_values(rows, "abm_colour"),
        "contacted_before_decision_values": _stable_values(
            rows, "contacted_before_decision"
        ),
        "full_task_ids": _stable_values(rows, "full_task_id"),
        "routed_task_ids": _stable_values(rows, "routed_task_id"),
        "action_space_ids": _stable_values(rows, "action_space_id"),
        "source_answer_slot_ids": _stable_values(
            rows, "source_answer_slot_id"
        ),
    }


def build_comparison_cohorts(
    comparability_index: Mapping[str, Any],
    controls: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign exact AND-matched observations to deterministic cohorts."""

    detached = _json_copy(comparability_index)
    if not isinstance(detached, dict):
        raise ComparabilityCohortError("comparability_index must be an object")
    if detached.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ComparabilityCohortError(
            f"comparability_index must use {INDEX_SCHEMA_VERSION!r}"
        )
    run_id = _required_text(detached.get("run_id"), "comparability_index.run_id")
    observations = detached.get("observations")
    if not isinstance(observations, list):
        raise ComparabilityCohortError(
            "comparability_index.observations must be an array"
        )
    selected = normalize_comparability_controls(controls)
    enabled_fields = [field for field in CONTROL_FIELDS if selected[field]]

    eligible_by_signature: dict[bytes, list[dict[str, Any]]] = {}
    signatures: dict[bytes, dict[str, Any]] = {}
    ineligible: list[dict[str, Any]] = []
    seen_observation_ids: set[str] = set()
    for index, raw_observation in enumerate(observations):
        if not isinstance(raw_observation, dict):
            raise ComparabilityCohortError(
                f"comparability_index.observations[{index}] must be an object"
            )
        observation = dict(raw_observation)
        observation_id = _required_text(
            observation.get("observation_id"),
            f"comparability_index.observations[{index}].observation_id",
        )
        if observation_id in seen_observation_ids:
            raise ComparabilityCohortError(
                f"duplicate observation identity {observation_id!r}"
            )
        seen_observation_ids.add(observation_id)
        missing_fields = [
            field for field in enabled_fields if not _observed(observation.get(field))
        ]
        if missing_fields:
            ineligible.append(
                {
                    "observation_id": observation_id,
                    "decision_context_id": observation.get("decision_context_id"),
                    "task_id": observation.get("task_id"),
                    "agent_id": _json_copy(observation.get("agent_id")),
                    "agent_type": observation.get("agent_type"),
                    "decision_point": observation.get("decision_point"),
                    "tick": observation.get("tick"),
                    "abm_colour": observation.get("abm_colour"),
                    "contacted_before_decision": observation.get(
                        "contacted_before_decision"
                    ),
                    "full_task_id": observation.get("full_task_id"),
                    "routed_task_id": observation.get("routed_task_id"),
                    "action_space_id": observation.get("action_space_id"),
                    "source_answer_slot_id": observation.get(
                        "source_answer_slot_id"
                    ),
                    "missing_enabled_fields": missing_fields,
                    "reason": "missing enabled comparability value",
                }
            )
            continue

        signature = {
            "algorithm": "comparison_cohort_identity.v1",
            "run_id": run_id,
            "controls": selected,
            "enabled_values": {
                field: _json_copy(observation[field]) for field in enabled_fields
            },
        }
        signature_key = _canonical_json_bytes(signature)
        signatures.setdefault(signature_key, signature)
        eligible_by_signature.setdefault(signature_key, []).append(observation)

    cohort_catalog: dict[str, dict[str, Any]] = {}
    memberships: list[dict[str, Any]] = []
    digest_by_id: dict[str, str] = {}
    for signature_key in sorted(eligible_by_signature):
        signature = signatures[signature_key]
        digest = _sha256_hex(signature)
        cohort_id = f"COH_{digest[:COHORT_ID_DIGEST_LENGTH]}"
        previous = digest_by_id.setdefault(cohort_id, digest)
        if previous != digest:
            raise ComparabilityCohortError(
                f"truncated cohort identity collision for {cohort_id}"
            )
        rows = sorted(
            eligible_by_signature[signature_key],
            key=lambda row: str(row["observation_id"]),
        )
        cohort_catalog[cohort_id] = _cohort_record(
            cohort_id, digest, signature, rows
        )
        memberships.extend(
            {
                "observation_id": row["observation_id"],
                "decision_context_id": row["decision_context_id"],
                "task_id": row["task_id"],
                "agent_id": _json_copy(row["agent_id"]),
                "agent_type": row["agent_type"],
                "decision_point": row["decision_point"],
                "tick": row["tick"],
                "abm_colour": row.get("abm_colour"),
                "contacted_before_decision": row[
                    "contacted_before_decision"
                ],
                "full_task_id": row["full_task_id"],
                "routed_task_id": row["routed_task_id"],
                "action_space_id": row["action_space_id"],
                "source_answer_slot_id": row["source_answer_slot_id"],
                "cohort_id": cohort_id,
                "enabled_values": _json_copy(signature["enabled_values"]),
            }
            for row in rows
        )

    ordered_catalog = {
        cohort_id: cohort_catalog[cohort_id]
        for cohort_id in sorted(cohort_catalog)
    }
    memberships.sort(key=lambda row: str(row["observation_id"]))
    ineligible.sort(key=lambda row: str(row["observation_id"]))
    distinct_agents = {
        _canonical_json_bytes(row["agent_id"])
        for rows in eligible_by_signature.values()
        for row in rows
    }
    return _json_copy(
        {
            "schema_version": COHORT_SCHEMA_VERSION,
            "run_id": run_id,
            "controls": selected,
            "counts": {
                "observation_count": len(observations),
                "eligible_observation_count": len(memberships),
                "ineligible_observation_count": len(ineligible),
                "distinct_eligible_agent_count": len(distinct_agents),
                "cohort_count": len(ordered_catalog),
                "singleton_cohort_count": sum(
                    record["observation_count"] == 1
                    for record in ordered_catalog.values()
                ),
                "insufficient_size_cohort_count": sum(
                    record["observation_count"]
                    < MINIMUM_OPERATIONAL_OBSERVATION_COUNT
                    for record in ordered_catalog.values()
                ),
                "minimum_operational_observation_count": (
                    MINIMUM_OPERATIONAL_OBSERVATION_COUNT
                ),
            },
            "cohort_catalog": ordered_catalog,
            "observation_memberships": memberships,
            "ineligible_observations": ineligible,
        }
    )


__all__ = [
    "COHORT_SCHEMA_VERSION",
    "CONTROL_FIELDS",
    "DEFAULT_COMPARABILITY_CONTROLS",
    "MINIMUM_OPERATIONAL_OBSERVATION_COUNT",
    "ComparabilityCohortError",
    "build_comparison_cohorts",
    "normalize_comparability_controls",
]
