"""Strict active-run boundary and shared read index for Reflection pages."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any

from reflection_engine.Reflection_engine_main.reflection_measurement import (
    V3_TABLE_SCHEMA_VERSION,
    validate_reflection_measurement,
)


RESULT_SCHEMA = "reflection_descriptive_results"


class UnsupportedReflectionError(ValueError):
    """Raised when UI state is not one internally consistent current run."""


def typed_identity_token(value: Any) -> str:
    """Return a stable token that preserves a JSON scalar's Python type."""

    if isinstance(value, (Mapping, list, tuple)) or value is None:
        raise UnsupportedReflectionError("Agent IDs must be non-null JSON scalars")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise UnsupportedReflectionError(
            "Agent IDs must be finite JSON scalars"
        ) from exc
    return f"{type(value).__name__}:{encoded}"


def display_identity(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise UnsupportedReflectionError(
            "Identity values must be finite JSON scalars"
        ) from exc


def evidence_family_label(normalized_family: Any) -> str:
    """Map the persisted normalized evidence family to UI vocabulary."""

    family = str(normalized_family or "").strip().casefold()
    labels = {
        "surroundings": "Surroundings",
        "memory": "Memory",
        "profile": "Profile",
        "pathway": "Pathway",
    }
    return labels.get(family, "Evidence")


def _rows(value: Any, label: str) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise UnsupportedReflectionError(f"{label} must be an array")
    output: list[Mapping[str, Any]] = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise UnsupportedReflectionError(f"{label}[{index}] must be an object")
        output.append(row)
    return tuple(output)


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
    field: str,
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field) or "")].append(row)
    return {key: tuple(value) for key, value in grouped.items()}


def _unique_rows(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    label: str,
) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        identity = str(row.get(field) or "").strip()
        if not identity:
            raise UnsupportedReflectionError(f"{label} identity is required")
        if identity in output:
            raise UnsupportedReflectionError(
                f"duplicate {label} identity {identity!r}"
            )
        output[identity] = row
    return output


@dataclass(frozen=True)
class MeasurementViewIndex:
    """One reusable set of lookups over a frozen Reflection measurement."""

    measurement: Mapping[str, Any]
    observations: tuple[Mapping[str, Any], ...]
    observations_by_id: Mapping[str, Mapping[str, Any]]
    observations_by_type: Mapping[str, tuple[Mapping[str, Any], ...]]
    observations_by_selection: Mapping[
        tuple[str, str, int], tuple[Mapping[str, Any], ...]
    ]
    tables: Mapping[str, tuple[Mapping[str, Any], ...]]
    provenance: Mapping[str, tuple[Mapping[str, Any], ...]]
    evidence_by_id: Mapping[str, Mapping[str, Any]]
    evidence_by_observation: Mapping[str, tuple[Mapping[str, Any], ...]]
    signals_by_observation: Mapping[str, tuple[Mapping[str, Any], ...]]
    spans_by_signal: Mapping[str, tuple[Mapping[str, Any], ...]]
    occurrences_by_signal: Mapping[str, tuple[Mapping[str, Any], ...]]
    chain_steps_by_id: Mapping[str, Mapping[str, Any]]
    chain_steps_by_observation: Mapping[str, tuple[Mapping[str, Any], ...]]
    profiles_by_observation: Mapping[str, Mapping[str, Any]]
    harness_by_decision_context: Mapping[
        str, tuple[Mapping[str, Any], ...]
    ]
    dockings_by_id: Mapping[str, Mapping[str, Any]]
    dockings_by_agent: Mapping[str, tuple[Mapping[str, Any], ...]]
    cohort_slots_by_id: Mapping[str, tuple[Mapping[str, Any], ...]]
    action_distributions_by_cohort: Mapping[
        str, tuple[Mapping[str, Any], ...]
    ]

    @classmethod
    def build(
        cls,
        measurement: Mapping[str, Any],
        *,
        validate: bool = False,
        result: Mapping[str, Any] | None = None,
    ) -> "MeasurementViewIndex":
        frozen: Mapping[str, Any] = (
            validate_reflection_measurement(measurement)
            if validate
            else measurement
        )
        if not isinstance(frozen, Mapping):
            raise UnsupportedReflectionError("measurement must be an object")
        observations = _rows(frozen.get("observations"), "measurement.observations")
        observations_by_id = _unique_rows(
            observations, "observation_id", "observation"
        )
        by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        by_selection: dict[
            tuple[str, str, int], list[Mapping[str, Any]]
        ] = defaultdict(list)
        for row in observations:
            agent_type_id = str(row.get("agent_type_id") or "")
            context = row.get("context")
            if not isinstance(context, Mapping):
                raise UnsupportedReflectionError("observation.context must be an object")
            decision_point = context.get("decision_point")
            if isinstance(decision_point, bool) or not isinstance(decision_point, int):
                raise UnsupportedReflectionError(
                    "observation.context.decision_point must be an integer"
                )
            token = typed_identity_token(row.get("agent_id"))
            by_type[agent_type_id].append(row)
            by_selection[(agent_type_id, token, decision_point)].append(row)

        raw_tables = frozen.get("tables")
        raw_provenance = frozen.get("provenance")
        if not isinstance(raw_tables, Mapping) or not isinstance(raw_provenance, Mapping):
            raise UnsupportedReflectionError(
                "measurement tables and provenance must be objects"
            )
        tables = {
            str(name): _rows(value, f"measurement.tables.{name}")
            for name, value in raw_tables.items()
        }
        provenance = {
            str(name): _rows(value, f"measurement.provenance.{name}")
            for name, value in raw_provenance.items()
        }
        evidence = provenance.get("evidence_catalog_table", ())
        signals = tables.get("low_level_signal_table", ())
        spans = tables.get("source_span_table", ())
        occurrences = tables.get("signal_occurrence_table", ())
        chain_steps = provenance.get("chain_step_table", ())
        profiles = tables.get("observation_profile_table", ())
        harness = provenance.get("harness_trace_table", ())
        dockings = provenance.get("docking_protocol_table", ())
        chain_steps_by_observation = _group_rows(chain_steps, "answer_unit_id")
        chain_steps_by_observation = {
            observation_id: tuple(
                sorted(
                    rows,
                    key=lambda row: int(row.get("chain_position", 0) or 0),
                )
            )
            for observation_id, rows in chain_steps_by_observation.items()
        }
        dockings_by_agent_lists: dict[
            str, list[Mapping[str, Any]]
        ] = defaultdict(list)
        for row in dockings:
            payload = row.get("payload")
            if not isinstance(payload, Mapping):
                raise UnsupportedReflectionError(
                    "docking_protocol_table payload must be an object"
                )
            if set(payload) != {
                "sender_id",
                "receiver_id",
                "element_type",
                "content",
                "narrative",
            }:
                raise UnsupportedReflectionError(
                    "DockingProtocol payload fields are invalid"
                )
            participant_tokens = {
                typed_identity_token(payload.get("sender_id")),
                typed_identity_token(payload.get("receiver_id")),
            }
            for token in participant_tokens:
                dockings_by_agent_lists[token].append(row)

        cohort_slots_by_id: dict[str, tuple[Mapping[str, Any], ...]] = {}
        action_distributions_by_cohort: dict[
            str, tuple[Mapping[str, Any], ...]
        ] = {}
        cohort_results = (result or {}).get("cohort_results")
        if cohort_results is not None:
            if not isinstance(cohort_results, Mapping):
                raise UnsupportedReflectionError(
                    "reflection result cohort_results must be an object"
                )
            for type_result in cohort_results.values():
                if not isinstance(type_result, Mapping):
                    raise UnsupportedReflectionError(
                        "reflection result agent-type result must be an object"
                    )
                catalog = type_result.get("cohort_catalog")
                if not isinstance(catalog, Mapping):
                    raise UnsupportedReflectionError(
                        "reflection result cohort_catalog must be an object"
                    )
                for cohort_id, cohort in catalog.items():
                    identity = str(cohort_id)
                    if identity in cohort_slots_by_id:
                        raise UnsupportedReflectionError(
                            f"duplicate cohort identity {identity!r}"
                        )
                    if not isinstance(cohort, Mapping):
                        raise UnsupportedReflectionError(
                            "reflection result cohort must be an object"
                        )
                    raw_ids = cohort.get("observation_ids")
                    if not isinstance(raw_ids, list):
                        raise UnsupportedReflectionError(
                            "reflection result cohort observation_ids must be an array"
                        )
                    slots: list[Mapping[str, Any]] = []
                    for raw_observation_id in raw_ids:
                        observation_id = str(raw_observation_id)
                        observation = observations_by_id.get(observation_id)
                        if observation is None:
                            raise UnsupportedReflectionError(
                                "reflection cohort refers to an unknown observation"
                            )
                        action = observation.get("realised_action")
                        context = observation.get("context")
                        if not isinstance(action, Mapping) or not isinstance(
                            context, Mapping
                        ):
                            raise UnsupportedReflectionError(
                                "reflection observation action/context is incomplete"
                            )
                        agent_id = observation.get("agent_id")
                        slots.append(
                            {
                                "observation_id": observation_id,
                                "agent_id": agent_id,
                                "agent_token": typed_identity_token(agent_id),
                                "agent_label": display_identity(agent_id),
                                "action_space_id": str(
                                    action.get("action_space_id") or ""
                                ),
                                "action_key": str(action.get("key") or ""),
                                "action_label": str(
                                    action.get("label") or action.get("key") or ""
                                ),
                                "tick": str(context.get("tick", "—")),
                            }
                        )
                    cohort_slots_by_id[identity] = tuple(
                        sorted(
                            slots,
                            key=lambda row: (
                                str(row["agent_token"]),
                                str(row["observation_id"]),
                            ),
                        )
                    )
                for row in _rows(
                    type_result.get("action_distributions"),
                    "reflection result action_distributions",
                ):
                    cohort_id = str(row.get("cohort_id") or "")
                    existing = list(
                        action_distributions_by_cohort.get(cohort_id, ())
                    )
                    existing.append(row)
                    action_distributions_by_cohort[cohort_id] = tuple(existing)
        return cls(
            measurement=frozen,
            observations=observations,
            observations_by_id=observations_by_id,
            observations_by_type={
                key: tuple(value) for key, value in by_type.items()
            },
            observations_by_selection={
                key: tuple(value) for key, value in by_selection.items()
            },
            tables=tables,
            provenance=provenance,
            evidence_by_id=_unique_rows(evidence, "evidence_ref_id", "evidence"),
            evidence_by_observation=_group_rows(evidence, "answer_unit_id"),
            signals_by_observation=_group_rows(signals, "observation_id"),
            spans_by_signal=_group_rows(spans, "signal_id"),
            occurrences_by_signal=_group_rows(occurrences, "signal_id"),
            chain_steps_by_id=_unique_rows(
                chain_steps, "chain_step_id", "chain step"
            ),
            chain_steps_by_observation=chain_steps_by_observation,
            profiles_by_observation=_unique_rows(
                profiles, "observation_id", "observation profile"
            ) if profiles else {},
            harness_by_decision_context=_group_rows(
                harness, "decision_context_id"
            ),
            dockings_by_id=_unique_rows(
                dockings, "docking_id", "docking protocol"
            ),
            dockings_by_agent={
                token: tuple(rows)
                for token, rows in dockings_by_agent_lists.items()
            },
            cohort_slots_by_id=cohort_slots_by_id,
            action_distributions_by_cohort=action_distributions_by_cohort,
        )

    def selected_observations(
        self,
        agent_type_id: str,
        agent_token: str,
        decision_point: int,
    ) -> tuple[Mapping[str, Any], ...]:
        return self.observations_by_selection.get(
            (agent_type_id, agent_token, decision_point), ()
        )


def coerce_measurement_index(
    value: Mapping[str, Any] | MeasurementViewIndex,
) -> MeasurementViewIndex:
    if isinstance(value, MeasurementViewIndex):
        return value
    return MeasurementViewIndex.build(value)


def validate_reflection_result(
    result: Mapping[str, Any],
    measurement: Mapping[str, Any],
    *,
    detach: bool = True,
) -> Mapping[str, Any]:
    if not isinstance(result, Mapping):
        raise UnsupportedReflectionError("reflection result must be an object")
    detached = (json.loads(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
    ) if detach else result)
    expected = {
        "schema": RESULT_SCHEMA,
        "table_schema": V3_TABLE_SCHEMA_VERSION,
        "run_id": measurement.get("run_id"),
        "measurement_sha256": measurement.get("measurement_sha256"),
        "status": "complete",
    }
    for field, value in expected.items():
        if detached.get(field) != value:
            raise UnsupportedReflectionError(
                f"reflection result {field} does not match the active measurement"
            )
    if not isinstance(detached.get("cohort_results"), dict):
        raise UnsupportedReflectionError("reflection result cohort_results are required")
    if not isinstance(detached.get("tables"), dict):
        raise UnsupportedReflectionError("reflection result tables are required")
    return detached


@dataclass(frozen=True)
class ActiveReflectionView:
    """Atomically validated result, measurement, identity, and shared index."""

    result: Mapping[str, Any]
    measurement: Mapping[str, Any]
    run_id: str
    measurement_sha256: str
    index: MeasurementViewIndex

    @classmethod
    def build(
        cls,
        result: Mapping[str, Any],
        measurement: Mapping[str, Any],
        *,
        prevalidated_measurement: bool = False,
        detach_result: bool = True,
    ) -> "ActiveReflectionView":
        try:
            frozen = measurement if prevalidated_measurement else validate_reflection_measurement(measurement)
        except (TypeError, ValueError) as exc:
            raise UnsupportedReflectionError("Unsupported reflection measurement") from exc
        validated_result = validate_reflection_result(result, frozen, detach=detach_result)
        return cls(
            result=validated_result,
            measurement=frozen,
            run_id=str(frozen["run_id"]),
            measurement_sha256=str(frozen["measurement_sha256"]),
            index=MeasurementViewIndex.build(frozen, result=validated_result),
        )


__all__ = [
    "ActiveReflectionView",
    "MeasurementViewIndex",
    "RESULT_SCHEMA",
    "UnsupportedReflectionError",
    "coerce_measurement_index",
    "display_identity",
    "evidence_family_label",
    "typed_identity_token",
    "validate_reflection_result",
]
