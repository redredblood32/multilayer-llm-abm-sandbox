"""Build a wide, regression-ready CSV from one frozen Reflection measurement."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Iterable

from reflection_engine.Reflection_engine_main.comparability_ingestion import (
    extract_reflection_payload,
)


FIXED_COLUMNS = (
    "simulation_run_id",
    "reflection_run_id",
    "observation_id",
    "agent_id",
    "agent_type_id",
    "agent_type",
    "decision_context_id",
    "decision_point",
    "simulation_tick",
    "task_id",
    "task_ordinal",
    "task_title",
    "routed_task_id",
    "action_space_id",
    "action_key",
    "action_label",
    "abm_colour",
    "contacted_before_decision",
    "reflection_profile_status",
)

_FORMULA_PREFIXES = ("=", "+", "-", "@")
_STATE_SOURCE_ORDER = {"abm": 0, "network": 1}

StateKey = tuple[str, str]
SignalKey = tuple[str, str, str]
ThemeKey = tuple[str, str]


@dataclass(frozen=True)
class ReflectionRegressionCsv:
    """One deterministic CSV export and its user-facing summary metadata."""

    content: bytes
    file_name: str
    row_count: int
    column_count: int
    state_predictor_count: int
    signal_predictor_count: int
    theme_predictor_count: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ReflectionRegressionTable:
    """Typed source rows shared by CSV and Excel, before CSV text escaping."""

    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    state_predictor_count: int
    signal_predictor_count: int
    theme_predictor_count: int
    warnings: tuple[str, ...]
    predictor_definitions: dict[str, str]
    predictor_agent_types: dict[str, str]
    state_predictor_sources: dict[str, tuple[str, str]]


def build_reflection_regression_table(
    *,
    reflection_run_id: str,
    uploaded_json: Mapping[str, Any],
    measurement: Mapping[str, Any] | None,
    predictor_catalogue=None,
) -> ReflectionRegressionTable:
    """Return typed observation-level predictors without serializing values."""

    if not isinstance(uploaded_json, Mapping):
        raise TypeError("uploaded_json must be an object.")
    frozen = _measurement_parts(measurement)
    payload, _source_schema = extract_reflection_payload(uploaded_json)
    simulation_run_id = _required_text(payload.get("run_id"), "Simulation run ID")
    measurement_run_id = _required_text(
        frozen.get("run_id"), "Reflection measurement run ID"
    )
    if simulation_run_id != measurement_run_id:
        raise ValueError(
            "Reflection measurement and Simulation payload run IDs do not match."
        )

    warnings: set[str] = set()
    source_tasks, states_by_context, state_keys = _source_indexes(payload, warnings)
    observations = _observation_rows(frozen)
    profiles = _profile_index(frozen)
    signal_labels, signals_by_observation = _signal_index(frozen)
    theme_labels, theme_presence = _theme_index(frozen, profiles, observations)
    if predictor_catalogue is not None:
        state_keys.update(predictor_catalogue['states'])
        signal_labels.update(predictor_catalogue['signals'])
        theme_labels.update(predictor_catalogue['themes'])

    state_headers = _state_headers(state_keys)
    signal_headers = _signal_headers(signal_labels)
    theme_headers = _theme_headers(theme_labels)
    dynamic_headers = [
        *(state_headers[key] for key in _sorted_state_keys(state_keys)),
        *(signal_headers[key] for key in _sorted_signal_keys(signal_labels)),
        *(theme_headers[key] for key in _sorted_theme_keys(theme_labels)),
    ]
    if len(dynamic_headers) != len(set(dynamic_headers)):
        raise ValueError("Regression predictor column names are not unique.")

    rows: list[dict[str, Any]] = []
    for observation in observations:
        observation_id = _required_text(
            observation.get("observation_id"), "observation_id"
        )
        context = _required_mapping(
            observation.get("context"), f"Observation {observation_id} context"
        )
        action = _required_mapping(
            observation.get("realised_action"),
            f"Observation {observation_id} realised_action",
        )
        source_task = source_tasks.get(observation_id)
        if source_task is None:
            raise ValueError(
                f"Observation {observation_id!r} does not resolve to a completed "
                "Simulation task."
            )
        agent_type_id = _required_text(
            observation.get("agent_type_id"),
            f"Observation {observation_id} agent_type_id",
        )
        profile = profiles.get(observation_id)
        if profile is None:
            raise ValueError(
                f"Observation {observation_id!r} has no Reflection profile."
            )
        profile_status = str(profile.get("profile_status") or "").strip()
        decision_context_id = _required_text(
            context.get("decision_context_id"),
            f"Observation {observation_id} decision_context_id",
        )
        present_signals = signals_by_observation.get(observation_id, set())
        row: dict[str, Any] = {
            "simulation_run_id": simulation_run_id,
            "reflection_run_id": str(reflection_run_id),
            "observation_id": observation_id,
            "agent_id": observation.get("agent_id"),
            "agent_type_id": agent_type_id,
            "agent_type": observation.get("agent_type"),
            "decision_context_id": decision_context_id,
            "decision_point": context.get("decision_point"),
            "simulation_tick": context.get("tick"),
            "task_id": context.get("task_id"),
            "task_ordinal": source_task.get("task_ordinal"),
            "task_title": context.get("task_title"),
            "routed_task_id": context.get("routed_task_id"),
            "action_space_id": action.get("action_space_id"),
            "action_key": action.get("key"),
            "action_label": action.get("label"),
            "abm_colour": context.get("abm_colour"),
            "contacted_before_decision": context.get(
                "contacted_before_decision"
            ),
            "reflection_profile_status": profile_status,
        }
        decision_states = states_by_context.get(decision_context_id, {})
        for state_key in _sorted_state_keys(state_keys):
            row[state_headers[state_key]] = decision_states.get(state_key)
        for signal_key in _sorted_signal_keys(signal_labels):
            row[signal_headers[signal_key]] = (
                1
                if signal_key in present_signals
                else 0
                if signal_key[0] == agent_type_id
                else None
            )
        for theme_key in _sorted_theme_keys(theme_labels):
            if theme_key[0] != agent_type_id or profile_status != "frozen":
                value = None
            else:
                value = 1 if theme_presence[(observation_id, theme_key[1])] else 0
            row[theme_headers[theme_key]] = value
        rows.append(row)

    fieldnames = [*FIXED_COLUMNS, *dynamic_headers]
    return ReflectionRegressionTable(
        columns=tuple(fieldnames), rows=tuple(rows),
        state_predictor_count=len(state_headers),
        signal_predictor_count=len(signal_headers),
        theme_predictor_count=len(theme_headers),
        warnings=tuple(sorted(warnings, key=str.casefold)),
        predictor_definitions={
            **{header: f"Recorded {key[0].upper()} state at {key[1]}. Units are not supplied." for key, header in state_headers.items()},
            **{header: f"Presence of low-level label '{key[1]}' with direction '{key[2]}' for {signal_labels[key]}." for key, header in signal_headers.items()},
            **{header: f"Presence of high-level theme '{theme_labels[key][1]}' for {theme_labels[key][0]}." for key, header in theme_headers.items()},
        },
        predictor_agent_types={
            **{header: key[0] for key, header in signal_headers.items()},
            **{header: key[0] for key, header in theme_headers.items()},
        },
        state_predictor_sources={header: key for key, header in state_headers.items()},
    )


def build_reflection_regression_csv(
    *, reflection_run_id: str, uploaded_json: Mapping[str, Any],
    measurement: Mapping[str, Any] | None,
) -> ReflectionRegressionCsv:
    """Keep the existing CSV interface and escaping rules unchanged."""
    table = build_reflection_regression_table(
        reflection_run_id=reflection_run_id, uploaded_json=uploaded_json,
        measurement=measurement,
    )
    rows, fieldnames = table.rows, table.columns
    warnings = set(table.warnings)
    payload, _ = extract_reflection_payload(uploaded_json)
    simulation_run_id = payload["run_id"]
    content = _write_csv(rows, fieldnames, warnings)
    filename = (
        "reflection_regression_data_"
        f"{_safe_filename_part(simulation_run_id)}_"
        f"{_safe_filename_part(str(reflection_run_id))}.csv"
    )
    return ReflectionRegressionCsv(
        content=content,
        file_name=filename,
        row_count=len(rows),
        column_count=len(fieldnames),
        state_predictor_count=table.state_predictor_count,
        signal_predictor_count=table.signal_predictor_count,
        theme_predictor_count=table.theme_predictor_count,
        warnings=tuple(sorted(warnings, key=str.casefold)),
    )


def _measurement_parts(
    measurement: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(measurement, Mapping):
        raise ValueError("Reflection export requires its frozen measurement.")
    frozen = dict(measurement)
    if frozen.get("schema") != "reflection_measurement":
        raise ValueError("Reflection export requires a current frozen measurement.")
    if not isinstance(frozen.get("observations"), list) or not isinstance(
        frozen.get("tables"), Mapping
    ):
        raise ValueError("Reflection measurement is incomplete.")
    required_tables = {
        "low_level_signal_table",
        "high_level_category_table",
        "category_presence_table",
        "observation_profile_table",
    }
    missing = sorted(required_tables - set(frozen["tables"]))
    if missing:
        raise ValueError(
            "Reflection measurement is missing required tables: "
            + ", ".join(missing)
            + "."
        )
    return frozen


def _source_indexes(
    payload: Mapping[str, Any], warnings: set[str]
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[StateKey, Any]],
    set[StateKey],
]:
    agents = payload.get("agents")
    if not isinstance(agents, list):
        raise ValueError("Simulation payload agents must be an array.")
    tasks: dict[str, dict[str, Any]] = {}
    states_by_context: dict[str, dict[StateKey, Any]] = {}
    state_keys: set[StateKey] = set()
    state_types: dict[StateKey, set[str]] = defaultdict(set)
    for raw_agent in agents:
        agent = _required_mapping(raw_agent, "Simulation agent")
        decisions = agent.get("decisions")
        if not isinstance(decisions, list):
            raise ValueError("Simulation agent decisions must be an array.")
        for raw_decision in decisions:
            decision = _required_mapping(raw_decision, "Simulation decision")
            context_id = _required_text(
                decision.get("decision_context_id"), "decision_context_id"
            )
            if context_id in states_by_context:
                raise ValueError(
                    f"Duplicate Simulation decision context {context_id!r}."
                )
            decision_states: dict[StateKey, Any] = {}
            surroundings = decision.get("surroundings", [])
            if surroundings is None:
                surroundings = []
            if not isinstance(surroundings, list):
                raise ValueError(
                    f"Decision {context_id!r} surroundings must be an array."
                )
            for index, raw_state in enumerate(surroundings, start=1):
                state = _required_mapping(
                    raw_state,
                    f"Decision {context_id} surroundings[{index}]",
                )
                source = str(state.get("source") or "").strip().casefold()
                if source not in _STATE_SOURCE_ORDER:
                    warnings.add(
                        f"Decision {context_id}: omitted surroundings value "
                        f"{index} with unsupported source {source or '<blank>'!r}."
                    )
                    continue
                path = str(state.get("path") or "").strip()
                if not path:
                    warnings.add(
                        f"Decision {context_id}: omitted {source.upper()} "
                        "surroundings value with no path."
                    )
                    continue
                value = state.get("value")
                state_key = (source, path)
                if value is None:
                    continue
                if not _is_scalar(value):
                    warnings.add(
                        f"Decision {context_id}: omitted nested {source.upper()} "
                        f"state {path!r}; regression CSV state values must be scalar."
                    )
                    continue
                previous = decision_states.get(state_key, _MISSING)
                if previous is not _MISSING and _scalar_token(previous) != _scalar_token(
                    value
                ):
                    raise ValueError(
                        f"Decision {context_id!r} contains conflicting values for "
                        f"{source.upper()} state path {path!r}."
                    )
                decision_states[state_key] = value
                state_keys.add(state_key)
                state_types[state_key].add(_scalar_type(value))
            states_by_context[context_id] = decision_states

            raw_tasks = decision.get("tasks")
            if not isinstance(raw_tasks, list):
                raise ValueError(
                    f"Decision {context_id!r} tasks must be an array."
                )
            for raw_task in raw_tasks:
                task = _required_mapping(raw_task, f"Decision {context_id} task")
                if str(task.get("status") or "").strip().casefold() != "completed":
                    continue
                task_id = _required_text(task.get("task_id"), "task_id")
                observation_id = f"{context_id}::{task_id}"
                if observation_id in tasks:
                    raise ValueError(
                        f"Duplicate completed Simulation task {observation_id!r}."
                    )
                tasks[observation_id] = task

    for state_key, observed_types in state_types.items():
        if len(observed_types) > 1:
            warnings.add(
                f"State {state_key[0].upper()} {state_key[1]!r} contains mixed "
                f"scalar types: {', '.join(sorted(observed_types))}."
            )
    return tasks, states_by_context, state_keys


def _observation_rows(measurement: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = measurement["observations"]
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("Reflection observations must contain objects.")
    observations = [dict(row) for row in rows]
    observations.sort(key=lambda row: str(row.get("observation_id") or ""))
    observation_ids = [str(row.get("observation_id") or "") for row in observations]
    if not all(observation_ids) or len(observation_ids) != len(set(observation_ids)):
        raise ValueError("Reflection observation identities are incomplete or duplicated.")
    return observations


def _profile_index(measurement: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    rows = measurement["tables"]["observation_profile_table"]
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("Reflection observation profiles are invalid.")
    profiles: dict[str, dict[str, Any]] = {}
    for row in rows:
        observation_id = _required_text(
            row.get("observation_id"), "profile observation_id"
        )
        if observation_id in profiles:
            raise ValueError(f"Duplicate Reflection profile {observation_id!r}.")
        profiles[observation_id] = dict(row)
    return profiles


def _signal_index(
    measurement: Mapping[str, Any],
) -> tuple[dict[SignalKey, str], dict[str, set[SignalKey]]]:
    rows = measurement["tables"]["low_level_signal_table"]
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("Reflection low-level signal table is invalid.")
    labels: dict[SignalKey, str] = {}
    present: dict[str, set[SignalKey]] = defaultdict(set)
    for row in rows:
        observation_id = _required_text(
            row.get("observation_id"), "signal observation_id"
        )
        agent_type_id = _required_text(
            row.get("agent_type_id"), "signal agent_type_id"
        )
        label = _required_text(row.get("low_level_label"), "low-level signal label")
        direction = _required_text(row.get("direction"), "signal direction").casefold()
        signal_key = (agent_type_id, label, direction)
        labels.setdefault(signal_key, str(row.get("agent_type") or agent_type_id))
        present[observation_id].add(signal_key)
    return labels, present


def _theme_index(
    measurement: Mapping[str, Any],
    profiles: Mapping[str, Mapping[str, Any]],
    observations: Iterable[Mapping[str, Any]],
) -> tuple[dict[ThemeKey, tuple[str, str]], dict[tuple[str, str], bool]]:
    tables = measurement["tables"]
    categories = tables["high_level_category_table"]
    presence_rows = tables["category_presence_table"]
    if not isinstance(categories, list) or any(
        not isinstance(row, Mapping) for row in categories
    ):
        raise ValueError("Reflection high-level category table is invalid.")
    if not isinstance(presence_rows, list) or any(
        not isinstance(row, Mapping) for row in presence_rows
    ):
        raise ValueError("Reflection category presence table is invalid.")

    labels: dict[ThemeKey, tuple[str, str]] = {}
    categories_by_type: dict[str, set[str]] = defaultdict(set)
    for row in categories:
        agent_type_id = _required_text(
            row.get("agent_type_id"), "theme agent_type_id"
        )
        highlevel_id = _required_text(row.get("highlevel_id"), "highlevel_id")
        key = (agent_type_id, highlevel_id)
        if key in labels:
            raise ValueError(f"Duplicate Reflection theme {highlevel_id!r}.")
        labels[key] = (
            str(row.get("agent_type") or agent_type_id),
            _required_text(row.get("highlevel_label"), "high-level theme label"),
        )
        categories_by_type[agent_type_id].add(highlevel_id)

    presence: dict[tuple[str, str], bool] = {}
    for row in presence_rows:
        observation_id = _required_text(
            row.get("observation_id"), "theme presence observation_id"
        )
        highlevel_id = _required_text(
            row.get("highlevel_id"), "theme presence highlevel_id"
        )
        key = (observation_id, highlevel_id)
        if key in presence:
            raise ValueError(
                f"Duplicate theme presence row for {observation_id!r}, "
                f"{highlevel_id!r}."
            )
        presence[key] = bool(row.get("category_present"))

    for observation in observations:
        observation_id = str(observation.get("observation_id") or "")
        agent_type_id = str(observation.get("agent_type_id") or "")
        profile = profiles.get(observation_id)
        if profile is None or profile.get("profile_status") != "frozen":
            continue
        for highlevel_id in categories_by_type.get(agent_type_id, set()):
            if (observation_id, highlevel_id) not in presence:
                raise ValueError(
                    f"Frozen observation {observation_id!r} is missing theme "
                    f"presence for {highlevel_id!r}."
                )
    return labels, presence


def _state_headers(keys: set[StateKey]) -> dict[StateKey, str]:
    bases = {
        key: f"state__{_slug(key[0])}__{_slug(key[1])}" for key in keys
    }
    return _unique_headers(bases, namespace="state")


def _signal_headers(labels: Mapping[SignalKey, str]) -> dict[SignalKey, str]:
    bases = {
        key: (
            f"signal__{_slug(agent_type)}__{_slug(key[1])}__{_slug(key[2])}"
        )
        for key, agent_type in labels.items()
    }
    return _unique_headers(bases, namespace="signal")


def _theme_headers(
    labels: Mapping[ThemeKey, tuple[str, str]],
) -> dict[ThemeKey, str]:
    bases = {
        key: f"theme__{_slug(agent_type)}__{_slug(label)}"
        for key, (agent_type, label) in labels.items()
    }
    return _unique_headers(bases, namespace="theme")


def _unique_headers(
    bases: Mapping[tuple[Any, ...], str], *, namespace: str
) -> dict[tuple[Any, ...], str]:
    by_base: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for key, base in bases.items():
        by_base[base].append(key)
    headers: dict[tuple[Any, ...], str] = {}
    for base in sorted(by_base):
        matches = sorted(by_base[base], key=_identity_token)
        if len(matches) == 1:
            headers[matches[0]] = base
            continue
        for key in matches:
            digest = hashlib.sha256(
                _identity_token((namespace, *key)).encode("utf-8")
            ).hexdigest()[:8]
            headers[key] = f"{base}__{digest}"
    return headers


def _sorted_state_keys(keys: Iterable[StateKey]) -> list[StateKey]:
    return sorted(
        keys,
        key=lambda key: (
            _STATE_SOURCE_ORDER[key[0]],
            key[1].casefold(),
            key[1],
        ),
    )


def _sorted_signal_keys(labels: Mapping[SignalKey, str]) -> list[SignalKey]:
    return sorted(
        labels,
        key=lambda key: (
            labels[key].casefold(),
            key[1].casefold(),
            key[2],
            key[0],
            key[1],
        ),
    )


def _sorted_theme_keys(
    labels: Mapping[ThemeKey, tuple[str, str]],
) -> list[ThemeKey]:
    return sorted(
        labels,
        key=lambda key: (
            labels[key][0].casefold(),
            labels[key][1].casefold(),
            key[0],
            key[1],
        ),
    )


def _write_csv(
    rows: Iterable[Mapping[str, Any]],
    fieldnames: list[str],
    warnings: set[str],
) -> bytes:
    protected_columns: set[str] = set()
    buffer = StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames,
        extrasaction="raise",
        lineterminator="\r\n",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                field: _csv_safe_value(
                    row.get(field), field=field, protected_columns=protected_columns
                )
                for field in fieldnames
            }
        )
    for field in sorted(protected_columns, key=str.casefold):
        warnings.add(
            f"Column {field!r} contained text beginning with a spreadsheet "
            "formula character; an apostrophe was added for safety."
        )
    return buffer.getvalue().encode("utf-8-sig")


def _csv_safe_value(
    value: Any, *, field: str, protected_columns: set[str]
) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Column {field!r} contains a non-finite number.")
        return value
    text = str(value)
    if text.startswith(_FORMULA_PREFIXES):
        protected_columns.add(field)
        return "'" + text
    return text


def _slug(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    characters: list[str] = []
    previous_separator = False
    for character in text:
        if character.isalnum():
            characters.append(character)
            previous_separator = False
        elif not previous_separator:
            characters.append("_")
            previous_separator = True
    slug = "".join(characters).strip("_")
    return slug or "value"


def _identity_token(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int, float))


def _scalar_token(value: Any) -> tuple[str, str]:
    return type(value).__name__, _identity_token(value)


def _scalar_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number"
    return "text"


def _required_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object.")
    return dict(value)


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text.")
    return value.strip()


def _safe_filename_part(value: str) -> str:
    clean = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in str(value).strip()
    )
    return clean.strip("._") or "run"


_MISSING = object()


__all__ = [
    "FIXED_COLUMNS",
    "ReflectionRegressionCsv",
    "build_reflection_regression_csv",
]
