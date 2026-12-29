"""Categorical logistic-regression backend for frozen Reflection measurements.

The backend is intentionally UI- and persistence-free.  It consumes the
authoritative post-Reflection measurement, never cohort output, and returns a
deterministic strict-JSON table bundle suitable for a later page adapter.
"""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import pandas as pd

from reflection_engine.Reflection_engine_main.reflection_measurement import (
    validate_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.statistical_testing.categorical_logit import (
    fit_categorical_logit,
)
from reflection_engine.Reflection_engine_main.terminal_logger import (
    ReflectionTerminalLogger,
    coerce_terminal_logger,
    error_fields,
)


REGRESSION_REQUEST_SCHEMA_VERSION = "reflection_regression_request.v1"
REGRESSION_CATALOG_SCHEMA_VERSION = "reflection_regression_catalog.v1"
REGRESSION_RESULT_SCHEMA_VERSION = "reflection_regression_result.v1"
REGRESSION_TABLE_SCHEMA_VERSION = "reflection_regression_tables.v1"
REGRESSION_ALGORITHM_VERSION = "reflection_categorical_logit.v1"
IDENTITY_DIGEST_LENGTH = 24

MODEL_FAMILIES = frozenset({"binary_logit", "multinomial_logit"})
COVARIANCE_TYPES = frozenset({"model_based", "hc1", "hc3", "cluster_cr1"})
CONTEXT_PREDICTORS = (
    "decision_point",
    "abm_colour",
    "contacted_before_decision",
    "routed_task_id",
)
CONTEXT_LABELS = {
    "decision_point": "Decision point",
    "abm_colour": "ABM colour",
    "contacted_before_decision": "Contacted before decision",
    "routed_task_id": "Routed task",
}

RESULT_TABLES = (
    "analysis_scope_table",
    "variable_catalog_table",
    "outcome_level_table",
    "model_specification_table",
    "sample_membership_table",
    "support_table",
    "fit_summary_table",
    "coefficient_table",
    "predictor_test_table",
    "probability_contrast_table",
    "classification_metric_table",
    "diagnostic_curve_table",
    "confusion_matrix_table",
    "warning_table",
)


class ReflectionRegressionError(ValueError):
    """Raised when a regression request or result contract is invalid."""


def _json_safe(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series)):
        return [_json_safe(item) for item in list(value)]
    raise ReflectionRegressionError(
        f"Regression output contains unsupported type {type(value).__name__}."
    )


def _json_detach(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(
                _json_safe(value),
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ReflectionRegressionError(
            "Regression contracts must contain finite JSON values."
        ) from exc


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ReflectionRegressionError(
            "Regression identity input must be finite JSON."
        ) from exc


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _display_id(prefix: str, digest: str) -> str:
    return f"{prefix}_{digest[:IDENTITY_DIGEST_LENGTH]}"


def _canonical_token(value: Any) -> str:
    return _canonical_json_bytes(value).decode("utf-8")


def _display_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ReflectionRegressionError(f"{field} must be non-empty text.")
    text = " ".join(value.split()).strip()
    if not text:
        raise ReflectionRegressionError(f"{field} must be non-empty text.")
    return text


def _exact_fields(value: Any, expected: set[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ReflectionRegressionError(f"{field} must be an object.")
    detached = dict(value)
    missing = sorted(expected - set(detached))
    unexpected = sorted(set(detached) - expected)
    if missing or unexpected:
        parts = []
        if missing:
            parts.append("missing " + ", ".join(missing))
        if unexpected:
            parts.append("unsupported " + ", ".join(unexpected))
        raise ReflectionRegressionError(f"{field} fields are invalid: {'; '.join(parts)}.")
    return detached


def _observed(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def _sorted_values(values: list[Any]) -> list[Any]:
    by_token: dict[str, Any] = {}
    for value in values:
        by_token.setdefault(_canonical_token(value), value)
    return [by_token[token] for token in sorted(by_token)]


def _level_counts(values: list[Any]) -> list[dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for value in values:
        token = _canonical_token(value)
        counts.setdefault(token, {"value": value, "count": 0})["count"] += 1
    return [counts[token] for token in sorted(counts)]


def _profile_indexes(measurement: Mapping[str, Any]) -> tuple[dict[str, dict], dict]:
    profiles = {
        str(row["observation_id"]): row
        for row in measurement["tables"]["observation_profile_table"]
    }
    presence = {
        (str(row["observation_id"]), str(row["highlevel_id"])): bool(
            row["category_present"]
        )
        for row in measurement["tables"].get("category_presence_table", [])
    }
    return profiles, presence


def _scope_signature(
    measurement: Mapping[str, Any], agent_type_id: str, action_space_id: str
) -> tuple[str, str]:
    digest = _sha256(
        {
            "algorithm": "reflection_regression_scope.v1",
            "run_id": measurement["run_id"],
            "measurement_sha256": measurement["measurement_sha256"],
            "agent_type_id": agent_type_id,
            "action_space_id": action_space_id,
        }
    )
    return _display_id("RSC", digest), digest


def _catalogue_rows(measurement: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    profiles, presence = _profile_indexes(measurement)
    type_by_id = {
        str(row["agent_type_id"]): row for row in measurement["agent_types"]
    }
    category_by_type: dict[str, list[dict[str, Any]]] = {}
    for row in measurement["tables"].get("high_level_category_table", []):
        category_by_type.setdefault(str(row["agent_type_id"]), []).append(row)
    action_catalog = measurement.get("identity_catalogues", {}).get(
        "action_space_catalog", {}
    )
    routed_catalog = measurement.get("identity_catalogues", {}).get(
        "routed_task_catalog", {}
    )
    observations_by_scope: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for observation in measurement["observations"]:
        key = (
            str(observation["agent_type_id"]),
            str(observation["realised_action"]["action_space_id"]),
        )
        observations_by_scope.setdefault(key, []).append(observation)

    scope_rows: list[dict[str, Any]] = []
    variable_rows: list[dict[str, Any]] = []
    outcome_rows: list[dict[str, Any]] = []
    for agent_type_id, action_space_id in sorted(observations_by_scope):
        observations = sorted(
            observations_by_scope[(agent_type_id, action_space_id)],
            key=lambda row: str(row["observation_id"]),
        )
        scope_id, scope_sha256 = _scope_signature(
            measurement, agent_type_id, action_space_id
        )
        type_row = type_by_id[agent_type_id]
        action_record = (
            dict(action_catalog.get(action_space_id) or {})
            if isinstance(action_catalog, Mapping)
            else {}
        )
        options = action_record.get("options")
        if not isinstance(options, list):
            options = []
        observed_action_counts: dict[str, int] = {}
        observed_labels: dict[str, str] = {}
        for observation in observations:
            action = observation["realised_action"]
            key = str(action["key"])
            observed_action_counts[key] = observed_action_counts.get(key, 0) + 1
            observed_labels.setdefault(key, str(action["label"]))
        authorized = {
            str(row["key"]): str(row["label"])
            for row in options
            if isinstance(row, Mapping) and row.get("key") is not None
        }
        for key, label in observed_labels.items():
            authorized.setdefault(key, label)
        for action_key in sorted(authorized):
            outcome_rows.append(
                {
                    "scope_id": scope_id,
                    "agent_type_id": agent_type_id,
                    "action_space_id": action_space_id,
                    "action_key": action_key,
                    "action_label": authorized[action_key],
                    "authorized": True,
                    "observed_count": int(observed_action_counts.get(action_key, 0)),
                }
            )
        frozen_count = sum(
            profiles[str(row["observation_id"])].get("profile_status") == "frozen"
            for row in observations
        )
        distinct_agents = len(
            {_canonical_token(row["agent_id"]) for row in observations}
        )
        scope_rows.append(
            {
                "scope_id": scope_id,
                "scope_sha256": scope_sha256,
                "agent_type_id": agent_type_id,
                "agent_type": type_row["agent_type"],
                "action_space_id": action_space_id,
                "observation_count": len(observations),
                "frozen_profile_count": frozen_count,
                "semantic_failure_count": len(observations) - frozen_count,
                "distinct_agent_count": distinct_agents,
                "observed_outcome_count": len(observed_action_counts),
                "authorized_outcome_count": len(authorized),
                "observed_action_counts": {
                    key: observed_action_counts[key]
                    for key in sorted(observed_action_counts)
                },
            }
        )

        for field in CONTEXT_PREDICTORS:
            values = [
                row["context"].get(field)
                for row in observations
                if _observed(row["context"].get(field))
            ]
            levels = _sorted_values(values)
            is_binary = all(isinstance(value, bool) for value in levels)
            route_labels = {}
            if field == "routed_task_id" and isinstance(routed_catalog, Mapping):
                route_labels = {
                    str(level): str(
                        (routed_catalog.get(str(level)) or {}).get(
                            "display_label", str(level)
                        )
                    )
                    for level in levels
                }
            variable_rows.append(
                {
                    "scope_id": scope_id,
                    "agent_type_id": agent_type_id,
                    "action_space_id": action_space_id,
                    "variable_id": f"context::{field}",
                    "display_label": CONTEXT_LABELS[field],
                    "source_kind": "context",
                    "source_field": field,
                    "data_type": "binary" if is_binary else "categorical",
                    "eligible_as_predictor": len(levels) >= 2,
                    "observed_count": len(values),
                    "missing_count": len(observations) - len(values),
                    "distinct_level_count": len(levels),
                    "levels": _level_counts(values),
                    "level_labels": route_labels,
                    "default_reference": False if is_binary and False in levels else None,
                }
            )

        for category in sorted(
            category_by_type.get(agent_type_id, []),
            key=lambda row: str(row["highlevel_id"]),
        ):
            category_id = str(category["highlevel_id"])
            values = [
                presence.get((str(row["observation_id"]), category_id), False)
                for row in observations
                if profiles[str(row["observation_id"])].get("profile_status")
                == "frozen"
            ]
            levels = _sorted_values(values)
            variable_rows.append(
                {
                    "scope_id": scope_id,
                    "agent_type_id": agent_type_id,
                    "action_space_id": action_space_id,
                    "variable_id": f"theme_presence::{category_id}",
                    "display_label": category["highlevel_label"],
                    "source_kind": "theme_presence",
                    "source_field": category_id,
                    "data_type": "binary",
                    "eligible_as_predictor": len(levels) >= 2,
                    "observed_count": len(values),
                    "missing_count": len(observations) - len(values),
                    "distinct_level_count": len(levels),
                    "levels": _level_counts(values),
                    "level_labels": {"false": "Not present", "true": "Present"},
                    "default_reference": False if False in levels else None,
                }
            )
    return {
        "scope_catalog_table": scope_rows,
        "variable_catalog_table": variable_rows,
        "outcome_level_table": outcome_rows,
    }


def _table_schema(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {**row, "table_schema": REGRESSION_TABLE_SCHEMA_VERSION} for row in rows
    ]


def build_reflection_regression_catalog(
    measurement: Mapping[str, Any],
) -> dict[str, Any]:
    """Return valid regression scopes, variables, and outcome support."""

    frozen = validate_reflection_measurement(measurement)
    rows = _catalogue_rows(frozen)
    payload = {
        "schema": REGRESSION_CATALOG_SCHEMA_VERSION,
        "table_schema": REGRESSION_TABLE_SCHEMA_VERSION,
        "run_id": frozen["run_id"],
        "measurement_sha256": frozen["measurement_sha256"],
        "status": "ready",
        "counts": {
            "scope_count": len(rows["scope_catalog_table"]),
            "variable_count": len(rows["variable_catalog_table"]),
            "outcome_level_count": len(rows["outcome_level_table"]),
        },
        "tables": {
            name: _table_schema(table_rows) for name, table_rows in rows.items()
        },
    }
    detached = _json_detach(payload)
    detached["catalog_sha256"] = _sha256(detached)
    return detached


_MODEL_FIELDS = {
    "model_family",
    "key_predictor_ids",
    "adjustment_control_ids",
    "reference_levels",
    "focal_action_key",
    "outcome_reference_action_key",
    "alpha",
    "confidence_level",
    "covariance",
    "minimum_cell_count",
    "max_iterations",
    "extreme_coefficient_threshold",
    "classification_threshold",
}
_MODEL_REQUIRED = {
    "model_family",
    "key_predictor_ids",
    "adjustment_control_ids",
    "reference_levels",
}


def _number(
    value: Any,
    *,
    field: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReflectionRegressionError(f"{field} must be numeric.")
    number = float(value)
    if not np.isfinite(number):
        raise ReflectionRegressionError(f"{field} must be finite.")
    if minimum is not None and (
        number <= minimum if strict_minimum else number < minimum
    ):
        comparator = "greater than" if strict_minimum else "at least"
        raise ReflectionRegressionError(f"{field} must be {comparator} {minimum}.")
    if maximum is not None and number > maximum:
        raise ReflectionRegressionError(f"{field} must be at most {maximum}.")
    return number


def _positive_integer(value: Any, *, field: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ReflectionRegressionError(
            f"{field} must be an integer of at least {minimum}."
        )
    return int(value)


def _string_list(value: Any, *, field: str, allow_empty: bool) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ReflectionRegressionError(f"{field} must be an array of text IDs.")
    normalized = [_display_text(item, field=field) for item in value]
    if not allow_empty and not normalized:
        raise ReflectionRegressionError(f"{field} must not be empty.")
    if len(normalized) != len(set(normalized)):
        raise ReflectionRegressionError(f"{field} must not contain duplicates.")
    return normalized


def _normalize_covariance(value: Any, *, model_index: int) -> dict[str, Any]:
    field = f"request.models[{model_index}].covariance"
    if value is None:
        return {"type": "hc3"}
    if not isinstance(value, Mapping):
        raise ReflectionRegressionError(f"{field} must be an object.")
    covariance = dict(value)
    covariance_type = covariance.get("type")
    if covariance_type not in COVARIANCE_TYPES:
        raise ReflectionRegressionError(
            f"{field}.type must be one of {sorted(COVARIANCE_TYPES)}."
        )
    if covariance_type == "cluster_cr1":
        allowed = {"type", "cluster_field", "minimum_cluster_count"}
        unexpected = sorted(set(covariance) - allowed)
        if unexpected:
            raise ReflectionRegressionError(
                f"{field} contains unsupported fields: {', '.join(unexpected)}."
            )
        cluster_field = covariance.get("cluster_field", "agent_id")
        if cluster_field != "agent_id":
            raise ReflectionRegressionError(
                f"{field}.cluster_field must be 'agent_id'."
            )
        minimum = _positive_integer(
            covariance.get("minimum_cluster_count", 20),
            field=f"{field}.minimum_cluster_count",
            minimum=2,
        )
        return {
            "type": "cluster_cr1",
            "cluster_field": "agent_id",
            "minimum_cluster_count": minimum,
        }
    if set(covariance) != {"type"}:
        raise ReflectionRegressionError(
            f"{field} accepts only 'type' for {covariance_type}."
        )
    return {"type": str(covariance_type)}


def _normalized_model(
    raw: Any,
    *,
    index: int,
    variable_by_id: dict[str, dict[str, Any]],
    authorized_actions: set[str],
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ReflectionRegressionError(f"request.models[{index}] must be an object.")
    value = dict(raw)
    missing = sorted(_MODEL_REQUIRED - set(value))
    unexpected = sorted(set(value) - _MODEL_FIELDS)
    if missing or unexpected:
        raise ReflectionRegressionError(
            f"request.models[{index}] has invalid fields; missing={missing}, "
            f"unsupported={unexpected}."
        )
    model_family = value.get("model_family")
    if model_family not in MODEL_FAMILIES:
        raise ReflectionRegressionError(
            f"request.models[{index}].model_family must be one of "
            f"{sorted(MODEL_FAMILIES)}."
        )
    key_predictors = _string_list(
        value.get("key_predictor_ids"),
        field=f"request.models[{index}].key_predictor_ids",
        allow_empty=False,
    )
    controls = _string_list(
        value.get("adjustment_control_ids"),
        field=f"request.models[{index}].adjustment_control_ids",
        allow_empty=True,
    )
    overlap = sorted(set(key_predictors).intersection(controls))
    if overlap:
        raise ReflectionRegressionError(
            "A variable cannot be both Key X and an adjustment control: "
            + ", ".join(overlap)
        )
    predictors = key_predictors + controls
    unknown = sorted(set(predictors) - set(variable_by_id))
    if unknown:
        raise ReflectionRegressionError(
            "Model contains variables outside the selected scope: " + ", ".join(unknown)
        )
    references = value.get("reference_levels")
    if not isinstance(references, Mapping):
        raise ReflectionRegressionError(
            f"request.models[{index}].reference_levels must be an object."
        )
    references = _json_detach(dict(references))
    unknown_references = sorted(set(references) - set(predictors))
    if unknown_references:
        raise ReflectionRegressionError(
            "Reference levels were supplied for unselected variables: "
            + ", ".join(unknown_references)
        )
    for variable_id in predictors:
        variable = variable_by_id[variable_id]
        level_values = [row["value"] for row in variable["levels"]]
        if variable["data_type"] != "binary" and variable_id not in references:
            raise ReflectionRegressionError(
                f"Model must explicitly select a reference for {variable_id}."
            )
        if variable_id in references and _canonical_token(
            references[variable_id]
        ) not in {_canonical_token(level) for level in level_values}:
            raise ReflectionRegressionError(
                f"Reference level for {variable_id} is not observed in the scope."
            )

    focal_action_key = value.get("focal_action_key")
    reference_action_key = value.get("outcome_reference_action_key")
    if model_family == "binary_logit":
        focal_action_key = _display_text(
            focal_action_key,
            field=f"request.models[{index}].focal_action_key",
        )
        if "outcome_reference_action_key" in value:
            raise ReflectionRegressionError(
                "Binary regression does not accept outcome_reference_action_key."
            )
        if focal_action_key not in authorized_actions:
            raise ReflectionRegressionError(
                f"Focal action {focal_action_key!r} is not authorized in the scope."
            )
    else:
        reference_action_key = _display_text(
            reference_action_key,
            field=f"request.models[{index}].outcome_reference_action_key",
        )
        if "focal_action_key" in value:
            raise ReflectionRegressionError(
                "Multinomial regression does not accept focal_action_key."
            )
        if reference_action_key not in authorized_actions:
            raise ReflectionRegressionError(
                f"Outcome reference {reference_action_key!r} is not authorized in the scope."
            )

    alpha = _number(
        value.get("alpha", 0.05),
        field=f"request.models[{index}].alpha",
        minimum=0.0,
        maximum=1.0,
        strict_minimum=True,
    )
    if alpha >= 1.0:
        raise ReflectionRegressionError("alpha must be strictly below 1.")
    confidence_level = _number(
        value.get("confidence_level", 0.95),
        field=f"request.models[{index}].confidence_level",
        minimum=0.0,
        maximum=1.0,
        strict_minimum=True,
    )
    if confidence_level >= 1.0:
        raise ReflectionRegressionError("confidence_level must be strictly below 1.")
    normalized = {
        "model_family": model_family,
        "key_predictor_ids": key_predictors,
        "adjustment_control_ids": controls,
        "reference_levels": references,
        **(
            {"focal_action_key": focal_action_key}
            if model_family == "binary_logit"
            else {"outcome_reference_action_key": reference_action_key}
        ),
        "alpha": alpha,
        "confidence_level": confidence_level,
        "covariance": _normalize_covariance(value.get("covariance"), model_index=index),
        "minimum_cell_count": _positive_integer(
            value.get("minimum_cell_count", 10),
            field=f"request.models[{index}].minimum_cell_count",
        ),
        "max_iterations": _positive_integer(
            value.get("max_iterations", 200),
            field=f"request.models[{index}].max_iterations",
        ),
        "extreme_coefficient_threshold": _number(
            value.get("extreme_coefficient_threshold", 20.0),
            field=f"request.models[{index}].extreme_coefficient_threshold",
            minimum=0.0,
            strict_minimum=True,
        ),
        "classification_threshold": _number(
            value.get("classification_threshold", 0.5),
            field=f"request.models[{index}].classification_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
    }
    model_sha256 = _sha256(
        {"algorithm": REGRESSION_ALGORITHM_VERSION, "model": normalized}
    )
    return {
        **normalized,
        "model_id": _display_id("MOD", model_sha256),
        "model_sha256": model_sha256,
    }


def _normalize_request(
    measurement: dict[str, Any], request: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    value = _exact_fields(
        _json_detach(request),
        {"schema", "run_id", "measurement_sha256", "scope", "models"},
        field="request",
    )
    if value["schema"] != REGRESSION_REQUEST_SCHEMA_VERSION:
        raise ReflectionRegressionError(
            f"request.schema must be {REGRESSION_REQUEST_SCHEMA_VERSION!r}."
        )
    if value["run_id"] != measurement["run_id"]:
        raise ReflectionRegressionError("request.run_id does not match measurement.")
    if value["measurement_sha256"] != measurement["measurement_sha256"]:
        raise ReflectionRegressionError(
            "request.measurement_sha256 does not match the frozen measurement."
        )
    scope = _exact_fields(
        value["scope"], {"agent_type_id", "action_space_id"}, field="request.scope"
    )
    agent_type_id = _display_text(
        scope["agent_type_id"], field="request.scope.agent_type_id"
    )
    action_space_id = _display_text(
        scope["action_space_id"], field="request.scope.action_space_id"
    )
    catalog = build_reflection_regression_catalog(measurement)
    scope_matches = [
        row
        for row in catalog["tables"]["scope_catalog_table"]
        if row["agent_type_id"] == agent_type_id
        and row["action_space_id"] == action_space_id
    ]
    if len(scope_matches) != 1:
        raise ReflectionRegressionError(
            "The request scope must resolve to one observed Agent type/action space."
        )
    scope_row = scope_matches[0]
    variable_rows = [
        row
        for row in catalog["tables"]["variable_catalog_table"]
        if row["scope_id"] == scope_row["scope_id"]
    ]
    variable_by_id = {row["variable_id"]: row for row in variable_rows}
    outcome_rows = [
        row
        for row in catalog["tables"]["outcome_level_table"]
        if row["scope_id"] == scope_row["scope_id"]
    ]
    authorized_actions = {str(row["action_key"]) for row in outcome_rows}
    raw_models = value["models"]
    if not isinstance(raw_models, list) or not raw_models:
        raise ReflectionRegressionError("request.models must be a non-empty array.")
    models = [
        _normalized_model(
            raw,
            index=index,
            variable_by_id=variable_by_id,
            authorized_actions=authorized_actions,
        )
        for index, raw in enumerate(raw_models)
    ]
    digests = [row["model_sha256"] for row in models]
    if len(digests) != len(set(digests)):
        raise ReflectionRegressionError("request.models contains duplicate specifications.")
    models.sort(key=lambda row: row["model_sha256"])
    normalized = {
        "schema": REGRESSION_REQUEST_SCHEMA_VERSION,
        "run_id": measurement["run_id"],
        "measurement_sha256": measurement["measurement_sha256"],
        "scope": {
            "agent_type_id": agent_type_id,
            "action_space_id": action_space_id,
        },
        "models": models,
    }
    return normalized, scope_row, variable_rows, outcome_rows


def _analysis_identity(normalized_request: Mapping[str, Any]) -> tuple[str, str]:
    digest = _sha256(
        {
            "algorithm": REGRESSION_ALGORITHM_VERSION,
            "request": normalized_request,
        }
    )
    return _display_id("REG", digest), digest


def _materialize_model_frame(
    measurement: dict[str, Any],
    scope: Mapping[str, Any],
    model: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    profiles, presence = _profile_indexes(measurement)
    observations = [
        row
        for row in measurement["observations"]
        if row["agent_type_id"] == scope["agent_type_id"]
        and row["realised_action"]["action_space_id"] == scope["action_space_id"]
    ]
    selected_variables = list(model["key_predictor_ids"]) + list(
        model["adjustment_control_ids"]
    )
    included_rows: list[dict[str, Any]] = []
    membership: list[dict[str, Any]] = []
    for observation in sorted(observations, key=lambda row: str(row["observation_id"])):
        observation_id = str(observation["observation_id"])
        profile = profiles[observation_id]
        reason = None
        missing_variables: list[str] = []
        values: dict[str, Any] = {}
        if profile.get("profile_status") != "frozen":
            reason = "semantic_profile_unavailable"
        else:
            for variable_id in selected_variables:
                if variable_id.startswith("context::"):
                    field = variable_id.removeprefix("context::")
                    value = observation["context"].get(field)
                elif variable_id.startswith("theme_presence::"):
                    category_id = variable_id.removeprefix("theme_presence::")
                    value = presence.get((observation_id, category_id), False)
                else:  # pragma: no cover - request validation prevents this.
                    value = None
                if not _observed(value):
                    missing_variables.append(variable_id)
                else:
                    values[variable_id] = value
            if missing_variables:
                reason = "missing_selected_variable"
        included = reason is None
        membership.append(
            {
                "model_id": model["model_id"],
                "observation_id": observation_id,
                "included": included,
                "reason": reason,
                "missing_variable_ids": sorted(missing_variables),
            }
        )
        if included:
            included_rows.append(
                {
                    "__observation_id__": observation_id,
                    "__agent_id_token__": _canonical_token(observation["agent_id"]),
                    "__action_key__": str(observation["realised_action"]["key"]),
                    "__action_label__": str(observation["realised_action"]["label"]),
                    **values,
                }
            )
    columns = [
        "__observation_id__",
        "__agent_id_token__",
        "__action_key__",
        "__action_label__",
        *selected_variables,
    ]
    return pd.DataFrame(included_rows, columns=columns), membership


def _common_rows(
    rows: list[dict[str, Any]],
    *,
    run_id: str,
    analysis_id: str,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        common = {
            "run_id": run_id,
            "analysis_id": analysis_id,
            **({"model_id": model_id} if model_id is not None else {}),
        }
        output.append(
            {**common, **row, "table_schema": REGRESSION_TABLE_SCHEMA_VERSION}
        )
    return output


def _overall_status(statuses: list[str]) -> str:
    if statuses and all(status == "ok" for status in statuses):
        return "complete"
    if statuses and all(status == "not_testable" for status in statuses):
        return "not_testable"
    if statuses and all(status == "failed" for status in statuses):
        return "failed"
    return "partial"


def _run_body(
    measurement: Mapping[str, Any], request: Mapping[str, Any]
) -> dict[str, Any]:
    frozen = validate_reflection_measurement(measurement)
    normalized_request, scope, variable_rows, outcome_rows = _normalize_request(
        frozen, request
    )
    analysis_id, analysis_sha256 = _analysis_identity(normalized_request)
    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in RESULT_TABLES}
    tables["analysis_scope_table"] = _common_rows(
        [
            {
                **{
                    key: value
                    for key, value in scope.items()
                    if key != "table_schema"
                },
                "measurement_sha256": frozen["measurement_sha256"],
            }
        ],
        run_id=frozen["run_id"],
        analysis_id=analysis_id,
    )
    tables["variable_catalog_table"] = _common_rows(
        [
            {key: value for key, value in row.items() if key != "table_schema"}
            for row in variable_rows
        ],
        run_id=frozen["run_id"],
        analysis_id=analysis_id,
    )
    tables["outcome_level_table"] = _common_rows(
        [
            {key: value for key, value in row.items() if key != "table_schema"}
            for row in outcome_rows
        ],
        run_id=frozen["run_id"],
        analysis_id=analysis_id,
    )

    statuses: list[str] = []
    modeled_observations = 0
    excluded_observations = 0
    for model in normalized_request["models"]:
        model_id = model["model_id"]
        specification_row = deepcopy(model)
        tables["model_specification_table"].extend(
            _common_rows(
                [specification_row],
                run_id=frozen["run_id"],
                analysis_id=analysis_id,
                model_id=model_id,
            )
        )
        frame, membership = _materialize_model_frame(frozen, scope, model)
        modeled_observations += len(frame)
        excluded_observations += sum(not row["included"] for row in membership)
        tables["sample_membership_table"].extend(
            _common_rows(
                membership,
                run_id=frozen["run_id"],
                analysis_id=analysis_id,
                model_id=model_id,
            )
        )
        if frame.empty:
            numerical = {
                "status": "not_testable",
                "reason": "NO_ELIGIBLE_OBSERVATIONS",
                "fit_summary": {
                    "status": "not_testable",
                    "reason": "NO_ELIGIBLE_OBSERVATIONS",
                    "observations": 0,
                },
                **{
                    key: []
                    for key in (
                        "support",
                        "coefficients",
                        "predictor_tests",
                        "probability_contrasts",
                        "classification_metrics",
                        "diagnostic_curve",
                        "confusion_matrix",
                        "warnings",
                    )
                },
            }
        else:
            numerical = fit_categorical_logit(frame, model)
        statuses.append(str(numerical["status"]))
        table_mapping = {
            "support_table": "support",
            "coefficient_table": "coefficients",
            "predictor_test_table": "predictor_tests",
            "probability_contrast_table": "probability_contrasts",
            "classification_metric_table": "classification_metrics",
            "diagnostic_curve_table": "diagnostic_curve",
            "confusion_matrix_table": "confusion_matrix",
            "warning_table": "warnings",
        }
        tables["fit_summary_table"].extend(
            _common_rows(
                [numerical["fit_summary"]],
                run_id=frozen["run_id"],
                analysis_id=analysis_id,
                model_id=model_id,
            )
        )
        for table_name, result_key in table_mapping.items():
            rows = list(numerical[result_key])
            if table_name == "warning_table" and numerical["status"] != "ok":
                rows.append(
                    {
                        "code": numerical["reason"],
                        "severity": (
                            "warning"
                            if numerical["status"] == "not_testable"
                            else "error"
                        ),
                        "details": numerical.get("details", {}),
                    }
                )
            tables[table_name].extend(
                _common_rows(
                    rows,
                    run_id=frozen["run_id"],
                    analysis_id=analysis_id,
                    model_id=model_id,
                )
            )

    status = _overall_status(statuses)
    result = {
        "schema": REGRESSION_RESULT_SCHEMA_VERSION,
        "table_schema": REGRESSION_TABLE_SCHEMA_VERSION,
        "run_id": frozen["run_id"],
        "measurement_sha256": frozen["measurement_sha256"],
        "analysis_id": analysis_id,
        "analysis_sha256": analysis_sha256,
        "status": status,
        "normalized_request": normalized_request,
        "counts": {
            "requested_model_count": len(statuses),
            "successful_model_count": sum(value == "ok" for value in statuses),
            "not_testable_model_count": sum(
                value == "not_testable" for value in statuses
            ),
            "failed_model_count": sum(value == "failed" for value in statuses),
            "scoped_observation_count": int(scope["observation_count"]),
            "modeled_observation_membership_count": modeled_observations,
            "excluded_observation_membership_count": excluded_observations,
        },
        "tables": tables,
    }
    return validate_reflection_regression_result(_json_detach(result))


def run_reflection_regression(
    measurement: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    terminal_logger: ReflectionTerminalLogger | None = None,
) -> dict[str, Any]:
    """Execute user-defined categorical logistic models against one frozen scope."""

    logger = coerce_terminal_logger(terminal_logger)
    started = time.perf_counter()
    logger.sync.info(
        "regression_started",
        operation="categorical_logit",
        run_id=measurement.get("run_id", "") if isinstance(measurement, Mapping) else "",
        llm_calls=0,
    )
    try:
        result = _run_body(measurement, request)
    except Exception as exc:
        logger.sync.error(
            "regression_failed",
            operation="categorical_logit",
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            llm_calls=0,
            **error_fields(exc),
        )
        raise
    logger.sync.info(
        "regression_completed",
        result=result["status"],
        analysis_id=result["analysis_id"],
        models=result["counts"]["requested_model_count"],
        successful=result["counts"]["successful_model_count"],
        not_testable=result["counts"]["not_testable_model_count"],
        failed=result["counts"]["failed_model_count"],
        duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
        llm_calls=0,
    )
    return result


def validate_reflection_regression_result(
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a detached validated regression-result table bundle."""

    value = _json_detach(result)
    if not isinstance(value, dict):
        raise ReflectionRegressionError("Regression result must be an object.")
    if value.get("schema") != REGRESSION_RESULT_SCHEMA_VERSION:
        raise ReflectionRegressionError("Regression result schema is unsupported.")
    if value.get("table_schema") != REGRESSION_TABLE_SCHEMA_VERSION:
        raise ReflectionRegressionError("Regression table schema is unsupported.")
    if value.get("status") not in {"complete", "partial", "not_testable", "failed"}:
        raise ReflectionRegressionError("Regression result status is invalid.")
    normalized_request = value.get("normalized_request")
    if not isinstance(normalized_request, dict):
        raise ReflectionRegressionError("Regression result is missing normalized_request.")
    expected_id, expected_sha256 = _analysis_identity(normalized_request)
    if value.get("analysis_id") != expected_id or value.get(
        "analysis_sha256"
    ) != expected_sha256:
        raise ReflectionRegressionError("Regression analysis identity is invalid.")
    if value.get("run_id") != normalized_request.get("run_id") or value.get(
        "measurement_sha256"
    ) != normalized_request.get("measurement_sha256"):
        raise ReflectionRegressionError("Regression result/request binding is invalid.")
    tables = value.get("tables")
    if not isinstance(tables, dict) or set(tables) != set(RESULT_TABLES):
        raise ReflectionRegressionError("Regression result tables are incomplete.")
    for table_name in RESULT_TABLES:
        rows = tables[table_name]
        if not isinstance(rows, list):
            raise ReflectionRegressionError(f"{table_name} must be an array.")
        if any(
            not isinstance(row, dict)
            or row.get("table_schema") != REGRESSION_TABLE_SCHEMA_VERSION
            or row.get("analysis_id") != expected_id
            or row.get("run_id") != value["run_id"]
            for row in rows
        ):
            raise ReflectionRegressionError(
                f"{table_name} contains rows outside the regression contract."
            )
    counts = value.get("counts")
    if not isinstance(counts, dict):
        raise ReflectionRegressionError("Regression result counts are required.")
    fit_statuses = [row.get("status") for row in tables["fit_summary_table"]]
    if len(fit_statuses) != counts.get("requested_model_count"):
        raise ReflectionRegressionError("Regression model counts do not match results.")
    if sum(status == "ok" for status in fit_statuses) != counts.get(
        "successful_model_count"
    ):
        raise ReflectionRegressionError("Successful regression count is invalid.")
    return value


__all__ = [
    "COVARIANCE_TYPES",
    "MODEL_FAMILIES",
    "REGRESSION_CATALOG_SCHEMA_VERSION",
    "REGRESSION_REQUEST_SCHEMA_VERSION",
    "REGRESSION_RESULT_SCHEMA_VERSION",
    "REGRESSION_TABLE_SCHEMA_VERSION",
    "ReflectionRegressionError",
    "build_reflection_regression_catalog",
    "run_reflection_regression",
    "validate_reflection_regression_result",
]
