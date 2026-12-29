from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from reflection_engine.Reflection_engine_main.reflection_regression import (
    REGRESSION_CATALOG_SCHEMA_VERSION,
    REGRESSION_REQUEST_SCHEMA_VERSION,
    REGRESSION_RESULT_SCHEMA_VERSION,
    REGRESSION_TABLE_SCHEMA_VERSION,
    ReflectionRegressionError,
    build_reflection_regression_catalog,
    run_reflection_regression,
    validate_reflection_regression_result,
)


SOURCE_TABLE_SCHEMA = "reflection_symbolic_tables"
PROVENANCE_TABLES = (
    "evidence_catalog_table",
    "chain_step_table",
    "answer_ledger_table",
    "direct_carryover_table",
    "simulation_tool_call_table",
    "harness_trace_table",
    "docking_protocol_table",
)


def _sha256(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _measurement(*, observation_count: int = 240) -> dict:
    rng = np.random.default_rng(271828)
    actions = (
        ("NO_ACTION", "Take no action"),
        ("PREPARE", "Prepare supplies"),
        ("EVACUATE", "Evacuate now"),
    )
    observations = []
    profiles = []
    presence = []
    for index in range(observation_count):
        risk = bool(index % 2)
        trust = bool((index // 3) % 2)
        contacted = bool((index // 2) % 2)
        decision_point = index % 3 + 1
        colour = "red" if (index // 4) % 2 else "blue"
        logits = np.array(
            [
                0.2 - 0.65 * risk - 0.25 * contacted,
                -0.1 + 0.35 * trust + 0.15 * (decision_point == 2),
                -0.2 + 0.85 * risk + 0.42 * contacted + 0.30 * (colour == "red"),
            ]
        )
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        action_index = int(rng.choice(len(actions), p=probabilities))
        action_key, action_label = actions[action_index]
        observation_id = f"obs-{index:04d}"
        profile_status = "semantic_failure" if index in {17, 113} else "frozen"
        semantic_error = "synthetic semantic failure" if profile_status != "frozen" else ""
        profile = {
            "observation_id": observation_id,
            "agent_type_id": "AT_CITIZEN",
            "agent_type": "Citizen",
            "agent_id": f"agent-{index % 40:02d}",
            "profile_status": profile_status,
            "semantic_error": semantic_error,
            "highlevel_ids": (
                [
                    category_id
                    for category_id, value in (
                        ("HLC_RISK", risk),
                        ("HLC_TRUST", trust),
                    )
                    if value
                ]
                if profile_status == "frozen"
                else []
            ),
            "categories": [],
            "supporting_signal_ids": [],
            "table_schema": SOURCE_TABLE_SCHEMA,
        }
        observations.append(
            {
                "observation_id": observation_id,
                "agent_id": f"agent-{index % 40:02d}",
                "agent_type_id": "AT_CITIZEN",
                "agent_type": "Citizen",
                "normalized_agent_type": "citizen",
                "context": {
                    "decision_point": decision_point,
                    "tick": index,
                    "abm_colour": colour,
                    "contacted_before_decision": contacted,
                    "routed_task_id": "RT_PROTECTIVE_ACTION",
                    "action_space_id": "AS_PROTECTIVE_ACTION",
                    "decision_context_id": f"ctx-{index:04d}",
                    "task_id": "T1",
                    "task_title": "Protective action",
                    "task_instruction": "Choose a protective action.",
                    "source_answer_slot_id": "slot-protective-action",
                },
                "realised_action": {
                    "action_space_id": "AS_PROTECTIVE_ACTION",
                    "key": action_key,
                    "label": action_label,
                },
                "surfaced_response": "Synthetic response.",
                "frozen_profile": deepcopy(profile),
            }
        )
        profiles.append(profile)
        if profile_status == "frozen":
            presence.extend(
                {
                    "observation_id": observation_id,
                    "agent_type_id": "AT_CITIZEN",
                    "highlevel_id": category_id,
                    "category_present": value,
                    "table_schema": SOURCE_TABLE_SCHEMA,
                }
                for category_id, value in (
                    ("HLC_RISK", risk),
                    ("HLC_TRUST", trust),
                )
            )

    measurement = {
        "schema": "reflection_measurement",
        "table_schema": SOURCE_TABLE_SCHEMA,
        "run_id": "run_regression_fixture",
        "status": "awaiting_controls",
        "counts": {
            "realised_observation_count": observation_count,
            "frozen_profile_count": observation_count - 2,
            "semantic_failure_count": 2,
        },
        "agent_types": [
            {
                "agent_type_id": "AT_CITIZEN",
                "agent_type": "Citizen",
                "normalized_agent_type": "citizen",
                "observation_count": observation_count,
                "category_count": 2,
                "semantic_failure_count": 2,
                "table_schema": SOURCE_TABLE_SCHEMA,
            }
        ],
        "identity_catalogues": {
            "full_task_catalog": {},
            "routed_task_catalog": {
                "RT_PROTECTIVE_ACTION": {
                    "routed_task_id": "RT_PROTECTIVE_ACTION",
                    "action_space_id": "AS_PROTECTIVE_ACTION",
                    "display_label": "Protective action",
                }
            },
            "action_space_catalog": {
                "AS_PROTECTIVE_ACTION": {
                    "action_space_id": "AS_PROTECTIVE_ACTION",
                    "mode": "catalogue",
                    "options": [
                        {"key": key, "label": label} for key, label in actions
                    ],
                }
            },
            "detected_colours": ["blue", "red"],
        },
        "observations": observations,
        "tables": {
            "agent_type_scope_table": [
                {
                    "agent_type_id": "AT_CITIZEN",
                    "agent_type": "Citizen",
                    "table_schema": SOURCE_TABLE_SCHEMA,
                }
            ],
            "observation_profile_table": profiles,
            "category_presence_table": presence,
            "high_level_category_table": [
                {
                    "agent_type_id": "AT_CITIZEN",
                    "agent_type": "Citizen",
                    "normalized_agent_type": "citizen",
                    "highlevel_id": "HLC_RISK",
                    "highlevel_label": "Risk perception",
                    "table_schema": SOURCE_TABLE_SCHEMA,
                },
                {
                    "agent_type_id": "AT_CITIZEN",
                    "agent_type": "Citizen",
                    "normalized_agent_type": "citizen",
                    "highlevel_id": "HLC_TRUST",
                    "highlevel_label": "Authority trust",
                    "table_schema": SOURCE_TABLE_SCHEMA,
                },
            ],
        },
        "provenance": {name: [] for name in PROVENANCE_TABLES},
    }
    measurement["measurement_sha256"] = _sha256(measurement)
    return measurement


def _request(measurement: dict, *, models: list[dict] | None = None) -> dict:
    if models is None:
        models = [
            {
                "model_family": "binary_logit",
                "focal_action_key": "EVACUATE",
                "key_predictor_ids": [
                    "theme_presence::HLC_RISK",
                    "context::contacted_before_decision",
                ],
                "adjustment_control_ids": [
                    "context::decision_point",
                    "context::abm_colour",
                ],
                "reference_levels": {
                    "context::decision_point": 1,
                    "context::abm_colour": "blue",
                },
            },
            {
                "model_family": "multinomial_logit",
                "outcome_reference_action_key": "NO_ACTION",
                "key_predictor_ids": ["theme_presence::HLC_RISK"],
                "adjustment_control_ids": [
                    "context::contacted_before_decision",
                    "context::decision_point",
                ],
                "reference_levels": {"context::decision_point": 1},
            },
        ]
    return {
        "schema": REGRESSION_REQUEST_SCHEMA_VERSION,
        "run_id": measurement["run_id"],
        "measurement_sha256": measurement["measurement_sha256"],
        "scope": {
            "agent_type_id": "AT_CITIZEN",
            "action_space_id": "AS_PROTECTIVE_ACTION",
        },
        "models": models,
    }


def test_catalogue_normalizes_context_themes_and_outcomes() -> None:
    measurement = _measurement()
    original = deepcopy(measurement)

    catalog = build_reflection_regression_catalog(measurement)

    assert catalog["schema"] == REGRESSION_CATALOG_SCHEMA_VERSION
    assert catalog["table_schema"] == REGRESSION_TABLE_SCHEMA_VERSION
    assert catalog["counts"] == {
        "scope_count": 1,
        "variable_count": 6,
        "outcome_level_count": 3,
    }
    scope = catalog["tables"]["scope_catalog_table"][0]
    assert scope["agent_type_id"] == "AT_CITIZEN"
    assert scope["action_space_id"] == "AS_PROTECTIVE_ACTION"
    assert scope["semantic_failure_count"] == 2
    variables = {
        row["variable_id"]: row
        for row in catalog["tables"]["variable_catalog_table"]
    }
    assert "context::action_space_id" not in variables
    assert variables["context::decision_point"]["data_type"] == "categorical"
    assert [row["value"] for row in variables["context::decision_point"]["levels"]] == [
        1,
        2,
        3,
    ]
    assert variables["context::contacted_before_decision"]["data_type"] == "binary"
    assert variables["theme_presence::HLC_RISK"]["default_reference"] is False
    assert variables["theme_presence::HLC_RISK"]["missing_count"] == 2
    assert measurement == original


def test_binary_and_multinomial_models_return_deterministic_ui_ready_tables() -> None:
    measurement = _measurement()
    request = _request(measurement)
    original_measurement = deepcopy(measurement)
    original_request = deepcopy(request)

    first = run_reflection_regression(measurement, request)
    second = run_reflection_regression(measurement, request)

    assert first == second
    assert measurement == original_measurement
    assert request == original_request
    assert first["schema"] == REGRESSION_RESULT_SCHEMA_VERSION
    assert first["status"] == "complete"
    assert first["counts"]["requested_model_count"] == 2
    assert first["counts"]["successful_model_count"] == 2
    assert first["counts"]["excluded_observation_membership_count"] == 4
    assert set(first["tables"]) == {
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
    }
    assert {row["model_family"] for row in first["tables"]["fit_summary_table"]} == {
        "binary_logit",
        "multinomial_logit",
    }
    assert first["tables"]["coefficient_table"]
    assert all(
        row["table_schema"] == REGRESSION_TABLE_SCHEMA_VERSION
        for rows in first["tables"].values()
        for row in rows
    )
    assert {
        row["evaluation_scope"]
        for row in first["tables"]["classification_metric_table"]
    } == {"in_sample"}
    assert any(
        row.get("roc_auc") is not None
        for row in first["tables"]["classification_metric_table"]
    )
    json.dumps(first, allow_nan=False)
    validate_reflection_regression_result(first)


def test_multinomial_probability_changes_sum_to_zero() -> None:
    measurement = _measurement()
    request = _request(measurement)
    result = run_reflection_regression(measurement, request)
    model_family_by_id = {
        row["model_id"]: row["model_family"]
        for row in result["tables"]["model_specification_table"]
    }
    multinomial_rows = [
        row
        for row in result["tables"]["probability_contrast_table"]
        if model_family_by_id[row["model_id"]] == "multinomial_logit"
    ]
    grouped: dict[tuple[str, str], float] = {}
    for row in multinomial_rows:
        key = (row["variable_id"], json.dumps(row["comparison_level"], sort_keys=True))
        grouped[key] = grouped.get(key, 0.0) + row["probability_change"]
    assert grouped
    assert all(abs(value) < 1e-10 for value in grouped.values())


def test_scope_and_model_contracts_reject_ambiguous_requests() -> None:
    measurement = _measurement()
    wrong_scope = _request(measurement)
    wrong_scope["scope"]["action_space_id"] = "AS_OTHER"
    with pytest.raises(ReflectionRegressionError, match="one observed"):
        run_reflection_regression(measurement, wrong_scope)

    overlap = _request(
        measurement,
        models=[
            {
                "model_family": "binary_logit",
                "focal_action_key": "EVACUATE",
                "key_predictor_ids": ["theme_presence::HLC_RISK"],
                "adjustment_control_ids": ["theme_presence::HLC_RISK"],
                "reference_levels": {},
            }
        ],
    )
    with pytest.raises(ReflectionRegressionError, match="both Key X"):
        run_reflection_regression(measurement, overlap)

    missing_reference = _request(
        measurement,
        models=[
            {
                "model_family": "binary_logit",
                "focal_action_key": "EVACUATE",
                "key_predictor_ids": ["context::decision_point"],
                "adjustment_control_ids": [],
                "reference_levels": {},
            }
        ],
    )
    with pytest.raises(ReflectionRegressionError, match="explicitly select"):
        run_reflection_regression(measurement, missing_reference)


def test_zero_variance_and_insufficient_clusters_are_not_testable() -> None:
    measurement = _measurement()
    constant_request = _request(
        measurement,
        models=[
            {
                "model_family": "binary_logit",
                "focal_action_key": "EVACUATE",
                "key_predictor_ids": ["context::routed_task_id"],
                "adjustment_control_ids": [],
                "reference_levels": {
                    "context::routed_task_id": "RT_PROTECTIVE_ACTION"
                },
            }
        ],
    )
    constant_result = run_reflection_regression(measurement, constant_request)
    assert constant_result["status"] == "not_testable"
    assert constant_result["tables"]["fit_summary_table"][0]["reason"] == (
        "ZERO_VARIANCE_PREDICTOR"
    )

    clustered_request = _request(
        measurement,
        models=[
            {
                "model_family": "binary_logit",
                "focal_action_key": "EVACUATE",
                "key_predictor_ids": ["theme_presence::HLC_RISK"],
                "adjustment_control_ids": [],
                "reference_levels": {},
                "covariance": {
                    "type": "cluster_cr1",
                    "cluster_field": "agent_id",
                    "minimum_cluster_count": 50,
                },
            }
        ],
    )
    clustered_result = run_reflection_regression(measurement, clustered_request)
    assert clustered_result["status"] == "not_testable"
    assert clustered_result["tables"]["fit_summary_table"][0]["reason"] == (
        "INSUFFICIENT_CLUSTER_COUNT"
    )


@pytest.mark.parametrize(
    "covariance",
    [
        {"type": "model_based"},
        {"type": "hc1"},
        {"type": "hc3"},
        {
            "type": "cluster_cr1",
            "cluster_field": "agent_id",
            "minimum_cluster_count": 20,
        },
    ],
)
def test_supported_covariance_methods_produce_finite_inference(covariance) -> None:
    measurement = _measurement()
    request = _request(
        measurement,
        models=[
            {
                "model_family": "binary_logit",
                "focal_action_key": "EVACUATE",
                "key_predictor_ids": ["theme_presence::HLC_RISK"],
                "adjustment_control_ids": ["context::contacted_before_decision"],
                "reference_levels": {},
                "covariance": covariance,
            }
        ],
    )

    result = run_reflection_regression(measurement, request)

    assert result["status"] == "complete"
    summary = result["tables"]["fit_summary_table"][0]
    assert summary["covariance_type"] == covariance["type"]
    assert summary["focal_event_count"] > 0
    assert summary["non_focal_event_count"] > 0
    assert all(
        np.isfinite(row["standard_error"])
        for row in result["tables"]["coefficient_table"]
    )


def test_hash_tampering_and_result_tampering_fail_closed() -> None:
    measurement = _measurement()
    request = _request(measurement)
    request["measurement_sha256"] = "0" * 64
    with pytest.raises(ReflectionRegressionError, match="does not match"):
        run_reflection_regression(measurement, request)

    valid_request = _request(measurement)
    result = run_reflection_regression(measurement, valid_request)
    tampered = deepcopy(result)
    tampered["analysis_id"] = "REG_tampered"
    with pytest.raises(ReflectionRegressionError, match="identity"):
        validate_reflection_regression_result(tampered)
