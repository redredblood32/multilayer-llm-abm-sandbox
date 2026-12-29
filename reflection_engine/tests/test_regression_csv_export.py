from __future__ import annotations

import csv
from copy import deepcopy
from io import StringIO

import pytest

from reflection_engine.Reflection_engine_main.regression_csv_export import (
    FIXED_COLUMNS,
    build_reflection_regression_csv,
)


def _export_input() -> tuple[dict, dict]:
    uploaded = {
        "schema_version": "reflection_signals.v2",
        "run_id": "simulation-run",
        "agents": [
            {
                "agent_id": "001234567890123456789",
                "agent_type": "Household",
                "decisions": [
                    {
                        "decision_context_id": "context-household",
                        "decision_point": 1,
                        "tick": 2,
                        "surroundings": [
                            {
                                "source": "ABM",
                                "path": '$["road"]["status"]',
                                "value": "restricted",
                            },
                            {
                                "source": "ABM",
                                "path": '$["road-status"]',
                                "value": "open",
                            },
                            {
                                "source": "NETWORK",
                                "path": '$["messages"]',
                                "value": 3,
                            },
                            {
                                "source": "ABM",
                                "path": '$["nested"]',
                                "value": {"not": "scalar"},
                            },
                        ],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "status": "completed",
                            },
                            {
                                "task_id": "T2",
                                "task_ordinal": 2,
                                "status": "completed",
                            },
                            {
                                "task_id": "T3",
                                "task_ordinal": 3,
                                "status": "failed",
                            },
                        ],
                    }
                ],
            },
            {
                "agent_id": "OFF-2",
                "agent_type": "Officer",
                "decisions": [
                    {
                        "decision_context_id": "context-officer",
                        "decision_point": 1,
                        "tick": 2,
                        "surroundings": [
                            {
                                "source": "ABM",
                                "path": '$["siren"]["active"]',
                                "value": True,
                            }
                        ],
                        "tasks": [
                            {
                                "task_id": "T1",
                                "task_ordinal": 1,
                                "status": "completed",
                            }
                        ],
                    }
                ],
            },
        ],
    }
    observations = [
        {
            "observation_id": "context-household::T1",
            "agent_id": "001234567890123456789",
            "agent_type_id": "AT_household",
            "agent_type": "Household",
            "context": {
                "decision_context_id": "context-household",
                "decision_point": 1,
                "tick": 2,
                "task_id": "T1",
                "task_title": "=Immediate action",
                "routed_task_id": "RT_household_1",
                "abm_colour": "red",
                "contacted_before_decision": False,
            },
            "realised_action": {
                "action_space_id": "AS_protective",
                "key": "EVACUATE",
                "label": "+Evacuate now",
            },
            "surfaced_response": "Excluded response text.",
        },
        {
            "observation_id": "context-household::T2",
            "agent_id": "001234567890123456789",
            "agent_type_id": "AT_household",
            "agent_type": "Household",
            "context": {
                "decision_context_id": "context-household",
                "decision_point": 1,
                "tick": 2,
                "task_id": "T2",
                "task_title": "Explain action",
                "routed_task_id": "RT_household_2",
                "abm_colour": "red",
                "contacted_before_decision": True,
            },
            "realised_action": {
                "action_space_id": "AS_explanation",
                "key": "EXPLAINED",
                "label": "Explained",
            },
        },
        {
            "observation_id": "context-officer::T1",
            "agent_id": "OFF-2",
            "agent_type_id": "AT_officer",
            "agent_type": "Officer",
            "context": {
                "decision_context_id": "context-officer",
                "decision_point": 1,
                "tick": 2,
                "task_id": "T1",
                "task_title": "Issue direction",
                "routed_task_id": "RT_officer_1",
                "abm_colour": "blue",
                "contacted_before_decision": False,
            },
            "realised_action": {
                "action_space_id": "AS_direction",
                "key": "DIRECT",
                "label": "Direct evacuation",
            },
        },
    ]
    measurement = {
        "schema": "reflection_measurement",
        "run_id": "simulation-run",
        "observations": observations,
        "tables": {
            "low_level_signal_table": [
                {
                    "signal_id": "S1",
                    "observation_id": "context-household::T1",
                    "agent_type_id": "AT_household",
                    "agent_type": "Household",
                    "low_level_label": "Fire proximity",
                    "direction": "positive",
                },
                {
                    "signal_id": "S1-duplicate-label",
                    "observation_id": "context-household::T1",
                    "agent_type_id": "AT_household",
                    "agent_type": "Household",
                    "low_level_label": "Fire proximity",
                    "direction": "positive",
                },
                {
                    "signal_id": "S2",
                    "observation_id": "context-household::T1",
                    "agent_type_id": "AT_household",
                    "agent_type": "Household",
                    "low_level_label": "Fire proximity",
                    "direction": "negative",
                },
                {
                    "signal_id": "S3",
                    "observation_id": "context-household::T2",
                    "agent_type_id": "AT_household",
                    "agent_type": "Household",
                    "low_level_label": "Risk evidence",
                    "direction": "mixed",
                },
                {
                    "signal_id": "S4",
                    "observation_id": "context-officer::T1",
                    "agent_type_id": "AT_officer",
                    "agent_type": "Officer",
                    "low_level_label": "Calm authority",
                    "direction": "positive",
                },
            ],
            "high_level_category_table": [
                {
                    "agent_type_id": "AT_household",
                    "agent_type": "Household",
                    "highlevel_id": "HL_risk_1",
                    "highlevel_label": "Risk awareness",
                },
                {
                    "agent_type_id": "AT_household",
                    "agent_type": "Household",
                    "highlevel_id": "HL_risk_2",
                    "highlevel_label": "Risk-awareness",
                },
                {
                    "agent_type_id": "AT_officer",
                    "agent_type": "Officer",
                    "highlevel_id": "HL_authority",
                    "highlevel_label": "Authority",
                },
            ],
            "category_presence_table": [
                {
                    "observation_id": "context-household::T1",
                    "agent_type_id": "AT_household",
                    "highlevel_id": "HL_risk_1",
                    "category_present": True,
                },
                {
                    "observation_id": "context-household::T1",
                    "agent_type_id": "AT_household",
                    "highlevel_id": "HL_risk_2",
                    "category_present": False,
                },
                {
                    "observation_id": "context-officer::T1",
                    "agent_type_id": "AT_officer",
                    "highlevel_id": "HL_authority",
                    "category_present": True,
                },
            ],
            "observation_profile_table": [
                {
                    "observation_id": "context-household::T1",
                    "profile_status": "frozen",
                },
                {
                    "observation_id": "context-household::T2",
                    "profile_status": "semantic_failure",
                },
                {
                    "observation_id": "context-officer::T1",
                    "profile_status": "frozen",
                },
            ],
        },
    }
    return uploaded, measurement


def _read_export(content: bytes) -> tuple[list[str], list[dict[str, str]]]:
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(StringIO(text, newline=""))
    return list(reader.fieldnames or []), list(reader)


def test_export_builds_one_wide_regression_ready_csv() -> None:
    uploaded, measurement = _export_input()
    exported = build_reflection_regression_csv(
        reflection_run_id="reflection/run",
        uploaded_json=uploaded,
        measurement=measurement,
    )

    fields, rows = _read_export(exported.content)
    assert exported.content.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in exported.content
    assert exported.file_name == (
        "reflection_regression_data_simulation-run_reflection_run.csv"
    )
    assert tuple(fields[: len(FIXED_COLUMNS)]) == FIXED_COLUMNS
    assert exported.row_count == 3
    assert exported.column_count == len(fields)
    assert exported.state_predictor_count == 4
    assert exported.signal_predictor_count == 4
    assert exported.theme_predictor_count == 3
    assert "task_instruction" not in fields
    assert "surfaced_response" not in fields
    assert "reflection_high_level_labels" not in fields
    assert "reflection_low_level_labels" not in fields

    road_fields = [
        field for field in fields if field.startswith("state__abm__road_status__")
    ]
    risk_theme_fields = [
        field
        for field in fields
        if field.startswith("theme__household__risk_awareness__")
    ]
    assert len(road_fields) == 2
    assert len(set(road_fields)) == 2
    assert all(len(field.rsplit("__", 1)[-1]) == 8 for field in road_fields)
    assert len(risk_theme_fields) == 2

    by_id = {row["observation_id"]: row for row in rows}
    household = by_id["context-household::T1"]
    failure = by_id["context-household::T2"]
    officer = by_id["context-officer::T1"]
    assert household["agent_id"] == "001234567890123456789"
    assert household["task_ordinal"] == "1"
    assert household["task_title"] == "'=Immediate action"
    assert household["action_label"] == "'+Evacuate now"
    assert household["contacted_before_decision"] == "0"
    assert failure["contacted_before_decision"] == "1"
    assert {household[field] for field in road_fields} == {"open", "restricted"}
    assert {failure[field] for field in road_fields} == {"open", "restricted"}
    assert officer["state__abm__siren_active"] == "1"
    assert household["state__network__messages"] == "3"
    assert officer["state__network__messages"] == ""

    positive = "signal__household__fire_proximity__positive"
    negative = "signal__household__fire_proximity__negative"
    mixed = "signal__household__risk_evidence__mixed"
    officer_signal = "signal__officer__calm_authority__positive"
    assert household[positive] == "1"
    assert household[negative] == "1"
    assert household[mixed] == "0"
    assert household[officer_signal] == ""
    assert failure[positive] == "0"
    assert failure[negative] == "0"
    assert failure[mixed] == "1"
    assert officer[officer_signal] == "1"
    assert officer[positive] == ""

    present_risk = next(
        field for field in risk_theme_fields if household[field] == "1"
    )
    absent_risk = next(
        field for field in risk_theme_fields if household[field] == "0"
    )
    assert present_risk != absent_risk
    assert all(failure[field] == "" for field in risk_theme_fields)
    assert all(officer[field] == "" for field in risk_theme_fields)
    assert officer["theme__officer__authority"] == "1"
    assert household["theme__officer__authority"] == ""
    assert any("omitted nested ABM state" in item for item in exported.warnings)
    assert any("'task_title'" in item for item in exported.warnings)
    assert any("'action_label'" in item for item in exported.warnings)


def test_export_is_deterministic_when_source_tables_are_reordered() -> None:
    uploaded, measurement = _export_input()
    expected = build_reflection_regression_csv(
        reflection_run_id="reflection-run",
        uploaded_json=uploaded,
        measurement=measurement,
    )

    reordered_upload = deepcopy(uploaded)
    reordered_upload["agents"].reverse()
    for agent in reordered_upload["agents"]:
        agent["decisions"].reverse()
        for decision in agent["decisions"]:
            decision["surroundings"].reverse()
            decision["tasks"].reverse()
    reordered_measurement = deepcopy(measurement)
    reordered_measurement["observations"].reverse()
    for rows in reordered_measurement["tables"].values():
        rows.reverse()

    actual = build_reflection_regression_csv(
        reflection_run_id="reflection-run",
        uploaded_json=reordered_upload,
        measurement=reordered_measurement,
    )
    assert actual == expected


def test_export_rejects_conflicting_state_values() -> None:
    uploaded, measurement = _export_input()
    uploaded = deepcopy(uploaded)
    uploaded["agents"][0]["decisions"][0]["surroundings"].append(
        {
            "source": "ABM",
            "path": '$["road"]["status"]',
            "value": "clear",
        }
    )
    with pytest.raises(ValueError, match="conflicting values"):
        build_reflection_regression_csv(
            reflection_run_id="reflection-run",
            uploaded_json=uploaded,
            measurement=measurement,
        )


def test_export_rejects_missing_or_mismatched_measurements() -> None:
    uploaded, measurement = _export_input()
    with pytest.raises(ValueError, match="frozen measurement"):
        build_reflection_regression_csv(
            reflection_run_id="reflection-run",
            uploaded_json=uploaded,
            measurement=None,
        )
    historical = deepcopy(measurement)
    historical["schema"] = "legacy_measurement"
    with pytest.raises(ValueError, match="current frozen measurement"):
        build_reflection_regression_csv(
            reflection_run_id="reflection-run",
            uploaded_json=uploaded,
            measurement=historical,
        )
    mismatched = deepcopy(measurement)
    mismatched["run_id"] = "different-run"
    with pytest.raises(ValueError, match="run IDs do not match"):
        build_reflection_regression_csv(
            reflection_run_id="reflection-run",
            uploaded_json=uploaded,
            measurement=mismatched,
        )

