from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import pytest

from reflection_engine.Reflection_engine_UI.components import measurement_view
from reflection_engine.Reflection_engine_UI.components.measurement_view import (
    ActiveReflectionView,
    UnsupportedReflectionError,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    MEASUREMENT_SCHEMA_VERSION,
    V3_TABLE_SCHEMA_VERSION,
)


def _digest(value: dict) -> str:
    detached = deepcopy(value)
    detached.pop("measurement_sha256", None)
    encoded = json.dumps(
        detached,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _measurement() -> dict:
    table_schema = V3_TABLE_SCHEMA_VERSION
    value = {
        "schema": MEASUREMENT_SCHEMA_VERSION,
        "table_schema": table_schema,
        "run_id": "run-current",
        "agent_types": [
            {
                "agent_type_id": "AT-1",
                "agent_type": "Citizen",
                "table_schema": table_schema,
            }
        ],
        "observations": [
            {
                "observation_id": "OBS-int",
                "agent_type_id": "AT-1",
                "agent_id": 1,
                "context": {"decision_point": 1},
            },
            {
                "observation_id": "OBS-str",
                "agent_type_id": "AT-1",
                "agent_id": "1",
                "context": {"decision_point": 1},
            },
        ],
        "tables": {
            "observation_profile_table": [
                {
                    "observation_id": "OBS-int",
                    "table_schema": table_schema,
                },
                {
                    "observation_id": "OBS-str",
                    "table_schema": table_schema,
                },
            ],
            "low_level_signal_table": [],
            "source_span_table": [],
            "signal_occurrence_table": [],
        },
        "provenance": {
            name: []
            for name in (
                "evidence_catalog_table",
                "chain_step_table",
                "answer_ledger_table",
                "direct_carryover_table",
                "simulation_tool_call_table",
                "harness_trace_table",
                "docking_protocol_table",
            )
        },
    }
    value["measurement_sha256"] = _digest(value)
    return value


def _result(measurement: dict) -> dict:
    return {
        "schema": "reflection_descriptive_results",
        "table_schema": V3_TABLE_SCHEMA_VERSION,
        "run_id": measurement["run_id"],
        "measurement_sha256": measurement["measurement_sha256"],
        "status": "complete",
        "cohort_results": {},
        "tables": {},
    }


def test_active_view_binds_result_measurement_hash_and_typed_index() -> None:
    measurement = _measurement()
    active = ActiveReflectionView.build(_result(measurement), measurement)

    assert active.run_id == "run-current"
    assert active.index.selected_observations("AT-1", "int:1", 1)[0][
        "observation_id"
    ] == "OBS-int"
    assert active.index.selected_observations("AT-1", 'str:"1"', 1)[0][
        "observation_id"
    ] == "OBS-str"


def test_active_view_validates_and_builds_its_index_once(monkeypatch) -> None:
    measurement = _measurement()
    validation_calls = 0
    index_calls = 0
    original_validate = measurement_view.validate_reflection_measurement
    original_build = measurement_view.MeasurementViewIndex.build.__func__

    def counted_validate(value):
        nonlocal validation_calls
        validation_calls += 1
        return original_validate(value)

    def counted_build(cls, value, **kwargs):
        nonlocal index_calls
        index_calls += 1
        return original_build(cls, value, **kwargs)

    monkeypatch.setattr(
        measurement_view,
        "validate_reflection_measurement",
        counted_validate,
    )
    monkeypatch.setattr(
        measurement_view.MeasurementViewIndex,
        "build",
        classmethod(counted_build),
    )

    active = ActiveReflectionView.build(_result(measurement), measurement)
    for _ in range(5):
        assert active.index.selected_observations("AT-1", "int:1", 1)

    assert validation_calls == 1
    assert index_calls == 1


@pytest.mark.parametrize("field", ["schema", "run_id", "measurement_sha256"])
def test_active_view_rejects_noncanonical_or_mismatched_result(field: str) -> None:
    measurement = _measurement()
    result = _result(measurement)
    result[field] = "mismatch"

    with pytest.raises(UnsupportedReflectionError):
        ActiveReflectionView.build(result, measurement)


def test_versioned_measurement_schema_is_unsupported_without_translation() -> None:
    measurement = _measurement()
    measurement["schema"] = "reflection_measurement.v3"
    measurement["measurement_sha256"] = _digest(measurement)

    with pytest.raises(UnsupportedReflectionError):
        ActiveReflectionView.build(_result(measurement), measurement)
