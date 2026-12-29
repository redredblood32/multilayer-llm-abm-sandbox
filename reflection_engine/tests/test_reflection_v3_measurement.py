from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import pytest

from reflection_engine.Reflection_engine_UI.fixtures.build_agent_view_fixtures import (
    build_fixture,
)
from reflection_engine.Reflection_engine_main.reflection_measurement import (
    CONTEXT_CONTROL_FIELDS,
    DEFAULT_CONTEXT_CONTROLS,
    ReflectionMeasurementError,
    build_controlled_cohorts,
    run_reflection_measurement,
)
from reflection_engine.Reflection_engine_main.processing.hierarchical_consolidator import (
    GROUP_FIELDS,
)
from reflection_engine.Reflection_engine_main.regression_csv_export import (
    build_reflection_regression_csv,
)
from reflection_engine.Reflection_engine_main.reflection_run_store import (
    ReflectionRunStore,
)
from reflection_engine.tests.semantic_embedding_test_support import (
    distinct_label_embeddings,
)


def _synthetic_payload() -> dict:
    payload = build_fixture("smoke")
    for agent, agent_type in zip(
        payload["agents"],
        ("Citizen", "Police", "Employer", "Employer"),
    ):
        agent["agent_type"] = agent_type
    return payload


def _atomic_batch(request: dict) -> dict:
    directions = ("positive", "negative", "mixed")
    results = []
    for index, item in enumerate(request["items"]):
        text = item["context"]["segment_text"]
        results.append(
            {
                "item_id": item["item_id"],
                "atoms": [
                    {
                        "text": text,
                        "source_start": 0,
                        "source_end": len(text),
                        "local_label": (
                            "economic evidence"
                            if str(item["context"]["task_id"]) == "T1"
                            else "risk evidence"
                        ),
                        "semantic_label": directions[index % len(directions)],
                        "atomic_note": "One exact source signal.",
                        "confidence": "high",
                    }
                ],
            }
        )
    return {"results": results}


def _highlevel(wire: dict) -> dict:
    return {
        "groups": {
            "fields": GROUP_FIELDS,
            "rows": [
                [
                    (
                        "Economic situation"
                        if "economic" in str(row[1]).casefold()
                        else "Risk perception"
                    ),
                    (
                        "Economic circumstances represented in the response."
                        if "economic" in str(row[1]).casefold()
                        else "Perceived situational risk."
                    ),
                    [row[0]],
                ]
                for row in wire["items"]["rows"]
            ],
        },
    }


def _measurement(payload: dict, *, batch_scopes: list[set[str]] | None = None) -> dict:
    def batch(request: dict) -> dict:
        if batch_scopes is not None:
            batch_scopes.append(
                {str(item["context"]["cohort_id"]) for item in request["items"]}
            )
        return _atomic_batch(request)

    return run_reflection_measurement(
        payload,
        llm_options={
            "atomic_batch_labeler": batch,
            "hierarchical_llm": _highlevel,
            "semantic_embedding_callable": distinct_label_embeddings,
        },
    )


def _configuration(measurement: dict, agent_type: str, **changes) -> dict:
    value = {
        "run_id": measurement["run_id"],
        "agent_type": agent_type,
        "context_controls": dict(DEFAULT_CONTEXT_CONTROLS),
        "controlled_highlevel_ids": [],
    }
    value.update(changes)
    return value


def _apply_all_controls(
    store: ReflectionRunStore,
    draft,
    measurement: dict,
    *,
    context_controls: dict[str, bool] | None = None,
):
    for state in list(draft.agent_type_states.values()):
        draft = store.apply_measurement_controls(
            draft.run_id,
            agent_type=state["agent_type"],
            configuration=_configuration(
                measurement,
                state["agent_type"],
                **(
                    {"context_controls": dict(context_controls)}
                    if context_controls is not None
                    else {}
                ),
            ),
            expected_revision=draft.revision,
        )
    return draft


def test_measurement_isolates_simulated_agent_types_and_freezes_profiles() -> None:
    payload = _synthetic_payload()
    original = deepcopy(payload)
    batch_scopes: list[set[str]] = []

    measurement = _measurement(payload, batch_scopes=batch_scopes)

    assert payload == original
    assert [row["agent_type"] for row in measurement["agent_types"]] == [
        "Citizen",
        "Employer",
        "Police",
    ]
    assert "Responder" not in {row["agent_type"] for row in measurement["agent_types"]}
    assert measurement["counts"]["realised_observation_count"] == 12
    assert measurement["counts"]["frozen_profile_count"] == 12
    assert measurement["counts"]["semantic_failure_count"] == 0
    assert batch_scopes and all(len(scope_ids) == 1 for scope_ids in batch_scopes)
    assert len(
        {
            row["agent_type_id"]
            for row in measurement["tables"]["high_level_category_table"]
        }
    ) == 3
    assert all(
        row["profile_status"] == "frozen"
        for row in measurement["tables"]["observation_profile_table"]
    )
    assert all(
        "source_span_ids" in category
        for profile in measurement["tables"]["observation_profile_table"]
        for category in profile["categories"]
    )
    assert len(measurement["provenance"]["simulation_tool_call_table"]) == len(
        payload["simulation_context"]["simulation_tool_call_table"]
    )
    assert all(
        row["table_schema"] == measurement["table_schema"]
        for row in measurement["provenance"]["simulation_tool_call_table"]
    )


def test_measurement_freezes_optional_harness_trace_provenance() -> None:
    payload = _synthetic_payload()
    agent = payload["agents"][0]
    decision = agent["decisions"][0]
    task = decision["tasks"][0]
    payload["simulation_context"]["harness_trace_table"] = [
        {
            "agent_id": agent["agent_id"],
            "decision_context_id": decision["decision_context_id"],
            "decision_point": decision["decision_point"],
            "tick": decision["tick"],
            "step_id": "agent-cycle",
            "trace_id": decision["decision_context_id"] + "::harness::1",
            "sequence": 1,
            "subagent_name": "Responder",
            "role": "responder",
            "provider": "openrouter",
            "model": "example/model",
            "status": "completed",
            "task_ids": [task["task_id"]],
            "input": {"question": task["instruction"]},
            "output": {"story": task["answer"]["raw"]},
        }
    ]

    measurement = _measurement(payload)
    frozen = measurement["provenance"]["harness_trace_table"]

    assert len(frozen) == 1
    assert frozen[0]["role"] == "responder"
    assert frozen[0]["model"] == "example/model"
    assert frozen[0]["table_schema"] == measurement["table_schema"]


def test_measurement_freezes_required_raw_dockings() -> None:
    payload = _synthetic_payload()
    agent = payload["agents"][0]
    decision = agent["decisions"][0]
    raw_payload = {
        "sender_id": "generator-001",
        "receiver_id": agent["agent_id"],
        "element_type": "tool",
        "content": [{"warning": {"severity": "high"}}],
        "narrative": "Government warning.",
    }
    payload["simulation_context"]["docking_protocol_table"] = [
        {
            "docking_id": "DOCK-1",
            "capture_sequence": 1,
            "result_ordinal": 1,
            "decision_point": decision["decision_point"],
            "tick": decision["tick"],
            "step_id": "generator-cycle",
            "execution_scope": "flat",
            "decision_context_id": None,
            "delivery_status": "landed",
            "sender_memory_event_id": None,
            "receiver_memory_event_id": "ME1",
            "payload": raw_payload,
        }
    ]

    measurement = _measurement(payload)
    frozen = measurement["provenance"]["docking_protocol_table"]

    assert len(frozen) == 1
    assert frozen[0]["payload"] == raw_payload
    assert frozen[0]["delivery_status"] == "landed"
    assert frozen[0]["table_schema"] == measurement["table_schema"]

    legacy = _synthetic_payload()
    legacy["simulation_context"].pop("docking_protocol_table")
    legacy["contract_revision"] = (
        "sha256:3aa6ecf9854676fd643163a942e06cc859d5b82ced529b459acc769581b082ea"
    )
    legacy_measurement = _measurement(legacy)
    assert legacy_measurement["provenance"]["docking_protocol_table"] == []


def test_measurement_emits_only_canonical_reflection_discriminators() -> None:
    measurement = _measurement(_synthetic_payload())

    assert measurement["schema"] == "reflection_measurement"
    assert measurement["table_schema"] == "reflection_symbolic_tables"
    for tables in (measurement["tables"], measurement["provenance"]):
        for rows in tables.values():
            for row in rows:
                assert row.get("table_schema") == "reflection_symbolic_tables"
                assert "table_schema_version" not in row
                assert "dataset_schema_version" not in row


def test_badge_adds_one_presence_boolean_and_direction_never_controls_membership() -> None:
    measurement = _measurement(_synthetic_payload())
    citizen = next(row for row in measurement["agent_types"] if row["agent_type"] == "Citizen")
    economic = next(
        row
        for row in measurement["tables"]["high_level_category_table"]
        if row["agent_type_id"] == citizen["agent_type_id"]
        and row["highlevel_label"] == "Economic situation"
    )
    broad_controls = {field: False for field in CONTEXT_CONTROL_FIELDS}
    result = build_controlled_cohorts(
        measurement,
        agent_type="Citizen",
        configuration=_configuration(
            measurement,
            "Citizen",
            context_controls=broad_controls,
            controlled_highlevel_ids=[economic["highlevel_id"]],
        ),
    )

    states = {
        cohort["category_states"][economic["highlevel_id"]]
        for cohort in result["cohort_catalog"].values()
    }
    assert states == {False, True}
    assert result["counts"]["cohort_count"] == 2
    assert all(
        set(cohort["defining_key"])
        == {f"category_present::{economic['highlevel_id']}"}
        for cohort in result["cohort_catalog"].values()
    )
    assert not any(
        "direction" in field.casefold()
        for cohort in result["cohort_catalog"].values()
        for field in cohort["defining_key"]
    )
    assert sum(
        cohort["observation_count"]
        for cohort in result["cohort_catalog"].values()
    ) == citizen["observation_count"]


def test_controls_are_strict_missing_context_is_unresolved_and_singletons_are_valid() -> None:
    measurement = _measurement(_synthetic_payload())
    citizen_observation = next(
        row for row in measurement["observations"] if row["agent_type"] == "Citizen"
    )
    altered = deepcopy(measurement)
    altered.pop("measurement_sha256")
    citizen_observation_id = citizen_observation["observation_id"]
    next(
        row for row in altered["observations"] if row["observation_id"] == citizen_observation_id
    )["context"]["abm_colour"] = None
    from reflection_engine.Reflection_engine_main import reflection_measurement as module

    altered["measurement_sha256"] = module._measurement_digest(altered)
    result = build_controlled_cohorts(
        altered,
        agent_type="Citizen",
        configuration=_configuration(altered, "Citizen"),
    )
    assert any(
        row["observation_id"] == citizen_observation_id
        and row["disposition"] == "missing_enabled_context"
        for row in result["unresolved_observations"]
    )
    assert all("operational" not in cohort for cohort in result["cohort_catalog"].values())
    assert all(cohort["observation_count"] >= 1 for cohort in result["cohort_catalog"].values())

    invalid = _configuration(measurement, "Citizen")
    invalid["direction"] = "positive"
    with pytest.raises(ReflectionMeasurementError, match="unsupported fields"):
        build_controlled_cohorts(
            measurement,
            agent_type="Citizen",
            configuration=invalid,
        )


def test_apply_replaces_one_type_without_changing_measurement_or_other_types(tmp_path) -> None:
    payload = _synthetic_payload()
    measurement = _measurement(payload)
    store = ReflectionRunStore(tmp_path)
    source_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    draft = store.create_measurement_draft(
        run_id=measurement["run_id"],
        uploaded_file_name="synthetic.json",
        uploaded_file_hash=hashlib.sha256(source_bytes).hexdigest(),
        uploaded_json=payload,
        source_uploaded_json=payload,
        measurement=measurement,
    )

    citizen_config = _configuration(measurement, "Citizen")
    draft = store.apply_measurement_controls(
        draft.run_id,
        agent_type="Citizen",
        configuration=citizen_config,
        expected_revision=draft.revision,
    )
    first_id = draft.agent_type_states[next(
        key for key, state in draft.agent_type_states.items() if state["agent_type"] == "Citizen"
    )]["configuration"]["configuration_id"]
    assert draft.status == "awaiting_controls"
    assert draft.measurement["measurement_sha256"] == measurement["measurement_sha256"]
    assert all(
        state["status"] == "not_configured"
        for state in draft.agent_type_states.values()
        if state["agent_type"] != "Citizen"
    )

    replacement = _configuration(
        measurement,
        "Citizen",
        context_controls={field: False for field in CONTEXT_CONTROL_FIELDS},
    )
    draft = store.apply_measurement_controls(
        draft.run_id,
        agent_type="Citizen",
        configuration=replacement,
        expected_revision=draft.revision,
    )
    citizen_state = next(
        state for state in draft.agent_type_states.values() if state["agent_type"] == "Citizen"
    )
    assert citizen_state["configuration"]["configuration_id"] != first_id
    assert draft.measurement["measurement_sha256"] == measurement["measurement_sha256"]

    citizen_type_id = citizen_state["agent_type_id"]
    applied_revision = draft.revision
    draft = store.clear_measurement_controls(
        draft.run_id,
        agent_type_id=citizen_type_id,
        expected_revision=applied_revision,
    )
    cleared = draft.agent_type_states[citizen_type_id]
    assert draft.revision == applied_revision + 1
    assert draft.status == "awaiting_controls"
    assert cleared["status"] == "not_configured"
    assert cleared["configuration"] is None
    assert cleared["cohort_result"] is None
    assert draft.measurement["measurement_sha256"] == measurement["measurement_sha256"]

    with pytest.raises(ValueError, match="changed since it was loaded"):
        store.clear_measurement_controls(
            draft.run_id,
            agent_type_id=citizen_type_id,
            expected_revision=applied_revision,
        )
    with pytest.raises(ValueError, match="already not configured"):
        store.clear_measurement_controls(
            draft.run_id,
            agent_type_id=citizen_type_id,
            expected_revision=draft.revision,
        )
    with pytest.raises(ValueError, match="not part of this draft"):
        store.clear_measurement_controls(
            draft.run_id,
            agent_type_id="AT_missing",
            expected_revision=draft.revision,
        )

    draft = store.apply_measurement_controls(
        draft.run_id,
        agent_type="Citizen",
        configuration=replacement,
        expected_revision=draft.revision,
    )

    for state in list(draft.agent_type_states.values()):
        if state["status"] == "applied":
            continue
        draft = store.apply_measurement_controls(
            draft.run_id,
            agent_type=state["agent_type"],
            configuration=_configuration(measurement, state["agent_type"]),
            expected_revision=draft.revision,
        )
    assert draft.status == "ready_to_finalize"
    ready_revision = draft.revision
    draft = store.clear_measurement_controls(
        draft.run_id,
        agent_type_id=citizen_type_id,
        expected_revision=ready_revision,
    )
    assert draft.revision == ready_revision + 1
    assert draft.status == "awaiting_controls"
    with pytest.raises(ValueError, match="Every detected simulated Agent type"):
        store.finalize_measurement_draft(
            draft.run_id,
            expected_revision=draft.revision,
        )
    draft = store.apply_measurement_controls(
        draft.run_id,
        agent_type="Citizen",
        configuration=replacement,
        expected_revision=draft.revision,
    )
    assert draft.status == "ready_to_finalize"
    completed = store.finalize_measurement_draft(
        draft.run_id,
        expected_revision=draft.revision,
    )
    assert completed.measurement["schema"] == "reflection_measurement"
    assert completed.result["status"] == "complete"
    assert completed.result["measurement_sha256"] == measurement["measurement_sha256"]
    assert not draft.draft_path.exists()
    regression_csv = build_reflection_regression_csv(
        reflection_run_id=completed.run_id,
        uploaded_json=completed.uploaded_json,
        measurement=completed.measurement,
    )
    assert regression_csv.row_count == 12
    assert regression_csv.signal_predictor_count > 0
    assert regression_csv.theme_predictor_count > 0


def test_reset_controls_clears_all_types_atomically(tmp_path) -> None:
    payload = _synthetic_payload()
    measurement = _measurement(payload)
    store = ReflectionRunStore(tmp_path)
    draft = store.create_measurement_draft(
        run_id=measurement["run_id"],
        uploaded_file_name="synthetic.json",
        uploaded_file_hash="fixture-hash",
        uploaded_json=payload,
        source_uploaded_json=payload,
        measurement=measurement,
    )
    draft = _apply_all_controls(store, draft, measurement)
    ready_revision = draft.revision

    reset = store.reset_measurement_controls(
        draft.run_id,
        expected_revision=ready_revision,
    )

    assert reset.revision == ready_revision + 1
    assert reset.status == "awaiting_controls"
    assert reset.measurement == measurement
    assert all(
        state["status"] == "not_configured"
        and state["configuration"] is None
        and state["cohort_result"] is None
        for state in reset.agent_type_states.values()
    )
    with pytest.raises(ValueError, match="changed since it was loaded"):
        store.reset_measurement_controls(
            reset.run_id,
            expected_revision=ready_revision,
        )
    with pytest.raises(ValueError, match="already reset"):
        store.reset_measurement_controls(
            reset.run_id,
            expected_revision=reset.revision,
        )


def test_completed_controls_can_restart_and_replace_without_measurement(
    tmp_path,
    monkeypatch,
) -> None:
    payload = _synthetic_payload()
    measurement = _measurement(payload)
    store = ReflectionRunStore(tmp_path)
    draft = store.create_measurement_draft(
        run_id=measurement["run_id"],
        uploaded_file_name="synthetic.json",
        uploaded_file_hash="fixture-hash",
        uploaded_json=payload,
        source_uploaded_json=payload,
        measurement=measurement,
    )
    draft = _apply_all_controls(store, draft, measurement)
    first = store.finalize_measurement_draft(
        draft.run_id,
        expected_revision=draft.revision,
    )
    first_artifact = json.loads(first.artifact_path.read_text(encoding="utf-8"))
    assert first.revision == draft.revision

    with pytest.raises(ValueError, match="changed since it was loaded"):
        store.restart_measurement_controls(
            first.run_id,
            expected_revision=first.revision - 1,
        )

    restarted = store.restart_measurement_controls(
        first.run_id,
        expected_revision=first.revision,
    )
    assert restarted.revision == first.revision + 1
    assert restarted.status == "awaiting_controls"
    assert restarted.measurement == first.measurement == measurement
    assert restarted.uploaded_json == first.uploaded_json
    assert restarted.source_uploaded_json == first.source_uploaded_json
    assert all(
        state["status"] == "not_configured"
        for state in restarted.agent_type_states.values()
    )
    assert store.list_runs() == []
    assert [record.run_id for record in store.list_measurement_drafts()] == [first.run_id]
    assert store.load_run(first.run_id).result == first.result
    with pytest.raises(ValueError, match="already being redesigned"):
        store.restart_measurement_controls(
            first.run_id,
            expected_revision=first.revision,
        )

    alternate_controls = dict(DEFAULT_CONTEXT_CONTROLS)
    alternate_controls["contacted_before_decision"] = True
    restarted = _apply_all_controls(
        store,
        restarted,
        measurement,
        context_controls=alternate_controls,
    )

    original_load_run = store.load_run
    monkeypatch.setattr(
        store,
        "load_run",
        lambda _run_id: (_ for _ in ()).throw(ValueError("validation failed")),
    )
    with pytest.raises(ValueError, match="validation failed"):
        store.finalize_measurement_draft(
            restarted.run_id,
            expected_revision=restarted.revision,
        )
    monkeypatch.setattr(store, "load_run", original_load_run)
    assert json.loads(first.artifact_path.read_text(encoding="utf-8")) == first_artifact
    assert store.load_measurement_draft(first.run_id).revision == restarted.revision
    assert store.load_run(first.run_id).result == first.result

    replacement = store.finalize_measurement_draft(
        restarted.run_id,
        expected_revision=restarted.revision,
    )
    assert replacement.revision == restarted.revision
    assert replacement.revision > first.revision
    assert replacement.measurement == first.measurement
    assert replacement.cohort_results != first.cohort_results
    assert not restarted.draft_path.exists()
    assert [record.run_id for record in store.list_runs()] == [first.run_id]
    assert store.list_measurement_drafts() == []


def test_control_changes_make_no_llm_calls() -> None:
    measurement = _measurement(_synthetic_payload())
    before = deepcopy(measurement)
    result = build_controlled_cohorts(
        measurement,
        agent_type="Police",
        configuration=_configuration(measurement, "Police"),
    )
    assert result["measurement_sha256"] == measurement["measurement_sha256"]
    assert measurement == before
    forbidden = {
        "numerical_vector_table",
        "vector_trace_table",
        "classification_table",
        "som_node_table",
        "cluster_assignment_table",
        "flagged_agent_table",
    }
    assert forbidden.isdisjoint(measurement["tables"])
