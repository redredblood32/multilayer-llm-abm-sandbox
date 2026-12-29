from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile

import pytest
from jsonschema import Draft202012Validator

from reflection_engine.Reflection_engine_main.reflection_pipeline import (
    normalize_reflection_signals_v2,
)
from reflection_engine.Reflection_engine_main.reflection_upload import (
    parse_reflection_upload,
)
from simulation_engine.contracts import (
    reflection_v2_contract as contract_module,
)
from simulation_engine.contracts.reflection_v2_contract import (
    REFLECTION_COLLECTOR_SCHEMA_VERSION,
    REFLECTION_ENVELOPE_SCHEMA_VERSION,
    REFLECTION_INPUT_SCHEMA_VERSION,
    ReflectionV2ContractError,
    build_answer_slot_basis,
    build_answer_slot_id,
    canonical_json_sha256,
    load_vendored_contract_manifest,
    normalize_answer_slot_text,
    project_envelope_decision_for_payload,
    validate_reflection_capture_payload,
    validate_reflection_decision_envelope,
    validate_reflection_signals_payload,
)
from simulation_engine.runtime import (
    reflection_ingestion_collector as collector_module,
)
from simulation_engine.runtime.reflection_ingestion_collector import (
    ReflectionIngestionCollector,
)


def valid_envelope() -> dict:
    manifest = load_vendored_contract_manifest()
    slot_basis = build_answer_slot_basis(
        authored_item_id="A1",
        text="Choose whether to evacuate.",
        source_occurrence=1,
        authored_subitem_ordinal=1,
        kind="question",
    )
    outcome_contract = {
        "mode": "catalogue",
        "options": [
            {"key": "EVACUATE", "label": "Evacuate"},
            {"key": "WAIT", "label": "Wait"},
        ],
    }
    snapshot_identity = {"ABM": "a" * 64, "network": "b" * 64}
    context_digest = "c" * 64
    return {
        "schema_version": REFLECTION_ENVELOPE_SCHEMA_VERSION,
        "contract_revision": manifest["current_simulation_producer_revision"],
        "run_id": "contract-test",
        "agent": {
            "agent_id": "agent-4",
            "agent_type": "household",
            "profile_fingerprint": "d" * 64,
            "pathway_package_fingerprint": "e" * 64,
        },
        "decision": {
            "decision_context_id": (
                f"ctx_dp3_tick1_{context_digest[:32]}"
            ),
            "decision_context_basis_sha256": context_digest,
            "decision_point": 3,
            "tick": 1,
            "snapshot_fingerprint": canonical_json_sha256(snapshot_identity),
            "snapshot_identity": snapshot_identity,
            "memory_view": [],
            "memory_events": [],
            "surroundings": [],
            "tasks": [
                {
                    "task_id": "T1",
                    "task_ordinal": 1,
                    "answer_slot_id": "slot_" + slot_basis["basis_sha256"][:24],
                    "answer_slot_basis": slot_basis,
                    "outcome_contract": outcome_contract,
                    "outcome_contract_sha256": canonical_json_sha256(
                        outcome_contract
                    ),
                    "kind": "question",
                    "title": "Evacuation choice",
                    "instruction": "Choose whether to evacuate.",
                    "status": "completed",
                    "answer": {
                        "key": "EVACUATE",
                        "label": "Evacuate",
                        "raw": "I will evacuate.",
                    },
                    "answer_ledger": [],
                    "profile_fingerprint": "d" * 64,
                    "profile_facts": [],
                    "pathway_package_fingerprint": "e" * 64,
                    "pathways": [],
                    "responder": {
                        "story": "I will evacuate.",
                        "evidence_chain": [],
                        "reasoning_steps": [],
                    },
                }
            ],
        },
        "context_rows": {
            "grid_state_table": [],
            "agent_placement_table": [],
        },
    }


def payload_from_envelope(envelope: dict) -> dict:
    return {
        "schema_version": REFLECTION_INPUT_SCHEMA_VERSION,
        "run_id": envelope["run_id"],
        "contract_revision": envelope["contract_revision"],
        "producer": {
            "system": "simulation_engine",
            "schema_version": REFLECTION_COLLECTOR_SCHEMA_VERSION,
        },
        "simulation_context": {
            **envelope["context_rows"],
            "simulation_tool_call_table": [],
            "docking_protocol_table": [],
            "group_action_table": [],
        },
        "agents": [
            {
                **envelope["agent"],
                "decisions": [envelope["decision"]],
            }
        ],
    }


def test_slot_algorithm_matches_master_plan_example() -> None:
    assert normalize_answer_slot_text(" Choose\u00a0whether TO evacuate. ") == (
        "choose whether to evacuate."
    )
    assert build_answer_slot_id(
        "Choose whether to evacuate.",
        1,
        1,
        "question",
    ) == "slot_2694616b7db4f92678228905"
    basis = build_answer_slot_basis(
        authored_item_id="A1",
        text="Choose whether to evacuate.",
        source_occurrence=1,
        authored_subitem_ordinal=1,
        kind="question",
    )
    assert basis["authored_text_sha256"] == (
        "771fa902990c6b207ce5a0ef240a874f7674f4a725aa1baac4396574fa42590b"
    )
    assert basis["basis_sha256"] == (
        "2694616b7db4f92678228905a533fc7ed426e5b29c5df7221993c1ac121d80ea"
    )


def test_raw_capture_validator_is_structural_and_path_aware() -> None:
    collector = ReflectionIngestionCollector(
        repo_root=Path(tempfile.mkdtemp()),
        run_id="contract-test",
    )
    capture = collector.build_capture_payload()
    assert validate_reflection_capture_payload(capture) == capture

    invalid = deepcopy(capture)
    invalid["readiness"]["capture_attempt_count"] = -1
    with pytest.raises(
        ReflectionV2ContractError,
        match=r"\$\.readiness\.capture_attempt_count",
    ):
        validate_reflection_capture_payload(invalid)


def test_non_finite_values_are_rejected_before_export() -> None:
    envelope = valid_envelope()
    envelope["context_rows"]["grid_state_table"] = [
        {"unsafe_measure": float("nan")}
    ]

    with pytest.raises(ReflectionV2ContractError, match="non_json_value"):
        validate_reflection_decision_envelope(envelope)


def test_valid_envelope_and_payload_return_detached_copies() -> None:
    envelope = valid_envelope()
    validated = validate_reflection_decision_envelope(envelope)
    payload = payload_from_envelope(validated)
    final = validate_reflection_signals_payload(payload)
    validated["decision"]["tasks"][0]["title"] = "changed"
    assert envelope["decision"]["tasks"][0]["title"] == "Evacuation choice"
    assert final["schema_version"] == REFLECTION_INPUT_SCHEMA_VERSION


def test_current_producer_payload_requires_raw_docking_table() -> None:
    payload = payload_from_envelope(valid_envelope())
    payload["simulation_context"].pop("docking_protocol_table")

    with pytest.raises(
        ReflectionV2ContractError,
        match="docking_protocol_table",
    ):
        validate_reflection_signals_payload(payload)


def test_envelope_keeps_prompt_text_while_final_projection_removes_it() -> None:
    envelope = valid_envelope()
    envelope["decision"]["memory_view"] = [
        {
            "memory_id": "M1",
            "memory_event_id": "ME1",
            "sequence": 1,
            "memory_expansion_ordinal": 1,
            "event_type": "inbound_message",
            "direction": "inbound",
            "authority": "reported",
            "source_agent_id": "warning-system",
            "decision_point": 2,
            "tick": 1,
            "status": "landed",
            "reflection_text": "A warning was received.",
            "prompt_text": "[M1] Prior warning - A warning was received.",
        }
    ]
    envelope["decision"]["memory_events"] = [
        {
            "memory_event_id": "ME1",
            "sequence": 1,
            "event_type": "inbound_message",
            "direction": "inbound",
            "authority": "reported",
            "source_agent_id": "warning-system",
            "decision_context_id": "",
            "decision_point": 2,
            "tick": 1,
            "status": "landed",
        }
    ]

    validated = validate_reflection_decision_envelope(envelope)
    assert "prompt_text" in validated["decision"]["memory_view"][0]
    projected = project_envelope_decision_for_payload(validated["decision"])
    assert "prompt_text" not in projected["memory_view"][0]


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (
            lambda value: value["decision"]["tasks"][0].update(
                answer_slot_id="slot_" + "0" * 24
            ),
            "answer_slot_digest_mismatch",
        ),
        (
            lambda value: value.update(contract_revision="sha256:" + "0" * 64),
            "contract_revision_mismatch",
        ),
        (
            lambda value: value["agent"].update(agent_id=True),
            "schema_validation_error",
        ),
        (
            lambda value: value.update(schema_version="wrong.v2"),
            "schema_validation_error",
        ),
        (
            lambda value: value.update(run_id=""),
            "schema_validation_error",
        ),
        (
            lambda value: value["decision"]["tasks"].append(
                deepcopy(value["decision"]["tasks"][0])
            ),
            "duplicate_answer_slot_id",
        ),
        (
            lambda value: value["decision"]["tasks"][0].update(
                task_ordinal=0
            ),
            "schema_validation_error",
        ),
    ],
)
def test_invalid_envelope_reports_stable_error(
    mutator,
    code: str,
) -> None:
    envelope = valid_envelope()
    mutator(envelope)
    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_decision_envelope(envelope)
    assert captured.value.errors[0]["code"] == code
    assert captured.value.errors[0]["path"].startswith("$")


def test_payload_rejects_duplicate_decision_context() -> None:
    payload = payload_from_envelope(valid_envelope())
    payload["agents"][0]["decisions"].append(
        deepcopy(payload["agents"][0]["decisions"][0])
    )
    with pytest.raises(
        ReflectionV2ContractError,
        match="duplicate_decision_context_id",
    ):
        validate_reflection_signals_payload(payload)


def _payload_with_second_routed_contract() -> dict:
    payload = payload_from_envelope(valid_envelope())
    second = deepcopy(payload["agents"][0]["decisions"][0])
    second_digest = "f" * 64
    second["decision_context_basis_sha256"] = second_digest
    second["decision_context_id"] = f"ctx_dp6_tick1_{second_digest[:32]}"
    second["decision_point"] = 6
    rerouted = {
        "mode": "catalogue",
        "options": [
            {"key": "STAY", "label": "Stay"},
            {"key": "LEAVE", "label": "Leave"},
        ],
    }
    second["tasks"][0]["outcome_contract"] = rerouted
    second["tasks"][0]["outcome_contract_sha256"] = canonical_json_sha256(
        rerouted
    )
    second["tasks"][0]["answer"] = {
        "key": "STAY",
        "label": "Stay",
        "raw": "I will stay.",
    }
    second["tasks"][0]["responder"]["story"] = "I will stay."
    payload["agents"][0]["decisions"].append(second)
    return payload


def test_payload_allows_routed_contract_variants_for_one_answer_slot() -> None:
    payload = _payload_with_second_routed_contract()

    validated = validate_reflection_signals_payload(payload)

    decisions = validated["agents"][0]["decisions"]
    assert len(decisions) == 2
    first_task = decisions[0]["tasks"][0]
    second_task = decisions[1]["tasks"][0]
    assert first_task["answer_slot_id"] == second_task["answer_slot_id"]
    assert (
        first_task["answer_slot_basis"]["basis_sha256"]
        == second_task["answer_slot_basis"]["basis_sha256"]
    )
    assert (
        first_task["outcome_contract_sha256"]
        != second_task["outcome_contract_sha256"]
    )


def test_payload_rejects_answer_slot_basis_drift() -> None:
    payload = _payload_with_second_routed_contract()
    basis = payload["agents"][0]["decisions"][1]["tasks"][0]["answer_slot_basis"]
    original_digest = basis["basis_sha256"]
    basis["basis_sha256"] = original_digest[:24] + "a" * 40

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_signals_payload(payload)

    assert captured.value.errors[0]["code"] == "answer_slot_basis_drift"
    assert captured.value.errors[0]["path"] == (
        "$.agents[0].decisions[1].tasks[0]"
        ".answer_slot_basis.basis_sha256"
    )


def test_relaxed_slot_rule_keeps_contract_digest_check() -> None:
    payload = _payload_with_second_routed_contract()
    payload["agents"][0]["decisions"][1]["tasks"][0][
        "outcome_contract_sha256"
    ] = "0" * 64

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_signals_payload(payload)

    assert captured.value.errors[0]["code"] == "outcome_contract_digest_mismatch"


def test_relaxed_slot_rule_keeps_outcome_membership_check() -> None:
    payload = _payload_with_second_routed_contract()
    task = payload["agents"][0]["decisions"][1]["tasks"][0]
    task["answer"] = {
        "key": "EVACUATE",
        "label": "Evacuate",
        "raw": "I will evacuate.",
    }
    task["responder"]["story"] = "I will evacuate."

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_signals_payload(payload)

    assert captured.value.errors[0]["code"] == "outcome_not_allowed"


def test_relaxed_slot_rule_keeps_per_decision_slot_uniqueness() -> None:
    payload = _payload_with_second_routed_contract()
    second = payload["agents"][0]["decisions"][1]
    second["tasks"].append(deepcopy(second["tasks"][0]))

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_signals_payload(payload)

    assert captured.value.errors[0]["code"] == "duplicate_answer_slot_id"


def surroundings_envelope(*, all_tasks_failed: bool = False) -> dict:
    envelope = valid_envelope()
    decision = envelope["decision"]
    fingerprint = decision["snapshot_fingerprint"]
    decision["surroundings"] = [
        {
            "surrounding_id": "SURR1",
            "source": "ABM",
            "path": "environment.flood_level",
            "value": 1.4,
            "prompt_text": "The flood level is 1.4 m and rising.",
            "snapshot_fingerprint": fingerprint,
        },
        {
            "surrounding_id": "SURR2",
            "source": "network",
            "path": "neighbors.evacuated",
            "value": ["agent-9", "agent-12"],
            "prompt_text": "Two neighbors have already evacuated.",
            "snapshot_fingerprint": fingerprint,
        },
    ]

    first = decision["tasks"][0]
    first["responder"]["evidence_chain"] = ["SURR1"]
    first["responder"]["reasoning_steps"] = [
        {
            "evidence_id": "SURR1",
            "stage": "decision",
            "contribution": (
                "The rising flood level justifies evacuating now."
            ),
        }
    ]

    second_basis = build_answer_slot_basis(
        authored_item_id="A2",
        text="Choose whether to wait for official notice.",
        source_occurrence=1,
        authored_subitem_ordinal=1,
        kind="question",
    )
    second = deepcopy(first)
    second["task_id"] = "T2"
    second["task_ordinal"] = 2
    second["answer_slot_id"] = "slot_" + second_basis["basis_sha256"][:24]
    second["answer_slot_basis"] = second_basis
    second["title"] = "Waiting choice"
    second["instruction"] = "Choose whether to wait for official notice."
    second["answer"] = {"key": "WAIT", "label": "Wait", "raw": "I will wait."}
    second["responder"]["story"] = "I will wait."
    second["responder"]["reasoning_steps"] = [
        {
            "evidence_id": "SURR1",
            "stage": "decision",
            "contribution": (
                "Neighbor evacuation is not yet decisive, so "
                "waiting remains safe."
            ),
        }
    ]
    decision["tasks"].append(second)

    if all_tasks_failed:
        for task in decision["tasks"]:
            task["status"] = "failed"
            task["error"] = {
                "code": "responder_failed",
                "stage": "responder",
                "message": "Responder was unavailable.",
            }
            for field in (
                "answer",
                "answer_ledger",
                "profile_fingerprint",
                "profile_facts",
                "pathway_package_fingerprint",
                "pathways",
                "responder",
            ):
                task.pop(field, None)

    return envelope


def surroundings_payload_from_envelope(envelope: dict) -> dict:
    payload = payload_from_envelope(envelope)
    payload["agents"][0]["decisions"] = [
        project_envelope_decision_for_payload(envelope["decision"])
    ]
    return payload


def test_valid_multi_task_decision_with_surroundings_passes_both_validators() -> None:
    envelope = surroundings_envelope()
    assert validate_reflection_decision_envelope(envelope)
    assert validate_reflection_signals_payload(
        surroundings_payload_from_envelope(envelope)
    )


def test_later_surroundings_record_mismatch_reports_decision_scoped_path() -> None:
    envelope = surroundings_envelope()
    envelope["decision"]["surroundings"][1]["snapshot_fingerprint"] = "f" * 64

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_decision_envelope(envelope)

    assert captured.value.errors[0]["code"] == "snapshot_fingerprint_mismatch"
    assert captured.value.errors[0]["path"] == (
        "$.decision.surroundings[1].snapshot_fingerprint"
    )


def test_aggregate_surroundings_mismatch_reports_full_decision_path() -> None:
    envelope = surroundings_envelope()
    envelope["decision"]["surroundings"][1]["snapshot_fingerprint"] = "f" * 64

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_signals_payload(
            surroundings_payload_from_envelope(envelope)
        )

    assert captured.value.errors[0]["code"] == "snapshot_fingerprint_mismatch"
    assert captured.value.errors[0]["path"] == (
        "$.agents[0].decisions[0].surroundings[1].snapshot_fingerprint"
    )


def test_unreferenced_surroundings_record_is_still_fingerprint_checked() -> None:
    # Both evidence chains reference SURR1 only, so SURR2 is unreferenced.
    envelope = surroundings_envelope()
    envelope["decision"]["surroundings"][1]["snapshot_fingerprint"] = "f" * 64

    with pytest.raises(
        ReflectionV2ContractError,
        match="snapshot_fingerprint_mismatch",
    ):
        validate_reflection_decision_envelope(envelope)


def test_failed_tasks_do_not_skip_surroundings_fingerprint_validation() -> None:
    envelope = surroundings_envelope(all_tasks_failed=True)
    envelope["decision"]["surroundings"][1]["snapshot_fingerprint"] = "f" * 64

    with pytest.raises(ReflectionV2ContractError) as captured:
        validate_reflection_decision_envelope(envelope)

    assert captured.value.errors[0]["code"] == "snapshot_fingerprint_mismatch"
    assert captured.value.errors[0]["path"] == (
        "$.decision.surroundings[1].snapshot_fingerprint"
    )


def test_empty_surroundings_remain_valid() -> None:
    envelope = valid_envelope()
    assert envelope["decision"]["surroundings"] == []
    assert validate_reflection_decision_envelope(envelope)


def test_surroundings_semantics_run_once_per_decision_validation(
    monkeypatch,
) -> None:
    calls: list[str] = []
    real = contract_module._validate_surroundings_semantics

    def spy(decision, path):
        calls.append(path)
        return real(decision, path)

    monkeypatch.setattr(
        contract_module,
        "_validate_surroundings_semantics",
        spy,
    )

    envelope = surroundings_envelope()
    assert len(envelope["decision"]["tasks"]) == 2
    validate_reflection_decision_envelope(envelope)
    assert calls == ["$.decision"]

    payload = surroundings_payload_from_envelope(surroundings_envelope())
    for digest_char in ("f", "9"):
        extra = deepcopy(payload["agents"][0]["decisions"][0])
        digest = digest_char * 64
        extra["decision_context_basis_sha256"] = digest
        extra["decision_context_id"] = f"ctx_dp3_tick1_{digest[:32]}"
        payload["agents"][0]["decisions"].append(extra)

    validate_reflection_signals_payload(payload)
    assert calls == ["$.decision"] + [
        f"$.agents[0].decisions[{index}]" for index in range(3)
    ]


def _capture(
    collector: ReflectionIngestionCollector,
    envelope: dict | None,
    *,
    step_id: str = "agent-cycle",
    agent_id: str | int = "agent-4",
) -> dict:
    begun = collector.begin_agent_execution(
        agent_id=agent_id,
        decision_point=3,
        tick=1,
        step_id=step_id,
    )
    action_result = {"results": []}
    if envelope is not None:
        action_result["reflection_decision"] = envelope
    return collector.record_agent_execution(
        execution_token=begun["capture_token"],
        agent_id=agent_id,
        action_result=action_result,
        decision_point=3,
        tick=1,
        step_id=step_id,
    )


def test_collector_writes_raw_first_and_canonical_from_envelope_only() -> None:
    envelope = valid_envelope()
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        assert _capture(collector, envelope)["accepted"] is True
        summary = collector.finalize(status="success")

        assert summary["saved_raw"] is True
        assert summary["saved_canonical"] is True
        assert summary["canonical_ready"] is True
        assert summary["decision_context_count"] == 1
        assert summary["task_count"] == 1
        assert summary["empty_evidence_chain_count"] == 1
        assert Path(summary["raw_path"]).name == "reflection_signals_capture.json"
        assert Path(summary["canonical_path"]).name == (
            "reflection_signals_simulation_engine_contract-test.json"
        )
        canonical = json.loads(
            Path(summary["canonical_path"]).read_text(encoding="utf-8")
        )
        validate_reflection_signals_payload(canonical)
        raw = json.loads(Path(summary["raw_path"]).read_text(encoding="utf-8"))
        schema = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "simulation_engine"
                / "contracts"
                / "reflection_signals_v2"
                / "simulation_reflection_capture.v2.schema.json"
            ).read_text(encoding="utf-8")
        )
        Draft202012Validator(schema).validate(raw)
        assert raw["readiness"]["canonical_ready"] is True


def test_non_empty_harness_trace_schema_validates_and_writes_canonical() -> None:
    envelope = valid_envelope()
    context_id = envelope["decision"]["decision_context_id"]
    harness_trace = [
        {
            "trace_id": f"{context_id}::harness::{sequence}",
            "sequence": sequence,
            "subagent_name": "Responder",
            "role": "responder",
            "provider": "test-provider",
            "model": "test-model",
            "status": "completed",
            "task_ids": ["T1"],
            "input": {"sequence": sequence},
            "output": {"accepted": True},
        }
        for sequence in range(1, 373)
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        begun = collector.begin_agent_execution(
            agent_id=envelope["agent"]["agent_id"],
            decision_point=3,
            tick=1,
            step_id="agent-cycle",
        )
        recorded = collector.record_agent_execution(
            execution_token=begun["capture_token"],
            agent_id=envelope["agent"]["agent_id"],
            action_result={
                "reflection_decision": envelope,
                "results": [],
                "generation_pipeline": {"harness_trace": harness_trace},
            },
            decision_point=3,
            tick=1,
            step_id="agent-cycle",
        )
        assert recorded["accepted"] is True

        summary = collector.finalize(status="success")

        assert summary["saved_canonical"] is True
        canonical = json.loads(
            Path(summary["canonical_path"]).read_text(encoding="utf-8")
        )
        validated = validate_reflection_signals_payload(canonical)
        rows = validated["simulation_context"]["harness_trace_table"]
        assert len(rows) == 372
        assert {row["agent_id"] for row in rows} == {"agent-4"}


def test_canonical_payload_contains_exact_raw_docking_protocol_row() -> None:
    envelope = valid_envelope()
    raw_payload = {
        "sender_id": "agent-4",
        "receiver_id": "agent-9",
        "element_type": "tool",
        "content": [{"message": "Leave now", "priority": "high"}],
        "narrative": "Citizen warning.",
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        begun = collector.begin_agent_execution(
            agent_id="agent-4",
            decision_point=3,
            tick=1,
            step_id="agent-cycle",
        )
        recorded = collector.record_agent_execution(
            execution_token=begun["capture_token"],
            agent_id="agent-4",
            action_result={
                "reflection_decision": envelope,
                "results": [
                    {
                        "tool_id": 1,
                        "allowed": True,
                        "reason": "allowed",
                        "payload": raw_payload,
                        "docking_result": {
                            "success": True,
                            "landing_result": {
                                "memory_event": {
                                    "memory_event_id": "ME-IN-9"
                                }
                            },
                        },
                        "memory_delivery": {
                            "recorded": True,
                            "memory_event_id": "ME-OUT-4",
                        },
                    }
                ],
            },
            decision_point=3,
            tick=1,
            step_id="agent-cycle",
        )
        assert recorded["accepted"] is True
        assert recorded["docking_protocol_count"] == 1
        summary = collector.finalize(status="success")

        assert summary["saved_canonical"] is True
        canonical = validate_reflection_signals_payload(
            json.loads(collector.canonical_path.read_text(encoding="utf-8"))
        )
        row = canonical["simulation_context"]["docking_protocol_table"][0]
        assert row["payload"] == raw_payload
        assert row["decision_context_id"] == envelope["decision"][
            "decision_context_id"
        ]
        assert row["delivery_status"] == "landed"
        assert row["sender_memory_event_id"] == "ME-OUT-4"
        assert row["receiver_memory_event_id"] == "ME-IN-9"


def test_same_tick_distinct_contexts_and_typed_agent_ids_are_preserved() -> None:
    first = valid_envelope()
    second = deepcopy(first)
    second_digest = "f" * 64
    second["decision"]["decision_context_basis_sha256"] = second_digest
    second["decision"]["decision_context_id"] = (
        f"ctx_dp3_tick1_{second_digest[:32]}"
    )
    numeric = deepcopy(first)
    numeric_digest = "1" * 64
    numeric["agent"]["agent_id"] = 4
    numeric["decision"]["decision_context_basis_sha256"] = numeric_digest
    numeric["decision"]["decision_context_id"] = (
        f"ctx_dp3_tick1_{numeric_digest[:32]}"
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=first["run_id"],
            write_incremental=False,
        )
        assert _capture(collector, first, step_id="first")["accepted"]
        assert _capture(collector, second, step_id="second")["accepted"]
        assert _capture(
            collector,
            numeric,
            step_id="numeric",
            agent_id=4,
        )["accepted"]
        summary = collector.finalize(status="success")

        assert summary["decision_context_count"] == 3
        canonical = json.loads(
            collector.canonical_path.read_text(encoding="utf-8")
        )
        assert {
            (type(agent["agent_id"]), agent["agent_id"])
            for agent in canonical["agents"]
        } == {(str, "agent-4"), (int, 4)}
        string_agent = next(
            agent
            for agent in canonical["agents"]
            if agent["agent_id"] == "agent-4"
        )
        assert len(string_agent["decisions"]) == 2


def test_incremental_raw_is_diagnostic_only_and_context_can_be_disabled() -> None:
    envelope = valid_envelope()
    envelope["context_rows"]["grid_state_table"] = [
        {
            "agent_id": envelope["agent"]["agent_id"],
            "decision_context_id": envelope["decision"][
                "decision_context_id"
            ],
            "decision_point": 3,
            "tick": 1,
            "active_step": 1,
            "subgrid": "north",
            "cell_state": "restricted",
        }
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=True,
            include_simulation_context=False,
        )
        assert _capture(collector, envelope)["accepted"]
        assert collector.raw_path.exists()
        assert not collector.canonical_path.exists()
        incremental = json.loads(
            collector.raw_path.read_text(encoding="utf-8")
        )
        assert all(not rows for rows in incremental["context_tables"].values())

        summary = collector.finalize(status="success")
        canonical = json.loads(
            collector.canonical_path.read_text(encoding="utf-8")
        )
        assert summary["saved_canonical"] is True
        assert all(
            not rows
            for rows in canonical["simulation_context"].values()
        )


def test_canonical_atomic_write_failure_leaves_no_active_partial(
    monkeypatch,
    tmp_path,
) -> None:
    envelope = valid_envelope()
    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id=envelope["run_id"],
        write_incremental=False,
    )
    assert _capture(collector, envelope)["accepted"]
    real_atomic_write = collector_module._atomic_write_json

    def fail_canonical(path, payload):
        if path == collector.canonical_path:
            raise OSError("simulated canonical replacement failure")
        return real_atomic_write(path, payload)

    monkeypatch.setattr(
        collector_module,
        "_atomic_write_json",
        fail_canonical,
    )
    summary = collector.finalize(status="success")

    assert summary["saved_raw"] is True
    assert summary["saved_canonical"] is False
    assert summary["canonical_withheld_reason"] == "canonical_write_failed"
    assert collector.raw_path.exists()
    assert not collector.canonical_path.exists()


def test_postwrite_raw_failure_recovers_active_canonical(
    monkeypatch,
    tmp_path,
) -> None:
    envelope = valid_envelope()
    collector = ReflectionIngestionCollector(
        repo_root=tmp_path,
        run_id=envelope["run_id"],
        write_incremental=False,
    )
    assert _capture(collector, envelope)["accepted"]
    real_atomic_write = collector_module._atomic_write_json
    raw_write_count = 0

    def fail_first_postwrite(path, payload):
        nonlocal raw_write_count
        if path == collector.raw_path:
            raw_write_count += 1
            if raw_write_count == 2:
                raise OSError("simulated postwrite readiness failure")
        return real_atomic_write(path, payload)

    monkeypatch.setattr(
        collector_module,
        "_atomic_write_json",
        fail_first_postwrite,
    )
    summary = collector.finalize(status="success")

    assert summary["saved_raw"] is True
    assert summary["saved_canonical"] is False
    assert summary["canonical_ready"] is False
    assert summary["canonical_withheld_reason"] == "raw_write_failed"
    assert not collector.canonical_path.exists()
    assert summary["stale_artifacts_quarantined"]
    raw = json.loads(collector.raw_path.read_text(encoding="utf-8"))
    assert raw["readiness"]["canonical_ready"] is False
    assert raw["readiness"]["canonical_withheld_reason"] == "raw_write_failed"


def test_missing_or_unfinished_capture_writes_raw_only() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id="contract-test",
            write_incremental=False,
        )
        assert _capture(collector, None)["reason"] == (
            "missing_reflection_decision"
        )
        collector.begin_agent_execution(
            agent_id="agent-4",
            decision_point=3,
            tick=1,
            step_id="unfinished",
        )
        summary = collector.finalize(status="success")

        assert summary["saved_raw"] is True
        assert summary["saved_canonical"] is False
        assert summary["missing_envelope_count"] == 2
        assert summary["rejected_envelope_count"] == 2
        assert summary["canonical_withheld_reason"] == (
            "unfinished_expected_execution"
        )
        assert summary["canonical_path"] is None


def test_duplicate_context_and_error_status_suppress_canonical() -> None:
    envelope = valid_envelope()
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        assert _capture(collector, envelope, step_id="first")["accepted"]
        duplicate = _capture(collector, envelope, step_id="second")
        assert duplicate["accepted"] is False
        summary = collector.finalize(status="error")

        assert summary["duplicate_decision_context_count"] == 1
        assert summary["canonical_withheld_reason"] == (
            "simulation_not_successful"
        )
        assert summary["saved_canonical"] is False


def test_begin_run_quarantines_current_and_legacy_same_run_artifacts() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id="contract-test",
            write_incremental=False,
        )
        stage = collector.raw_path.parent.parent
        collector.raw_path.parent.mkdir(parents=True, exist_ok=True)
        collector.canonical_path.parent.mkdir(parents=True, exist_ok=True)
        collector.raw_path.write_text("old-v2", encoding="utf-8")
        legacy = stage / "raw" / "reflection_stories.json"
        legacy.write_text("old-v1", encoding="utf-8")

        begun = collector.begin_run()
        assert len(begun["quarantined"]) == 2
        assert {row["artifact_generation"] for row in begun["quarantined"]} == {
            "current_v2",
            "legacy_v1",
        }
        assert not collector.raw_path.exists()
        assert collector.begin_run() == begun


def test_action_exception_closes_token_and_is_not_counted_as_missing() -> None:
    sentinel = "REFLECTION_TEST_SECRET"
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id="contract-test",
            write_incremental=False,
        )
        begun = collector.begin_agent_execution(
            agent_id="agent-4",
            decision_point=3,
            tick=1,
            step_id="agent-cycle",
        )
        collector.record_agent_execution_failure(
            execution_token=begun["capture_token"],
            agent_id="agent-4",
            error=RuntimeError(
                f"action failed password={sentinel} " + ("trace " * 200)
            ),
            decision_point=3,
            tick=1,
            step_id="agent-cycle",
        )
        summary = collector.finalize(status="success")

        assert summary["capture_attempt_count"] == 1
        assert summary["rejected_envelope_count"] == 1
        assert summary["missing_envelope_count"] == 0
        assert summary["canonical_withheld_reason"] == (
            "no_reflection_decisions"
        )
        raw = json.loads(collector.raw_path.read_text(encoding="utf-8"))
        error_message = raw["capture_events"][0]["error"]["message"]
        assert sentinel not in json.dumps(raw)
        assert "[REDACTED]" in error_message
        assert len(error_message) <= 512


def test_failed_task_is_answer_local_and_does_not_suppress_canonical() -> None:
    envelope = valid_envelope()
    task = envelope["decision"]["tasks"][0]
    task["status"] = "failed"
    task["error"] = {
        "code": "responder_failed",
        "stage": "responder",
        "message": "Responder was unavailable.",
    }
    for field in (
        "answer",
        "answer_ledger",
        "profile_fingerprint",
        "profile_facts",
        "pathway_package_fingerprint",
        "pathways",
        "responder",
    ):
        task.pop(field, None)

    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        assert _capture(collector, envelope)["accepted"]
        summary = collector.finalize(status="success")

        assert summary["saved_canonical"] is True
        assert summary["failed_task_count"] == 1
        assert summary["completed_task_count"] == 0


def test_collector_accepts_multi_task_decision_with_surroundings() -> None:
    envelope = surroundings_envelope()
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        recorded = _capture(collector, envelope)
        assert recorded["accepted"] is True
        summary = collector.finalize(status="success")

        assert summary["saved_raw"] is True
        assert summary["saved_canonical"] is True
        assert summary["canonical_ready"] is True
        assert summary["accepted_envelope_count"] == 1
        assert summary["rejected_envelope_count"] == 0
        assert summary["decision_context_count"] == 1
        assert summary["task_count"] == 2
        assert summary["empty_evidence_chain_count"] == 0


def test_collector_rejects_surroundings_fingerprint_mismatch() -> None:
    envelope = surroundings_envelope()
    envelope["decision"]["surroundings"][1]["snapshot_fingerprint"] = "f" * 64
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        recorded = _capture(collector, envelope)
        assert recorded["accepted"] is False
        assert recorded["reason"] == "snapshot_fingerprint_mismatch"
        summary = collector.finalize(status="success")

        assert summary["saved_raw"] is True
        assert summary["saved_canonical"] is False
        assert summary["accepted_envelope_count"] == 0
        assert summary["rejected_envelope_count"] == 1
        assert summary["canonical_withheld_reason"] == (
            "no_reflection_decisions"
        )

        raw = json.loads(Path(summary["raw_path"]).read_text(encoding="utf-8"))
        event = raw["capture_events"][0]
        assert event["envelope_status"] == "rejected"
        assert event["error"]["code"] == "snapshot_fingerprint_mismatch"
        assert event["error"]["path"] == (
            "$.decision.surroundings[1].snapshot_fingerprint"
        )
        assert event["observed_envelope_sha256"] == canonical_json_sha256(
            envelope
        )


def test_collector_canonical_output_parses_through_reflection_upload() -> None:
    envelope = surroundings_envelope()
    with tempfile.TemporaryDirectory() as temp_dir:
        collector = ReflectionIngestionCollector(
            repo_root=Path(temp_dir),
            run_id=envelope["run_id"],
            write_incremental=False,
        )
        assert _capture(collector, envelope)["accepted"] is True
        summary = collector.finalize(status="success")
        canonical_path = Path(summary["canonical_path"])
        canonical_bytes = canonical_path.read_bytes()

    parsed = parse_reflection_upload(canonical_bytes, canonical_path.name)
    assert parsed.decision_context_count == 1
    assert parsed.answer_count == 2
    assert parsed.comparability_index

    context = normalize_reflection_signals_v2(parsed.uploaded_json)
    units = context.answer_units
    assert len(units) == 2

    surroundings_rows = []
    for unit in units:
        unit_surroundings = [
            step.evidence
            for step in unit.chain_steps
            if step.evidence.raw_family == "SURR"
        ]
        assert len(unit_surroundings) == 1
        surroundings_rows.extend(unit_surroundings)

    assert len({row.evidence_ref_id for row in surroundings_rows}) == 2
    assert len({row.source_ref_id for row in surroundings_rows}) == 1
    assert {row.normalized_family for row in surroundings_rows} == {
        "surroundings"
    }
    assert {row.resolution_status for row in surroundings_rows} == {"resolved"}
