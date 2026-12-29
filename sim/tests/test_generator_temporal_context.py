"""Model-request regressions for the frozen Generator execution coordinate."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from simulation_engine.sub_agents import generator_main as gm
from simulation_engine.sub_agents import generator_main_contract as gmc


def _context(payload):
    prompt = payload["prompt"]
    start = prompt.index('{\n  "activation_context"')
    return json.JSONDecoder().raw_decode(prompt[start:])[0]


def _generator(llm, *, tracking=False):
    contract = {"prompt": "Monitor warnings.", "task": "Notify the receiver when required."}
    if tracking:
        contract["tracking_directives"] = {"snapshot": "Maintain the current warning."}
    return gm.Generator(
        "generator-1",
        llm=llm,
        network={"connected_elements": [{"id": "receiver", "attributes": {"narrative": ""}}]},
        abm_snapshot_access="none",
        contract=contract,
    )


def _response(role, *, action=True, tracking=False):
    if role == "planner":
        return {"decision": {
            "status": "action_required" if action else "no_action",
            "objective": "Notify receiver." if action else None,
            "reason": "The authored condition is satisfied." if action else "The condition is not satisfied.",
        }}
    if role == "responder":
        plan = {"tasks": [{"tool_task_id": "GT1", "receiver_id": "receiver", "instruction": "Send the warning."}] if action else []}
        if tracking:
            plan["tracking_update"] = {"snapshot": {"warning": "yellow"}}
        return {"tool_plan": plan}
    return {"tool": {"receiver_id": "receiver", "content": [{"message": "warning"}]}}


@pytest.mark.parametrize("caller_context", [False, True])
def test_all_generator_roles_receive_runtime_time_without_schema_or_bare_aliases(caller_context):
    requests = []
    generator = _generator(None)
    generator.ABM_snapshot_temporal = {"decision_point": 3, "tick": 2}

    def llm(role):
        def call(payload):
            requests.append((role, _context(payload)))
            return _response(role)
        return call

    generator.configure_generator_runtime(stage_llms={role: llm(role) for role in ("planner", "responder", "tool")})
    supplied = {
        "schema_version": "forged", "current_decision_point": 99, "current_tick": 77,
        "decision_point": 98, "tick": 76, "task": "Keep caller-authored task.",
        "ABM_snapshot": {"forged": True},
    } if caller_context else None
    original = json.loads(json.dumps(supplied))
    backend_contexts = []
    original_generate = generator._generate_tools

    def generate(context):
        backend_contexts.append(context)
        return original_generate(context)

    with patch.object(generator, "_generate_tools", side_effect=generate):
        result = generator.tool_generator(supplied)

    assert len(result["tools"]) == 1
    assert [role for role, _ in requests] == ["planner", "responder", "tool"]
    for _, request in requests:
        activation = request["activation_context"]
        assert (activation["current_decision_point"], activation["current_tick"]) == (3, 2)
        assert not {"schema_version", "decision_point", "tick"} & activation.keys()
        assert activation["ABM_snapshot"] is None
        if caller_context:
            assert activation["task"] == "Keep caller-authored task."
        else:
            assert activation["generator_id"] == "generator-1"
            assert activation["authored_prompt"] == "Monitor warnings."
    assert backend_contexts[0]["schema_version"] == gm.GENERATOR_CONTEXT_SCHEMA_VERSION
    assert supplied == original


def test_clock_changes_between_stages_and_retry_do_not_change_requests_or_tracking():
    requests = []
    generator = _generator(None, tracking=True)
    generator.ABM_snapshot_temporal = {"decision_point": 3, "tick": 2}
    decision_calls = 0

    def llm(role):
        def call(payload):
            nonlocal decision_calls
            requests.append((role, _context(payload)))
            # Mutate the same runtime mapping first, then replace it. Neither
            # change may affect this activation's coordinate or tracker.
            generator.ABM_snapshot_temporal["decision_point"] = 44
            generator.ABM_snapshot_temporal = {"decision_point": 55, "tick": 99}
            if role == "planner":
                decision_calls += 1
                if decision_calls == 1:
                    return {"invalid": "retry the decision"}
            return _response(role, tracking=True)
        return call

    generator.configure_generator_runtime(stage_llms={role: llm(role) for role in ("planner", "responder", "tool")})
    with patch.object(gm, "DEFAULT_RETRY_INITIAL_DELAY", 0):
        result = generator.tool_generator()

    assert [role for role, _ in requests] == ["planner", "planner", "responder", "tool"]
    for _, request in requests:
        activation = request["activation_context"]
        assert (activation["current_decision_point"], activation["current_tick"]) == (3, 2)
        assert "schema_version" not in activation
    assert "previous_error" in requests[1][1]
    assert result["tracking"]["snapshot"]["updated"]
    assert generator.tracking_tool_box.raw_values_snapshot[-1]["DP_assignment"] == 3


@pytest.mark.parametrize("clock", [
    None, {}, {"decision_point": None, "tick": None},
    {"decision_point": 1}, {"tick": 0},
    {"decision_point": 0, "tick": 1}, {"decision_point": -1, "tick": 1},
    {"decision_point": True, "tick": 1}, {"decision_point": 1.0, "tick": 1},
    {"decision_point": "1", "tick": 1}, {"decision_point": 1, "tick": -1},
    {"decision_point": 1, "tick": False}, {"decision_point": 1, "tick": 1.0},
    {"decision_point": 1, "tick": "1"},
])
@pytest.mark.parametrize("caller_context", [False, True])
def test_activation_rejects_missing_or_invalid_runtime_clock_before_model_call(clock, caller_context):
    calls = []
    generator = _generator(lambda payload: calls.append(payload))
    generator.ABM_snapshot_temporal = clock
    generator.content_landing({"sender_id": "sensor", "content": ["retain on failure"]})
    supplied = {"current_decision_point": 7, "current_tick": 8} if caller_context else None

    with pytest.raises(gm.GeneratorValidationError, match="both are required"):
        generator.tool_generator(supplied)

    assert calls == []
    assert len(generator.pending_inbound_snapshot()) == 1
    assert not generator._activation_running
    assert generator.internal_memory_stream == {}


def test_prerun_inspection_budget_allows_unavailable_time_and_boundary_tick_zero_is_valid():
    # The normal runtime registers the shared token counter used by budgeting.
    from simulation_engine.runtime import simulation_engine_v1_active_dev  # noqa: F401

    generator = _generator(lambda payload: _response("planner", action=False))
    backend = generator.build_task_from_json_task()
    assert backend["schema_version"] == gm.GENERATOR_CONTEXT_SCHEMA_VERSION
    assert backend["current_decision_point"] is None
    assert backend["current_tick"] is None
    with patch.object(generator, "_build_contract_payload", wraps=generator._build_contract_payload) as build:
        budget = generator.describe_llm_budget()
    assert budget["total_input_tokens"] > 0
    budget_context = build.call_args.args[1]
    assert budget_context["current_decision_point"] is None
    assert budget_context["current_tick"] is None
    assert "schema_version" not in budget_context
    generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 0}
    assert generator.tool_generator() == {"tools": []}


def test_internal_schema_validation_remains_required():
    generator = _generator(lambda payload: pytest.fail("invalid schema reached model"))
    generator.ABM_snapshot_temporal = {"decision_point": 1, "tick": 1}
    generator._begin_activation()
    try:
        context = generator._prepare_activation_context()
        context["schema_version"] = "obsolete"
        with pytest.raises(ValueError, match="Generator context must use"):
            generator._generate_tools(context)
    finally:
        generator._settle_activation(completed=False)


@pytest.mark.parametrize("contract", [gmc.decision_contract(), gmc.tool_planning_contract(), gmc.tool_builder_contract()])
def test_all_generator_contracts_explain_frozen_current_execution_time(contract):
    assert "current_decision_point" in contract["prompt"]
    assert "current_tick" in contract["prompt"]
    assert "remain fixed throughout this activation" in contract["prompt"]
    assert "historical inbound timestamps and prior tracking observations" in contract["prompt"]
