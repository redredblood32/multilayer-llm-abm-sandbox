"""Offline checks for the frozen Agent clock in actual worker requests."""

from copy import deepcopy
import json

import pytest

from simulation_engine.sub_agents.agent_task_planner import Agent_task_planner
from simulation_engine.sub_agents.agent_tool_execution import (
    AgentToolExecutionInputError,
    Agent_tool_execution,
)
from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner
from tests.test_reflection_v2_workers import (
    authored_item,
    completed_decision_point,
    planner_context,
)
from tests.test_tool_planner_prompt_optimization import _plan, _variables


EXECUTION_KEYS = {
    "tool_plan", "current_tool_task_index", "current_tool_task",
    "ABM_snapshot", "network_snapshot", "current_decision_point", "current_tick",
}


def _context(payload, marker):
    return json.JSONDecoder().raw_decode(payload["prompt"].split(marker, 1)[1])[0]


@pytest.mark.parametrize("dp,tick,colour", [
    (1, 0, "white"), (1, 1, "white"), (1, 2, "white"),
    (2, 1, "yellow"), (3, 1, "yellow"), (4, 1, "red"), (5, 1, "red"),
    (3, 2, None),
])
def test_task_planner_requests_project_frozen_clock_and_preserve_context(dp, tick, colour):
    source = planner_context([authored_item("A1", "Choose.")])
    source.update(decision_point=dp, tick=tick)
    source["ABM_snapshot"] = (
        {"current_subgrid": {"attributes": {"subgrid_colour": colour}}}
        if colour is not None else None
    )
    source["recent_decision_points"] = (
        [completed_decision_point(dp - 1)] if dp > 1 else []
    )
    frozen = deepcopy(source)
    seen = []

    def llm(payload):
        seen.append(_context(payload, "## Assigned Agent context\n\n"))
        # Simulate the processor advancing while this worker repairs output.
        source.update(decision_point=dp + 10, tick=tick + 10)
        if len(seen) == 1:
            return {}
        return {"highlevel_plan": {"plan_title": "Choice", "tasks": [{
            "task_id": "T1", "authored_item_id": "A1", "kind": "question",
            "title": "Choice", "instruction": "Choose Yes.",
            "outcome_contract": {"mode": "catalogue", "options": [
                {"key": "YES", "label": "Yes"},
            ]},
        }]}}

    planner = Agent_task_planner(source, retry_count=2, llm=llm)
    planner.plan_task()
    assert len(seen) == 2
    assert seen[0] == seen[1]
    context = seen[0]
    assert (context["current_decision_point"], context["current_tick"]) == (dp, tick)
    assert "decision_point" not in context and "tick" not in context
    for field in ("ABM_snapshot", "network_snapshot", "recent_decision_points"):
        assert context[field] == frozen[field]
    assert planner.Fulltask == frozen


@pytest.mark.parametrize("field,bad", [
    ("decision_point", None), ("decision_point", True), ("decision_point", 0),
    ("decision_point", 1.0), ("decision_point", "1"),
    ("tick", None), ("tick", False), ("tick", -1), ("tick", 1.0), ("tick", "1"),
])
def test_task_planner_rejects_invalid_clock_before_request(field, bad):
    source = planner_context([authored_item("A1", "Choose.")])
    source[field] = bad
    with pytest.raises(ValueError, match=field):
        Agent_task_planner(source)._planner_context()


def _execution_payload():
    planner = Agent_tool_planner(_variables())
    planner.tool_plan = planner.parse_response(_plan())
    planner.tool_plan["status"] = "running"
    leaf = planner.tool_plan["tasks"][0]
    leaf["status"] = "running"
    return planner._executor_payload(task_index=0, task=leaf)


@pytest.mark.parametrize("field,bad", [
    ("current_decision_point", None), ("current_decision_point", True),
    ("current_decision_point", 0), ("current_decision_point", 1.0),
    ("current_decision_point", "1"), ("current_tick", None),
    ("current_tick", False), ("current_tick", -1), ("current_tick", 1.0),
    ("current_tick", "1"),
])
def test_executor_rejects_invalid_clock_before_request(field, bad):
    payload = _execution_payload()
    payload[field] = bad
    builder = Agent_tool_execution(llm=lambda _: pytest.fail("Invalid clock reached model"))
    with pytest.raises(AgentToolExecutionInputError, match=field):
        builder.execute(payload)


@pytest.mark.parametrize("field", ["current_decision_point", "current_tick"])
def test_executor_requires_both_clock_fields(field):
    payload = _execution_payload()
    payload.pop(field)
    with pytest.raises(AgentToolExecutionInputError, match=field):
        Agent_tool_execution().validate_context(payload)


@pytest.mark.parametrize("dp,tick", [(1, 0), (1, 1), (1, 2), (2, 1), (3, 2)])
def test_tool_handoff_and_builder_retries_share_one_frozen_pair(dp, tick):
    variables = _variables()
    variables["self_termination"] = {"enabled": True, "condition": "The reply is decided."}
    active = variables["memory_context"]["current_active_decision_point"]
    active.update(decision_point=dp, tick=tick, ABM_snapshot=None)
    if dp == 1:
        variables["memory_context"]["previous_decision_points"] = []
    frozen = deepcopy(variables)
    planner_requests, builder_requests, handoffs = [], [], []
    attempts = {}

    def planner_llm(payload):
        planner_requests.append(_context(payload, "CURRENT TOOL-PLANNING CONTEXT\n\n"))
        active.update(decision_point=99, tick=99)
        return {} if len(planner_requests) == 1 else _plan(terminate=True)

    def builder_llm(payload):
        context = _context(payload, "CURRENT EXECUTION CONTEXT\n\n")
        builder_requests.append(context)
        task = context["current_tool_task"]
        attempts[task["tool_task_id"]] = attempts.get(task["tool_task_id"], 0) + 1
        if attempts[task["tool_task_id"]] == 1:
            return {}
        tool = (
            {"receiver_id": "terminate", "content": ["TRUE"]}
            if task["kind"] == "terminate_self" else
            {"receiver_id": 17, "content": [{"message": "I decline the request."}]}
        )
        return {"tool": tool}

    builder = Agent_tool_execution(llm=builder_llm, retry_count=2)

    def execute(payload):
        handoffs.append(deepcopy(payload))
        validated = builder.validate_context(payload)
        assert set(payload) == set(validated) == EXECUTION_KEYS
        assert validated["current_decision_point"] == dp
        assert validated["current_tick"] == tick
        return builder(payload)

    planner = Agent_tool_planner(variables, llm=planner_llm, executor=execute, retry_count=2)
    result = planner.plan_and_execute()
    assert result["status"] == "completed"
    assert all(task["status"] == "completed" for task in result["tasks"])
    assert len(planner_requests) == 2 and len(builder_requests) == 4 and len(handoffs) == 2
    assert planner_requests[0] == planner_requests[1]
    for context in planner_requests:
        assert "current_decision_point" not in context and "current_tick" not in context
        current = context["memory_context"]["current_active_decision_point"]
        assert (current["decision_point"], current["tick"]) == (dp, tick)
        assert current["ABM_snapshot"] is None
        assert context["memory_context"].get("previous_decision_points", []) == (
            frozen["memory_context"]["previous_decision_points"]
        )
    for context in handoffs + builder_requests:
        assert (context["current_decision_point"], context["current_tick"]) == (dp, tick)
        assert "decision_point" not in context and "tick" not in context
        assert context["ABM_snapshot"] is None
        assert context["network_snapshot"] == frozen["memory_context"][
            "current_active_decision_point"
        ]["network_snapshot"]
    assert planner.memory_context == frozen["memory_context"]
    assert builder_requests[0] == builder_requests[1]
    assert builder_requests[2] == builder_requests[3]
    assert "frozen, read-only execution metadata" in builder.read_contract(
        builder.validate_context(handoffs[0])
    )[0]


@pytest.mark.parametrize("field,bad", [
    ("decision_point", None), ("decision_point", True), ("decision_point", 0),
    ("decision_point", 1.0), ("tick", None), ("tick", False),
    ("tick", -1), ("tick", 1.0), ("tick", "1"),
])
def test_tool_planner_requires_valid_frozen_memory_clock(field, bad):
    variables = _variables()
    variables["memory_context"]["current_active_decision_point"][field] = bad
    with pytest.raises(ValueError):
        Agent_tool_planner(variables)


def test_tool_planner_cannot_fabricate_execution_clock_from_missing_memory():
    variables = _variables()
    variables.pop("memory_context")
    with pytest.raises(ValueError, match="reasoning Memory"):
        Agent_tool_planner(variables)
