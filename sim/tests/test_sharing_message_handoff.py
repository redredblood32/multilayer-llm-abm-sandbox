"""Offline prompt and real handoff checks; mocked models do not assess intent."""

from copy import deepcopy
import json

import pytest

from simulation_engine.sub_agents.agent_tool_execution import Agent_tool_execution
from simulation_engine.sub_agents.agent_tool_planner import (
    Agent_tool_planner,
    temporary_exit_instruction,
)
from tests.test_tool_planner_prompt_optimization import _plan, _variables


AGENT_13_STORY = (
    "Even on a normal weekday, I would take the household chores and start the "
    "emergency kit, then leave time for social media. I do not think there will "
    "be much time to prepare once things actually start happening, and with "
    "only two days of food and water and no kit yet, that is the gap I want to "
    "close. I am not great at following through, but I do not want to put it "
    "off until it is too late."
)
NETWORK_NARRATIVE = "Resident in a neighbouring household"


def _prompt_context(prompt, heading):
    context, _ = json.JSONDecoder().raw_decode(prompt.split(heading, 1)[1].lstrip())
    return context


@pytest.fixture
def agent_13_dp1():
    variables = _variables()
    variables.update(agent_id="agent-13", allow_sharing=True)
    task = variables["response_bundle"]["tasks"][0]
    task.update(
        title="Choose three daily activities",
        instruction=(
            "DP1, white: choose household chores, groceries and bills; household "
            "chores, emergency-kit preparation and social media; or groceries, "
            "bills and social media."
        ),
    )
    task["responder"]["story"] = AGENT_13_STORY
    memory = variables["memory_context"]
    memory["previous_decision_points"] = []
    current = memory["current_active_decision_point"]
    current.update(
        decision_point=1, tick=1,
        ABM_snapshot={"current_subgrid": {"attributes": {"subgrid_colour": "white"}}},
        network_snapshot={"connected_elements": [{
            "id": "agent-7", "attributes": {"narrative": NETWORK_NARRATIVE},
        }]},
    )
    current["task_progress"]["completed_tasks"][0].update(
        answer_key="PLAN_CHORES_KIT_SOCIAL", answer_raw=AGENT_13_STORY,
    )
    return variables


def test_agent_13_activity_context_and_no_action_pass_without_building(agent_13_dp1):
    original = deepcopy(agent_13_dp1)
    calls = []

    def planner_llm(payload):
        calls.append("planner")
        prompt = payload["prompt"]
        context = _prompt_context(prompt, "CURRENT TOOL-PLANNING CONTEXT\n\n")
        assert context["agent_id"] == "agent-13"
        assert context["allow_sharing"] is True
        assert context["visible_receiver_ids"] == ["agent-7"]
        assert len(context["response_bundle"]["tasks"]) == 1
        assert context["response_bundle"]["tasks"][0]["responder"] == {
            "story": AGENT_13_STORY,
        }
        assert context["memory_context"]["current_active_decision_point"][
            "task_progress"
        ]["completed_tasks"][0]["answer_key"] == "PLAN_CHORES_KIT_SOCIAL"
        guidance = " ".join(prompt.split("CURRENT TOOL-PLANNING CONTEXT", 1)[0].split())
        assert "allow_sharing permits communication; it does not request it." in guidance
        assert "Choosing an activity, mentioning social media" in guidance
        assert "A sharing question scheduled for a later decision point is not current authorization." in guidance
        assert "Activity without sharing:" in guidance
        assert "Sharing refusal:" in guidance
        assert "Communicating disagreement:" in guidance
        response = _plan()
        plan = response["tool_plan"]
        plan["dispositions"][0].update(
            decision="no_action", group_id=None,
            reason="The current activity choice does not express an intention to share.",
        )
        plan.update(groups=[], tasks=[], no_action_reason="No current sharing intent.")
        return response

    def builder_llm(_payload):
        pytest.fail("A no-action plan must not invoke the Tool Builder")

    planner = Agent_tool_planner(
        agent_13_dp1, llm=planner_llm,
        executor=Agent_tool_execution(llm=builder_llm),
    )
    result = planner.plan_and_execute()
    assert result["status"] == "completed"
    assert result["groups"] == result["tasks"] == planner.built_tools == []
    assert calls == ["planner"]
    assert agent_13_dp1 == original


@pytest.mark.parametrize("story,answer_key,brief,message", [
    (
        "I will tell my neighbour that I am buying only what I need.",
        "SHARE_STRATEGY",
        "Recipient: 17, the intended neighbour. Relevant completed response: "
        "'I will tell my neighbour that I am buying only what I need.' Compose "
        "one message about the sender's decision to buy only what they need. "
        "Keep first-person attribution; do not imply shopping has already "
        "happened or add advice. Return one message content item.",
        "My plan is to buy just what I need.",
    ),
    (
        "I choose to share my decision to stay home with my neighbour.",
        "TELL_NEIGHBOUR",
        "Recipient: 17, the intended neighbour. Relevant completed response: "
        "'I choose to share my decision to stay home with my neighbour.' "
        "Compose one message about the sender's decision to stay home, with "
        "no additional facts or commitments. Return one message content item.",
        "I've decided to stay at home.",
    ),
    (
        "I will tell my neighbour I disagree with their request and will stay home.",
        "OPEN_RESPONSE",
        "Recipient: 17, the intended neighbour. Relevant completed response: "
        "'I will tell my neighbour I disagree with their request and will stay "
        "home.' Compose one message preserving the sender's disagreement "
        "and intention to stay home; do not imply agreement or invent the "
        "neighbour's reply. Return one message content item.",
        "I disagree with your request. I intend to stay at home.",
    ),
])
def test_complete_brief_reaches_builder_and_allows_natural_wording(
    story, answer_key, brief, message,
):
    variables = _variables()
    variables["allow_sharing"] = True
    variables["response_bundle"]["tasks"][0]["responder"]["story"] = story
    current = variables["memory_context"]["current_active_decision_point"]
    current["network_snapshot"]["connected_elements"][0]["attributes"][
        "narrative"
    ] = NETWORK_NARRATIVE
    current["task_progress"]["completed_tasks"][0].update(
        answer_key=answer_key, answer_raw=story,
    )
    original = deepcopy(variables)
    calls = []

    def planner_llm(payload):
        calls.append("planner")
        context = _prompt_context(payload["prompt"], "CURRENT TOOL-PLANNING CONTEXT\n\n")
        assert context["response_bundle"]["tasks"][0]["responder"]["story"] == story
        guidance = " ".join(payload["prompt"].split())
        assert "Tool Execution (the Tool Builder) writes the final message." in guidance
        assert "It does not receive the full Responder bundle." in guidance
        assert "instruction a self-contained brief" in guidance
        response = _plan()
        response["tool_plan"]["tasks"][0]["instruction"] = brief
        return response

    def builder_llm(payload):
        calls.append("builder")
        context = _prompt_context(payload["prompt"], "CURRENT EXECUTION CONTEXT\n\n")
        assert context["current_tool_task"]["instruction"] == brief
        assert context["tool_plan"]["tasks"][0]["instruction"] == brief
        assert context["current_tool_task"]["receiver_id"] == 17
        assert "response_bundle" not in context
        assert context["network_snapshot"]["connected_elements"][0][
            "attributes"
        ]["narrative"] == NETWORK_NARRATIVE
        guidance = " ".join(payload["prompt"].split("CURRENT EXECUTION CONTEXT", 1)[0].split())
        assert "compose natural wording" in guidance
        assert "Network narratives describe participants; they are not message bodies." in guidance
        assert "Natural message wording need not be identical to the brief" in guidance
        assert message not in brief
        return {"tool": {"receiver_id": 17, "content": [{"message": message}]}}

    builder = Agent_tool_execution(llm=builder_llm)
    planner = Agent_tool_planner(variables, llm=planner_llm, executor=builder)
    result = planner.plan_and_execute()
    assert calls == ["planner", "builder"]
    assert result["status"] == result["tasks"][0]["status"] == "completed"
    assert result["tasks"][0]["instruction"] == brief
    assert planner.built_tools == [{
        "receiver_id": 17, "content": [{"message": message}],
    }]
    assert builder.attempts == [{"attempt": 1, "status": "ok"}]
    assert variables == original


@pytest.mark.parametrize("kind", ["terminate_self", "temporary_exit"])
def test_builder_prompt_preserves_canonical_lifecycle_tools(kind):
    variables = _variables()
    response = _plan(terminate=kind == "terminate_self")
    if kind == "terminate_self":
        variables["self_termination"] = {"enabled": True, "condition": "The reply is decided."}
        expected = {"receiver_id": "terminate", "content": ["TRUE"]}
    else:
        variables["temporary_exit"] = {
            "enabled": True, "current_color": "red",
            "rules": [{"rule_id": "evacuated", "exit_colors": ["red"],
                       "condition": "I evacuated.", "return_colors": ["blue"]}],
        }
        plan = response["tool_plan"]
        plan["tasks"][0]["rule_id"] = None
        plan["tasks"].append({
            "kind": kind, "tool_task_id": "TP2", "group_id": None,
            "source_task_id": None, "receiver_id": "temporary_exit",
            "instruction": temporary_exit_instruction("evacuated"), "rule_id": "evacuated",
        })
        plan["temporary_exit_decision"] = {
            "decision": "temporary_exit", "reason": "I evacuated.",
            "tool_task_id": "TP2", "rule_id": "evacuated",
        }
        expected = {"receiver_id": "temporary_exit", "content": [{"rule_id": "evacuated"}]}

    def builder_llm(payload):
        context = _prompt_context(payload["prompt"], "CURRENT EXECUTION CONTEXT\n\n")
        task = context["current_tool_task"]
        if task["kind"] == "dock":
            return {"tool": {"receiver_id": 17, "content": [{"message": "I decline the request."}]}}
        assert task["kind"] == kind
        assert 'If current_tool_task.kind is terminate_self, return exactly:' in payload["prompt"]
        assert 'If current_tool_task.kind is temporary_exit, return exactly:' in payload["prompt"]
        return {"tool": expected}

    planner = Agent_tool_planner(
        variables, llm=lambda _payload: response,
        executor=Agent_tool_execution(llm=builder_llm),
    )
    result = planner.plan_and_execute()
    assert [task["status"] for task in result["tasks"]] == ["completed", "completed"]
    assert planner.built_tools[-1] == expected
