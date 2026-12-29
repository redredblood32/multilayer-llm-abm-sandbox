from copy import deepcopy
import json

import pytest

from simulation_engine.sub_agents.agent_tool_planner import (
    AgentToolPlannerValidationError,
    Agent_tool_planner,
    TERMINATE_SELF_INSTRUCTION,
    temporary_exit_instruction,
)
from simulation_engine.sub_agents.agent_tool_planner_contract import contract


STORY = "I will tell the connected receiver that I decline the request."


def _variables():
    return {
        "agent_id": "sender",
        "response_bundle": {
            "plan_title": "Reply to the request",
            "tasks": [{
                "task_id": "T1", "kind": "question", "title": "Reply",
                "instruction": "Decide whether to send a reply.",
                "status": "completed", "grounding_summary": None,
                "responder": {"story": STORY, "evidence_chain": [], "reasoning_steps": []},
                "error": None,
            }],
        },
        "memory_context": {
            "previous_decision_points": [{
                "decision_point": 1, "final_ABM_snapshot": None,
                "memory_entries": [{
                    "memory_id": "M1", "event_type": "self_decision",
                    "authority": "self_decision", "prompt_text": f"[M1] {STORY}",
                }],
            }],
            "additional_context": [],
            "current_active_decision_point": {
                "decision_point": 2, "tick": 0, "ABM_snapshot": None,
                "network_snapshot": {"connected_elements": [{
                    "id": 17, "attributes": {"narrative": "Connected receiver"},
                }]},
                "surroundings": [], "prior_memory_entries": [],
                "task_progress": {
                    "active_task_id": None,
                    "completed_tasks": [{
                        "ledger_id": "L1", "source_task_id": "T1",
                        "answer_key": "SHARING", "answer_raw": STORY,
                        "source_answer_unit_id": "ctx::T1", "authority": "answer_ledger",
                    }],
                },
            },
        },
    }


def _rows(context):
    return context["memory_context"]["current_active_decision_point"][
        "task_progress"
    ]["completed_tasks"]


def _plan(*, terminate=False):
    tasks = [{
        "kind": "dock", "tool_task_id": "TP1", "group_id": "G1",
        "source_task_id": "T1", "receiver_id": 17,
        "instruction": 'Send one content item: {"message":"I decline the request."}.',
    }]
    if terminate:
        tasks.append({
            "kind": "terminate_self", "tool_task_id": "TP2", "group_id": None,
            "source_task_id": None, "receiver_id": "terminate",
            "instruction": TERMINATE_SELF_INSTRUCTION,
        })
    return {"tool_plan": {
        "plan_title": "Reply", "dispositions": [{
            "source_task_id": "T1", "decision": "action",
            "reason": "The story commits to communicating a refusal.", "group_id": "G1",
        }],
        "groups": [{
            "group_id": "G1", "source_task_id": "T1", "title": "Reply",
            "objective": "Communicate the refusal.", "tool_task_ids": ["TP1"],
        }],
        "tasks": tasks, "no_action_reason": None,
        "termination_decision": {
            "decision": "terminate" if terminate else "continue",
            "reason": "The authored condition is satisfied." if terminate else "No termination.",
            "tool_task_id": "TP2" if terminate else None,
        },
    }}


def test_prompt_deduplicates_only_current_story_and_preserves_canonical_memory():
    variables = _variables()
    original = deepcopy(variables)
    planner = Agent_tool_planner(variables, max_tool_tasks=1)
    canonical = deepcopy(planner.memory_context)

    projected = planner._prompt_context()
    assert _rows(projected) == [{
        "ledger_id": "L1", "source_task_id": "T1", "answer_key": "SHARING",
    }]
    assert projected["response_bundle"]["tasks"][0]["responder"] == {"story": STORY}
    # Same words in an older decision are a separate event, never deduplicated.
    assert projected["memory_context"]["previous_decision_points"] == (
        variables["memory_context"]["previous_decision_points"]
    )
    assert projected["visible_receiver_ids"] == [17]
    assert projected["max_tool_tasks"] == 1
    assert planner._prompt_context() == projected
    planner.read_contract()
    assert planner.memory_context == canonical
    assert variables == original


@pytest.mark.parametrize("source_task_id,answer_raw", [
    ("T1", "A different statement that must remain visible."),
    ("T9", STORY),
    (["T1"], STORY),
])
def test_projection_keeps_unmatched_ledger_text(source_task_id, answer_raw):
    variables = _variables()
    row = _rows(variables)[0]
    row.update(source_task_id=source_task_id, answer_raw=answer_raw)
    projected = Agent_tool_planner(variables)._prompt_context()
    assert _rows(projected)[0]["answer_raw"] == answer_raw


def test_projection_does_not_drop_text_for_a_failed_task():
    variables = _variables()
    failed = deepcopy(variables["response_bundle"]["tasks"][0])
    failed.update(task_id="T2", status="failed", responder=None,
                  error={"stage": "responder", "message": "No valid answer."})
    variables["response_bundle"]["tasks"].append(failed)
    _rows(variables)[0]["source_task_id"] = "T2"
    projected = Agent_tool_planner(variables)._prompt_context()
    assert _rows(projected)[0]["answer_raw"] == STORY


def test_plan_generation_sees_one_current_story_and_accepts_numeric_receiver():
    variables = _variables()
    variables["memory_context"]["previous_decision_points"] = []

    def llm(payload):
        assert payload["prompt"].count(STORY) == 1
        return _plan()

    planner = Agent_tool_planner(variables, llm=llm, max_tool_tasks=1)
    result = planner.generate_plan()
    assert result["tasks"][0]["receiver_id"] == 17
    assert result["tasks"][0]["instruction"] == _plan()["tool_plan"]["tasks"][0]["instruction"]
    assert planner.attempts == [{"attempt": 1, "status": "ok"}]


def test_limit_allows_one_dock_plus_a_final_globally_numbered_termination():
    variables = _variables()
    variables["self_termination"] = {"enabled": True, "condition": "The reply is decided."}
    planner = Agent_tool_planner(variables, max_tool_tasks=1)
    plan = planner.parse_response(_plan(terminate=True))
    assert [task["tool_task_id"] for task in plan["tasks"]] == ["TP1", "TP2"]
    assert plan["groups"][0]["tool_task_ids"] == ["TP1"]


def test_temporary_exit_uses_trusted_colour_and_configured_rule_id():
    variables = _variables()
    variables["temporary_exit"] = {
        "enabled": True,
        "current_color": "red",
        "rules": [{
            "rule_id": "evacuated", "exit_colors": ["red"],
            "condition": "I evacuated.", "return_colors": ["blue"],
        }],
    }
    response = _plan()
    plan = response["tool_plan"]
    plan["tasks"][0]["rule_id"] = None
    plan["tasks"].append({
        "kind": "temporary_exit", "tool_task_id": "TP2",
        "group_id": None, "source_task_id": None,
        "receiver_id": "temporary_exit",
        "instruction": temporary_exit_instruction("evacuated"),
        "rule_id": "evacuated",
    })
    plan["temporary_exit_decision"] = {
        "decision": "temporary_exit", "reason": "I evacuated.",
        "tool_task_id": "TP2", "rule_id": "evacuated",
    }
    parsed = Agent_tool_planner(variables, max_tool_tasks=1).parse_response(response)
    assert parsed["temporary_exit_decision"]["rule_id"] == "evacuated"
    assert parsed["tasks"][-1]["kind"] == "temporary_exit"

    variables["temporary_exit"]["current_color"] = "green"
    with pytest.raises(AgentToolPlannerValidationError, match="trusted current colour"):
        Agent_tool_planner(variables, max_tool_tasks=1).parse_response(response)


@pytest.mark.parametrize("violation,error", [
    ("receiver_type", "not visible"),
    ("limit", "at most 1 dock leaves"),
    ("termination_disabled", "access is disabled"),
    ("numbering", "must use tool_task_id 'TP2'"),
])
def test_plan_validation_still_enforces_clarified_rules(violation, error):
    variables = _variables()
    response = _plan(terminate=violation in {"termination_disabled", "numbering"})
    plan = response["tool_plan"]
    if violation == "receiver_type":
        plan["tasks"][0]["receiver_id"] = "17"
    elif violation == "limit":
        extra = deepcopy(plan["tasks"][0])
        extra.update(tool_task_id="TP2", instruction="Send a second message.")
        plan["tasks"].append(extra)
        plan["groups"][0]["tool_task_ids"].append("TP2")
    elif violation == "numbering":
        variables["self_termination"] = {"enabled": True, "condition": "The reply is decided."}
        plan["tasks"][-1]["tool_task_id"] = "TP1"
    with pytest.raises(AgentToolPlannerValidationError, match=error):
        Agent_tool_planner(variables, max_tool_tasks=1).parse_response(response)


def test_contract_output_example_remains_a_valid_plan():
    variables = _variables()
    variables["memory_context"]["current_active_decision_point"]["network_snapshot"] = {
        "connected_elements": [{"id": "agent_1", "attributes": {"narrative": "Receiver"}}],
    }
    example = contract()["prompt"].split("Return only:\n", 1)[1]
    response, _ = json.JSONDecoder().raw_decode(example)
    assert Agent_tool_planner(variables).parse_response(response)["tasks"][0]["receiver_id"] == "agent_1"
