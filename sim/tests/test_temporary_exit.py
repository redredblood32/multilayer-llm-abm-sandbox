from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from simulation_engine.runtime.life_cycle_engine import (
    LifeCycleRule,
    LifeCycleRuntime,
    TemporaryExitRule,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor
from simulation_engine.interface_designs import element_settings_card_editor as card_editor
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4,
    validate_agent_prompt_design,
)


def _snapshot(color: str | None) -> dict[str, Any]:
    return {
        "element_snapshot": {
            "element_id": "agent-1",
            "element_type": "agent",
            "agent_type": "resident",
        },
        "abm_snapshot": {"color": color} if color is not None else None,
        "network_snapshot": {"layers": []},
    }


def _runtime(*, return_colors: tuple[str, ...] = ("blue",),
             exit_colors: tuple[str, ...] = ("red",)) -> LifeCycleRuntime:
    return LifeCycleRuntime(
        "agent-1",
        rules=[
            LifeCycleRule(rule_id="red", trigger_color="red", budget=2),
            LifeCycleRule(rule_id="green", trigger_color="green", budget=3),
            LifeCycleRule(rule_id="blue", trigger_color="blue", budget=1),
        ],
        temporary_rules=[TemporaryExitRule(
            rule_id="evacuated", exit_colors=exit_colors,
            return_colors=return_colors, condition="I evacuated.",
        )],
    )


def test_red_exit_discards_budget_and_blue_reactivates_once() -> None:
    runtime = _runtime()
    assert runtime.calculate(_snapshot("red"), 1).remaining_executions == 2
    assert runtime.consume_execution(decision_point=1).remaining_executions == 1
    exit_result = runtime.enter_temporary_exit(rule_id="evacuated", decision_point=1)
    assert exit_result["ok"] is True
    assert runtime.status == "temporarily_exited"
    assert runtime.remaining_executions == 0
    assert runtime.calculate(_snapshot("green"), 2).element_active_for_current_dp is False
    assert runtime.calculate(_snapshot("red"), 3).element_active_for_current_dp is False
    blue = runtime.calculate(_snapshot("blue"), 4)
    assert blue.action == "activate"
    assert blue.remaining_executions == 1
    assert runtime.consume_execution(decision_point=4).remaining_executions == 0
    assert runtime.calculate(_snapshot("blue"), 5).element_active_for_current_dp is False


def test_same_colour_return_requires_departure_and_later_recurrence() -> None:
    runtime = _runtime(return_colors=("red",), exit_colors=("red", "green"))
    runtime.calculate(_snapshot("red"), 1)
    runtime.enter_temporary_exit(rule_id="evacuated", decision_point=1)
    assert runtime.calculate(_snapshot("red"), 2).lifecycle_status == "temporarily_exited"
    assert runtime.calculate(_snapshot("green"), 3).lifecycle_status == "temporarily_exited"
    assert runtime.calculate(_snapshot("red"), 4).action == "activate"


def test_permanent_rule_overrides_hold_and_return() -> None:
    runtime = _runtime()
    runtime.rules.append(LifeCycleRule(
        rule_id="permanent", trigger_color="blue", action="terminate",
    ))
    runtime.calculate(_snapshot("red"), 1)
    runtime.enter_temporary_exit(rule_id="evacuated", decision_point=1)
    decision = runtime.calculate(_snapshot("blue"), 2)
    assert decision.action == "terminate"
    assert runtime.terminated is True
    assert runtime.temporarily_exited is False
    assert runtime.activate()["ok"] is False


def test_return_without_positive_activation_budget_only_releases_hold() -> None:
    runtime = _runtime(return_colors=("yellow",))
    runtime.calculate(_snapshot("red"), 1)
    runtime.enter_temporary_exit(rule_id="evacuated", decision_point=1)
    decision = runtime.calculate(_snapshot("yellow"), 2)
    assert decision.element_active_for_current_dp is False
    assert runtime.temporarily_exited is False
    assert runtime.status == "inactive"


def test_exit_requires_current_trusted_colour() -> None:
    runtime = _runtime()
    runtime.calculate(_snapshot("green"), 1)
    result = runtime.enter_temporary_exit(rule_id="evacuated", decision_point=1)
    assert result["reason"] == "temporary_exit_color_not_eligible"
    assert runtime.temporarily_exited is False




def test_v4_prompt_design_keeps_ordered_rule_ids() -> None:
    design = validate_agent_prompt_design({
        "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4,
        "task_planner_instructions": "Choose the current task.",
        "responder_instructions": "Narrate the action.",
        "authored_task": "Choose an action.",
        "authored_items": [{
            "item_id": "A1", "kind": "question", "text": "What will you do?",
            "authored_subitem_ordinal": 1,
            "outcome_contract": {"mode": "open_response", "options": [
                {"key": "OPEN_RESPONSE", "label": "Open response"},
            ]},
        }],
        "temporary_exit_rules": [
            {"rule_id": "evacuated", "exit_colors": ["red"],
             "condition": "I evacuated.", "return_colors": ["blue"]},
            {"rule_id": "shelter", "exit_colors": ["red"],
             "condition": "I sheltered.", "return_colors": ["green"]},
        ],
    }, self_termination_access=False, temporary_exit_access=True)
    assert [rule["rule_id"] for rule in design["temporary_exit_rules"]] == [
        "evacuated", "shelter",
    ]
    state = card_editor.ensure_agent_state(
        {}, "agent-1", profile={"age": 30}, pathways=None,
        prompt_design=design, self_termination_access=False,
        temporary_exit_access=True,
    )
    candidate = card_editor.agent_candidate_from_state(
        state, self_termination_access=False, temporary_exit_access=True,
    )
    assert candidate["prompt_design"]["temporary_exit_rules"] == design[
        "temporary_exit_rules"
    ]


def test_processor_consumes_once_then_applies_valid_temporary_control() -> None:
    class AgentStub:
        id = "agent-1"
        element_type = "Agent"
        element_active = True
        llm = None
        temporary_exit_access = True
        agent_prompt_design = {"temporary_exit_rules": [{
            "rule_id": "evacuated", "exit_colors": ["red"],
            "condition": "I evacuated.", "return_colors": ["blue"],
        }]}
        json_task: dict[str, Any] = {}
        calls = 0

        def dock_and_send(self) -> dict[str, Any]:
            self.calls += 1
            return {
                "results": [], "tools_total": 0, "tools_allowed": 0,
                "tools_rejected": 0,
                "lifecycle_requests": [{
                    "type": "temporary_exit", "requester_id": self.id,
                    "target_element_id": self.id,
                    "receiver_id": "temporary_exit",
                    "content": [{"rule_id": "evacuated"}],
                    "tool_task_id": "TP1", "source_task_id": None,
                    "decision_context_id": "dp-1", "plan_schema_version":
                    "simulation_agent_tool_plan.v4",
                    "temporary_exit_decision": {
                        "decision": "temporary_exit", "reason": "I evacuated.",
                        "tool_task_id": "TP1", "rule_id": "evacuated",
                    },
                    "final_leaf": True,
                }],
            }

    plan = {"elements": [], "abm": {}, "network": {}, "run_config": {
        "run_id": "temporary-exit-test", "decision_points": 1,
        "ticks_per_decision_point": 1,
        "reflection_ingestion": {"enabled": False},
    }, "lifecycle": {"rules": []}}
    engine = processor(plan, llm=lambda *_args, **_kwargs: "{}")
    agent = AgentStub()
    lifecycle = _runtime()
    lifecycle.calculate(_snapshot("red"), 1)
    agent.lifecycle_runtime = lifecycle
    engine.elements = {agent.id: agent}
    engine._refresh_runtime_context_after_lifecycle_change = lambda **_kwargs: {}
    report = engine._step_element_cycle({
        "step_id": "agent-cycle", "type": "element_cycle",
        "element_ids": [agent.id], "element_type": "Agent",
        "action": "dock_and_send",
    }, dp=1, tick=1)
    result = report["element_results"][agent.id]
    assert "temporary_exit" in result, result
    assert result["temporary_exit"]["applied"] == 1
    assert lifecycle.remaining_executions == 0
    assert lifecycle.temporarily_exited is True
    assert agent.element_active is False
    assert engine.element_lifecycle_state[agent.id]["hold_rule_id"] == "evacuated"
    engine._step_element_cycle({
        "step_id": "later-slot", "type": "element_cycle",
        "element_ids": [agent.id], "element_type": "Agent",
        "action": "dock_and_send",
    }, dp=1, tick=1)
    assert agent.calls == 1
