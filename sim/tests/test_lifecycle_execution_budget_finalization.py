from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from simulation_engine.runtime.life_cycle_engine import LifeCycleRule, LifeCycleRuntime
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor


def _minimal_plan(run_id: str) -> dict[str, Any]:
    return {
        "elements": [],
        "abm": {},
        "network": {},
        "run_config": {
            "run_id": run_id,
            "decision_points": 1,
            "ticks_per_decision_point": 1,
            "reflection_ingestion": {"enabled": False},
        },
        "lifecycle": {"rules": []},
    }


class _StubAgent:
    element_type = "Agent"
    element_active = True
    llm = None

    def __init__(self, element_id: str, action: Callable[[], Any]) -> None:
        self.id = element_id
        self._action = action
        self.json_task: dict[str, Any] = {}

    def dock_and_send(self) -> Any:
        return self._action()


def _valid_action_result(*, tools_allowed: Any = 0) -> dict[str, Any]:
    return {
        "results": [],
        "tools_allowed": tools_allowed,
        "tools_rejected": 0,
        "tools_total": 0,
    }


def _managed_runtime(
    *,
    run_id: str,
    budget: int,
    action: Callable[[], Any],
) -> tuple[processor, _StubAgent, LifeCycleRuntime, list[int]]:
    runtime = processor(_minimal_plan(run_id), llm=lambda *_args, **_kwargs: "{}")
    agent = _StubAgent("agent-1", action)
    lifecycle = LifeCycleRuntime(
        element_id=agent.id,
        rules=[LifeCycleRule(rule_id="always-active", budget=budget)],
    )
    decision = lifecycle.calculate(
        {
            "element_snapshot": {
                "element_id": agent.id,
                "element_type": "agent",
                "agent_type": None,
            },
            "abm_snapshot": None,
            "network_snapshot": None,
        },
        decision_point=1,
    )
    assert decision.element_active_for_current_dp is True
    agent.lifecycle_runtime = lifecycle
    agent.element_active = True
    runtime.elements = {agent.id: agent}

    remaining_history: list[int] = []
    original_consume = lifecycle.consume_execution

    def _consume_once(**kwargs: Any):
        consumption = original_consume(**kwargs)
        remaining_history.append(consumption.remaining_executions)
        return consumption

    lifecycle.consume_execution = _consume_once  # type: ignore[method-assign]
    return runtime, agent, lifecycle, remaining_history


def _conditional_dispatch(runtime: processor, element_id: str) -> dict[str, Any]:
    return runtime._execute_conditional_element_request(
        request={
            "flow_id": "flow-1",
            "stage_index": 1,
            "parent_element_id": "root-agent",
            "element_id": element_id,
            "action": "dock_and_send",
        },
        dp=1,
        tick=1,
        step_id="agent-cycle",
        kwargs={},
        include_docking_results=True,
    )


def _flat_dispatch(runtime: processor, element_id: str) -> dict[str, Any]:
    report = runtime._step_element_cycle(
        {
            "step_id": "agent-cycle",
            "type": "element_cycle",
            "element_ids": [element_id],
            "element_type": "Agent",
            "action": "dock_and_send",
        },
        dp=1,
        tick=1,
    )
    return report["element_results"][element_id]


@pytest.mark.parametrize("dispatch", [_flat_dispatch, _conditional_dispatch])
def test_action_exception_consumes_one_budget_unit(
    dispatch: Callable[[processor, str], dict[str, Any]],
) -> None:
    def _raise_action_error() -> Any:
        raise RuntimeError("boom")

    runtime, agent, lifecycle, remaining_history = _managed_runtime(
        run_id=f"lifecycle-action-failure-{dispatch.__name__}",
        budget=1,
        action=_raise_action_error,
    )

    report = dispatch(runtime, agent.id)

    assert report["ok"] is False
    assert report["error"].endswith(":boom")
    assert remaining_history == [0]
    assert lifecycle.remaining_executions == 0
    assert agent.element_active is False
    assert report["lifecycle_after_execution"]["consumption"] == {
        "action": "deactivate",
        "rule_id": "always-active",
        "reason": "scheduled_execution_attempt",
        "configured_budget": 1,
        "remaining_executions": 0,
        "current_rule_entry_decision_point": 1,
        "last_execution_decision_point": 1,
        "lifecycle_status": "inactive",
        "element_active_for_current_dp": False,
    }


def test_flat_post_processing_failure_does_not_consume_twice() -> None:
    runtime, agent, lifecycle, remaining_history = _managed_runtime(
        run_id="lifecycle-flat-post-processing",
        budget=2,
        action=lambda: _valid_action_result(tools_allowed="not-an-int"),
    )

    report = _flat_dispatch(runtime, agent.id)

    assert report["ok"] is False
    assert "invalid literal for int()" in report["error"]
    assert remaining_history == [1]
    assert lifecycle.remaining_executions == 1
    assert agent.element_active is True
    consumption = report["lifecycle_after_execution"]["consumption"]
    assert consumption["reason"] == "budget_remaining"
    assert consumption["remaining_executions"] == 1


@pytest.mark.parametrize("dispatch", [_flat_dispatch, _conditional_dispatch])
def test_conditional_expansion_failure_does_not_consume_twice(
    dispatch: Callable[[processor, str], dict[str, Any]],
) -> None:
    runtime, agent, lifecycle, remaining_history = _managed_runtime(
        run_id=f"lifecycle-expansion-failure-{dispatch.__name__}",
        budget=2,
        action=_valid_action_result,
    )

    def _raise_expansion_error(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("branch boom")

    runtime._run_conditional_execution_after_element = _raise_expansion_error

    report = dispatch(runtime, agent.id)

    assert report["ok"] is False
    assert report["error"].endswith(":branch boom")
    assert remaining_history == [1]
    assert lifecycle.remaining_executions == 1
    assert agent.element_active is True
    assert report["lifecycle_after_execution"]["consumption"][
        "remaining_executions"
    ] == 1


@pytest.mark.parametrize("dispatch", [_flat_dispatch, _conditional_dispatch])
def test_lifecycle_failure_is_not_retried(
    dispatch: Callable[[processor, str], dict[str, Any]],
) -> None:
    runtime = processor(
        _minimal_plan(f"lifecycle-finalizer-failure-{dispatch.__name__}"),
        llm=lambda *_args, **_kwargs: "{}",
    )
    agent = _StubAgent("agent-1", _valid_action_result)
    runtime.elements = {agent.id: agent}
    lifecycle_calls: list[str] = []

    def _raise_lifecycle_error(**_kwargs: Any) -> dict[str, Any]:
        lifecycle_calls.append("lifecycle")
        raise RuntimeError("lifecycle boom")

    runtime._evaluate_active_agent_lifecycle_after_execution = _raise_lifecycle_error

    report = dispatch(runtime, agent.id)

    assert report["ok"] is False
    assert "lifecycle boom" in report["error"]
    assert lifecycle_calls == ["lifecycle"]
    assert report["lifecycle_after_execution"] == {
        "enabled": True,
        "error": "post_execution_lifecycle_failed:lifecycle boom",
    }


def test_pre_dispatch_rejections_do_not_finalize_lifecycle() -> None:
    runtime = processor(
        _minimal_plan("lifecycle-pre-dispatch-rejections"),
        llm=lambda *_args, **_kwargs: "{}",
    )
    lifecycle_calls: list[str] = []
    runtime._evaluate_active_agent_lifecycle_after_execution = (
        lambda **_kwargs: lifecycle_calls.append("lifecycle")
    )

    inactive_agent = _StubAgent("inactive", _valid_action_result)
    inactive_agent.element_active = False
    terminal_agent = _StubAgent("terminal", _valid_action_result)
    missing_action_agent = _StubAgent("missing-action", _valid_action_result)
    runtime.elements = {
        inactive_agent.id: inactive_agent,
        terminal_agent.id: terminal_agent,
        missing_action_agent.id: missing_action_agent,
    }
    runtime.element_lifecycle_state[terminal_agent.id] = {"terminal": True}

    inactive_report = _flat_dispatch(runtime, inactive_agent.id)
    missing_element_report = _conditional_dispatch(runtime, "does-not-exist")
    terminal_report = _conditional_dispatch(runtime, terminal_agent.id)
    missing_action_report = runtime._execute_conditional_element_request(
        request={
            "flow_id": "flow-1",
            "stage_index": 1,
            "parent_element_id": "root-agent",
            "element_id": missing_action_agent.id,
            "action": "does_not_exist",
        },
        dp=1,
        tick=1,
        step_id="agent-cycle",
        kwargs={},
        include_docking_results=True,
    )

    assert inactive_report["error"] == "element_inactive"
    assert missing_element_report["error"] == "element_not_found"
    assert terminal_report["error"] == "element_terminal"
    assert missing_action_report["error"] == "missing_action:does_not_exist"
    assert lifecycle_calls == []
