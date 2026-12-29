from __future__ import annotations

import pytest

from simulation_engine.runtime.life_cycle_engine import LifeCycleRule, LifeCycleRuntime
from simulation_engine.runtime.simulation_engine_v1_active_dev import processor


def _compile_rules(raw_rules: list[dict[str, object]]) -> list[LifeCycleRule]:
    runtime_processor = object.__new__(processor)
    runtime_processor._lifecycle_config = {"rules": raw_rules}
    return runtime_processor.build_agent_lifecycle_rules()


def _snapshot(color: str) -> dict[str, object]:
    return {
        "element_snapshot": {
            "element_id": "agent-a",
            "element_type": "agent",
            "agent_type": "resident",
        },
        "abm_snapshot": {"color": color},
        "network_snapshot": {"layers": []},
    }


@pytest.mark.parametrize(
    "rule_ids",
    [
        ("shared", "shared"),
        (" shared ", "shared"),
    ],
)
def test_direct_runtime_rejects_duplicate_rule_ids_after_normalization(
    rule_ids: tuple[str, str],
) -> None:
    rules = [
        LifeCycleRule(rule_id=rule_ids[0], trigger_color="yellow"),
        LifeCycleRule(rule_id=rule_ids[1], trigger_color="red"),
    ]

    with pytest.raises(
        ValueError,
        match=r"Duplicate lifecycle rule_id after normalization.*'shared'",
    ):
        LifeCycleRuntime(element_id="agent-a", rules=rules)


@pytest.mark.parametrize("invalid_rule_id", [None, "", "   ", 7])
def test_compiler_rejects_explicit_invalid_rule_ids(
    invalid_rule_id: object,
) -> None:
    with pytest.raises(
        ValueError,
        match="Lifecycle rule 1 rule_id must be a non-empty string",
    ):
        _compile_rules(
            [{"rule_id": invalid_rule_id, "trigger_color": "red"}]
        )


@pytest.mark.parametrize(
    "raw_rules",
    [
        [
            {"trigger_color": "yellow"},
            {"rule_id": "rule_1", "trigger_color": "red"},
        ],
        [
            {"rule_id": "rule_2", "trigger_color": "yellow"},
            {"trigger_color": "red"},
        ],
    ],
)
def test_compiler_rejects_generated_and_explicit_rule_id_collisions(
    raw_rules: list[dict[str, object]],
) -> None:
    with pytest.raises(
        ValueError,
        match=r"Duplicate lifecycle rule_id after normalization.*'rule_[12]'",
    ):
        _compile_rules(raw_rules)


def test_compiler_normalizes_rule_ids_and_ignores_non_agent_rules() -> None:
    rules = _compile_rules(
        [
            {
                "rule_id": " shared ",
                "target_element_type": "generator",
            },
            {"rule_id": " shared ", "trigger_color": "yellow"},
            {"rule_id": "Shared", "trigger_color": "red"},
        ]
    )

    assert [rule.rule_id for rule in rules] == ["shared", "Shared"]


def test_unique_rule_transition_receives_a_fresh_budget() -> None:
    lifecycle = LifeCycleRuntime(
        element_id="agent-a",
        rules=[
            LifeCycleRule(
                rule_id="yellow",
                trigger_color="yellow",
                budget=1,
            ),
            LifeCycleRule(
                rule_id="red",
                trigger_color="red",
                budget=3,
            ),
        ],
    )

    yellow = lifecycle.calculate(_snapshot("yellow"), decision_point=1)
    consumption = lifecycle.consume_execution(decision_point=1)
    red = lifecycle.calculate(_snapshot("red"), decision_point=2)

    assert yellow.action == "activate"
    assert yellow.remaining_executions == 1
    assert consumption.action == "deactivate"
    assert consumption.remaining_executions == 0
    assert red.action == "activate"
    assert red.rule_id == "red"
    assert red.previous_matched_rule_id == "yellow"
    assert red.configured_budget == 3
    assert red.remaining_executions == 3
    assert red.current_rule_entry_decision_point == 2
    assert red.element_active_for_current_dp is True
