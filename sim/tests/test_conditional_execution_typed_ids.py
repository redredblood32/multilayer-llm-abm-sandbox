from __future__ import annotations

from typing import Any

from simulation_engine.runtime.conditional_execution_scheduler import (
    ConditionalExecutionScheduler,
    ConditionalMatchAccessors,
)
from simulation_engine.runtime.simulation_engine_v1_active_dev import network, processor


class _Element:
    def __init__(self, element_type: str, agent_type: str | None = None) -> None:
        self.element_type = element_type
        self.agent_type = agent_type

    def dock_and_send(self) -> None:
        return None


def _accessors(elements: dict[Any, _Element]) -> ConditionalMatchAccessors:
    return ConditionalMatchAccessors(
        get_element=elements.get,
        is_active=lambda element_id: element_id in elements,
        is_terminal=lambda _element_id: False,
        get_agent_color=lambda _element_id: "white",
        element_in_layer=lambda _element_id, _layer_id: True,
    )


def _action_result(*receiver_ids: Any) -> dict[str, object]:
    return {
        "results": [
            {
                "allowed": True,
                "payload": {"receiver_id": receiver_id},
            }
            for receiver_id in receiver_ids
        ]
    }


def _agent_flow(
    first_stage: dict[str, object],
    second_stage: dict[str, object],
) -> ConditionalExecutionScheduler:
    return ConditionalExecutionScheduler(
        {
            "flows": [
                {
                    "flow_id": "typed-flow",
                    "stages": [first_stage, second_stage],
                }
            ]
        }
    )


def test_agent_selector_preserves_type_and_rejects_string_alias() -> None:
    scheduler = _agent_flow(
        {"agent_ids": [1], "action": "dock_and_send"},
        {"agent_ids": [1], "action": "dock_and_send"},
    )
    elements = {
        1: _Element("agent", "resident"),
        "1": _Element("agent", "resident"),
    }
    accessors = _accessors(elements)

    rejected_root = scheduler.root_requests_after_execution(
        element_id="1",
        action="dock_and_send",
        action_result=_action_result(1),
        accessors=accessors,
    )
    rejected_receiver = scheduler.root_requests_after_execution(
        element_id=1,
        action="dock_and_send",
        action_result=_action_result("1"),
        accessors=accessors,
    )
    accepted = scheduler.root_requests_after_execution(
        element_id=1,
        action="dock_and_send",
        action_result=_action_result(1),
        accessors=accessors,
    )

    assert scheduler.flows[0].stages[0].agent_ids == (1,)
    assert rejected_root["requests"] == []
    assert rejected_root["skips"][0]["reason"] == "agent_id_mismatch"
    assert rejected_receiver["requests"] == []
    assert rejected_receiver["skips"][0]["reason"] == "agent_id_mismatch"
    assert [request["element_id"] for request in accepted["requests"]] == [1]


def test_agent_selector_deduplicates_by_type_and_keeps_natural_string_order() -> None:
    scheduler = _agent_flow(
        {
            "agent_ids": ["agent-10", 1, "1", "agent-2", 1, "1"],
            "action": "dock_and_send",
        },
        {"agent_type": "resident", "action": "dock_and_send"},
    )

    assert scheduler.flows[0].stages[0].agent_ids == (
        1,
        "1",
        "agent-2",
        "agent-10",
    )


def test_malformed_selector_ids_remain_ignored() -> None:
    scheduler = _agent_flow(
        {
            "agent_ids": [None, True, float("nan"), [], "", "  ", 1],
            "action": "dock_and_send",
        },
        {"agent_type": "resident", "action": "dock_and_send"},
    )

    assert scheduler.flows[0].stages[0].agent_ids == (1,)


def test_generator_selector_preserves_exact_id_type() -> None:
    scheduler = ConditionalExecutionScheduler(
        {
            "flows": [
                {
                    "flow_id": "generator-flow",
                    "stages": [
                        {"generator_id": 1, "action": "dock_and_send"},
                        {"generator_id": 1, "action": "dock_and_send"},
                    ],
                }
            ]
        }
    )
    elements = {
        1: _Element("generator"),
        "1": _Element("generator"),
    }
    accessors = _accessors(elements)

    rejected = scheduler.root_requests_after_execution(
        element_id="1",
        action="dock_and_send",
        action_result=_action_result(1),
        accessors=accessors,
    )
    accepted = scheduler.root_requests_after_execution(
        element_id=1,
        action="dock_and_send",
        action_result=_action_result(1),
        accessors=accessors,
    )

    assert scheduler.flows[0].stages[0].generator_id == 1
    assert type(scheduler.flows[0].stages[0].generator_id) is int
    assert rejected["requests"] == []
    assert rejected["skips"][0]["reason"] == "generator_id_mismatch"
    assert [request["element_id"] for request in accepted["requests"]] == [1]


def test_contact_deduplication_retains_distinct_typed_ids_in_source_order() -> None:
    contacts = ConditionalExecutionScheduler.allowed_contact_receiver_ids(
        _action_result(1, "1", 1, "1")
    )

    assert contacts == [1, "1"]


def test_broad_receiver_stage_can_schedule_both_typed_contacts() -> None:
    scheduler = _agent_flow(
        {"agent_type": "resident", "action": "dock_and_send"},
        {"agent_type": "resident", "action": "dock_and_send"},
    )
    elements = {
        1: _Element("agent", "resident"),
        "1": _Element("agent", "resident"),
    }

    expansion = scheduler.root_requests_after_execution(
        element_id=1,
        action="dock_and_send",
        action_result=_action_result(1, "1"),
        accessors=_accessors(elements),
    )

    assert [request["element_id"] for request in expansion["requests"]] == [
        1,
        "1",
    ]


def test_visit_keys_and_cycle_detection_preserve_typed_identity() -> None:
    scheduler = _agent_flow(
        {"agent_ids": [1], "action": "dock_and_send"},
        {"agent_ids": ["1"], "action": "dock_and_send"},
    )
    int_key = scheduler.make_visit_key("typed-flow", 1, 1)
    string_key = scheduler.make_visit_key("typed-flow", 1, "1")

    expansion = scheduler.next_requests_after_execution(
        flow_id="typed-flow",
        stage_index=0,
        element_id=1,
        action_result=_action_result("1"),
        visited={int_key},
        accessors=_accessors(
            {
                1: _Element("agent", "resident"),
                "1": _Element("agent", "resident"),
            }
        ),
    )

    assert int_key != string_key
    assert [request["element_id"] for request in expansion["requests"]] == [
        "1"
    ]
    assert all(
        skip["reason"] != "branch_cycle_detected" for skip in expansion["skips"]
    )


def test_conditional_layer_membership_requires_exact_id_type_and_value() -> None:
    network_obj = network()
    network_obj.ensure_layer_exists(7).add_node("1")
    network_obj.ensure_layer_exists(8).add_node(1)
    runtime_processor = object.__new__(processor)
    runtime_processor.network_obj = network_obj

    assert runtime_processor._conditional_element_in_layer("1", 7) is True
    assert runtime_processor._conditional_element_in_layer(1, 7) is False
    assert runtime_processor._conditional_element_in_layer(1, 8) is True
    assert runtime_processor._conditional_element_in_layer("1", 8) is False
