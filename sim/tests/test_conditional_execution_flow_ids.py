from __future__ import annotations

import pytest

from simulation_engine.interface_designs.sim_loop_config import (
    conditional_execution_config_from_rows,
)
from simulation_engine.runtime.conditional_execution_scheduler import (
    ConditionalExecutionScheduler,
    ConditionalMatchAccessors,
)


class _Agent:
    element_type = "agent"
    element_active = True
    agent_type = "citizen"

    def dock_and_send(self) -> None:
        return None


def _flow(flow_id: object = None) -> dict:
    flow = {
        "stages": [
            {"agent_ids": ["source"], "action": "dock_and_send"},
            {"agent_ids": ["target"], "action": "dock_and_send"},
        ]
    }
    if flow_id is not None:
        flow["flow_id"] = flow_id
    return flow


@pytest.mark.parametrize(
    "flows",
    [
        [_flow("dup"), _flow("dup")],
        [_flow(" dup "), _flow("dup")],
        [_flow(), _flow("flow_0")],
        [_flow("flow_1"), _flow()],
    ],
)
def test_duplicate_normalized_flow_ids_fail_fast(flows: list[dict]) -> None:
    with pytest.raises(ValueError, match="Duplicate conditional flow_id"):
        ConditionalExecutionScheduler({"flows": flows})


def test_unique_flow_ids_route_through_the_correct_flow() -> None:
    elements = {element_id: _Agent() for element_id in ("A", "B", "C", "D")}
    accessors = ConditionalMatchAccessors(
        get_element=elements.get,
        is_active=lambda _element_id: True,
        is_terminal=lambda _element_id: False,
        get_agent_color=lambda _element_id: None,
        element_in_layer=lambda _element_id, _layer_id: True,
    )
    scheduler = ConditionalExecutionScheduler(
        {
            "flows": [
                {
                    "flow_id": "first",
                    "stages": [
                        {"agent_ids": ["A"]},
                        {"agent_ids": ["B"]},
                    ],
                },
                {
                    "flow_id": "second",
                    "stages": [
                        {"agent_ids": ["C"]},
                        {"agent_ids": ["D"]},
                    ],
                },
            ]
        }
    )

    report = scheduler.root_requests_after_execution(
        element_id="C",
        action="dock_and_send",
        action_result={
            "results": [
                {
                    "allowed": True,
                    "payload": {"receiver_id": "D"},
                }
            ]
        },
        accessors=accessors,
    )

    assert [request["element_id"] for request in report["requests"]] == ["D"]
    assert report["requests"][0]["flow_id"] == "second"


def test_repeated_ui_rows_compile_to_one_scheduler_flow() -> None:
    config = conditional_execution_config_from_rows(
        [
            {
                "flow_id": "grouped",
                "stage_index": 0,
                "agent_ids": ["source"],
                "action": "dock_and_send",
            },
            {
                "flow_id": "grouped",
                "stage_index": 1,
                "agent_ids": ["target"],
                "action": "dock_and_send",
            },
        ]
    )

    scheduler = ConditionalExecutionScheduler(config)

    assert [flow.flow_id for flow in scheduler.flows] == ["grouped"]

