from __future__ import annotations

from copy import deepcopy
from typing import Any

from simulation_engine.runtime.life_cycle_engine import LifeCycleRule, LifeCycleRuntime
from simulation_engine.runtime.simulation_engine_v1_active_dev import network, processor


class _SnapshotElement:
    def __init__(
        self,
        element_id: str,
        *,
        active: bool,
        push_inactive_snapshots: bool = True,
    ) -> None:
        self.id = element_id
        self.element_active = active
        self.push_inactive_snapshots = push_inactive_snapshots
        self.network_updates: list[dict[str, Any]] = []

    def update_network_snapshot_to_json_task(
        self,
        network_snapshot: Any,
        *,
        routing_receiver_ids: Any = None,
        lifecycle_state: Any = None,
        lifecycle_disabled: bool = False,
    ) -> dict[str, Any]:
        update = {
            "network_snapshot": deepcopy(network_snapshot),
            "routing_receiver_ids": tuple(routing_receiver_ids or ()),
            "lifecycle_state": deepcopy(lifecycle_state),
            "lifecycle_disabled": lifecycle_disabled,
        }
        self.network_updates.append(update)
        return deepcopy(update)


def _add_edge(
    network_obj: network,
    *,
    layer_id: int,
    source_id: str,
    target_id: str,
) -> None:
    network_obj.network_object_landing(
        {
            "layer_id": layer_id,
            "task_type": "ADD",
            "element_id": source_id,
            "element": source_id,
            "element_type": "Agent",
            "element_connections": [
                {
                    "element_id": target_id,
                    "element": target_id,
                    "element_type": "Agent",
                }
            ],
        }
    )


def _connected_ids(snapshot: dict[str, Any]) -> list[Any]:
    return [entry["id"] for entry in snapshot["connected_elements"]]


def test_visibility_tracks_deactivation_and_reactivation_without_graph_mutation() -> None:
    network_obj = network()
    _add_edge(network_obj, layer_id=1, source_id="agent-a", target_id="agent-b")
    _add_edge(network_obj, layer_id=2, source_id="agent-a", target_id="agent-b")
    agent_a = _SnapshotElement("agent-a", active=True)
    agent_b = _SnapshotElement("agent-b", active=True)
    network_obj.elements_container.update(
        {"agent-a": agent_a, "agent-b": agent_b}
    )

    network_obj.update_network_snapshot()

    assert _connected_ids(network_obj.snapshot_index["agent-a"]) == ["agent-b"]
    assert network_obj.routing_index["agent-a"] == ("agent-b",)
    assert _connected_ids(agent_a.network_updates[-1]["network_snapshot"]) == [
        "agent-b"
    ]

    agent_b.element_active = False
    network_obj.update_network_snapshot()

    assert network_obj.snapshot_index["agent-a"] == {"connected_elements": []}
    assert network_obj.routing_index["agent-a"] == ()
    assert agent_a.network_updates[-1]["network_snapshot"] == {
        "connected_elements": []
    }
    assert [row[0] for row in network_obj.network_snapshot] == ["agent-a"]
    for layer_id in (1, 2):
        graph = network_obj.layer_index[layer_id]
        assert graph.has_node("agent-b")
        assert graph.has_edge("agent-a", "agent-b")

    agent_b.element_active = True
    network_obj.update_network_snapshot()

    assert _connected_ids(network_obj.snapshot_index["agent-a"]) == ["agent-b"]
    assert network_obj.routing_index["agent-a"] == ("agent-b",)
    assert _connected_ids(agent_a.network_updates[-1]["network_snapshot"]) == [
        "agent-b"
    ]


def test_inactive_recipient_can_receive_active_context_without_routing() -> None:
    network_obj = network()
    _add_edge(network_obj, layer_id=1, source_id="agent-a", target_id="agent-b")
    _add_edge(network_obj, layer_id=1, source_id="agent-b", target_id="agent-a")
    agent_a = _SnapshotElement("agent-a", active=True)
    agent_b = _SnapshotElement(
        "agent-b",
        active=False,
        push_inactive_snapshots=True,
    )
    network_obj.elements_container.update(
        {"agent-a": agent_a, "agent-b": agent_b}
    )

    result = network_obj.update_network_snapshot()

    assert network_obj.snapshot_index["agent-a"] == {"connected_elements": []}
    assert network_obj.routing_index["agent-a"] == ()
    assert _connected_ids(network_obj.snapshot_index["agent-b"]) == ["agent-a"]
    assert network_obj.routing_index["agent-b"] == ()
    assert len(agent_b.network_updates) == 1
    assert _connected_ids(agent_b.network_updates[0]["network_snapshot"]) == [
        "agent-a"
    ]
    assert agent_b.network_updates[0]["routing_receiver_ids"] == ()
    assert agent_b.network_updates[0]["lifecycle_disabled"] is True
    assert result["pushed"]["agent-b"]["lifecycle_disabled"] is True


def test_inactive_recipient_push_setting_still_skips_delivery() -> None:
    network_obj = network()
    _add_edge(network_obj, layer_id=1, source_id="agent-b", target_id="agent-a")
    agent_a = _SnapshotElement("agent-a", active=True)
    agent_b = _SnapshotElement(
        "agent-b",
        active=False,
        push_inactive_snapshots=False,
    )
    network_obj.elements_container.update(
        {"agent-a": agent_a, "agent-b": agent_b}
    )

    result = network_obj.update_network_snapshot()

    assert agent_b.network_updates == []
    assert result["pushed"]["agent-b"] == {
        "pushed": False,
        "reason": "inactive_push_disabled",
    }
    assert _connected_ids(network_obj.snapshot_index["agent-b"]) == ["agent-a"]
    assert network_obj.routing_index["agent-b"] == ()


def test_inactive_agent_uses_authored_layer_membership_for_lifecycle_activation() -> None:
    network_obj = network()
    layer = network_obj.ensure_layer_exists(3)
    layer.add_edge("agent-b", "agent-a")
    agent_a = _SnapshotElement("agent-a", active=False)
    agent_b = _SnapshotElement("agent-b", active=True)
    network_obj.elements_container.update(
        {"agent-a": agent_a, "agent-b": agent_b}
    )

    refresh_result = network_obj.update_network_snapshot()

    assert [row[0] for row in refresh_result["network_snapshot"]] == ["agent-b"]
    assert network_obj.snapshot_index["agent-b"] == {"connected_elements": []}
    assert network_obj.routing_index["agent-b"] == ()
    runtime_processor = object.__new__(processor)
    runtime_processor.network_obj = network_obj
    lifecycle_network_snapshot = (
        runtime_processor._build_internal_lifecycle_network_snapshot("agent-a")
    )
    assert lifecycle_network_snapshot == {
        "element_id": "agent-a",
        "layers": [{"layer_id": 3, "present": True}],
    }

    lifecycle_runtime = LifeCycleRuntime(
        element_id="agent-a",
        rules=[
            LifeCycleRule(
                rule_id="red-layer-3",
                layer_id=3,
                trigger_color="red",
                budget=2,
            )
        ],
    )
    decision = lifecycle_runtime.calculate(
        snapshot_bundle={
            "element_snapshot": {
                "element_id": "agent-a",
                "element_type": "agent",
                "agent_type": None,
            },
            "abm_snapshot": {"color": "red"},
            "network_snapshot": lifecycle_network_snapshot,
        },
        decision_point=1,
    )

    assert decision.action == "activate"
    assert decision.rule_id == "red-layer-3"
    assert decision.configured_budget == 2
    assert decision.remaining_executions == 2
    assert decision.element_active_for_current_dp is True
    assert lifecycle_runtime.export_state()["lastLayerIds"] == [3]


def test_absent_layer_record_does_not_match_lifecycle_rule() -> None:
    lifecycle_runtime = LifeCycleRuntime(
        element_id="agent-a",
        rules=[
            LifeCycleRule(
                rule_id="red-layer-3",
                layer_id=3,
                trigger_color="red",
                budget=2,
            )
        ],
    )

    decision = lifecycle_runtime.calculate(
        snapshot_bundle={
            "element_snapshot": {
                "element_id": "agent-a",
                "element_type": "agent",
                "agent_type": None,
            },
            "abm_snapshot": {"color": "red"},
            "network_snapshot": {
                "element_id": "agent-a",
                "layers": [
                    {"layer_id": 2, "present": True},
                    {"layer_id": 3, "present": False},
                ],
            },
        },
        decision_point=1,
    )

    assert decision.action == "none"
    assert decision.reason == "no_matching_rule"
    assert decision.matched_rule_id is None
    assert lifecycle_runtime.export_state()["lastLayerIds"] == [2]


def test_internal_lifecycle_membership_preserves_typed_element_ids() -> None:
    network_obj = network()
    network_obj.ensure_layer_exists(4).add_node(1)
    network_obj.ensure_layer_exists(5).add_node("1")
    runtime_processor = object.__new__(processor)
    runtime_processor.network_obj = network_obj

    assert runtime_processor._build_internal_lifecycle_network_snapshot(1) == {
        "element_id": 1,
        "layers": [{"layer_id": 4, "present": True}],
    }
    assert runtime_processor._build_internal_lifecycle_network_snapshot("1") == {
        "element_id": "1",
        "layers": [{"layer_id": 5, "present": True}],
    }


def test_internal_lifecycle_snapshot_has_empty_layers_without_authored_membership() -> None:
    network_obj = network()
    network_obj.ensure_layer_exists(3).add_node("agent-b")
    runtime_processor = object.__new__(processor)
    runtime_processor.network_obj = network_obj

    assert runtime_processor._build_internal_lifecycle_network_snapshot("agent-a") == {
        "element_id": "agent-a",
        "layers": [],
    }
