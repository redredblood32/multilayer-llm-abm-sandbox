from __future__ import annotations

import json

from simulation_engine.runtime.simulation_engine_v1_active_dev import network
from simulation_engine.sub_agents.agent_main import Agent


def _serialized_exposure() -> dict:
    return {
        "schema_version": "exposure.v1",
        "owner_id": "agent-2",
        "owner_agent_type": "resident",
        "viewer": {"kind": "agent_type", "ref": "responder"},
        "values": {"age": 72},
    }


def test_agent_owns_exposures_without_adding_them_to_prompt_payload() -> None:
    agent = Agent(
        id="agent-2",
        narrative="A resident awaiting assistance.",
        profile={"age": 72},
        agent_type="resident",
        exposures={"agent_type:responder": _serialized_exposure()},
    )

    assert agent.exposures["agent_type:responder"].values == {"age": 72}
    assert "exposures" not in agent.json_task


def test_network_snapshot_projects_exposure_only_to_outgoing_observer() -> None:
    network_obj = network()
    network_obj.network_object_landing(
        {
            "layer_id": 1,
            "task_type": "ADD",
            "element_id": "agent-1",
            "element": "agent-1",
            "element_type": "Agent",
            "element_metadata": {
                "narrative": "A first responder.",
            },
            "element_connections": [
                {
                    "element_id": "agent-2",
                    "element": "agent-2",
                    "element_type": "Agent",
                    "element_metadata": {
                        "narrative": "A resident awaiting assistance.",
                    },
                    "weight": 0.8,
                    "target_exposure": _serialized_exposure(),
                }
            ],
        }
    )
    network_obj.update_network_snapshot()

    viewer_snapshot = network_obj.snapshot_index["agent-1"]
    assert viewer_snapshot == {
        "connected_elements": [{
            "id": "agent-2",
            "attributes": {
                "narrative": "A resident awaiting assistance.",
                "age": 72,
            },
        }],
    }

    owner_snapshot = network_obj.snapshot_index["agent-2"]
    assert owner_snapshot == {"connected_elements": []}

    assert "target_exposure" not in json.dumps(
        network_obj.network_snapshot,
        sort_keys=True,
    )
