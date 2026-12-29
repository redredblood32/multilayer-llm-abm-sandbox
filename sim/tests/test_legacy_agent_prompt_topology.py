from __future__ import annotations

from simulation_engine.interface_designs import (
    cross_layer_plotly_editor as pte,
)
from simulation_engine.interface_designs.run_readiness import (
    build_simulation_run_readiness,
)
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
)


def _prompt_design() -> dict:
    return {
        "schema_version": AGENT_PROMPT_DESIGN_SCHEMA_VERSION,
        "task_planner_instructions": "Select the applicable authored work.",
        "responder_instructions": "Respond consistently with the profile.",
        "authored_task": "Choose one action for the current scenario.",
        "authored_items": [
            {
                "item_id": "A1",
                "kind": "task",
                "text": "Choose one action for the current scenario.",
                "authored_subitem_ordinal": 1,
                "outcome_contract": {
                    "mode": "open_response",
                    "options": [
                        {"key": "OPEN_RESPONSE", "label": "Open response"}
                    ],
                },
            }
        ],
    }


def _readiness(agent_descriptors: dict[str, dict]):
    return build_simulation_run_readiness(
        network_locked=True,
        abm_locked=True,
        agent_descriptors=agent_descriptors,
        lifecycle_locked=True,
        exposure_locked=True,
        exposure_error=None,
        llm_locked=True,
        sim_loop_locked=True,
    )


def test_agent_defaults_and_normalization_do_not_inject_contract() -> None:
    assert "contract" not in pte.default_agent_settings("agent-1")

    descriptor = pte._normalized_agent_settings(
        {
            "id": "agent-1",
            "profile": {"age": 31},
            "pathways": None,
            "agent_prompt_design": _prompt_design(),
        },
        element_id="agent-1",
    )

    assert "contract" not in descriptor
    assert descriptor["agent_prompt_design"] == _prompt_design()
    assert _readiness({"agent-1": descriptor}).ready is True


def test_normalization_cleans_inert_legacy_values_from_all_agent_state() -> None:
    state = pte.TopologyEditorState()
    pte.add_layer(state)
    agent = pte.add_node(
        state,
        kind=pte.NODE_AGENT,
        layer_id=1,
        label="Agent 1",
    )
    cluster = pte.add_cluster(
        state,
        layer_id=1,
        agent_count=1,
    )
    layer = pte.get_layer(state, 1)

    state.agent_descriptors[agent.id]["contract"] = None
    layer.node_form[agent.id]["contract"] = None
    layer.cluster_form[cluster.id]["contract"] = None
    for child in pte.child_agents_for_cluster(state, cluster.id):
        state.agent_descriptors[child.id]["pipeline"] = None
        layer.node_form[child.id]["pipeline_contracts"] = None

    pte.normalize_topology_editor_state(state)

    assert all(
        descriptor.get("contract", "absent") == "absent"
        for descriptor in state.agent_descriptors.values()
    )
    assert all(
        descriptor.get("pipeline", "absent") == "absent"
        for descriptor in state.agent_descriptors.values()
    )
    assert all(
        form.get("contract", "absent") == "absent"
        for form in layer.node_form.values()
    )
    assert all(
        form.get("pipeline_contracts", "absent") == "absent"
        for form in layer.node_form.values()
    )
    assert "contract" not in layer.cluster_form[cluster.id]


def test_non_null_legacy_agent_contract_remains_a_readiness_blocker() -> None:
    descriptor = pte._normalized_agent_settings(
        {
            "id": "agent-1",
            "profile": {"age": 31},
            "pathways": None,
            "agent_prompt_design": _prompt_design(),
            "contract": "legacy authored contract",
        },
        element_id="agent-1",
    )

    assert descriptor["contract"] == "legacy authored contract"
    report = _readiness({"agent-1": descriptor})
    assert report.ready is False
    assert report.blockers == (
        "Unsupported legacy prompt fields were found for agent agent-1: contract.",
    )


def test_generator_contract_is_preserved() -> None:
    descriptor = pte._normalized_generator_settings(
        {
            "id": "generator-1",
            "contract": "canonical generator contract",
        },
        element_id="generator-1",
    )

    assert descriptor["contract"] == "canonical generator contract"


def test_unified_export_does_not_inject_agent_contract() -> None:
    state = pte.TopologyEditorState()
    pte.add_layer(state)
    agent = pte.add_node(
        state,
        kind=pte.NODE_AGENT,
        layer_id=1,
        label="Agent 1",
    )
    state.agent_descriptors[agent.id].update(
        {
            "profile": {"age": 31},
            "pathways": None,
            "agent_prompt_design": _prompt_design(),
        }
    )

    payload = pte.to_unified_network_json(state)
    exported_agent = payload["isolated_layers"][0]["network"][
        "standalone_nodes"
    ][0]

    assert exported_agent["element_type"] == pte.NODE_AGENT
    assert "contract" not in exported_agent
    assert exported_agent["agent_prompt_design"] == _prompt_design()
