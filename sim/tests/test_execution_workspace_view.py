"""Workspace guard, inspector and invalidation tests for the execution view.

Streamlit session state is a plain patched dict. The fragment's gate logic,
destructive-unlock guard, exact inspector helpers and revision-based selection
invalidation are exercised without running the app; matching remains delegated
to the production helpers.
"""
from __future__ import annotations

from copy import deepcopy

from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_canvas_view as canvas
from simulation_engine.interface_designs import execution_workspace_view as workspace
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
)


def _content():
    return SimLoopContent(
        blocks=(
            SimLoopBlockContent("agent-1", "agent", ("agent-1",)),
            SimLoopBlockContent("cluster-1", "cluster", ("agent-2", "agent-3")),
            SimLoopBlockContent("generator-1", "generator", ()),
        ),
        agents=(
            SimLoopAgentContent("agent-1", (1,), "citizen"),
            SimLoopAgentContent("agent-2", (1,), "citizen"),
            SimLoopAgentContent("agent-3", (2,), "analyst"),
        ),
        lifecycle_colors=("blue", "red"),
        execution_options=("agent-1", "cluster-1", "generator-1"),
    )


def _condition(agent_type=None, layer=None, agent_ids=None, color=None):
    stage = {"action": "dock_and_send"}
    if layer is not None:
        stage["layer_id"] = layer
    if agent_type is not None:
        stage["agent_type"] = agent_type
    if agent_ids:
        stage["agent_ids"] = list(agent_ids)
    if color:
        stage["trigger_color"] = color
    return stage


def _flows():
    return [
        {"flow_id": "flow_0", "stages": [_condition(agent_type="citizen"), _condition(layer=2)]},
        {"flow_id": "flow_1", "stages": [_generator_stage("generator-1")]},
    ]


def _generator_stage(generator_id):
    return {"generator_id": generator_id, "action": "dock_and_send"}


ORDER = ["agent-1", "cluster-1", "generator-1"]


def _model(order=ORDER, flows=None, content=None):
    return canvas.compute_execution_model(content or _content(), order, deepcopy(flows or _flows()))


# --- session reconciliation and gates -------------------------------------------------


def test_replacement_clears_only_preview_execution_keys():
    state = {
        "active_simulation_project_id": "p",
        "active_run_id": "r",
        "sim_loop_locked": True,
        "locked_execution_plan": [{"step_id": "restored"}],
        workspace.PREFIX + "zoom": 0.5,
        workspace.PREFIX + "selection": ("block", "agent-1", 0, "a", "b"),
    }
    workspace.reconcile_execution_context(state)
    state[workspace.PREFIX + "model_cache"] = ("sig", {"cards": []})
    state["active_run_id"] = "restored"
    state["locked_execution_plan"] = [{"step_id": "new"}]
    workspace.reconcile_execution_context(state)
    assert {key for key in state if key.startswith(workspace.PREFIX)} == {workspace.PREFIX + "generation"}
    assert state["sim_loop_locked"] is True
    assert state["locked_execution_plan"] == [{"step_id": "new"}]


def test_first_generation_is_recorded_without_clearing_state():
    state = {"active_simulation_project_id": "p", "active_run_id": None}
    workspace.reconcile_execution_context(state)
    assert state[workspace.PREFIX + "generation"] == ("p", None)


def test_workspace_gates_require_abm_policies_without_model_configuration():
    state = {}
    for key, label in (("is_network_locked", "Network Design"), ("abm_design_locked", "ABM Design")):
        assert workspace.workspace_gate(state) == label
        state[key] = True
    assert workspace.workspace_gate(state) is None
    assert workspace.workspace_gate(dict(state, llm_locked=False, provider_locked=False)) is None
    assert workspace.workspace_gate({"sim_loop_locked": True}) is None


def test_destructive_unlock_is_guarded_while_a_headless_project_is_active():
    assert workspace.unlock_disabled({"simulation_headless_project_active": True})
    assert not workspace.unlock_disabled({"simulation_headless_project_active": False})
    assert not workspace.unlock_disabled({})


# --- exact inspector helpers ------------------------------------------------------------


def test_stage_match_rows_are_sorted_and_carry_member_ids():
    model = _model()
    rows = workspace.stage_match_rows(model, "flow_0", 0)
    assert [row["occurrence"] for row in rows] == [0, 1]
    assert rows[0] == {
        "occurrence": 0,
        "block_id": "agent-1",
        "kind": "agent",
        "element_ids": ["agent-1"],
    }
    assert rows[1]["element_ids"] == ["agent-2"]
    assert workspace.stage_match_rows(model, "flow_0", 9) == []


def test_empty_stage_reason_explains_each_empty_case():
    content = _content()
    model = _model(content=content)
    # Generator stage whose tag is ordered: no rows only if not matched; here
    # flow_1 stage 0 matches, so the reason is empty.
    assert workspace.empty_stage_reason(content, model, "flow_1", 0) == ""
    # Unordered generator: exact tag exists in content but not in the order.
    unordered = _model(order=["agent-1", "cluster-1"])
    assert (
        workspace.empty_stage_reason(content, unordered, "flow_1", 0)
        == "The source Generator is not present in the execution order."
    )
    # Generator entirely unavailable from the active content.
    unavailable = _model(order=["agent-1"], flows=[
        {"flow_id": "flow_1", "stages": [_generator_stage("generator-9")]}
    ])
    assert (
        workspace.empty_stage_reason(content, unavailable, "flow_1", 0)
        == "The selected Generator is unavailable in the active content."
    )
    # Matching agents exist but their blocks are not in the order.
    orphaned = _model(order=["generator-1"])
    assert (
        workspace.empty_stage_reason(content, orphaned, "flow_0", 0)
        == "Matching Agents exist, but their execution blocks are not in the execution order."
    )
    # No active agent satisfies the restrictions at all.
    impossible = _model(flows=[
        {"flow_id": "flow_0", "stages": [_condition(agent_type="mayor"), _condition(layer=2)]}
    ])
    assert workspace.empty_stage_reason(content, impossible, "flow_0", 0).startswith(
        "No active Agents satisfy"
    )
    # A stage with candidates is never "empty".
    assert workspace.empty_stage_reason(content, model, "flow_0", 0) == ""


def test_member_flow_badges_list_exact_flow_stages_per_member():
    model = _model()
    assert workspace.member_flow_badges(model, 0, "agent-1") == ["flow_0 · stage 1"]
    assert workspace.member_flow_badges(model, 1, "agent-2") == ["flow_0 · stage 1"]
    assert workspace.member_flow_badges(model, 1, "agent-3") == ["flow_0 · stage 2"]
    assert workspace.member_flow_badges(model, 1, "agent-9") == []
    generator_badges = workspace.member_flow_badges(model, 2, "generator-1")
    assert "flow_1 · stage 1" in generator_badges


def test_stage_condition_lines_are_exact():
    assert workspace.stage_condition_lines(
        {"kind": "generator", "generator_id": "generator-1"}
    ) == ["Generator: generator-1"]
    assert workspace.stage_condition_lines(
        {
            "kind": "agent",
            "layer": 2,
            "agent_type": "FireFighter",
            "agent_ids": ["agent-3"],
            "color": "red",
        }
    ) == [
        "Layer 2",
        "Agent type: FireFighter",
        "Agents: agent-3",
        "Color is red",
    ]
    assert workspace.stage_condition_lines({"kind": "agent"}) == [
        "Any Agent (choose a restriction)"
    ]


def test_occurrence_layers_unite_cluster_members():
    content = _content()
    assert workspace.occurrence_layers(content, "agent-1") == [1]
    assert workspace.occurrence_layers(content, "cluster-1") == [1, 2]
    assert workspace.occurrence_layers(content, "generator-1") == []
    assert workspace.occurrence_layers(content, "ghost") == []


# --- selection invalidation ----------------------------------------------------------------


def test_selection_survives_equal_rebuilds_and_dies_on_revision_change():
    model = _model()
    selected = (layout.BLOCK, "cluster-1", 1, model["revision"], model["token"])
    again = _model()
    assert layout.valid_selection(again, selected)
    moved = _model(order=["cluster-1", "agent-1", "generator-1"])
    assert not layout.valid_selection(moved, selected)
    extra_flow = _flows()
    extra_flow.append(
        {"flow_id": "flow_9", "stages": [_condition(agent_type="citizen"), _condition(layer=1)]}
    )
    changed = _model(flows=extra_flow)
    assert not layout.valid_selection(changed, selected)


def test_duplicate_occurrences_select_the_exact_position():
    model = _model(order=["cluster-1", "generator-1", "cluster-1"])
    first = (layout.BLOCK, "cluster-1", 0, model["revision"], model["token"])
    repeat = (layout.BLOCK, "cluster-1", 2, model["revision"], model["token"])
    swapped = (layout.BLOCK, "cluster-1", 1, model["revision"], model["token"])
    assert layout.valid_selection(model, first)
    assert layout.valid_selection(model, repeat)
    assert not layout.valid_selection(model, swapped)
    assert layout.selected_key(model, repeat) == (layout.BLOCK, "cluster-1", 2)


def test_locked_inputs_feed_the_frozen_flows_not_the_draft_rows():
    from unittest.mock import patch

    session = {
        "sim_loop_ordered_tags": ["wrong-draft"],
        "locked_execution_plan": [{"step_id": f"agent_cycle_{i}_{tag}"} for i,tag in enumerate(ORDER)],
        "conditional_execution_rows": [
            {"flow_id": "flow_7", "stage_index": 0, "agent_type": "citizen"}
        ],
        "locked_conditional_execution": {"flows": deepcopy(_flows())},
    }
    with patch.object(canvas.st, "session_state", session):
        order, flows = canvas.locked_canvas_inputs()
    assert order == ORDER
    assert [flow["flow_id"] for flow in flows] == ["flow_0", "flow_1"]
    model = canvas.compute_execution_model(_content(), order, flows)
    assert [flow["flow_id"] for flow in model["raw_flows"]] == ["flow_0", "flow_1"]


def test_all_stage_combinations_expose_candidate_cards_for_the_inspector():
    flows = [
        {"flow_id": "flow_0", "stages": [_condition(agent_type="citizen"), _condition(layer=2)]},
        {"flow_id": "flow_1", "stages": [_condition(agent_type="citizen"), _generator_stage("generator-1")]},
        {"flow_id": "flow_2", "stages": [_generator_stage("generator-1"), _condition(agent_type="citizen")]},
        {"flow_id": "flow_3", "stages": [_generator_stage("generator-1"), _generator_stage("generator-1")]},
    ]
    model = _model(flows=flows)
    for flow_id in ("flow_0", "flow_1", "flow_2", "flow_3"):
        cards = [
            card for card in model["cards"]
            if card["key"][0] == layout.FLOW and card["key"][1] == flow_id
        ]
        assert len(cards) == 2
        for stage_index in (0, 1):
            assert workspace.stage_match_rows(model, flow_id, stage_index), (flow_id, stage_index)


def test_queued_actions_recheck_generation_run_state_and_lock(monkeypatch):
    from simulation_engine.interface_designs.dashboard_workflow_view import action_generation
    state = {key: True for key in ('is_network_locked','abm_design_locked','llm_locked','provider_locked','exposure_locked','lifecycle_locked')}
    state['active_simulation_project_id']='p'
    calls=[]
    def mutate(): calls.append('commit')
    monkeypatch.setattr(workspace.st, 'session_state', state)
    def queue(): state[workspace.PREFIX+'pending']=(action_generation(state),mutate,(),{})
    queue();state['simulation_headless_project_active']=True
    workspace._consume_action(_content());assert not calls
    state['simulation_headless_project_active']=False
    queue();state['active_simulation_project_id']='replacement'
    workspace._consume_action(_content());assert not calls
    queue();state['sim_loop_locked']=True
    workspace._consume_action(_content());assert not calls
    state['sim_loop_locked']=False
    state.update(llm_locked=False, provider_locked=False)
    queue();workspace._consume_action(_content());assert calls==['commit']
    for key in ('is_network_locked','abm_design_locked'):
        state[key]=False
        queue();workspace._consume_action(_content());assert calls==['commit']
        state[key]=True


def test_final_configuration_validation_rejects_bad_references_and_unrestricted_stages():
    assert not workspace.execution_issues(_content(), ORDER, [])
    assert workspace.execution_issues(_content(), [], [])
    for stages in ([{}, _condition(layer=1)], [_generator_stage('gone'),_generator_stage('generator-1')],
                   [_condition(color='missing'),_condition(layer=1)]):
        assert workspace.execution_issues(_content(),ORDER,[{'flow_id':'f','stages':stages}])
