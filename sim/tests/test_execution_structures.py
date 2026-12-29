"""Structure authoring state: scopes, ownership, transfers, compile and lock.

Pure functions over a plain mapping; no Streamlit runtime is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from simulation_engine.interface_designs import execution_structures as xs
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent,
    SimLoopBlockContent,
    SimLoopContent,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures/fixture_walkthrough_plan.json"


def generators(*ids):
    return tuple(SimLoopBlockContent(item, "generator", ()) for item in ids)


WALK = SimLoopContent(
    blocks=generators(*(f"E{i}" for i in range(1, 9))),
    agents=(), lifecycle_colors=("blue", "red"),
    execution_options=tuple(f"E{i}" for i in range(1, 9)),
)
MIXED = SimLoopContent(
    blocks=(
        *generators("E1", "E2"),
        SimLoopBlockContent("C1", "cluster", ("A1", "A2")),
        SimLoopBlockContent("A1", "agent", ("A1",)),
        SimLoopBlockContent("A3", "agent", ("A3",)),
        SimLoopBlockContent("A4", "agent", ("A4",)),
    ),
    agents=(
        SimLoopAgentContent("A1", (1,), "citizen"),
        SimLoopAgentContent("A2", (1,), "citizen"),
        SimLoopAgentContent("A3", (2,), "analyst"),
        SimLoopAgentContent("A4", (2,), "citizen"),
    ),
    lifecycle_colors=("blue", "red"),
    execution_options=("E1", "E2", "C1", "A1", "A3", "A4"),
)


def base_state(order=("E1", "E2")):
    return {
        "active_simulation_project_id": "p1", "active_run_id": "r1",
        "is_network_locked": True, "abm_design_locked": True,
        # The network lock writes its route batch; this fixture has no routes.
        "signaling_payload_batch": [],
        "sim_loop_ordered_tags": list(order), "conditional_execution_rows": [],
    }


def gen_flow(flow_id, *ids):
    return [{"flow_id": flow_id, "stage_index": i, "generator_id": g, "action": "dock_and_send"} for i, g in enumerate(ids)]


def walkthrough_state():
    state = base_state(["E1", "E2"])
    s1 = xs.create_structure(state, 1)
    s2 = xs.add_peer(state, xs.section_of(state, s1)["section_id"])
    assert (s1, s2) == ("S1", "S2")
    xs.switch_scope(state, OUTSIDE := xs.OUTSIDE)
    xs.append_token(state, WALK, OUTSIDE, "network_snapshot:outside_setup")
    s3 = xs.create_structure(state, 3)
    xs.add_peer(state, xs.section_of(state, s3)["section_id"])
    # S1: push E3 then cycle E3; flow E3 -> E4.
    xs.switch_scope(state, "S1")
    xs.append_token(state, WALK, "S1", "E3")
    xs.assign_member(state, WALK, "S1", "E4")
    xs.set_scope_order(state, "S1", [xs.push_token("E3"), "E3"])
    xs.set_scope_rows(state, "S1", gen_flow("flow_0", "E3", "E4"))
    # S2: cycle E5 then push E6; flow E5 -> E6 -> Outside E1.
    xs.switch_scope(state, "S2")
    xs.append_token(state, WALK, "S2", "E5")
    xs.assign_member(state, WALK, "S2", "E6")
    xs.append_token(state, WALK, "S2", xs.push_token("E6"))
    xs.set_scope_rows(state, "S2", gen_flow("flow_0", "E5", "E6", "E1"))
    xs.switch_scope(state, "S3")
    xs.append_token(state, WALK, "S3", "E7")
    xs.switch_scope(state, "S4")
    xs.append_token(state, WALK, "S4", "E8")
    xs.switch_scope(state, xs.OUTSIDE)
    return state


# Scope state and structure validation


def test_new_design_starts_in_outside_and_flat_state_is_untouched():
    state = base_state()
    assert xs.active_scope(state) == xs.OUTSIDE
    assert xs.scope_ids(state) == [xs.OUTSIDE]
    assert not xs.is_structured(state)
    assert xs.DESIGN_KEY not in state


def test_switch_s1_s2_s1_restores_every_scope_value():
    state = walkthrough_state()
    xs.switch_scope(state, "S1")
    state["sim_loop_draft_stages"] = [{"generator_id": "E3"}]
    state["sim_loop_agent_ids"] = ["x"]
    state["sim_loop_lifecycle_operator"] = "is"
    state["sim_loop_generator_picker"] = "E4"
    state[xs.ORDER_OCCURRENCE_KEY] = 1
    before = {key: state.get(key) for key in xs.SCOPE_KEYS}
    xs.switch_scope(state, "S2")
    assert state["sim_loop_ordered_tags"] == ["E5", xs.push_token("E6")]
    assert state["sim_loop_draft_stages"] == []
    assert state["sim_loop_generator_picker"] is None
    state["sim_loop_draft_stages"] = [{"generator_id": "E5"}]
    xs.switch_scope(state, "S1")
    assert {key: state.get(key) for key in xs.SCOPE_KEYS} == before
    xs.switch_scope(state, "S2")
    assert state["sim_loop_draft_stages"] == [{"generator_id": "E5"}]


def test_switch_bumps_tag_editor_version_and_ignores_same_or_unknown_scope():
    state = walkthrough_state()
    version = state.get("sim_loop_tags_version", 0)
    assert xs.switch_scope(state, "S1")
    assert state["sim_loop_tags_version"] == version + 1
    assert state["sim_loop_tags_programmatic_update"] is True
    assert not xs.switch_scope(state, "S1")
    assert not xs.switch_scope(state, "S9")


def test_repeated_tags_and_identical_flow_ids_stay_distinguishable():
    state = walkthrough_state()
    xs.set_scope_order(state, "S1", [xs.push_token("E3"), "E3", "E3"])
    plan = xs.plan_input(state, WALK, locked=False)
    assert plan["structures"]["S1"]["flows"][0]["flow_id"] == "flow_0"
    assert plan["structures"]["S2"]["flows"][0]["flow_id"] == "flow_0"
    steps = xs.compile_scope_steps(state, WALK, "S1", shuffle=False)
    assert [step["step_id"] for step in steps] == ["push_E3", "generator_cycle_1_E3", "generator_cycle_2_E3"]
    compiled = xs.compile_design(state, WALK, shuffle=False)
    assert compiled["structures"]["S1"]["conditional_execution"]["flows"][0]["stages"][0]["generator_id"] == "E3"
    assert compiled["structures"]["S2"]["conditional_execution"]["flows"][0]["stages"][0]["generator_id"] == "E5"


def test_delayed_callback_from_s1_cannot_mutate_s2():
    state = walkthrough_state()
    xs.switch_scope(state, "S1")
    calls = []
    remove_first = xs.scoped(lambda: state, lambda: calls.append(state["sim_loop_ordered_tags"].pop(0)))
    xs.switch_scope(state, "S2")
    before = list(state["sim_loop_ordered_tags"])
    remove_first()
    assert calls == [] and state["sim_loop_ordered_tags"] == before
    xs.switch_scope(state, "S1")
    remove_first()
    assert calls == [xs.push_token("E3")]


def test_callback_from_another_project_or_run_is_discarded():
    state = walkthrough_state()
    edit = xs.scoped(lambda: state, lambda: state.__setitem__("touched", True))
    state["active_run_id"] = "r2"
    edit()
    assert "touched" not in state


def test_stale_occurrence_edit_is_ignored():
    state = walkthrough_state()
    order = xs.scope_order(state, xs.OUTSIDE)
    assert xs.edit_occurrence(state, WALK, xs.OUTSIDE, order, 0, 1)
    assert not xs.edit_occurrence(state, WALK, xs.OUTSIDE, order, 0, 1)


# --- compile and backend acceptance ---------------------------------------------------------------


def test_walkthrough_compiles_to_the_phase1_fixture_shape_and_validates():
    state = walkthrough_state()
    assert xs.design_issues(state, WALK) == []
    compiled = xs.compile_design(state, WALK, shuffle=False)
    outer = compiled["execution_plan"]
    assert [step["type"] for step in outer] == [
        "element_cycle", "element_cycle", "structure_section", "network_snapshot", "structure_section"]
    assert outer[2]["structure_ids"] == ["S1", "S2"]
    assert outer[4]["structure_ids"] == ["S3", "S4"]
    fixture = json.loads(FIXTURE.read_text())
    assert set(compiled["structures"]) == set(fixture["structures"])
    for sid, definition in fixture["structures"].items():
        assert sorted(compiled["structures"][sid]["element_ids"]) == sorted(definition["element_ids"])
        assert [s["type"] for s in compiled["structures"][sid]["execution_plan"]] == [
            s["type"] for s in definition["execution_plan"]]
    assert [s["generator_id"] for s in compiled["structures"]["S2"]["conditional_execution"]["flows"][0]["stages"]] == ["E5", "E6", "E1"]
    assert compiled["structure_execution"] == {"max_in_flight_llm_calls": 2}


def test_peer_flow_target_is_rejected_by_the_backend_check():
    state = walkthrough_state()
    xs.set_scope_rows(state, "S2", gen_flow("flow_0", "E5", "E3"))
    issues = xs.design_issues(state, WALK)
    assert issues and "E3" in issues[0]


def test_section_only_outer_order_can_lock_and_unlock_restores_draft():
    state = base_state([])
    xs.create_structure(state, -1)
    xs.append_token(state, WALK, "S1", "E1")
    xs.switch_scope(state, xs.OUTSIDE)
    assert xs.scope_order(state, xs.OUTSIDE) == ["S1"]
    xs.lock_design(state, WALK)
    assert state["sim_loop_locked"] and state[xs.LOCKED_STRUCTURES_KEY]["S1"]["element_ids"] == ["E1"]
    draft = json.dumps(state[xs.DESIGN_KEY], sort_keys=True)
    xs.unlock_design(state)
    assert not state["sim_loop_locked"]
    assert json.dumps(state[xs.DESIGN_KEY], sort_keys=True) == draft


def test_invalid_design_leaves_draft_editable():
    state = walkthrough_state()
    state[xs.DESIGN_KEY]["structures"]["S3"]["element_ids"] = []
    xs.set_scope_order(state, "S3", [])
    with pytest.raises(ValueError, match="S3"):
        xs.lock_design(state, WALK)
    assert not state.get("sim_loop_locked")


def test_unlock_rebuilds_draft_from_frozen_fields_only():
    state = walkthrough_state()
    xs.lock_design(state, WALK)
    frozen = {key: state[key] for key in ("locked_execution_plan", xs.LOCKED_STRUCTURES_KEY)}
    bare = base_state([])
    bare.update({"sim_loop_locked": True, "locked_conditional_execution": {"flows": []},
                 xs.LOCKED_STRUCTURE_EXECUTION_KEY: {"max_in_flight_llm_calls": 3}, **frozen})
    xs.unlock_design(bare)
    assert xs.scope_order(bare, xs.OUTSIDE) == ["E1", "E2", "S1 ∥ S2", "network_snapshot:outside_setup", "S3 ∥ S4"]
    assert xs.scope_order(bare, "S2") == ["E5", xs.push_token("E6")]
    assert xs.capacity(bare) == 3
    assert xs.design_issues(bare, WALK) == []


def test_step0_extension_is_a_noop_for_flat_designs():
    payload = {"run_config": {"execution_plan": []}}
    assert xs.extend_step_0_plan(dict(payload), {}) == payload


def test_checkpoint_cannot_apply_an_unvalidated_structured_component_echo():
    from simulation_engine.interface_designs.sim_loop_config import _sync_sim_loop_tags_for_checkpoint
    state = walkthrough_state()
    before = xs.scope_order(state, xs.OUTSIDE)
    state.update(sim_loop_tags_version=2, sim_loop_tags_input_2=["E3"], sim_loop_tags_programmatic_update=False)
    _sync_sim_loop_tags_for_checkpoint(state)
    assert xs.scope_order(state, xs.OUTSIDE) == before
    assert xs.owner_of(state, "E3") == "S1"


def test_lock_uses_the_native_loader_for_restored_outer_plugin_steps():
    state = walkthrough_state()
    data = xs.design(state)
    token = "plugin:custom"
    data.setdefault("scope_steps", {}).setdefault(xs.OUTSIDE, {})[token] = {"type": "plugin", "step_id": "custom"}
    xs.append_token(state, WALK, xs.OUTSIDE, token)
    with pytest.raises(ValueError, match="plugin_id"):
        xs.lock_design(state, WALK)
    assert not state.get("sim_loop_locked")
