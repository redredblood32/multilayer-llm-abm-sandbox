"""Lock, artifact save/reopen, unlock and Step 0 for structured designs."""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_execution_structures import WALK, base_state, walkthrough_state  # noqa: E402

from simulation_engine.interface_designs import execution_structures as xs

ROOT = Path(__file__).resolve().parents[1]
INTERFACE = ROOT / "simulation_engine" / "interface_designs" / "interface_v0.0004_1.py"
NATIVE_KEYS = ("sim_loop_locked", "sim_loop_ordered_tags", "locked_execution_plan",
               "conditional_execution_rows", "locked_conditional_execution", "locked_decision_point_hooks")


def _section(state):
    """The artifact's simulation_loop section, as the interface serializer builds it."""
    from simulation_engine.interface_designs.sim_loop_config import (
        _normalize_conditional_execution_rows, normalize_conditional_execution_config,
    )
    section = {
        "sim_loop_locked": bool(state.get("sim_loop_locked", False)),
        "sim_loop_ordered_tags": list(state.get("sim_loop_ordered_tags", []) or []),
        "locked_execution_plan": state.get("locked_execution_plan"),
        "conditional_execution_rows": _normalize_conditional_execution_rows(state.get("conditional_execution_rows", [])),
        "locked_conditional_execution": normalize_conditional_execution_config(
            state.get("locked_conditional_execution", {"flows": []})),
        "locked_decision_point_hooks": dict(state.get("locked_decision_point_hooks", {}) or {}),
    }
    return json.loads(json.dumps(xs.serialize_simulation_loop(state, section)))


def _reopen(section):
    """The interface restore mapping for the simulation_loop section."""
    restored = base_state(section["sim_loop_ordered_tags"])
    restored.update({
        "sim_loop_locked": section["sim_loop_locked"],
        "locked_execution_plan": copy.deepcopy(section["locked_execution_plan"]),
        "conditional_execution_rows": section["conditional_execution_rows"],
        "locked_conditional_execution": section["locked_conditional_execution"],
        "locked_decision_point_hooks": section["locked_decision_point_hooks"],
    })
    xs.restore_simulation_loop(section, restored)
    return restored


def test_interface_calls_the_structure_hooks_at_all_three_points():
    source = INTERFACE.read_text(encoding="utf-8")
    assert "simulation_loop=execution_structures.serialize_simulation_loop(st.session_state, {" in source
    assert "execution_structures.restore_simulation_loop(artifact.simulation_loop, restored_state)" in source
    assert "return execution_structures.extend_step_0_plan({" in source


def test_legacy_flat_artifact_is_unchanged_and_clears_structure_state():
    state = base_state(["E1", "E2"])
    section = _section(state)
    assert set(section) == set(NATIVE_KEYS)
    reopened = _reopen(section)
    assert reopened[xs.DESIGN_KEY] is None and reopened[xs.LOCKED_STRUCTURES_KEY] is None
    assert not xs.has_design(reopened)
    payload = {"run_config": {"execution_plan": [1]}}
    assert xs.extend_step_0_plan(copy.deepcopy(payload), reopened) == payload


def test_structured_draft_survives_save_reopen_and_unlock():
    state = walkthrough_state()
    xs.switch_scope(state, "S2")
    state["sim_loop_draft_stages"] = [{"generator_id": "E5", "action": "dock_and_send"}]
    reopened = _reopen(_section(state))
    assert xs.active_scope(reopened) == "S2"
    for scope in xs.scope_ids(state):
        assert xs.scope_order(reopened, scope) == xs.scope_order(state, scope)
        assert xs.scope_flows(reopened, scope) == xs.scope_flows(state, scope)
    assert xs.design_issues(reopened, WALK) == []
    xs.switch_scope(reopened, xs.OUTSIDE)
    xs.switch_scope(reopened, "S2")


def test_locked_reopen_reproduces_the_exact_frozen_fields_and_unlocks():
    state = walkthrough_state()
    random.seed(3)
    xs.lock_design(state, WALK)
    frozen = xs.locked_step_0_fields(state)
    reopened = _reopen(_section(state))
    assert xs.locked_step_0_fields(reopened) == frozen
    assert frozen["structures"]["S2"]["element_ids"] == ["E5", "E6"]
    assert frozen["run_config"]["structure_execution"] == {"max_in_flight_llm_calls": 2}
    xs.unlock_design(reopened)
    assert not reopened["sim_loop_locked"] and xs.LOCKED_STRUCTURES_KEY not in reopened
    assert xs.scope_order(reopened, xs.OUTSIDE) == xs.scope_order(state, xs.OUTSIDE)


def test_cluster_order_is_frozen_once_per_occurrence():
    from tests.test_execution_structures import MIXED
    state = base_state(["C1", "C1", "E1"])
    xs.create_structure(state, 2)
    xs.append_token(state, MIXED, "S1", "E2")
    xs.switch_scope(state, xs.OUTSIDE)
    seen = set()
    for seed in range(20):
        random.seed(seed)
        xs.lock_design(state, MIXED)
        plan = state["locked_execution_plan"]
        seen.add((tuple(plan[0]["element_ids"]), tuple(plan[1]["element_ids"])))
        frozen = json.dumps(xs.locked_step_0_fields(state), sort_keys=True)
        assert json.dumps(xs.locked_step_0_fields(state), sort_keys=True) == frozen
        xs.unlock_design(state)
    assert len({pair[0] for pair in seen}) == 2  # each occurrence is shuffled on its own


def test_export_is_accepted_by_the_phase1_loader(tmp_path):
    from structures_phase1_fixture import ScriptedProvider, make_engine, walkthrough_plan
    state = walkthrough_state()
    xs.lock_design(state, WALK)
    plan = walkthrough_plan(max_in_flight=2)
    fields = xs.locked_step_0_fields(state)
    plan["structures"] = fields["structures"]
    plan["run_config"].update(fields["run_config"])
    engine = make_engine(plan, tmp_path, ScriptedProvider())
    assert engine is not None


def test_invalid_ownership_keeps_the_draft_editable():
    state = walkthrough_state()
    xs.set_scope_rows(state, "S1", [
        {"flow_id": "flow_0", "stage_index": 0, "generator_id": "E3", "action": "dock_and_send"},
        {"flow_id": "flow_0", "stage_index": 1, "generator_id": "E5", "action": "dock_and_send"},
    ])
    before = json.dumps(state[xs.DESIGN_KEY], sort_keys=True, default=str)
    with pytest.raises(ValueError):
        xs.lock_design(state, WALK)
    assert not state.get("sim_loop_locked")
    assert json.dumps(state[xs.DESIGN_KEY], sort_keys=True, default=str) == before


def test_prerequisite_and_active_run_guards_still_apply():
    state = walkthrough_state()
    state["abm_design_locked"] = False
    with pytest.raises(ValueError, match="Lock Network Design"):
        xs.lock_design(state, WALK)
    state["abm_design_locked"] = True
    state["simulation_headless_project_active"] = True
    with pytest.raises(ValueError, match="simulation is active"):
        xs.lock_design(state, WALK)
