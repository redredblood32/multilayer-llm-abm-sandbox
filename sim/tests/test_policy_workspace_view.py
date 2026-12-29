"""Step 10 policy workspace: a presentation adapter, never a second policy engine.

Source checks pin the boundary to the native Exposure/Lifecycle owners, helper
tests pin the forced-inspection and guard behavior, and mounted AppTest runs
exercise the real native sections through the workspace fragment. The
``navigation``/``synchronize`` injection points are stubs; no provider
credentials, network access, or simulation dispatch is involved.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from tests.fragment_app_test import FragmentAppTest as AppTest

from simulation_engine.interface_designs import policy_workspace_view as view

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = (
    ROOT / "sim" / "simulation_engine" / "interface_designs"
    / "policy_workspace_view.py"
)
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")

CANONICAL_POLICY_KEYS = frozenset((
    "lifecycle_locked", "lifecycle_locked_payload", "lifecycle_rule_rows",
    "lifecycle_rule_source_signature", "lifecycle_lock_error",
    "exposure_locked", "exposure_policy_selections", "exposure_locked_payload",
    "exposure_compilation", "exposure_source_signature", "exposure_lock_error",
    "exposure_selected_owner_type", "locked_abm_payload", "sim_loop_locked",
    "locked_grid_size", "locked_subgrid_size",
))


def _function_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _render_source() -> str:
    tree = ast.parse(SOURCE)
    return ast.get_source_segment(SOURCE, _function_node(tree, "render_policy_workspace")) or ""


# ---------------------------------------------------------------------------
# Source boundary: the workspace never becomes a second policy engine.


def test_fragment_structure_and_native_owner_mounting() -> None:
    tree = ast.parse(SOURCE)
    renderer = _function_node(tree, "render_policy_workspace")
    assert any(
        isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "fragment"
        for decorator in renderer.decorator_list
    )
    render_source = _render_source()
    assert "st.columns([4, 5, 4]" in render_source
    collapsed = " ".join(render_source.split())
    assert "render_exposure_design_section.__wrapped__(" in collapsed
    assert "render_lifecycle_configuration_section.__wrapped__(" in collapsed
    assert render_source.count("flush_configuration_refresh()") == 2


def test_workspace_never_owns_or_fabricates_native_policy_state() -> None:
    tree = ast.parse(SOURCE)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AugAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            names = []
            if isinstance(target, ast.Attribute):
                names.append(target.attr)
            elif isinstance(target, ast.Subscript):
                slice_value = target.slice
                if isinstance(slice_value, ast.Constant):
                    names.append(str(slice_value.value))
            elif isinstance(target, ast.Name):
                names.append(target.id)
            for name in names:
                assert name not in CANONICAL_POLICY_KEYS, name
    assert "@st.cache_data" not in SOURCE
    assert "@st.cache_resource" not in SOURCE
    assert "st.form(" not in SOURCE
    assert "mocks" not in SOURCE
    # The interactive ABM renderer is documented as a future hook but never
    # called: the policy canvas is inspection-only.
    assert "abm._render_canvas" not in SOURCE
    assert "setattr(" not in SOURCE


# ---------------------------------------------------------------------------
# Pure helpers.


def state():
    return dict(
        active_simulation_project_id="p", active_run_id="r",
        is_network_locked=True, llm_locked=True, grid_lock=True,
        locked_grid_size=8, locked_subgrid_size=4,
        abm_design_locked=True, sim_loop_locked=False,
        simulation_headless_project_active=False,
        lifecycle_locked=False, exposure_locked=False,
        lifecycle_rule_rows=[{"color": "red"}],
    )


def test_reconcile_context_clears_disposable_ui_and_stale_policy_action_only():
    s = state()
    view.reconcile_context(s)
    s.update(
        preview_policy_frame=2, preview_policy_figure_cache=("k", "fig"),
        _simulation_configuration_action=(view.FRAGMENT_KEY, "lock_lifecycle_configuration_btn"),
    )
    s["active_simulation_project_id"] = "restored"
    s["lifecycle_rule_rows"] = [{"color": "white", "budget": 3}]
    view.reconcile_context(s)
    assert [key for key in s if str(key).startswith(view.PREFIX)] == [view.PREFIX+'generation']
    assert "_simulation_configuration_action" not in s
    assert s["lifecycle_rule_rows"] == [{"color": "white", "budget": 3}]

    # A same-boundary queued action is preserved for the native consumption.
    s["_simulation_configuration_action"] = (view.FRAGMENT_KEY, "lock_lifecycle_configuration_btn")
    view.reconcile_context(s)
    assert s["_simulation_configuration_action"][0] == view.FRAGMENT_KEY

    # Another owner's queued intent is never dropped by this workspace.
    s["active_run_id"] = "next"
    s["_simulation_configuration_action"] = ("simulation_configuration", "other_btn")
    view.reconcile_context(s)
    assert s["_simulation_configuration_action"] == ("simulation_configuration", "other_btn")


def test_authoring_blocked_rechecks_gates_at_consumption_time():
    s = state()
    assert view.authoring_blocked(s) is False
    assert view.authoring_blocked(
        dict(s, simulation_headless_project_active=True)) is True
    assert view.authoring_blocked(dict(s, is_network_locked=False)) is True
    # Models are independent of ABM policy authoring.
    assert view.authoring_blocked(dict(s, llm_locked=False, provider_locked=False)) is False
    # An incomplete ABM design still blocks the authoring body.
    stripped = dict(s, llm_locked=False, abm_design_locked=False,
                    lifecycle_locked=False)
    assert view.authoring_blocked(stripped) is True
    # An unwound ABM blocks authoring even if a downstream lock survives.
    assert view.authoring_blocked(dict(stripped, lifecycle_locked=True)) is True


def test_inspection_colors_force_locked_context_without_fake_defaults():
    maps = {1: {0: "red", 1: "white"}, 2: {0: "blue"}}
    locked = dict(state(), preview_policy_frame=2)
    assert view.inspection_colors(locked, maps) == {0: "blue"}
    first = dict(state(), preview_policy_frame=99)
    assert view.inspection_colors(first, maps) == {0: "red", 1: "white"}
    unlocked = dict(state(), abm_design_locked=False)
    assert view.inspection_colors(unlocked, maps) == {}
    assert view.inspection_colors(locked, {}) == {}
    assert view.inspection_colors(dict(state()), None) == {}


def test_lifecycle_value_rows_reflect_actual_state_only():
    rows = view.lifecycle_value_rows(dict(
        lifecycle_rule_rows=[
            {"enabled": True, "agent_type": "resident", "color": "red",
             "action": "activate", "budget": 3, "reason": ""},
            {"enabled": True, "agent_type": None, "color": "white",
             "action": "terminate", "budget": 0, "reason": "keep"},
        ]))
    assert rows == [
        {"agent type": "resident", "color": "red", "budget": 3, "action": "activate"},
        {"agent type": "Unassigned", "color": "white", "budget": 0, "action": "terminate"},
    ]
    assert view.lifecycle_value_rows({}) == []


def test_locked_values_ignore_incompatible_live_drafts():
    s=dict(lifecycle_locked=True, lifecycle_rule_rows=[{'color':'red','budget':99}],
           lifecycle_locked_payload={'rules':[{'agent_type':'resident','trigger_color':'red',
                                               'budget':2,'action':'activate'}]},
           exposure_locked=True, exposure_policy_selections={'resident':{'agent_type:viewer':['wrong']}},
           exposure_locked_payload={'policies':[{'owner_agent_type':'resident',
               'viewer':{'kind':'agent_type','ref':'viewer'},'fields':['age']}]})
    assert view.lifecycle_value_rows(s)[0]['budget']==2
    assert view.exposure_selection_lines(s)==['resident · agent_type:viewer · age']


def test_exposure_selection_lines_show_fields_and_narrative_only():
    lines = view.exposure_selection_lines(dict(exposure_policy_selections={
        "resident": {
            "agent_type:responder": ["age", "district"],
            "generator:1": [],
        }}))
    assert lines == [
        "resident · agent_type:responder · age, district",
        "resident · generator:1 · narrative only",
    ]
    assert view.exposure_selection_lines({}) == []
    long_fields = view.exposure_selection_lines(dict(exposure_policy_selections={
        "resident": {"agent_type:responder": [f"f{i}" for i in range(6)]}}))
    assert long_fields == ["resident · agent_type:responder · f0, f1, f2, f3 · +2 more"]


# ---------------------------------------------------------------------------
# Mounted journeys: real native owners through the workspace fragment.

HARNESS_SOURCE = """
import streamlit as st
from simulation_engine.interface_designs.exposure_ui import ensure_exposure_design_state
from simulation_engine.interface_designs.policy_workspace_view import render_policy_workspace

st.session_state.setdefault("is_network_locked", True)
st.session_state.setdefault("llm_locked", True)
st.session_state.setdefault("provider_locked", True)
st.session_state.setdefault("grid_lock", True)
st.session_state.setdefault("locked_grid_size", 8)
st.session_state.setdefault("locked_subgrid_size", 4)
st.session_state.setdefault("abm_design_locked", True)
st.session_state.setdefault("locked_abm_payload", {"dp_colors": {1: {0: "red", 1: "white"}}})
st.session_state.setdefault("agent_descriptors", {
    "resident-1": {"id": "resident-1", "agent_type": "resident",
                   "profile": {"age": 72, "district": "north"}},
    "responder-1": {"id": "responder-1", "agent_type": "responder",
                    "profile": {"age": 35, "rank": "captain"}},
})
st.session_state.setdefault("generator_descriptors", {"generator-1": {"id": "generator-1"}})
st.session_state.setdefault("signaling_payload_batch", [
    {"layer_id": 1, "element_id": "responder-1", "element": "responder-1",
     "element_type": "Agent", "task_type": "ADD",
     "element_connections": [{"element_id": "resident-1",
                              "element": "resident-1", "element_type": "Agent"}]},
    {"layer_id": 1, "element_id": "generator-1", "element": "generator-1",
     "element_type": "Generator", "task_type": "ADD",
     "element_connections": [{"element_id": "resident-1",
                              "element": "resident-1", "element_type": "Agent"}]},
])
st.session_state.setdefault("sim_loop_locked", False)
st.session_state.setdefault("lifecycle_locked", False)
st.session_state.setdefault("lifecycle_locked_payload", None)
st.session_state.setdefault("lifecycle_rule_rows", [])
st.session_state.setdefault("lifecycle_rule_source_signature", None)
st.session_state.setdefault("lifecycle_lock_error", None)
ensure_exposure_design_state()
# Mocked injection points; the native policy owners run for real.
render_policy_workspace(navigation=lambda: None, synchronize=lambda: None)
"""


@pytest.fixture()
def harness(tmp_path):
    path = tmp_path / "policy_workspace_harness.py"
    path.write_text(HARNESS_SOURCE, encoding="utf-8")
    return path


def _fresh_app(harness):
    return AppTest.from_file(str(harness), default_timeout=30).run(timeout=30)


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def test_mounted_workspace_locks_through_native_owners_and_keeps_reverse_unlock(
    harness,
):
    app = _fresh_app(harness)
    # Native owners initialize their own drafts; the inspector never does.
    assert app.session_state["lifecycle_rule_rows"]
    assert _button(app, "Lock Exposure Design")
    assert _button(app, "Lock Lifecycle Configuration")

    app = _button(app, "Lock Lifecycle Configuration").click().run(timeout=30)
    assert app.session_state["lifecycle_locked"] is True
    assert app.session_state["lifecycle_locked_payload"]["rules"]
    assert app.session_state["exposure_locked"] is False

    app = _button(app, "Lock Exposure Design").click().run(timeout=30)
    assert app.session_state["exposure_locked"] is True
    assert app.session_state["exposure_locked_payload"]["policies"]

    # Native reverse unlock: both siblings unwind independently, loop first.
    app = _button(app, "Unlock Lifecycle Configuration").click().run(timeout=30)
    assert app.session_state["lifecycle_locked"] is False
    assert app.session_state["exposure_locked"] is True

    app = _button(app, "Lock Lifecycle Configuration").click().run(timeout=30)
    app.session_state["sim_loop_locked"] = True
    app = app.run(timeout=30)
    assert not _button(app, "Unlock Lifecycle Configuration").disabled
    assert not _button(app, "Unlock Exposure Design").disabled


def test_mounted_workspace_is_read_only_while_a_run_is_active(harness):
    app = _fresh_app(harness)
    app.session_state["simulation_headless_project_active"] = True
    app = app.run(timeout=30)
    labels = [button.label for button in app.button]
    assert "Lock Exposure Design" not in labels
    assert "Lock Lifecycle Configuration" not in labels
    assert any(
        markdown.value == ":gray-badge[:material/lock: Read only during a run]"
        for markdown in app.markdown
    )
    # Inspection stays available; nothing canonical changed.
    assert app.session_state["exposure_locked"] is False


def test_mounted_workspace_shows_native_prerequisites_without_fake_locks(harness):
    app = _fresh_app(harness)
    app.session_state["abm_design_locked"] = False
    app = app.run(timeout=30)
    labels = [button.label for button in app.button]
    assert "Lock Exposure Design" not in labels
    assert "Lock Lifecycle Configuration" not in labels
    assert any("ABM Design" in caption.value for caption in app.caption)
    assert app.session_state["lifecycle_locked"] is False
    assert app.session_state["exposure_locked"] is False


def test_queued_policy_action_cannot_survive_a_boundary_change(harness):
    app = _fresh_app(harness)
    app.session_state["_simulation_configuration_action"] = (
        view.FRAGMENT_KEY, "lock_lifecycle_configuration_btn")
    app.session_state[view.PREFIX + "generation"] = (
        "stale-project", None, True, True, True, True, False, False)
    app = app.run(timeout=30)
    assert "_simulation_configuration_action" not in app.session_state
    assert app.session_state["lifecycle_locked"] is False
    assert app.session_state["lifecycle_locked_payload"] is None
