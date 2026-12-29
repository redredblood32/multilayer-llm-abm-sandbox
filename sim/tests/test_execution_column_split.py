"""Three-column split tests for the Preview execution workspace.

The mounted harness (``fixtures/execution_column_split_harness.py``) runs the
real fragment with stub navigation/synchronize only. Column ownership is
asserted behaviorally (which native controls mount, which read-only snapshot
appears) and structurally (the single native owner keeps routing the
conditional builder through one optional presentation target).
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from streamlit.testing.v1.errors import AppTestError

from tests.fragment_app_test import FragmentAppTest

from simulation_engine.interface_designs.sim_loop_config import (
    normalize_conditional_execution_config,
)

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / "simulation_engine" / "interface_designs"
HARNESS = Path(__file__).resolve().parent / "fixtures" / "execution_column_split_harness.py"

FLOW_ROWS = [
    {"flow_id": "flow_0", "stage_index": 0, "agent_type": "citizen", "action": "dock_and_send"},
    {"flow_id": "flow_0", "stage_index": 1, "layer_id": 2, "action": "dock_and_send"},
]

# Workspace mounted with the Full view open and a valid flow selection, to
# verify a selected stage still renders in the chart-only dialog.
SPLIT_FULL_VIEW_APP = '''
import streamlit as st
from simulation_engine.interface_designs import execution_canvas_view as canvas
from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_workspace_view as workspace
from simulation_engine.interface_designs.sim_loop_config import (
    SimLoopAgentContent, SimLoopBlockContent, SimLoopContent,
)
for key in ("is_network_locked", "abm_design_locked", "llm_locked",
            "provider_locked", "exposure_locked", "lifecycle_locked"):
    st.session_state.setdefault(key, True)
st.session_state.setdefault("simulation_dashboard_layout", "Preview")
ss = st.session_state
ss["sim_loop_ordered_tags"] = ["agent-1", "cluster-1"]
ss["conditional_execution_rows"] = [
    {"flow_id": "flow_0", "stage_index": 0, "agent_type": "citizen", "action": "dock_and_send"},
    {"flow_id": "flow_0", "stage_index": 1, "layer_id": 2, "action": "dock_and_send"},
]
ss.setdefault("preview_execution_full_open", True)
content = SimLoopContent(
    blocks=(
        SimLoopBlockContent("agent-1", "agent", ("agent-1",)),
        SimLoopBlockContent("cluster-1", "cluster", ("agent-2", "agent-3")),
    ),
    agents=(
        SimLoopAgentContent("agent-1", (1,), "citizen"),
        SimLoopAgentContent("agent-2", (1,), "citizen"),
        SimLoopAgentContent("agent-3", (2,), "analyst"),
    ),
    lifecycle_colors=("red", "blue"),
    execution_options=("agent-1", "cluster-1"),
)
order, flows = canvas.draft_canvas_inputs()
model = canvas.cached_execution_model(content, order, flows)
ss[canvas.SELECTION_KEY] = (layout.FLOW, "flow_0", 0, model["revision"], model["token"])
workspace.render_execution_workspace(
    content, navigation=lambda: None, synchronize=lambda: None,
    configuration_fragment_key=None,
)
'''


def _fresh_app() -> FragmentAppTest:
    return FragmentAppTest.from_file(str(HARNESS), default_timeout=60).run(timeout=60)


def test_workspace_resolves_renderer_from_current_native_module(monkeypatch):
    from simulation_engine.interface_designs import sim_loop_config as native
    from simulation_engine.interface_designs import execution_workspace_view  # noqa: F401

    # A module reload replaces this function while an imported workspace can
    # survive. It must not keep calling a function from the previous version.
    original = native._render_sim_loop_unlocked_controls
    targets = []

    def refreshed_renderer(*args, **kwargs):
        targets.append(kwargs.get("conditional_target"))
        return original(*args, **kwargs)

    monkeypatch.setattr(native, "_render_sim_loop_unlocked_controls", refreshed_renderer)
    app = _fresh_app()
    assert not app.exception
    assert targets and all(target is not None for target in targets)


def _assert_unique_widget_keys(app) -> None:
    """Duplicate user keys would raise during the run; assert ids stay unique."""
    for group in (app.button, app.selectbox, app.multiselect, app.slider):
        ids = [element.id for element in group]
        assert len(ids) == len(set(ids))
    assert not app.exception


def _authorize_condition_to_stage_flow(app) -> None:
    """Two-stage flow through the right-column builder: condition + generator."""
    app.selectbox(key="sim_loop_agent_type").set_value("analyst").run(timeout=30)
    app.selectbox(key="sim_loop_agent_layer").set_value(2).run(timeout=30)
    app.multiselect(key="sim_loop_agent_ids").set_value(["agent-3"]).run(timeout=30)
    app.selectbox(key="sim_loop_lifecycle_operator").set_value("equals").run(timeout=30)
    app.selectbox(key="sim_loop_lifecycle_color").set_value("red").run(timeout=30)
    app.button(key="sim_loop_commit_agent_condition_btn").click().run(timeout=30)
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(timeout=30)


def _author_order_and_lock(app) -> None:
    """Author one saved flow plus a three-tag order, then lock natively."""
    _authorize_condition_to_stage_flow(app)
    app.button(key="sim_loop_add_flow_btn").click().run(timeout=30)
    app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)  # agent-1
    app.selectbox(key="sim_loop_tag_picker").set_value("cluster-1").run(timeout=30)
    app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)
    app.selectbox(key="sim_loop_tag_picker").set_value("generator-1").run(timeout=30)
    app.button(key="sim_loop_add_tag_btn").click().run(timeout=30)
    app.button(key="lock_sim_loop_btn").click().run(timeout=30)


def _absent(app, key: str) -> None:
    with pytest.raises(KeyError):
        app.button(key=key)


# --- column ownership ---------------------------------------------------------------


def test_split_is_wired_through_one_native_owner_and_drops_inline_inspector():
    sim_source = (DESIGNS / "sim_loop_config.py").read_text(encoding="utf-8")
    view_source = (DESIGNS / "execution_workspace_view.py").read_text(encoding="utf-8")
    # Native owner: optional presentation target, default path unchanged.
    assert "conditional_target=None," in sim_source
    assert "with conditional_target:" in sim_source
    # Default (standalone) path still calls the native builder directly.
    assert "content, callback_factory, allow_expanders=allow_expanders," in sim_source
    assert 'st.columns([4, 5, 4], gap="small")' in view_source
    assert "conditional_target=right," in view_source
    # The mounted Full-view test below verifies the chart-only dialog.
    assert "render_conditional_flows_readonly(locked=locked, plan=plan)" in view_source
    assert 'st.subheader("Regular Execution")' in view_source
    assert 'st.subheader("Conditional Flows")' in view_source


def test_unlocked_columns_mount_regular_controls_and_the_conditional_builder():
    app = _fresh_app()
    # Left: regular execution ordering and the final lock action.
    app.button(key="sim_loop_add_tag_btn")
    app.button(key="sim_loop_clear_tag_btn")
    app.button(key="lock_sim_loop_btn")
    # Right: every conditional authoring control, incl. saved-flow clearing.
    app.button(key="sim_loop_commit_agent_condition_btn")
    app.button(key="sim_loop_commit_generator_stage_btn")
    app.button(key="sim_loop_clear_draft_btn")
    app.button(key="sim_loop_add_flow_btn")
    app.button(key="sim_loop_clear_flows_btn")
    app.multiselect(key="sim_loop_flows_to_remove")
    headings = [subheader.value for subheader in app.subheader]
    assert headings.count("Regular Execution") == 1
    assert headings.count("Conditional Flows") == 1
    assert "Execution inspector" not in headings
    assert any(markdown.value == "**Draft Flow**" for markdown in app.markdown)
    # Verify mounted ancestry, not merely the presence of the controls.
    left = next(column for column in app.get("column")
                if any(h.value == "Regular Execution" for h in column.subheader))
    right = next(column for column in app.get("column")
                 if any(h.value == "Conditional Flows" for h in column.subheader))
    left_keys = {button.key for button in left.button}
    right_keys = {button.key for button in right.button}
    assert {"sim_loop_add_tag_btn", "sim_loop_clear_tag_btn", "lock_sim_loop_btn"} <= left_keys
    assert {"sim_loop_commit_agent_condition_btn", "sim_loop_commit_generator_stage_btn",
            "sim_loop_clear_draft_btn", "sim_loop_add_flow_btn", "sim_loop_clear_flows_btn"} <= right_keys
    assert left_keys.isdisjoint(right_keys)
    _assert_unique_widget_keys(app)


def test_gated_workspace_renders_neither_column_heading():
    app = _fresh_app()
    app.session_state["abm_design_locked"] = False
    app.run(timeout=30)
    assert not app.exception
    headings = [subheader.value for subheader in app.subheader]
    assert "Regular Execution" not in headings
    assert "Conditional Flows" not in headings
    assert any(caption.value == "Lock ABM Design to continue." for caption in app.caption)


# --- submission guards ---------------------------------------------------------------


def test_unrestricted_and_incomplete_submissions_stay_disabled():
    app = _fresh_app()
    assert app.button(key="sim_loop_commit_agent_condition_btn").disabled
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(timeout=30)
    assert app.session_state["sim_loop_draft_stages"]
    # A single generator stage is an incomplete flow.
    assert app.button(key="sim_loop_add_flow_btn").disabled
    assert app.session_state["conditional_execution_rows"] == []
    # Preview suppression of the incomplete-flow warning is preserved.
    assert not [warning for warning in app.warning if "Flow is incomplete" in warning.value]
    _assert_unique_widget_keys(app)


def test_draft_stage_reordering_and_removal_stay_in_the_conditional_column():
    app = _fresh_app()
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(timeout=30)
    app.selectbox(key="sim_loop_generator_picker").set_value("generator-2").run(timeout=30)
    app.button(key="sim_loop_commit_generator_stage_btn").click().run(timeout=30)
    assert [stage["generator_id"] for stage in app.session_state["sim_loop_draft_stages"]] == [
        "generator-1",
        "generator-2",
    ]
    app.button(key="sim_loop_move_stage_down_0").click().run(timeout=30)
    assert [stage["generator_id"] for stage in app.session_state["sim_loop_draft_stages"]] == [
        "generator-2",
        "generator-1",
    ]
    app.button(key="sim_loop_remove_stage_0").click().run(timeout=30)
    assert [stage["generator_id"] for stage in app.session_state["sim_loop_draft_stages"]] == [
        "generator-1",
    ]
    app.button(key="sim_loop_clear_draft_btn").click().run(timeout=30)
    assert app.session_state["sim_loop_draft_stages"] == []


# --- authoring and lock snapshot ------------------------------------------------------


def test_condition_generator_and_flow_authoring_land_in_canonical_drafts():
    app = _fresh_app()
    _authorize_condition_to_stage_flow(app)
    assert app.session_state["sim_loop_draft_stages"][0]["agent_ids"] == ["agent-3"]
    app.button(key="sim_loop_add_flow_btn").click().run(timeout=30)
    rows = app.session_state["conditional_execution_rows"]
    assert [row["flow_id"] for row in rows] == ["flow_0", "flow_0"]
    assert app.session_state["sim_loop_draft_stages"] == []
    _assert_unique_widget_keys(app)


def test_lock_freezes_the_snapshot_and_turns_the_right_column_read_only():
    app = _fresh_app()
    _author_order_and_lock(app)
    assert not app.exception
    assert app.session_state["sim_loop_locked"] is True
    flows = normalize_conditional_execution_config(
        app.session_state["locked_conditional_execution"]
    )["flows"]
    assert [flow["flow_id"] for flow in flows] == ["flow_0"]
    plan = app.session_state["locked_execution_plan"]
    assert [step["step_id"] for step in plan] == [
        "agent_cycle_0_agent-1",
        "cluster_cycle_1_cluster-1",
        "generator_cycle_2_generator-1",
    ]
    # Right column lists the frozen flows; authoring controls are gone.
    assert any(
        markdown.value == ":gray-badge[:material/lock: Read only]"
        for markdown in app.markdown
    )
    assert any(markdown.value == "**Flow 01**" for markdown in app.markdown)
    assert any("Stage 1 · Layer 2" in markdown.value for markdown in app.markdown)
    assert any("Stage 2 · Generator: generator-1" in markdown.value for markdown in app.markdown)
    for key in ("sim_loop_commit_agent_condition_btn", "sim_loop_add_flow_btn", "lock_sim_loop_btn"):
        _absent(app, key)
    assert not app.button(key="unlock_sim_loop_btn").disabled
    _assert_unique_widget_keys(app)


def test_unlock_reverses_the_lock_and_restores_native_authoring():
    app = _fresh_app()
    _author_order_and_lock(app)
    flows = deepcopy(app.session_state["conditional_execution_rows"])
    assert len(flows) == 2
    app.button(key="unlock_sim_loop_btn").click().run(timeout=30)
    assert not app.exception
    assert app.session_state["sim_loop_locked"] is False
    assert app.session_state["conditional_execution_rows"] == flows
    assert app.session_state["locked_execution_plan"] is None
    app.button(key="sim_loop_commit_agent_condition_btn")
    app.button(key="lock_sim_loop_btn")
    _absent(app, "unlock_sim_loop_btn")


# --- run-state guards -----------------------------------------------------------------


def test_active_run_leaves_the_right_column_read_only_without_mutating_drafts():
    app = _fresh_app()
    app.session_state["sim_loop_ordered_tags"] = ["agent-1", "cluster-1"]
    app.session_state["conditional_execution_rows"] = deepcopy(FLOW_ROWS)
    app.session_state["sim_loop_draft_stages"] = [
        {"generator_id": "generator-2", "action": "dock_and_send"}
    ]
    app.run(timeout=30)
    before = deepcopy(
        {
            "rows": app.session_state["conditional_execution_rows"],
            "draft": app.session_state["sim_loop_draft_stages"],
        }
    )
    app.session_state["simulation_headless_project_active"] = True
    app.run(timeout=30)
    assert not app.exception
    assert any(
        markdown.value == ":gray-badge[:material/lock: Read only during a run]"
        for markdown in app.markdown
    )
    # The current draft flows stay visible, read-only.
    assert any(markdown.value == "**Flow 01**" for markdown in app.markdown)
    for key in ("sim_loop_commit_agent_condition_btn", "sim_loop_add_flow_btn", "lock_sim_loop_btn"):
        _absent(app, key)
    after = deepcopy(
        {
            "rows": app.session_state["conditional_execution_rows"],
            "draft": app.session_state["sim_loop_draft_stages"],
        }
    )
    assert after == before
    _assert_unique_widget_keys(app)


def test_locked_unlock_button_mirrors_the_native_disabled_guard():
    app = _fresh_app()
    _author_order_and_lock(app)
    app.session_state["simulation_headless_project_active"] = True
    app.run(timeout=30)
    unlock = app.button(key="unlock_sim_loop_btn")
    assert unlock.disabled
    with pytest.raises(AppTestError):
        unlock.click()
    assert app.session_state["sim_loop_locked"] is True
    assert any(
        markdown.value == ":gray-badge[:material/lock: Read only]"
        for markdown in app.markdown
    )


# --- Full view selection details ---------------------------------------------------


def test_full_view_renders_chart_without_inspector(tmp_path):
    source = tmp_path / "split_full_view.py"
    source.write_text(SPLIT_FULL_VIEW_APP)
    app = FragmentAppTest.from_file(str(source), default_timeout=60).run(timeout=60)
    assert not app.exception
    headings = [subheader.value for subheader in app.subheader]
    assert headings.count("Conditional Flows") == 1
    assert "Execution inspector" not in headings
    assert len(app.get("plotly_chart")) == 2  # inline and Full view
    assert app.button(key="preview_execution_full_close")
    assert not app.expander
    _assert_unique_widget_keys(app)
