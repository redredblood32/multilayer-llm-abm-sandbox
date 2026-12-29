"""Mounted regressions for the policy-stage refinement.

The Preview policy workspace keeps navigation plus the native Lifecycle
Configuration author in the left column, the inspection-only ABM canvas in
the middle, and the native Exposure Design author — with its own Lock and
Unlock — in the right column. The retired grid inspector, policy-values
panel, duplicate lifecycle table, raw audience-key lines and PNG fallback
preview must stay absent, and only the three specified captions may be
hidden. The native renderers keep their default output for Original. All
journeys run the real native owners with stubbed injection points; no
provider credentials, network access or simulation dispatch is involved.

Mounting uses the ``FragmentAppTest.from_file`` temporary-harness pattern:
the workspace passes its fragment key to the native owners, so lock
callbacks call ``st.rerun(fragment_key)`` and need the persistent named
fragment storage that only that adapter retains (the inherited
``AppTest.from_string`` factory returns a plain ``AppTest``).
"""
from __future__ import annotations

from tests.fragment_app_test import FragmentAppTest as AppTest

from simulation_engine.interface_designs import policy_workspace_view as view

LIFECYCLE_INTRO = "Set the execution budget"
LIFECYCLE_FOOTER = "Unassigned applies to agents without an Agent Type"
EXPOSURE_COUNTER = "audiences expose profile fields"
EXPOSURE_INTRO = "Choose which shared profile fields"

UPSTREAM_STATE = """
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
for key, default in (
    ("lifecycle_locked", False), ("lifecycle_locked_payload", None),
    ("lifecycle_rule_rows", []), ("lifecycle_rule_source_signature", None),
    ("lifecycle_lock_error", None),
):
    st.session_state.setdefault(key, default)
ensure_exposure_design_state()
"""

PREVIEW_APP = f"""
import streamlit as st
from simulation_engine.interface_designs.exposure_ui import ensure_exposure_design_state
from simulation_engine.interface_designs.policy_workspace_view import render_policy_workspace

{UPSTREAM_STATE}
render_policy_workspace(navigation=lambda: None, synchronize=lambda: None)
"""

NATIVE_DEFAULT_APP = f"""
import streamlit as st
from simulation_engine.interface_designs.exposure_ui import (
    ensure_exposure_design_state,
    render_exposure_design_section,
)
from simulation_engine.interface_designs.lifecycle_config_section import (
    render_lifecycle_configuration_section,
)

{UPSTREAM_STATE}
render_lifecycle_configuration_section()
render_exposure_design_section()
"""

NATIVE_REFINED_APP = f"""
import streamlit as st
from simulation_engine.interface_designs.exposure_ui import (
    ensure_exposure_design_state,
    render_exposure_design_section,
)
from simulation_engine.interface_designs.lifecycle_config_section import (
    render_lifecycle_configuration_section,
)

{UPSTREAM_STATE}
render_lifecycle_configuration_section(show_guidance=False)
render_exposure_design_section(show_audience_summary=False)
"""


def _app(source: str, tmp_path) -> AppTest:
    """Mount through the fragment-aware adapter via a temporary harness file."""
    app_file = tmp_path / 'policy_preview_fixture.py'
    app_file.write_text(source, encoding='utf-8')
    return AppTest.from_file(app_file, default_timeout=30).run(timeout=30)


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _workspace_columns(app: AppTest):
    """The three columns of the policy workspace, left to right."""
    try:
        columns = list(app.main.get_by_key("preview_policy_columns").columns)
    except KeyError:  # block user keys are unparsed in this tree: use the only columns
        columns = list(app.main.columns)
    assert len(columns) == 3, f"expected the 4:5:4 policy layout, got {len(columns)}"
    return columns


def _captions(app: AppTest) -> list[str]:
    return [caption.value for caption in app.caption]


def _header_help(app: AppTest) -> list[str]:
    # Section intros live in the header's help tooltip, not in captions.
    return [header.proto.help for header in app.header]


def test_lifecycle_mounts_left_and_exposure_right_with_own_locks(tmp_path):
    app = _app(PREVIEW_APP, tmp_path)
    left, middle, right = _workspace_columns(app)

    assert [header.value for header in left.header] == ["Lifecycle Configuration"]
    assert any(button.label == "Lock Lifecycle Configuration" for button in left.button)
    assert not any("Exposure" in button.label for button in left.button)
    assert len(left.multiselect) == 0

    assert [header.value for header in right.header] == ["Exposure Design"]
    assert any(button.label == "Lock Exposure Design" for button in right.button)
    assert not any("Lifecycle" in button.label for button in right.button)
    assert len(right.multiselect) > 0

    # The middle column stays the inspection-only canvas: no authoring widgets.
    assert [subheader.value for subheader in middle.subheader] == ["ABM inspection"]
    assert len(middle.button) == 0
    assert len(middle.multiselect) == 0
    # No nested column layout inside the inspection canvas: in this Streamlit
    # version ``Block.columns`` lists the canvas column itself, so anything
    # besides it would be an authoring sub-grid mounted by mistake.
    assert [column for column in middle.columns if column is not middle] == []


def test_preview_hides_only_the_three_specified_captions(tmp_path):
    app = _app(PREVIEW_APP, tmp_path)
    captions = _captions(app)
    helps = _header_help(app)
    assert not any(LIFECYCLE_INTRO in value for value in (*captions, *helps))
    assert not any(LIFECYCLE_FOOTER in value for value in (*captions, *helps))
    assert not any(EXPOSURE_COUNTER in value for value in captions)
    # Kept copy: exposure intro (header help), per-field help and empty states.
    assert any(EXPOSURE_INTRO in value for value in helps)
    assert any("Agent narrative remains visible" in value for value in helps)
    assert any(
        "directed connection(s)" in multiselect.proto.help
        for multiselect in app.multiselect
    )


def test_retired_surfaces_stay_absent_from_the_preview_stage(tmp_path):
    app = _app(PREVIEW_APP, tmp_path)
    subheaders = [subheader.value for subheader in app.subheader]
    assert "Grid inspector" not in subheaders
    assert "Policy values" not in subheaders
    # The production PNG fallback expander is gone entirely.
    assert len(app.expander) == 0
    # Exactly one table remains: the native lifecycle budget editor. The
    # removed policy-values dataframe had no explicit column order.
    frames = list(app.dataframe)
    assert len(frames) == 1
    assert list(frames[0].proto.column_order) == ["agent_type_label", "color", "budget"]
    # No raw draft/audience-key lines and no duplicated value table captions.
    captions = _captions(app)
    assert not any("narrative only" in value for value in captions)
    assert not any("agent_type:" in value for value in captions)


def test_native_renderers_default_captions_survive_and_flags_hide_exactly_three(tmp_path):
    default = _app(NATIVE_DEFAULT_APP, tmp_path)
    captions = _captions(default)
    assert any(LIFECYCLE_INTRO in value for value in _header_help(default))
    assert any(LIFECYCLE_FOOTER in value for value in _header_help(default))
    assert any(EXPOSURE_COUNTER in value for value in captions)

    refined = _app(NATIVE_REFINED_APP, tmp_path)
    captions = _captions(refined)
    assert not any(LIFECYCLE_INTRO in value for value in _header_help(refined))
    assert not any(LIFECYCLE_FOOTER in value for value in _header_help(refined))
    assert not any(EXPOSURE_COUNTER in value for value in captions)
    # Everything else is guidance-flag-immune: intro, field help, editor.
    assert any(EXPOSURE_INTRO in value for value in _header_help(refined))
    assert any(
        "directed connection(s)" in multiselect.proto.help
        for multiselect in refined.multiselect
    )
    assert len(refined.dataframe) == 1


def test_exposure_column_lock_unlock_independent_of_loop_in_preview(tmp_path):
    app = _app(PREVIEW_APP, tmp_path)
    app = _button(app, "Lock Lifecycle Configuration").click().run(timeout=30)
    assert not app.exception
    app = _button(app, "Lock Exposure Design").click().run(timeout=30)
    assert not app.exception
    assert app.session_state["lifecycle_locked"] is True
    assert app.session_state["exposure_locked"] is True
    # The native locked summary replaces the editors; each column keeps its
    # own Unlock control.
    _, _, right = _workspace_columns(app)
    assert any(button.label == "Unlock Exposure Design" for button in right.button)
    assert any("field selections" in value for value in _captions(app))

    # Policy locks remain independent of the execution order.
    app.session_state["sim_loop_locked"] = True
    app = app.run(timeout=30)
    assert not _button(app, "Unlock Exposure Design").disabled
    assert not _button(app, "Unlock Lifecycle Configuration").disabled
    app = _button(app, "Unlock Exposure Design").click().run(timeout=30)
    assert not app.exception
    assert app.session_state["exposure_locked"] is False
    assert app.session_state["lifecycle_locked"] is True
    assert app.session_state["sim_loop_locked"] is True
    # Native contract: exposure unlock preserves the field selections while
    # the locked lifecycle payload stays untouched.
    assert app.session_state["exposure_policy_selections"]
    assert not app.session_state["exposure_locked_payload"]
    assert app.session_state["lifecycle_locked_payload"]["rules"]


def test_unavailable_run_never_mounts_mutating_policy_owners(tmp_path):
    app = _app(PREVIEW_APP, tmp_path)
    app = _button(app, "Lock Lifecycle Configuration").click().run(timeout=30)
    assert not app.exception
    assert app.session_state["lifecycle_locked"] is True
    app.session_state["simulation_headless_project_active"] = True
    app = app.run(timeout=30)
    labels = [button.label for button in app.button]
    # Even locked owners stay unmounted: their unlock controls mutate state.
    assert "Unlock Lifecycle Configuration" not in labels
    assert "Unlock Exposure Design" not in labels
    assert "Lock Exposure Design" not in labels
    assert any(m.value == ":gray-badge[:material/lock: Read only during a run]" for m in app.markdown)
    assert app.session_state["lifecycle_locked"] is True


def test_queued_exposure_lock_cannot_consume_during_an_unavailable_run(tmp_path):
    app = _app(PREVIEW_APP, tmp_path)
    app.session_state["_simulation_configuration_action"] = (
        view.FRAGMENT_KEY, "lock_exposure_design_btn")
    app.session_state["simulation_headless_project_active"] = True
    app = app.run(timeout=30)
    # The render-context cleanup drops the stale intent; nothing locks.
    assert "_simulation_configuration_action" not in app.session_state
    assert app.session_state["exposure_locked"] is False
    assert app.session_state["exposure_locked_payload"] is None
