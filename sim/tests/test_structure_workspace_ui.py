"""Structure authoring through the mounted production workspace.

Drives the real widgets: tag picker, typed entry, order controls, structure
toolbar, membership, conditional builder and lock.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.fragment_app_test import FragmentAppTest

from simulation_engine.interface_designs import execution_structures as xs

HARNESS = Path(__file__).resolve().parent / "fixtures" / "structure_workspace_harness.py"


def _app(fixture="walkthrough", monkeypatch=None) -> FragmentAppTest:
    os.environ["STRUCTURE_HARNESS_FIXTURE"] = fixture
    app = FragmentAppTest.from_file(str(HARNESS), default_timeout=60)
    return app.run(timeout=60)


def _click(app, key):
    app.button(key=key).click().run(timeout=60)
    assert not app.exception, app.exception
    return app


_LABELS = {"abm_push:push_E3": "Snapshot push · E3", "abm_push:push_E6": "Snapshot push · E6",
           "network_snapshot:snapshot": "Network snapshot · snapshot"}


def _pick(app, key, value):
    box = app.selectbox(key=key)
    options = list(box.options)
    if key == "preview_execution_order_occurrence":
        box.select_index(int(value))
    elif key == "sim_loop_structure_insert_after":
        box.select_index(int(value) + 1)  # options: start, after 1, after 2, ...
    else:
        label = _LABELS.get(value, str(value))
        box.select_index(options.index(label))
    box.run(timeout=60)
    assert not app.exception, app.exception
    return app


def _add_tag(app, token):
    _pick(app, "sim_loop_tag_picker", token)
    return _click(app, "sim_loop_add_tag_btn")


class _StateView:
    """Mapping view over AppTest session state (which has no ``get``)."""

    def __init__(self, proxy):
        self._proxy = proxy

    def __contains__(self, key):
        return key in self._proxy

    def __getitem__(self, key):
        return self._proxy[key]

    def __setitem__(self, key, value):
        self._proxy[key] = value

    def get(self, key, default=None):
        return self._proxy[key] if key in self._proxy else default


def _state(app):
    return _StateView(app.session_state)


def _error(app):
    return _state(app)[xs.ERROR_KEY] if xs.ERROR_KEY in _state(app) else None


def _switch(app, scope):
    return _pick(app, "sim_loop_editing_scope", scope)


def _new_structure(app, after):
    _click(app, "preview_execution_structure_new")
    _pick(app, "sim_loop_structure_insert_after", after)
    return _click(app, "preview_execution_structure_new_create")


def _generator_stage(app, generator):
    _pick(app, "sim_loop_generator_picker", generator)
    return _click(app, "sim_loop_commit_generator_stage_btn")


def author_walkthrough(app):
    """Outside E1 → Outside E2 → [S1 ∥ S2] → Outside setup → [S3 ∥ S4]."""
    _add_tag(app, "E1")
    _add_tag(app, "E2")
    _new_structure(app, 1)                                   # S1 after E2
    _click(app, "preview_execution_structure_peer")          # S2 peer
    _switch(app, xs.OUTSIDE)
    _add_tag(app, "network_snapshot:snapshot")
    _new_structure(app, 3)                                   # S3 after snapshot
    _click(app, "preview_execution_structure_peer")          # S4
    # S1: assign E4 (conditional-only), schedule push E3 then E3.
    _switch(app, "S1")
    _pick(app, "sim_loop_member_picker", "E3")
    _click(app, "preview_execution_member_assign")
    _pick(app, "sim_loop_member_picker", "E4")
    _click(app, "preview_execution_member_assign")
    _add_tag(app, "abm_push:push_E3")
    _add_tag(app, "E3")
    _generator_stage(app, "E3")
    _generator_stage(app, "E4")
    _click(app, "sim_loop_add_flow_btn")
    # S2: E5 then push E6; flow E5 → E6 → Outside E1.
    _switch(app, "S2")
    _add_tag(app, "E5")
    _pick(app, "sim_loop_member_picker", "E6")
    _click(app, "preview_execution_member_assign")
    _add_tag(app, "abm_push:push_E6")
    _generator_stage(app, "E5")
    _generator_stage(app, "E6")
    _pick(app, "sim_loop_stage_target", xs.OUTSIDE)
    _generator_stage(app, "E1")
    _click(app, "sim_loop_add_flow_btn")
    _switch(app, "S3")
    _add_tag(app, "E7")
    _switch(app, "S4")
    _add_tag(app, "E8")
    _switch(app, xs.OUTSIDE)
    return app


# Scope switching and draft state


def test_new_design_starts_in_outside_with_one_heading_and_toolbar():
    app = _app()
    assert app.selectbox(key="sim_loop_editing_scope").value == xs.OUTSIDE
    headings = [item.value for item in app.subheader]
    assert headings.count("Conditional Execution") == 1
    assert not app.expander


def test_scope_switch_restores_unfinished_stage_and_form_values():
    app = _app()
    _add_tag(app, "E1")
    _new_structure(app, 0)
    _click(app, "preview_execution_structure_peer")
    _switch(app, "S1")
    _pick(app, "sim_loop_member_picker", "E3")
    _click(app, "preview_execution_member_assign")
    _generator_stage(app, "E3")
    assert len(_state(app)["sim_loop_draft_stages"]) == 1
    _switch(app, "S2")
    assert _state(app)["sim_loop_draft_stages"] == []
    _switch(app, "S1")
    stages = _state(app)["sim_loop_draft_stages"]
    assert [stage["generator_id"] for stage in stages] == ["E3"]
    assert app.selectbox(key="sim_loop_generator_picker").value == "E3"


def test_delayed_s1_order_edit_is_discarded_after_switching_to_s2():
    from simulation_engine.interface_designs import execution_structure_controls as controls
    app = _app()
    _add_tag(app, "E1")
    _new_structure(app, 0)
    _click(app, "preview_execution_structure_peer")
    _switch(app, "S1")
    _add_tag(app, "E3")
    _add_tag(app, "E3")
    pending_s1 = (
        (_state(app)["active_simulation_project_id"], _state(app)["active_run_id"], None, None, None),
        "S1", controls.act_edit_occurrence, (("E3", "E3"), 0, None), {},
    )
    _switch(app, "S2")
    _add_tag(app, "E5")
    _state(app)[controls.PENDING_KEY] = pending_s1
    app.run(timeout=60)
    assert xs.scope_order(_state(app), "S2") == ["E5"]
    assert xs.scope_order(_state(app), "S1") == ["E3", "E3"]


def test_repeated_tags_and_identical_flow_ids_are_distinct_after_walkthrough():
    app = author_walkthrough(_app())
    state = _state(app)
    s1 = xs.scope_flows(state, "S1")
    s2 = xs.scope_flows(state, "S2")
    assert s1[0]["flow_id"] == s2[0]["flow_id"] == "flow_0"
    assert [stage["generator_id"] for stage in s2[0]["stages"]] == ["E5", "E6", "E1"]


# Section ordering and membership


def test_walkthrough_authored_in_the_ui_matches_the_phase1_order():
    app = author_walkthrough(_app())
    state = _state(app)
    assert xs.scope_order(state, xs.OUTSIDE) == [
        "E1", "E2", "S1 ∥ S2", "network_snapshot:snapshot", "S3 ∥ S4"]
    assert xs.members(state, "S1") == ["E3", "E4"]
    assert xs.scope_order(state, "S1") == ["abm_push:push_E3", "E3"]
    assert xs.design_issues(state, _content()) == []


def test_section_moves_as_one_unit_and_clear_keeps_sections():
    app = author_walkthrough(_app())
    _pick(app, "preview_execution_order_occurrence", 2)
    _click(app, "preview_execution_order_-1")
    assert xs.scope_order(_state(app), xs.OUTSIDE)[:3] == ["E1", "S1 ∥ S2", "E2"]
    assert app.button(key="preview_execution_order_None").disabled
    _click(app, "sim_loop_clear_tag_btn")
    assert xs.scope_order(_state(app), xs.OUTSIDE) == ["S1 ∥ S2", "S3 ∥ S4"]
    assert xs.members(_state(app), "S1") == ["E3", "E4"]


def test_reorder_one_repeated_occurrence():
    app = author_walkthrough(_app())
    _switch(app, "S1")
    _add_tag(app, "E3")
    _pick(app, "preview_execution_order_occurrence", 2)
    _click(app, "preview_execution_order_-1")
    assert xs.scope_order(_state(app), "S1") == ["abm_push:push_E3", "E3", "E3"]
    _pick(app, "preview_execution_order_occurrence", 0)
    _click(app, "preview_execution_order_1")
    assert xs.scope_order(_state(app), "S1") == ["E3", "abm_push:push_E3", "E3"]


def test_transfer_conflict_names_element_and_structure():
    app = author_walkthrough(_app())
    _switch(app, "S2")
    _pick(app, "sim_loop_member_picker", "E2")
    _click(app, "preview_execution_member_assign")
    error = _error(app)
    assert error and "E2" in error and "Outside" in error
    assert "E2" not in xs.members(_state(app), "S2")


def test_delete_previews_effects_cancel_keeps_draft_and_last_peer_removes_section():
    app = author_walkthrough(_app())
    _switch(app, "S2")
    _click(app, "preview_execution_structure_delete_btn")
    captions = " ".join(item.value for item in app.caption)
    assert "Members return to Outside unscheduled." in captions and "Section becomes S1" in captions
    assert "E5, E6" not in captions
    assert "Members:" not in captions
    before = json.dumps(_state(app)[xs.DESIGN_KEY], sort_keys=True, default=str)
    _click(app, "preview_execution_structure_delete_cancel")
    assert json.dumps(_state(app)[xs.DESIGN_KEY], sort_keys=True, default=str) == before
    _click(app, "preview_execution_structure_delete_btn")
    _click(app, "preview_execution_structure_delete_confirm")
    state = _state(app)
    assert "S2" not in xs.structure_ids(state)
    assert xs.owner_of(state, "E5") == xs.OUTSIDE
    assert "E5" not in xs.scope_order(state, xs.OUTSIDE)
    assert xs.scope_order(state, xs.OUTSIDE)[2] == "S1"
    _switch(app, "S1")
    _click(app, "preview_execution_structure_delete_btn")
    _click(app, "preview_execution_structure_delete_confirm")
    assert "S1" not in xs.scope_order(_state(app), xs.OUTSIDE)


def _content():
    from simulation_engine.interface_designs.sim_loop_config import SimLoopBlockContent, SimLoopContent
    return SimLoopContent(
        blocks=tuple(SimLoopBlockContent(f"E{i}", "generator", ()) for i in range(1, 9)),
        agents=(), lifecycle_colors=("red", "blue"),
        execution_options=tuple(f"E{i}" for i in range(1, 9)),
    )


def test_locked_read_only_column_lists_every_scopes_flows_and_counts_them():
    app = author_walkthrough(_app())
    _click(app, "lock_sim_loop_btn")
    assert _state(app)["sim_loop_locked"]
    captions = " ".join(str(item.value) for item in app.markdown) + " ".join(str(c.value) for c in app.caption)
    assert "2 conditional flows" in captions and "4 structures" in captions
    markdown = [str(item.value) for item in app.markdown]
    assert "**S1**" in markdown and "**S2**" in markdown and "**Outside**" not in markdown
    assert not any("No conditional flows are saved." in str(c.value) for c in app.caption)
