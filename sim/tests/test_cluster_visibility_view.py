"""View-only cluster updates preserve model identity and editing state."""
from __future__ import annotations

import ast
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.test_dashboard_topology_integration import preview, button, open_element_editor, close_element_editor
from tests.test_preview_identity_consolidation import field, registry, add_profile
from tests.test_toolbox_data_flow_parity import _seed_state

INTERFACE = Path(__file__).parents[1] / "simulation_engine/interface_designs/interface_v0.0004_1.py"
PREFIX = "interface_plotly_topology_"


class Session(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def interface_functions(session, *names):
    tree = ast.parse(INTERFACE.read_text())
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"st": SimpleNamespace(session_state=session), "pte": pte,
                 "PLOTLY_TOPOLOGY_STATE_KEY": PREFIX + "state",
                 "PLOTLY_TOPOLOGY_PENDING_SELECTED_ELEMENT_KEY": PREFIX + "pending_selected_element",
                 "ELEMENT_SETTINGS_PENDING_PICKER_SYNC_KEY": "element_settings_pending_picker_sync"}
    exec(compile("from __future__ import annotations\n", str(INTERFACE), "exec"), namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *definitions], type_ignores=[])), str(INTERFACE), "exec"), namespace)
    return namespace


def commit_namespace(session):
    return interface_functions(session, "_is_cross_layer_synthetic", "_source_layer_idx_by_layer_id", "_commit_cluster_visibility_view")


def test_view_transaction_preserves_objects_and_skips_noop(monkeypatch):
    state, ids = _seed_state()
    child = next(iter(state.layer_[1].cluster_membership[ids["cluster"]]))
    state.selected_element_id = child
    original = deepcopy(state)
    objects = (state.layer_, state.agent_descriptors, state.generator_descriptors, state.element_import_context)
    calls = []
    monkeypatch.setattr(pte, "deepcopy", lambda *_: pytest.fail("view operation copied model"))
    monkeypatch.setattr(pte, "normalize_topology_editor_state", lambda *_: pytest.fail("view operation normalized model"))
    monkeypatch.setattr(pte, "validate_topology_identity_integrity", lambda *_: pytest.fail("view operation structurally validated"))
    assert pte.update_cluster_visibility_view(state, [ids["cluster"], "deleted"], sync_view=lambda s: calls.append(s))
    revision = state.render_revision
    assert not pte.update_cluster_visibility_view(state, [ids["cluster"]], sync_view=lambda s: pytest.fail("noop synchronized"))
    assert state.render_revision == revision
    assert state.selected_element_id == child
    assert child not in pte.visible_node_ids(state)
    assert state.layer_ == original.layer_
    assert state.agent_descriptors == original.agent_descriptors
    assert all(a is b for a, b in zip(objects, (state.layer_, state.agent_descriptors, state.generator_descriptors, state.element_import_context)))
    assert len(calls) == 1


def test_mirror_indices_empty_sets_and_atomic_failure():
    state, ids = _seed_state()
    synthetic = SimpleNamespace(layer_id=99, layer_kind="cross_layer_synthetic")
    session = Session(layer_=[state.layer_[1], synthetic, state.layer_[0]], collapsed_by_layer={0: set(), 2: set()})
    ns = commit_namespace(session)
    commit = ns["_commit_cluster_visibility_view"]
    pte.update_cluster_visibility_view(state, [ids["cluster"]], sync_view=commit)
    assert session.collapsed_by_layer == {0: {ids["cluster"]}, 2: set()}
    pte.update_cluster_visibility_view(state, [], sync_view=commit)
    assert session.collapsed_by_layer == {0: set(), 2: set()}

    class FailOnce(Session):
        fail = True
        def __setitem__(self, key, value):
            if key == PREFIX + "state" and self.fail:
                self.fail = False
                raise RuntimeError("mirror write failed")
            super().__setitem__(key, value)

    failing = FailOnce(session)
    ns["st"] = SimpleNamespace(session_state=failing)
    before = deepcopy(state.collapsed_by_layer)
    mirror = failing.collapsed_by_layer
    pte.visible_nodes(state)
    with pytest.raises(RuntimeError, match="mirror write"):
        pte.update_cluster_visibility_view(state, [ids["cluster"]], sync_view=commit)
    assert state.collapsed_by_layer == before
    assert failing.collapsed_by_layer is mirror
    assert id(state) not in pte._VISIBILITY_SNAPSHOT_CACHE


def test_hidden_logical_selection_survives_normalize_widget_and_stale_flow():
    state, ids = _seed_state()
    child = next(iter(state.layer_[1].cluster_membership[ids["cluster"]]))
    state.selected_element_id = child
    pte.update_cluster_visibility_view(state, [ids["cluster"]])
    session = Session({pte.SELECTED_ELEMENT_KEY: ids["agent"], pte.EDGE_SOURCES_KEY: [child], pte.REMOVE_ELEMENTS_KEY: [child]})
    pte.sanitize_widget_state(SimpleNamespace(session_state=session), state)
    assert state.selected_element_id == child
    assert session[pte.SELECTED_ELEMENT_KEY] == child
    assert not session.get(pte.EDGE_SOURCES_KEY)
    assert not session.get(pte.REMOVE_ELEMENTS_KEY)
    session.flow_state = SimpleNamespace(selected_id=ids["agent"])
    ns = interface_functions(session, "_sync_legacy_flow_selection_to_plotly_state")
    ns["_sync_legacy_flow_selection_to_plotly_state"](state)
    assert state.selected_element_id == child
    pte.remove_node_cascade(state, child)
    assert state.selected_element_id != child


def test_form_uses_view_callback_and_defers_failed_widget_restore():
    state, ids = _seed_state()
    class Form:
        session_state = {pte.STATE_KEY: state, pte.HIDE_CLUSTERS_KEY: [ids["cluster"]]}
        reruns = 0
        def form(self, *a, **kw): return nullcontext()
        def multiselect(self, *a, **kw): return self.session_state[pte.HIDE_CLUSTERS_KEY]
        def form_submit_button(self, *a, **kw): return True
        def rerun(self): self.reruns += 1
    def forbidden(): pytest.fail("structural hook used")
    hooks = pte.TopologyActionHooks(forbidden, forbidden, forbidden)
    with pte._toolbox_scope("topology_plotly_editor", hooks, None):
        form = Form()
        def fail(_state): raise RuntimeError("sync")
        pte._render_cluster_visibility_tools(form, state, cluster_visibility_callback=fail)
        assert not state.collapsed_by_layer[2]
        assert form.session_state[pte.HIDE_CLUSTERS_KEY] == [ids["cluster"]]
        assert form.session_state[pte.PENDING_HIDE_CLUSTERS_KEY] == []
        pte._apply_pending_widget_sync(form, state)
        assert form.session_state[pte.HIDE_CLUSTERS_KEY] == []
        form.reruns = 0
        pte._render_cluster_visibility_tools(form, state)
        assert form.reruns == 0


def add_cluster(app):
    button(app, "Add Agent Cluster").click().run()
    assert not app.exception
    state = app.session_state[PREFIX + "state"]
    cluster = pte.cluster_options_across_layers(state)[-1]
    children = sorted(pte.get_layer(state, pte.cluster_layer_id_map(state)[cluster]).cluster_membership[cluster])
    return cluster, children


def hide(app, clusters):
    widget = app.multiselect(key=PREFIX + "hide_clusters")
    if widget.value != clusters:
        widget.set_value(clusters).run()
    button(app, "Apply").click().run(timeout=60)
    assert not app.exception


def test_preview_hide_preserves_drafts_target_window_and_has_no_structural_commit(preview, monkeypatch):
    app, calls = preview
    cluster, children = add_cluster(app)
    child = children[0]
    open_element_editor(app, child)
    button(app, "Identity").click().run()
    field(app, "Public description", "text_area").set_value("Unsaved resident description")
    button(app, "Tasks and outcomes").click().run()
    field(app, "Task context", "text_area").set_value("Unsaved evidence review")
    button(app, "Identity").click().run()
    pew.stage_runtime_input(app.session_state, child, "memory_token_limit", 12345)
    registry(app, child)["validation_error"] = "Retain this design validation message"
    app.session_state[f"agent_prompt_editor_status_{child}"] = "invalid"
    receipt_keys = ("element_settings_save_receipts", "element_identity_save_receipts")
    for key in receipt_keys:
        app.session_state[key] = {child: "prior-saved-fingerprint"}
    pew.save_expanded(app.session_state, {"layer-id:1"})
    before_draft = deepcopy(registry(app, child))
    before_agents = deepcopy(app.session_state["agent_descriptors"])
    from simulation_engine.interface_designs.topology_action_transaction import LazyRollbackTransaction
    monkeypatch.setattr(LazyRollbackTransaction, "begin", lambda *_: pytest.fail("hide began structural transaction"))
    monkeypatch.setattr(LazyRollbackTransaction, "commit", lambda *_: pytest.fail("hide committed graph"))
    count = len(calls)
    hide(app, [cluster])
    state = app.session_state[PREFIX + "state"]
    assert len(calls) == count + 1
    assert state.selected_element_id == child
    assert app.session_state["element_settings_selected_element_id"] == child
    assert child not in pte.visible_node_ids(state)
    assert pew.window_requested(app.session_state)
    assert registry(app, child) == before_draft
    assert app.session_state[f"agent_prompt_editor_status_{child}"] == "invalid"
    assert all(app.session_state[key] == {child: "prior-saved-fingerprint"} for key in receipt_keys)
    assert pew.load_expanded(app.session_state) == {"layer-id:1"}
    assert app.session_state["agent_descriptors"] == before_agents
    assert pew.load_runtime_draft(app.session_state, child)["memory_token_limit"] == 12345
    count = len(calls)
    hide(app, [cluster])
    assert len(calls) == count  # unchanged Apply never rebuilds the canvas
    hide(app, [])
    app.run()
    assert app.session_state["element_settings_selected_element_id"] == child
    assert child in pte.visible_node_ids(app.session_state[PREFIX + "state"])
    assert all(not ids for ids in app.session_state["collapsed_by_layer"].values())
    assert registry(app, child) == before_draft


def test_hidden_identity_save_targets_correct_agent_and_survives_shell_switch(preview):
    app, _ = preview
    cluster, children = add_cluster(app)
    child = children[0]
    hide(app, [cluster])
    open_element_editor(app, child)
    button(app, "Identity").click().run()
    add_profile(app)
    field(app, "Public description", "text_area").set_value("Saved while hidden")
    other = deepcopy(app.session_state["agent_descriptors"][children[1]])
    button(app, "Save identity").click().run()
    assert not app.exception
    assert not app.error
    assert app.session_state["agent_descriptors"][child]["narrative"] == "Saved while hidden"
    assert app.session_state["agent_descriptors"][children[1]] == other
    assert child not in pte.visible_node_ids(app.session_state[PREFIX + "state"])
    close_element_editor(app)
    app.session_state['_simulation_dashboard_layout_override'] = 'Original'
    app.run()
    assert app.session_state["element_settings_selected_element_id"] == child
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    hide(app, [])
    assert app.session_state["agent_descriptors"][child]["narrative"] == "Saved while hidden"


def test_hidden_cluster_runtime_propagation_and_locked_visibility(preview):
    app, _ = preview
    cluster, children = add_cluster(app)
    hide(app, [cluster])
    open_element_editor(app, cluster)
    button(app, "Cluster runtime").click().run()
    app.number_input(key=f"preview_element_runtime_memory_token_limit_{cluster}").set_value(12345).run()
    app.button(key=f"preview_element_save_runtime_{cluster}").click().run()
    assert not app.exception
    assert not app.error
    for child in children:
        assert app.session_state["agent_descriptors"][child]["memory_token_limit"] == 12345
        assert child not in pte.visible_node_ids(app.session_state[PREFIX + "state"])
    close_element_editor(app)
    app.session_state["is_network_locked"] = True
    app.run()
    button(app, "Layer view").click().run()
    assert not button(app, "Apply").disabled
    hide(app, [])
    assert set(children) <= pte.visible_node_ids(app.session_state[PREFIX + "state"])


def test_staged_selection_uses_current_cluster_identity_after_structural_edits():
    state, ids = _seed_state()
    stale_choice = [ids["cluster"]]
    result = pte.duplicate_layers(state, [2])
    assert result
    pte.remove_node_cascade(state, ids["cluster"])
    # The duplicate has a distinct ID; the deleted source's staged request
    # must not accidentally hide the new cluster.
    pte.update_cluster_visibility_view(state, stale_choice)
    assert not any(state.collapsed_by_layer.values())
    assert pte.cluster_options_across_layers(state)


def test_explicit_selection_supersedes_old_pending_selection():
    state, ids = _seed_state()
    session = Session({PREFIX + "state": state, PREFIX + "pending_selected_element": ids["agent"]})
    ns = interface_functions(session, "_sync_element_settings_selection_from_canvas")
    ns["_resolve_element_settings_target"] = lambda layer_idx, element_id: {"element_id": element_id, "layer_idx": layer_idx}
    ns["_sync_element_settings_selection_from_canvas"](0, ids["generator"])
    assert PREFIX + "pending_selected_element" not in session
    assert state.selected_element_id == ids["generator"]
    assert session.element_settings_selected_element_id == ids["generator"]


def test_genuine_deletion_rejects_stale_settings_save():
    state, ids = _seed_state()
    child = next(iter(state.layer_[1].cluster_membership[ids["cluster"]]))
    pte.update_cluster_visibility_view(state, [ids["cluster"]])
    pte.remove_node_cascade(state, child)
    session = Session({PREFIX + "state": state})
    ns = interface_functions(session, "_commit_topology_state_transaction", "_save_element_settings_transaction")
    ns["deepcopy"] = deepcopy
    before = deepcopy(state)
    with pytest.raises((KeyError, ValueError)):
        ns["_save_element_settings_transaction"](child, {"memory_token_limit": 12345})
    assert session[PREFIX + "state"] is state
    assert state == before


def test_unhide_save_reload_does_not_resurrect_stale_visibility(tmp_path):
    from tests.test_artifact_catalog_app import ArtifactCatalogAppTests
    owner = ArtifactCatalogAppTests()
    try:
        app, repository = owner._fresh_app(tmp_path)
        app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
        app.run()
        button(app, "Add Layer").click().run()
        cluster, children = add_cluster(app)
        hide(app, [cluster])
        hide(app, [])
        from tests.test_dashboard_project_integration import toggle_project_panel
        toggle_project_panel(app, True)
        app.button(key="save_artifact_btn").click().run()
        assert not app.exception
        records = repository.discover(app.session_state["active_simulation_project_id"]).records
        assert len(records) == 1
        saved = records[0]
        toggle_project_panel(app, False)
        app.run()
        hide(app, [cluster])
        toggle_project_panel(app, True)
        app.selectbox(key="artifact_catalog_selector").select(saved.artifact_id).run()
        assert not app.button(key="load_saved_artifact_btn").disabled
        app.button(key="load_saved_artifact_btn").click().run()
        assert not app.exception
        app.run()
        state = app.session_state[PREFIX + "state"]
        assert all(not ids for ids in state.collapsed_by_layer.values())
        assert all(not ids for ids in app.session_state["collapsed_by_layer"].values())
        assert set(children) <= pte.visible_node_ids(state)
    finally:
        owner.doCleanups()
