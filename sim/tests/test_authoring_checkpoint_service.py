"""Backend checkpoint service: capture/save/restore over plain dict state."""

from __future__ import annotations

from copy import deepcopy
import json
from uuid import uuid4

import pytest

from simulation_artifacts import (
    AUTHORING_ENVELOPE_SCHEMA,
    ArtifactConflictError,
    ArtifactRepository,
    ArtifactSnapshot,
)
from simulation_engine.interface_designs import authoring_checkpoint_contract as contract
from simulation_engine.interface_designs import authoring_checkpoint_service as service
from simulation_engine.interface_designs.authoring_checkpoint_adapters import (
    CARD_REGISTRY_KEY,
    DraftEnvelopeError,
    RETAINED_ENVELOPE_KEY,
    cluster_narrative_key,
    exposure_field_key,
    identity_active_key,
    lifecycle_editor_key,
)

PROJECT_RUN = "run_alpha"


def _layers():
    return [
        {
            "layer_id": 0, "layer_key": "", "layer_label": "Layer 1", "layer_kind": "manual",
            "nodes": [{"id": "agent_1"}, {"id": "agent_2"}, {"id": "cluster_1"}, {"id": "gen_1"}],
            "edges": [], "node_form": {}, "cluster_membership": {"cluster_1": ["agent_2"]},
            "cluster_form": {"cluster_1": {}}, "edge_metadata": {}, "layer_meta": {},
        },
        {
            "layer_id": 1, "layer_key": "durable-layer", "layer_label": "Layer 2",
            "layer_kind": "manual", "nodes": [{"id": "agent_3"}], "edges": [],
            "node_form": {}, "cluster_membership": {}, "cluster_form": {},
            "edge_metadata": {}, "layer_meta": {},
        },
    ]


def _sections(state):
    descriptor = None
    return {
        "topology": {
            "layers": deepcopy(state["layer_"]),
            "agent_descriptors": deepcopy(state["agent_descriptors"]),
            "generator_descriptors": {}, "element_import_context": {},
            "collapsed_by_layer": {"0": ["cluster_1"]},  # agent_2 is hidden
            "cluster_hub_positions_by_layer": {}, "network_locked": False,
        },
        "abm": {
            "grid_size_selection": [100, 10], "simulation_type_selection": "Bushfires",
            "grid_lock": False, "locked_grid_size": None, "locked_subgrid_size": None,
            "locked_simulation_type": None, "decision_points": deepcopy(state["decision_points"]),
            "dp_colors": {}, "dp_is_saved": {}, "abm_design_locked": False,
            "abm_authoring_mode": "manual", "locked_abm_payload": None,
            "spawn_state": {
                "schema_version": 2, "locked": False, "seed": 42, "layer_drafts": {},
                "saved_layer_configs": {}, "initial_positions": {}, "required_cell_capacity": None,
                "shape_cells_by_layer": {}, "shape_agent_ids_by_layer": {},
                "selected_layer_id": None, "preview_scope": "selected",
            },
            "spread_state": {
                "spread_abm_crawl_colors_ordered": [], "spread_abm_crawl_colors_widget": [],
                "spread_abm_grid_cache": [], "spread_abm_seed_state": {},
                "spread_abm_selected_subgrid": None, "spread_abm_selected_state": None,
                "spread_abm_preview_decision_point": None, "spread_abm_seed_value": None,
                "spread_abm_gif_fps": None, "spread_abm_gif_dpi": None,
                "spread_abm_module_params": {}, "spread_abm_transition_delays": {},
                "spread_abm_transition_probabilities": {}, "spread_abm_transition_thresholds": {},
            },
        },
        "lifecycle": {
            "lifecycle_locked": False, "lifecycle_locked_payload": None,
            "lifecycle_rule_rows": deepcopy(state["lifecycle_rule_rows"]),
            "lifecycle_rule_source_signature": [],
        },
        "exposure": {
            "exposure_locked": False,
            "exposure_policy_selections": deepcopy(state["exposure_policy_selections"]),
            "exposure_locked_payload": None, "exposure_source_signature": None,
        },
        "llm_configuration": {
            "schema_version": "simulation_engine_llm_configuration.v1", "generator": descriptor,
            "agent": {role: None for role in (
                "task_planner", "decomposition", "responder", "summary", "tool_planner",
                "tool_execution")},
            "all_locked": False,
        },
        "simulation_loop": {
            "sim_loop_locked": False, "sim_loop_ordered_tags": list(state["sim_loop_ordered_tags"]),
            "locked_execution_plan": None, "conditional_execution_rows": [],
            "locked_conditional_execution": {"flows": []}, "locked_decision_point_hooks": {},
        },
        "ui_context": {"active_layer_idx": 0},
    }


def _state(project_id):
    return {
        "active_simulation_project_id": project_id,
        "active_run_id": PROJECT_RUN,
        "layer_": _layers(),
        "agent_descriptors": {"agent_1": {"profile": {"age": 42}}, "agent_2": {}, "agent_3": {}},
        "generator_descriptors": {"gen_1": {}},
        "decision_points": [{"id": "dp_1", "name": "Decision point 1"}],
        "lifecycle_rule_rows": [{"agent_type": "fixture", "color": "white", "budget": 1}],
        "lifecycle_rule_source_signature": None,
        "exposure_policy_selections": {"fixture": {"agent_type:fixture": []}},
        "sim_loop_ordered_tags": ["agent:fixture"],
        "provider_api_key_secret": "never-captured",
    }


class _Bindings:
    def __init__(self, repository, state, *, blocked=None):
        self.state = state
        self.blocked = blocked
        self.repository = repository

    def bind(self):
        contract.bind_checkpoint_interface(contract.CheckpointBindings(
            repository=self.repository,
            serialize_applied=lambda: ArtifactSnapshot(
                source_run_id=self.state["active_run_id"], status="draft", **_sections(self.state)),
            blocked_reason=lambda project_id: self.blocked,
            generation=lambda state: (state.get("active_simulation_project_id"), state.get("active_run_id")),
        ))


@pytest.fixture()
def env(tmp_path):
    repository = ArtifactRepository(tmp_path / "runtime")
    project_id = repository.create_project("Checkpoint Project").project_id
    state = _state(project_id)
    bindings = _Bindings(repository, state)
    bindings.bind()
    # Plain-dict tests run without the app's module-registered hooks; restore
    # them afterwards so later UI tests in this process keep their sync hooks.
    saved_hooks = dict(contract._SYNC_HOOKS)
    saved_bindings = list(contract._BINDINGS)
    contract._SYNC_HOOKS.clear()
    yield repository, project_id, state, bindings
    contract._SYNC_HOOKS.clear()
    contract._SYNC_HOOKS.update(saved_hooks)
    contract._BINDINGS[:] = saved_bindings


def _add_drafts(state):
    """Draft B over applied A across every owner."""
    state[CARD_REGISTRY_KEY] = {
        "agent_2": {  # hidden inside the collapsed cluster_1
            "kind": "agent", "version": 3, "source_fingerprint": "abc", "dirty": True,
            "expanded_section": "tasks", "profile_rows": [{"key": "age", "value": "43"}],
            "advanced_profile_json": "{ not valid json", "advanced_profile_pending": True,
            "validation_error": "stale message", "pending_toast": "Profile applied",
        },
        "agent_1": {"kind": "agent", "version": 1, "dirty": False, "expanded_section": "profile"},
    }
    state["preview_element_runtime_drafts"] = {"agent_3": {"memory_token_limit": 999}}
    state["element_identity_drafts"] = {"gen_1": {"kind": "generator", "name": "Draft name", "dirty": True}}
    narrative = cluster_narrative_key(PROJECT_RUN, "cluster_1")
    state[narrative] = "unsaved narrative"
    state[f"{narrative}_source"] = "saved narrative"
    state["interface_plotly_topology_edge_sources"] = ["agent_1", "agent_3"]
    state["interface_plotly_topology_cluster_radius"] = 2.5
    state["abm_authoring_mode_label"] = "Manual"
    state["abm_spawn_pattern_1"] = "line"
    state["subgrid_multiselect_dp_1"] = [1, 2]
    state["color_select_dp_1"] = "red"
    state[lifecycle_editor_key(None)] = {"edited_rows": {0: {"budget": 7}}, "added_rows": [], "deleted_rows": []}
    state[exposure_field_key("fixture", "agent_type:fixture")] = ["age"]
    state["sim_loop_draft_stages"] = [{"kind": "agent", "agent_type": "fixture"}]
    state["sim_loop_agent_type"] = "fixture"
    state["llm_payload_descriptor_sim_engine_agent_responder"] = {
        "provider": "openrouter", "model": "z-ai/glm-5.2", "api_key_status": "available"}
    state["model_selectbox_sim_engine_agent_responder"] = "z-ai/glm-5.2"
    state["param_openrouter_temperature_sim_engine_agent_responder"] = 0.3
    state["api_key_openrouter_sim_engine_shared_provider"] = "sk-secret"
    state["provider_selectbox_sim_engine_shared_provider"] = "OpenRouter"
    # Editing context
    state["simulation_dashboard_view"] = "ABM view"
    state["preview_workflow_stage"] = "Conditional Execution"
    state["element_settings_selected_layer_idx"] = 0
    state["element_settings_selected_element_id"] = "agent_2"
    state["element_settings_view_agent_2"] = "contract"
    state[identity_active_key(PROJECT_RUN, "agent_2")] = False
    state["preview_element_window_open"] = True
    state["preview_element_hierarchy_expanded"] = {"layer:0", "layer:1", "cluster:cluster_1"}
    state["simulation_preview_static_chart"] = False
    state["preview_abm_pending"] = {"event": "stale"}


def _origin(page="Execution", section=None):
    return contract.CheckpointOrigin(page=page, design_section=section)


def test_applied_a_and_draft_b_round_trip(env):
    repository, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    assert capture.includes_drafts
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    assert receipt.sequence == 1 and receipt.name.startswith("Checkpoint 001 · Execution · ")
    assert receipt.includes_drafts and not receipt.replayed

    loaded = repository.load(receipt.artifact_id)
    applied_a = _sections(state)
    assert loaded.snapshot.sections() == applied_a
    assert loaded.snapshot.status == "draft"
    prepared = service.prepare_checkpoint_restore(loaded)
    assert prepared.schema_version == 2
    patch = service.materialize_restore_patch(prepared, active_run_id="run_restored")

    card = patch[CARD_REGISTRY_KEY]["agent_2"]
    assert card["advanced_profile_json"] == "{ not valid json"  # invalid text preserved
    assert card["validation_error"] == "" and "pending_toast" not in card
    # A clean, unselected card entry is applied state, not a draft.
    assert "agent_1" not in patch[CARD_REGISTRY_KEY]
    assert card["expanded_section"] == "tasks"  # selected element's open section
    assert patch["preview_element_runtime_drafts"] == {"agent_3": {"memory_token_limit": 999}}
    assert patch["element_identity_drafts"]["gen_1"]["name"] == "Draft name"
    new_narrative = cluster_narrative_key("run_restored", "cluster_1")
    assert patch[new_narrative] == "unsaved narrative"
    assert patch[f"{new_narrative}_source"] == "saved narrative"
    assert patch[identity_active_key("run_restored", "agent_2")] is False
    assert patch["interface_plotly_topology_edge_sources"] == ["agent_1", "agent_3"]
    assert patch["interface_plotly_topology_cluster_radius"] == 2.5
    assert patch["abm_spawn_pattern_1"] == "line"
    assert patch["subgrid_multiselect_dp_1"] == [1, 2]
    assert patch["lifecycle_rule_rows"] == [{"agent_type": "fixture", "color": "white", "budget": 7}]
    assert patch["exposure_policy_selections"] == {"fixture": {"agent_type:fixture": ["age"]}}
    assert patch["sim_loop_draft_stages"] == [{"kind": "agent", "agent_type": "fixture"}]
    responder = patch["llm_payload_descriptor_sim_engine_agent_responder"]
    assert "api_key_status" not in responder
    assert patch["param_openrouter_temperature_sim_engine_agent_responder"] == 0.3
    assert patch["simulation_dashboard_view"] == "ABM view"
    assert patch["element_settings_selected_element_id"] == "agent_2"
    assert patch["element_settings_selected_layer_idx"] == 0
    assert patch["preview_element_window_open"] is True
    # Open branches at capture time start closed on restore: capture
    # never stores them and restore ignores the key entirely.
    assert "preview_element_hierarchy_expanded" not in patch
    assert patch["simulation_preview_static_chart"] is False
    assert "preview_abm_pending" not in patch
    assert prepared.dropped_owners == ()


def test_capture_never_stores_credentials_or_actions(env):
    repository, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    text = json.dumps(service.authoring_envelope(capture))
    assert "sk-secret" not in text and "never-captured" not in text
    assert "api_key" not in text and "preview_abm_pending" not in text
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    assert "sk-secret" not in repository.load(receipt.artifact_id).record.path.read_text()


def test_capture_does_not_mutate_state_or_applied_configuration(env):
    _, _, state, bindings = env
    _add_drafts(state)
    before = deepcopy(state)
    applied_before = _sections(state)
    service.capture_checkpoint(state, _origin())
    assert state == before
    assert _sections(state) == applied_before


def test_unchanged_project_with_no_drafts_is_not_marked_unfinished(env):
    _, project_id, state, _ = env
    capture = service.capture_checkpoint(state, _origin("Layer view"))
    assert not capture.includes_drafts
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    assert not receipt.includes_drafts


def test_blocked_capture_and_consumption_time_recheck(env):
    _, project_id, state, bindings = env
    bindings.blocked = "A simulation run is active."
    with pytest.raises(contract.CheckpointBlockedError, match="run is active"):
        service.capture_checkpoint(state, _origin())
    bindings.blocked = None
    capture = service.capture_checkpoint(state, _origin())
    bindings.blocked = "Run ownership cannot be verified."
    with pytest.raises(contract.CheckpointBlockedError):
        service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    bindings.blocked = None
    with pytest.raises(contract.CheckpointBlockedError):
        service.save_checkpoint(capture, project_id=str(uuid4()), request_id=str(uuid4()))
    state["active_simulation_project_id"] = None
    with pytest.raises(contract.CheckpointBlockedError):
        service.capture_checkpoint(state, _origin())
    with pytest.raises(contract.CheckpointError):
        service.capture_checkpoint(state, contract.CheckpointOrigin(page="Elsewhere"))


def test_sync_hooks_run_before_capture_and_failures_abort(env):
    _, _, state, _ = env

    def hook(target):
        target["sim_loop_agent_type"] = "typed-last-character"

    contract.register_draft_sync_hook("execution_last_keystroke", hook)
    capture = service.capture_checkpoint(state, _origin())
    assert capture.drafts["execution"]["sim_loop_agent_type"] == "typed-last-character"

    def broken(_target):
        raise RuntimeError("widget gone")

    contract.register_draft_sync_hook("broken", broken)
    with pytest.raises(contract.DraftSyncError):
        service.capture_checkpoint(state, _origin())


def test_retry_reuses_request_and_capture(env):
    _, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    request_id = str(uuid4())
    first = service.save_checkpoint(capture, project_id=project_id, request_id=request_id)
    again = service.save_checkpoint(capture, project_id=project_id, request_id=request_id)
    assert again.replayed and again.artifact_id == first.artifact_id and again.sequence == 1
    state["sim_loop_agent_type"] = "changed"
    other = service.capture_checkpoint(state, _origin())
    with pytest.raises(ArtifactConflictError):
        service.save_checkpoint(other, project_id=project_id, request_id=request_id)
    second = service.save_checkpoint(other, project_id=project_id, request_id=str(uuid4()))
    assert second.sequence == 2


def test_version_one_restore_has_no_drafts_and_clear_removes_old_ones(env):
    repository, project_id, state, _ = env
    snapshot = ArtifactSnapshot(source_run_id=PROJECT_RUN, status="draft", **_sections(state))
    record = repository.save(snapshot, project_id=project_id, name="Legacy save")
    prepared = service.prepare_checkpoint_restore(repository.load(record.artifact_id))
    assert prepared.schema_version == 1 and prepared.draft_state_patch == {}
    assert service.materialize_restore_patch(prepared, active_run_id="x") == {}
    _add_drafts(state)
    state["_authoring_checkpoint_request"] = {"request_id": "stale"}
    state["preview_execution_pending"] = "stale"
    state["_dashboard_retained_widget_keys"] = ("interface_plotly_topology_cluster_radius",)
    service.clear_authoring_draft_state(state)
    for key in (CARD_REGISTRY_KEY, "preview_element_runtime_drafts", "element_identity_drafts",
                "sim_loop_draft_stages", "interface_plotly_topology_edge_sources",
                "interface_plotly_topology_cluster_radius", "_authoring_checkpoint_request",
                "preview_execution_pending", "preview_abm_pending", "subgrid_multiselect_dp_1",
                cluster_narrative_key(PROJECT_RUN, "cluster_1"), "simulation_dashboard_view",
                "llm_payload_descriptor_sim_engine_agent_responder",
                "model_selectbox_sim_engine_agent_responder",
                identity_active_key(PROJECT_RUN, "agent_2")):
        assert key not in state, key
    # Canonical applied state and credentials are not this function's business.
    assert state["layer_"] and state["api_key_openrouter_sim_engine_shared_provider"] == "sk-secret"
    assert state["_dashboard_retained_widget_keys"] == ()


def test_generation_markers_bind_to_restored_generation(env):
    _, _, state, _ = env
    service.restore_generation_markers(state, ("project", "run_restored"))
    assert state["_dashboard_draft_generation"] == ("project", "run_restored")
    assert state["preview_workflow_generation"] == ("project", "run_restored")


def _envelope_checkpoint(repository, project_id, state, drafts, context=None):
    snapshot = ArtifactSnapshot(source_run_id=PROJECT_RUN, status="draft", **_sections(state))
    record, _, _ = repository.save_checkpoint(
        snapshot, project_id=project_id, request_id=str(uuid4()),
        authoring={"schema": AUTHORING_ENVELOPE_SCHEMA, "drafts": drafts,
                   "editing_context": context or {}},
        origin_page="Execution", capture_fingerprint="0" * 64,
        includes_drafts=any(bool(v) for v in drafts.values()))
    return repository.load(record.artifact_id)


def test_deleted_identities_are_dropped_and_layer_refs_resolve(env):
    repository, project_id, state, _ = env
    loaded = _envelope_checkpoint(repository, project_id, state, {
        "element_design": {"cards": {"agent_2": {"dirty": True}, "deleted_agent": {"dirty": True}}},
        "layer_view": {"interface_plotly_topology_remove_elements": ["agent_1", "deleted_agent"]},
        "future_owner": {"x": 1},
    }, context={
        "selection": {"element_id": "agent_3",
                      "layer_ref": {"index": 7, "layer_id": 1, "layer_key": "durable-layer"}},
        "hierarchy": [{"layer_ref": {"index": 0, "layer_id": 0, "layer_key": ""}},
                      {"layer_ref": {"index": 0, "layer_id": 99, "layer_key": ""}}],
    })
    prepared = service.prepare_checkpoint_restore(loaded)
    patch = prepared.draft_state_patch
    assert set(patch[CARD_REGISTRY_KEY]) == {"agent_2"}
    assert patch["interface_plotly_topology_remove_elements"] == ["agent_1"]
    assert patch["element_settings_selected_layer_idx"] == 1  # durable key wins over index
    assert "preview_element_hierarchy_expanded" not in patch
    assert any("deleted_agent" in item for item in prepared.dropped_owners)
    assert any("future_owner" in item for item in prepared.dropped_owners)


@pytest.mark.parametrize("hierarchy", [
    # Populated branches from an older checkpoint, no hierarchy at all,
    # and malformed shapes: every restore starts with the tree closed.
    [{"layer_ref": {"index": 0, "layer_id": 0, "layer_key": ""}},
     {"cluster": "cluster_1"}],
    [],
    "not-a-list",
    [{"layer_ref": None}, {"cluster": 7}, "branch"],
])
def test_populated_absent_and_malformed_hierarchy_all_start_closed(env, hierarchy):
    repository, project_id, state, _ = env
    loaded = _envelope_checkpoint(repository, project_id, state, {
        "element_design": {"cards": {"agent_2": {"dirty": True}}},
    }, context={"hierarchy": hierarchy})
    prepared = service.prepare_checkpoint_restore(loaded)
    patch = prepared.draft_state_patch
    assert "preview_element_hierarchy_expanded" not in patch
    # The drafts and selection restore independently of the tree.
    assert patch[CARD_REGISTRY_KEY] == {"agent_2": {"dirty": True}}


@pytest.mark.parametrize("drafts", [
    {"element_design": {"cards": ["not", "an", "object"]}},
    {"lifecycle": {"edited_rows": ["bad"]}},
    {"exposure": {"selections": "bad"}},
    {"llm_models": {"agent.responder": {"widgets": ["bad"]}}},
])
def test_malformed_owner_structure_fails_before_mutation(env, drafts):
    repository, project_id, state, _ = env
    loaded = _envelope_checkpoint(repository, project_id, state, drafts)
    with pytest.raises(DraftEnvelopeError):
        service.prepare_checkpoint_restore(loaded)


def test_locked_policies_do_not_receive_stale_working_values(env):
    repository, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    loaded = repository.load(receipt.artifact_id)
    loaded.snapshot.lifecycle["lifecycle_locked"] = True
    loaded.snapshot.exposure["exposure_locked"] = True
    prepared = service.prepare_checkpoint_restore(loaded)
    assert "lifecycle_rule_rows" not in prepared.draft_state_patch
    assert "exposure_policy_selections" not in prepared.draft_state_patch


def test_original_layout_retains_envelope_and_invalidates_edited_owners(env, monkeypatch):
    repository, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    def unexpected_section_copy(_snapshot):
        pytest.fail("Looking up or fingerprinting a draft owner copied the full design.")

    monkeypatch.setattr(ArtifactSnapshot, "sections", unexpected_section_copy)
    prepared = service.prepare_checkpoint_restore(repository.load(receipt.artifact_id))
    service.clear_authoring_draft_state(state)
    generation = (project_id, "run_restored")
    state["active_run_id"] = "run_restored"
    service.retain_authoring_envelope(state, prepared, generation=generation)
    assert RETAINED_ENVELOPE_KEY in state and "sim_loop_draft_stages" not in state
    # Explicit Original edits: an Execution draft and the Lifecycle section.
    state["sim_loop_draft_stages"] = [{"kind": "agent", "agent_type": "edited-in-original"}]
    state["lifecycle_rule_rows"] = [{"agent_type": "fixture", "color": "white", "budget": 3}]
    dropped = service.activate_retained_authoring_envelope(
        state, generation=generation, active_run_id="run_restored")
    assert set(dropped) == {"execution", "lifecycle"}
    assert state["sim_loop_draft_stages"] == [{"kind": "agent", "agent_type": "edited-in-original"}]
    assert state["lifecycle_rule_rows"][0]["budget"] == 3
    assert state[CARD_REGISTRY_KEY]["agent_2"]["advanced_profile_json"] == "{ not valid json"
    assert state["model_selectbox_sim_engine_agent_responder"] == "z-ai/glm-5.2"
    assert RETAINED_ENVELOPE_KEY not in state


def test_retained_envelope_from_another_generation_is_discarded(env):
    repository, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    prepared = service.prepare_checkpoint_restore(repository.load(receipt.artifact_id))
    service.clear_authoring_draft_state(state)
    service.retain_authoring_envelope(state, prepared, generation=(project_id, "run_old"))
    assert service.activate_retained_authoring_envelope(
        state, generation=(str(uuid4()), "run_new"), active_run_id="run_new") == ()
    assert CARD_REGISTRY_KEY not in state and RETAINED_ENVELOPE_KEY not in state


# --- Real interface session (AppTest) -------------------------------------

from tests.test_dashboard_workflow_integration import advance_to_policies, workflow_app  # noqa: E402,F401
from tests.test_dashboard_topology_integration import button  # noqa: E402


def test_real_session_keys_resolve_without_false_drafts(workflow_app, monkeypatch, tmp_path):
    from simulation_engine.interface_designs.authoring_checkpoint_adapters import live_identity

    monkeypatch.setenv("SIMULATION_CONTINUATION_STORE_ROOT", str(tmp_path / "continuation"))
    app = workflow_app
    advance_to_policies(app)
    state = dict(app.session_state.filtered_state)
    identity = live_identity(state)
    assert identity.element_ids and identity.dp_ids and identity.layer_refs
    assert lifecycle_editor_key(state.get("lifecycle_rule_source_signature")) in state
    drafts = service.capture_drafts(state)
    assert not any(drafts.values()), drafts  # an untouched locked design has no drafts

    button(app, "Lock Lifecycle Configuration").click().run()
    button(app, "Lock Exposure Design").click().run()
    button(app, "Execution").click().run()
    app.button(key="sim_loop_add_tag_btn").click().run()
    app.selectbox(key="sim_loop_agent_type").set_value("fixture").run()
    assert not app.exception
    drafts = service.capture_drafts(dict(app.session_state.filtered_state))
    assert drafts["execution"]["sim_loop_agent_type"] == "fixture"
    assert set(owner for owner, value in drafts.items() if value) == {"execution"}


def test_original_render_defaults_do_not_invalidate_retained_drafts(env):
    repository, project_id, state, _ = env
    _add_drafts(state)
    capture = service.capture_checkpoint(state, _origin())
    receipt = service.save_checkpoint(capture, project_id=project_id, request_id=str(uuid4()))
    prepared = service.prepare_checkpoint_restore(repository.load(receipt.artifact_id))
    service.clear_authoring_draft_state(state)
    generation = (project_id, "run_restored")
    state["active_run_id"] = "run_restored"
    service.retain_authoring_envelope(state, prepared, generation=generation)
    # The first Original render seeds an unlocked role payload with defaults.
    state["llm_payload_descriptor_sim_engine_agent_responder"] = {"provider": "ollama", "model": "default"}
    service.observe_retained_baseline(state)
    state["sim_loop_agent_type"] = "typed in original"  # a later explicit edit
    service.observe_retained_baseline(state)  # later runs never move the baseline
    dropped = service.activate_retained_authoring_envelope(
        state, generation=generation, active_run_id="run_restored")
    assert "llm_models" not in dropped and "execution" in dropped
    assert state["llm_payload_descriptor_sim_engine_agent_responder"]["model"] == "z-ai/glm-5.2"
    assert state["sim_loop_agent_type"] == "typed in original"


def test_capture_records_generation_after_serializer_binds_first_run(env):
    repository, project_id, state, bindings = env
    state["active_run_id"] = None
    original = bindings.repository

    def serialize():
        state["active_run_id"] = "first_run"  # _ensure_active_run_id behaviour
        return ArtifactSnapshot(source_run_id="first_run", status="draft", **_sections(state))

    contract.bind_checkpoint_interface(contract.CheckpointBindings(
        repository=original, serialize_applied=serialize,
        blocked_reason=lambda project_id: None,
        generation=lambda s: (s.get("active_simulation_project_id"), s.get("active_run_id")),
    ))
    capture = service.capture_checkpoint(state, _origin())
    assert capture.generation == (project_id, "first_run")


# Widget capture and restoration

from simulation_engine.interface_designs.authoring_checkpoint_adapters import (  # noqa: E402
    ADAPTERS_BY_OWNER,
    RestoreContext,
    restore_editing_context,
    snapshot_identity,
)

_SUFFIX = "sim_engine_agent_task_planner"


def _llm_state(**widgets):
    payload = {"provider": "openrouter", "model": "z-ai/glm-5.2", "timeout": 120,
               "request_kwargs": {"max_tokens": 4096, "reasoning_effort": "off"},
               "concurrent_requests": 1, "api_key_status": "available"}
    applied = {k: v for k, v in payload.items()}
    config = {"schema_version": "simulation_engine_llm_configuration.v2", "all_locked": False,
              "generator": {"planner": None, "responder": None, "tool": None},
              "agent": {"task_planner": applied}}
    return {"sim_engine_llm_configuration": config,
            f"llm_payload_descriptor_{_SUFFIX}": dict(payload),
            "api_key_openrouter_" + _SUFFIX: "sk-never", **widgets}


def test_llm_reasoning_toggle_changed_in_the_click_interaction_is_captured():
    adapter = ADAPTERS_BY_OWNER["llm_models"]
    toggle = f"reasoning_toggle_openrouter_z_ai_glm_5_2_{_SUFFIX}"
    # Payload still says "off" (not rebuilt yet); the widget already says on.
    captured = adapter.capture(_llm_state(**{toggle: True}))
    assert captured["agent.task_planner"]["widgets"][toggle] is True
    # Unchanged toggle: the role equals its applied descriptor, nothing to save.
    assert adapter.capture(_llm_state(**{toggle: False})) == {}
    select = f"reasoning_openrouter_z_ai_glm_5_2_{_SUFFIX}"
    assert "agent.task_planner" in adapter.capture(_llm_state(**{select: "high"}))
    text = json.dumps(adapter.capture(_llm_state(**{toggle: True})))
    assert "sk-never" not in text and "api_key" not in text


def test_llm_optional_parameter_switch_is_captured_and_restored():
    adapter = ADAPTERS_BY_OWNER["llm_models"]
    enabled = f"param_openrouter_z_ai_glm_5_2_on_top_p_{_SUFFIX}_enabled"
    budget = f"param_openrouter_z_ai_glm_5_2_on_reasoning_max_tokens_{_SUFFIX}_enabled"
    captured = adapter.capture(_llm_state(**{enabled: True}))
    widgets = captured["agent.task_planner"]["widgets"]
    assert widgets[enabled] is True
    # "reasoning_max_tokens" is not mistaken for the present "max_tokens".
    assert "agent.task_planner" in adapter.capture(_llm_state(**{budget: True}))
    # Switched off and absent from the payload: consistent, not a draft.
    assert adapter.capture(_llm_state(**{enabled: False})) == {}
    ctx = RestoreContext(sections={}, identity=snapshot_identity({}))
    patch = adapter.restore(json.loads(json.dumps(captured)), ctx)
    assert patch[enabled] is True
    assert "api_key_status" not in patch[f"llm_payload_descriptor_{_SUFFIX}"]
    assert not any("api_key" in key and "status" not in key for key in patch)


class _Topology:
    def __init__(self, visible, collapsed):
        self.visible_layer_ids = set(visible)
        self.collapsed_by_layer = collapsed


def _layer_state(**values):
    state = {"layer_": _layers(), "collapsed_by_layer": {0: {"cluster_1"}},
             "interface_plotly_topology_state": _Topology({0}, {0: {"cluster_1"}})}
    state.update({f"interface_plotly_topology_{k}": v for k, v in values.items()})
    return state


def test_layer_view_matches_applied_view_are_not_drafts():
    adapter = ADAPTERS_BY_OWNER["layer_view"]
    assert adapter.capture(_layer_state(visible_layers_widget=[0], hide_clusters=["cluster_1"])) == {}
    diverged = adapter.capture(_layer_state(visible_layers_widget=[0, 1], hide_clusters=[]))
    assert diverged == {"interface_plotly_topology_visible_layers_widget": [0, 1],
                        "interface_plotly_topology_hide_clusters": []}


def test_layer_view_empty_applied_visibility_is_not_replaced_with_all_layers():
    state = _layer_state(visible_layers_widget=[], hide_clusters=["cluster_1"])
    state["interface_plotly_topology_state"].visible_layer_ids = set()
    assert ADAPTERS_BY_OWNER["layer_view"].capture(state) == {}
    state["interface_plotly_topology_visible_layers_widget"] = [0]
    assert ADAPTERS_BY_OWNER["layer_view"].capture(state) == {
        "interface_plotly_topology_visible_layers_widget": [0]
    }


def test_spawn_layer_picker_round_trips_as_context_and_is_validated(env):
    _, _, state, _ = env
    state["abm_spawn_selected_layer_id"] = 1
    capture = service.capture_checkpoint(state, _origin("Spawn & Colour"))
    assert not capture.includes_drafts  # context only, not an unfinished edit
    assert capture.editing_context["view"]["abm_spawn_selected_layer_id"] == 1
    sections = _sections(state)
    ctx = RestoreContext(sections=sections, identity=snapshot_identity(sections))
    assert restore_editing_context(capture.editing_context, ctx)["abm_spawn_selected_layer_id"] == 1
    stale = deepcopy(dict(capture.editing_context))
    stale["view"] = {"abm_spawn_selected_layer_id": 9}
    ctx = RestoreContext(sections=sections, identity=snapshot_identity(sections))
    assert "abm_spawn_selected_layer_id" not in restore_editing_context(stale, ctx)
    # A context fallback is not a lost unfinished edit.
    assert ctx.dropped == []
    stale["view"] = {"abm_spawn_selected_layer_id": None}
    assert "abm_spawn_selected_layer_id" not in restore_editing_context(stale, ctx)


def test_execution_order_tags_hook_does_not_create_execution_drafts(env):
    """The sim_loop_config hook folds tags into the working order only."""
    from simulation_engine.interface_designs import sim_loop_config

    _, _, state, _ = env
    contract.register_draft_sync_hook("execution_order_tags", sim_loop_config._sync_sim_loop_tags_for_checkpoint)
    state.update({"sim_loop_tags_version": 2, "sim_loop_locked": False,
                  "sim_loop_tags_input_2": ["agent:fixture", "generator:gen_1"]})
    capture = service.capture_checkpoint(state, _origin())
    assert capture.drafts["execution"] == {}
    assert not capture.includes_drafts
    assert capture.snapshot.simulation_loop["sim_loop_ordered_tags"] == ["agent:fixture", "generator:gen_1"]
