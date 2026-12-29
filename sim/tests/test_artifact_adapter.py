from __future__ import annotations

from copy import deepcopy

import pytest

from simulation_artifacts import ArtifactRepository
from simulation_engine.interface_designs.artifact_adapter import (
    build_artifact_snapshot,
    clear_project_workspace,
    replace_session_state_transactionally,
)


def _snapshot(**overrides):
    values = {
        "source_run_id": "run_test",
        "ready": False,
        "topology": {},
        "abm": {},
        "lifecycle": {},
        "exposure": {},
        "llm_configuration": {},
        "simulation_loop": {},
        "ui_context": {},
    }
    values.update(overrides)
    return build_artifact_snapshot(**values)


def test_snapshot_sanitizes_credentials_but_preserves_api_key_status() -> None:
    snapshot = _snapshot(
        llm_configuration={
            "api_key": "secret",
            "nested": {
                "apikey": "secret-two",
                "api_key_status": "available",
                "request_kwargs": {"max_tokens": 512},
            },
        }
    )

    assert "api_key" not in snapshot.llm_configuration
    assert "apikey" not in snapshot.llm_configuration["nested"]
    assert snapshot.llm_configuration["nested"]["api_key_status"] == "available"
    assert snapshot.llm_configuration["nested"]["request_kwargs"] == {
        "max_tokens": 512
    }


def test_saved_snapshot_never_contains_provider_credentials(tmp_path) -> None:
    snapshot = _snapshot(
        topology={
            "layers": [
                {
                    "layer_id": 1,
                    "nodes": [],
                    "edges": [],
                    "node_form": {},
                    "cluster_membership": {},
                    "cluster_form": {},
                    "layer_kind": "manual",
                    "layer_key": "layer-1",
                    "layer_label": "Layer 1",
                    "edge_metadata": {},
                    "layer_meta": {},
                }
            ],
            "agent_descriptors": {},
            "generator_descriptors": {},
            "element_import_context": {},
            "collapsed_by_layer": {},
            "cluster_hub_positions_by_layer": {},
            "network_locked": False,
        },
        abm={
            "grid_size_selection": [100, 10],
            "simulation_type_selection": "Bushfires",
            "grid_lock": False,
            "locked_grid_size": None,
            "locked_subgrid_size": None,
            "locked_simulation_type": None,
            "decision_points": [],
            "dp_colors": {},
            "dp_is_saved": {},
            "abm_design_locked": False,
            "abm_authoring_mode": "manual",
            "locked_abm_payload": None,
            "spawn_state": {
                "schema_version": 2,
                "locked": False,
                "seed": 42,
                "layer_drafts": {},
                "saved_layer_configs": {},
                "initial_positions": {},
                "required_cell_capacity": None,
                "shape_cells_by_layer": {},
                "shape_agent_ids_by_layer": {},
                "selected_layer_id": None,
                "preview_scope": "selected",
            },
            "spread_state": {
                "spread_abm_crawl_colors_ordered": [],
                "spread_abm_crawl_colors_widget": [],
                "spread_abm_grid_cache": [],
                "spread_abm_seed_state": {},
                "spread_abm_selected_subgrid": None,
                "spread_abm_selected_state": None,
                "spread_abm_preview_decision_point": None,
                "spread_abm_seed_value": None,
                "spread_abm_gif_fps": None,
                "spread_abm_gif_dpi": None,
                "spread_abm_module_params": {},
                "spread_abm_transition_delays": {},
                "spread_abm_transition_probabilities": {},
                "spread_abm_transition_thresholds": {},
            },
        },
        lifecycle={
            "lifecycle_locked": False,
            "lifecycle_locked_payload": None,
            "lifecycle_rule_rows": [],
            "lifecycle_rule_source_signature": [],
        },
        exposure={
            "exposure_locked": False,
            "exposure_policy_selections": {},
            "exposure_locked_payload": None,
            "exposure_source_signature": None,
        },
        llm_configuration={
            "schema_version": "simulation_engine_llm_configuration.v2",
            "generator": {
                "planner": None,
                "responder": None,
                "tool": None,
            },
            "agent": {
                "task_planner": None,
                "decomposition": None,
                "responder": None,
                "summary": None,
                "tool_planner": None,
                "tool_execution": None,
            },
            "all_locked": False,
            "provider_password": "must-not-persist",
        },
        simulation_loop={
            "sim_loop_locked": False,
            "sim_loop_ordered_tags": [],
            "locked_execution_plan": None,
            "conditional_execution_rows": [],
            "locked_conditional_execution": {"flows": []},
            "locked_decision_point_hooks": {},
        },
        ui_context={"active_layer_idx": 0},
    )
    repository = ArtifactRepository(tmp_path / "runtime_data")
    project = repository.create_project("Test Project")
    record = repository.save(
        snapshot,
        project_id=project.project_id,
        name="Sanitized Artifact",
    )
    text = record.path.read_text(encoding="utf-8")

    assert "must-not-persist" not in text
    assert "provider_password" not in text


def test_transaction_replaces_only_managed_design_state() -> None:
    state = {
        "layer_": ["old"],
        "loaded_project_network_source": {"project_id": "old"},
        "interface_plotly_topology_hide_clusters_1": ["old-cluster"],
        "spread_abm_result": object(),
        "unrelated_user_preference": {"keep": True},
    }

    replace_session_state_transactionally(
        state,
        {"layer_": ["new"], "active_run_id": "run_new"},
        finalize=lambda: state.update({"signaling_payload_batch": ["rebuilt"]}),
    )

    assert state["layer_"] == ["new"]
    assert state["active_run_id"] == "run_new"
    assert state["signaling_payload_batch"] == ["rebuilt"]
    assert "spread_abm_result" not in state
    assert "loaded_project_network_source" not in state
    assert "interface_plotly_topology_hide_clusters_1" not in state
    assert state["unrelated_user_preference"] == {"keep": True}


def test_project_reset_clears_design_locks_pending_actions_and_run_caches() -> None:
    state = dict.fromkeys((
        "layer_", "flow_state", "agent_descriptors", "generator_descriptors",
        "is_network_locked", "loaded_project_network_source", "llm_locked",
        "provider_locked_sim_engine_shared_provider", "abm_design_locked",
        "spread_abm_result", "lifecycle_locked", "exposure_locked",
        "sim_loop_locked", "locked_execution_plan", "last_loaded_artifact_id",
        "pending_simulation_artifact_load", "artifact_catalog_selector",
        "simulation_last_run_report", "simulation_headless_attempt_id",
        "simulation_headless_terminal_rerun_key", "simulation_headless_report_cache_key",
        "simulation_response_preview:project:attempt", "project_network_selector",
        "element_settings_selected_element_id", "element_identity_drafts",
        "_cluster_prompt_editor_draft", "cluster_prompt_page_status_agent_planner",
        "interface_plotly_topology_state", "topology_sequence_diagram_view",
        "_simulation_configuration_action", "_configuration_upstream_rendered_signature",
        "_simulation_artifact_summary_cache", "_simulation_project_panel_refresh_requested",
    ), "old-project-state")
    preserved = {
        "api_key_openai_sim_engine_shared_provider": "test-only-credential",
        "active_simulation_project_id": "first",
        "simulation_project_selector": "second",
        "unrelated_user_preference": True,
    }
    state.update(preserved)
    clear_project_workspace(state)
    assert state == preserved


def test_transaction_rolls_back_every_change_when_finalize_fails() -> None:
    old_layer = object()
    state = {
        "layer_": [old_layer],
        "active_run_id": "run_old",
        "unrelated_user_preference": {"keep": True},
    }
    previous = deepcopy(state)
    previous["layer_"] = [old_layer]

    def fail_after_partial_commit() -> None:
        state["signaling_payload_batch"] = ["partial"]
        raise ValueError("exposure compilation failed")

    with pytest.raises(ValueError, match="exposure compilation failed"):
        replace_session_state_transactionally(
            state,
            {"layer_": ["new"], "active_run_id": "run_new"},
            finalize=fail_after_partial_commit,
        )

    assert state == previous
    assert state["layer_"][0] is old_layer


@pytest.mark.parametrize(
    "failure",
    [
        "Exposure compilation failed",
        "LLM restoration failed",
        "canvas mounting failed",
    ],
)
def test_transaction_rolls_back_each_finalize_stage(failure: str) -> None:
    state = {"layer_": ["old"], "active_run_id": "run_old", "keep": 1}
    previous = dict(state)

    def fail() -> None:
        state["signaling_payload_batch"] = ["partial"]
        raise ValueError(failure)

    with pytest.raises(ValueError, match=failure):
        replace_session_state_transactionally(
            state,
            {"layer_": ["new"], "active_run_id": "run_new"},
            finalize=fail,
        )
    assert state == previous


def test_transaction_rolls_back_an_injected_commit_failure() -> None:
    class OneShotFailingState(dict):
        armed = False

        def __setitem__(self, key, value):
            if self.armed and key == "active_run_id":
                self.armed = False
                raise RuntimeError("commit failed")
            super().__setitem__(key, value)

    state = OneShotFailingState(
        {"layer_": ["old"], "active_run_id": "run_old", "keep": 1}
    )
    previous = dict(state)
    state.armed = True

    with pytest.raises(RuntimeError, match="commit failed"):
        replace_session_state_transactionally(
            state,
            {"layer_": ["new"], "active_run_id": "run_new"},
            finalize=lambda: None,
        )
    assert state == previous
