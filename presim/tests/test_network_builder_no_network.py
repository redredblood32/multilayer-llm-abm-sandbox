"""Regression coverage for the standalone population path and skipped scopes."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from unittest import mock

import pytest
from streamlit.testing.v1 import AppTest
from shared_json_io import load_json

from pre_simulation.network_builder import interface_network_toolbox as ui
from pre_simulation.network_builder.headless import api
from pre_simulation.network_builder.headless.models import NetworkRunRequest
from pre_simulation.network_builder.runtime import execution_runtime as runtime
from pre_simulation.network_builder.runtime import network_sandbox_v0_0001 as sandbox_module
from pre_simulation.network_builder.runtime.progress_projection import progress_context
from pre_simulation.shared.contracts.agent_grounding_contract import build_agent_grounding_manifest
from pre_simulation.shared.project_manager import PreSimulationProjectStore
from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json


class SessionState(dict):
    def __getattr__(self, name):
        return self[name]

    def __setattr__(self, name, value):
        self[name] = value


def manifest(types=("A", "B"), count=2):
    return build_agent_grounding_manifest(
        run_id="standalone-test", producer_stage="memory_pathway",
        agents=[{
            "source_profile_id": index + 11,
            "element_id": f"agent-person-{index}",
            "agent_type": types[index % len(types)],
            "profile": {"age": index + 20, "region": "North"},
            "pathways": [{"kind": "edge", "source_var": "age", "target_var": "region",
                          "mechanism": "Test pathway", "group_size": 2}],
        } for index in range(count)],
    )


def request(types=("A", "B"), count=2, cross=None):
    grounding = manifest(types, count)
    return NetworkRunRequest(
        source_manifest=grounding,
        source={"subsystem": "external", "manifest_fingerprint": grounding["manifest_fingerprint"]},
        llm_descriptor=None,
        design={"schema_version": "pre_simulation_network_design.v2", "movement": {},
                "contract_assignments": {name: {"name": "no_network"} for name in types},
                "inter_layer_orders": {"orders": cross or []}},
    )


def state_for(req):
    return SessionState(
        network_csv_validation=ui.eval_uploaded_grounding_manifest(ui._ProjectGroundingUpload(
            json.dumps(req.source_manifest).encode(), "agents.json")),
        network_csv_locked=True, network_prompts_locked=True,
        network_contract_assignments=copy.deepcopy(req.design["contract_assignments"]),
        network_movement_config=copy.deepcopy(req.design["movement"]),
        network_movement_locked=True,
        network_inter_layer_orders_config=copy.deepcopy(req.design["inter_layer_orders"]),
        network_inter_layer_orders_locked=True,
        network_input_source_kind="manual",
    )


@pytest.mark.parametrize("cross", [[], [{"order_id": "empty", "bottom_layer_id": "A",
    "top_layer_id": "B", "connection_contract": {"name": "no_network"}}]])
def test_standalone_never_moves_encounters_or_calls_llm(cross):
    req = request(count=500, cross=cross)  # Deliberately exceeds movement grid capacity.
    with (
        mock.patch.object(sandbox_module.NetworkSandbox, "run_movement", side_effect=AssertionError("movement")),
        mock.patch.object(sandbox_module.InterLayerOrderExecutor, "_initialize_movement_runtimes", side_effect=AssertionError("cross movement")),
        mock.patch.object(sandbox_module.InterLayerOrderExecutor, "_detect_bottom_to_top_encounters", side_effect=AssertionError("encounters")),
        mock.patch.object(runtime, "build_network_sandbox_llm_callable", side_effect=AssertionError("LLM")),
    ):
        computed = runtime.run_network_request(req.to_dict())
    result = computed["result"]
    assert computed["metadata"]["connection_mode"] == "none"
    assert computed["metadata"]["steps_taken"] == 0
    assert computed["metadata"]["met_pair_count"] == 0
    assert computed["metadata"]["llm_request_count"] == 0
    for layer in result.isolated_layer_results:
        assert layer.steps_taken == 0
        assert layer.meeting_graph.number_of_edges() == 0
        assert layer.meetings == []
    assert len(result.inter_layer_results) == len(cross)
    for order in result.inter_layer_results:
        assert order.steps_taken == 0
        assert order.encounters == []
        assert len(order.agent_metadata) == 500
    assert not progress_context(req.to_dict())["within_llm_required"]
    assert not progress_context(req.to_dict())["between_llm_required"]


def test_cross_only_and_mixed_types_execute_only_active_scopes():
    cross = [{"order_id": "active", "bottom_layer_id": "A", "top_layer_id": "B",
              "connection_contract": {"name": "no_llm"}}]
    req = request(cross=cross).to_dict()
    req["design"]["movement"] = {**runtime.default_movement_config(), "max_steps": 0, "seed": 7}
    original = sandbox_module.NetworkSandbox.run_movement
    calls = []

    def movement(self, *args, **kwargs):
        calls.extend(kwargs["participating_types"])
        return original(self, *args, **kwargs)

    with mock.patch.object(sandbox_module.NetworkSandbox, "run_movement", movement):
        cross_only = runtime.run_network_request(req)
        assert calls == []
        assert cross_only["metadata"]["connection_mode"] == "encounter_directed"
        assert len(cross_only["result"].inter_layer_results) == 1
        assert set(cross_only["result"].inter_layer_results[0].agent_metadata) == {11, 12}
        req["design"]["contract_assignments"]["B"] = {"name": "no_llm"}
        mixed = runtime.run_network_request(req)
        assert calls == ["B"]
    assert mixed["result"].isolated_layer_results[0].metadata["connection_mode"] == "none"
    with mock.patch.object(ui.st, "session_state", state_for(NetworkRunRequest.from_dict(req))):
        items = ui._build_review_results_items(mixed["result"], req["design"]["movement"])
    assert len(items) == 3


def test_cross_review_preserves_source_order_and_recognises_legacy_results():
    cross = [{"order_id": "ba", "bottom_layer_id": "B", "top_layer_id": "A",
              "connection_contract": {"name": "no_llm"}}]
    req = request(cross=cross).to_dict()
    req["design"]["movement"] = {**runtime.default_movement_config(), "grid_size": 2, "max_steps": 0}
    order = runtime.run_network_request(req)["result"].inter_layer_results[0]
    item = ui._build_cross_layer_review_item(order_result=order, sequence_index=1)
    assert not item["uses_llm"]
    assert item["connection_badge"] == "Source → target"
    assert item["network_edge_pairs"] == [(12, 11)]
    assert len(item["dynamic_edge_timeline"]) == len(order.movement_history) + 1
    assert [(e["source_id"], e["target_id"]) for e in item["dynamic_edge_timeline"][-1]] == [(12, 11)]
    assert "source → target" in ui._between_type_order_rows(cross)[0]["Connection rule"]
    assert "both directions" in ui.CONNECTION_CONTRACT_LABELS["no_llm"]

    order.metadata["connection_mode"] = "encounter_bidirectional"
    order.directed_graph.add_edge(11, 12)
    legacy = ui._build_cross_layer_review_item(order_result=order, sequence_index=1)
    assert not legacy["uses_llm"]
    assert legacy["connection_badge"] == "Connections in both directions"
    assert "Connections: 2" in legacy["detail_lines"]


def test_export_preserves_grounding_and_imports_into_simulation_engine():
    req = request()
    computed = runtime.run_network_request(req.to_dict())
    payload = runtime.build_unified_payload(computed["result"], computed["metadata"], req.source_manifest)
    assert payload["meta"]["schema_version"] == "simulation_network_handoff.v2"
    assert payload["meta"]["population_fingerprint"] == req.source_manifest["population_fingerprint"]
    assert payload["meta"]["grounding_manifest_fingerprint"] == req.source_manifest["manifest_fingerprint"]
    assert payload["cross_layers"] == []
    nodes = {node["element_id"]: node for layer in payload["isolated_layers"] for node in layer["network"]["standalone_nodes"]}
    for agent in req.source_manifest["agents"]:
        node = nodes[agent["element_id"]]
        assert node["profile"] == agent["profile"]
        assert node["pathways"] == agent["pathways"]
        assert node["agent_type"] == agent["agent_type"]
    second = runtime.run_network_request(req.to_dict())
    assert payload == runtime.build_unified_payload(second["result"], second["metadata"], req.source_manifest)

    sim_root = str(Path(__file__).resolve().parents[2] / "sim")
    with mock.patch.object(sys, "path", [sim_root, *sys.path]):
        from simulation_engine.interface_designs.cross_layer_plotly_editor import from_unified_network_json
        imported = from_unified_network_json(payload)
    assert len(imported.layer_) == 2
    assert sum(len(layer.edges) for layer in imported.layer_) == 0
    for agent in req.source_manifest["agents"]:
        descriptor = imported.agent_descriptors[agent["element_id"]]
        assert descriptor["profile"] == agent["profile"]
        assert descriptor["pathways"] == agent["pathways"]


def test_export_publishes_saves_and_supersedes_old_worker(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.ensure_default_project()
    req = request()
    state = state_for(req)
    state.network_headless_attempt_id = "old-attempt"
    state.network_headless_committed_unified_path = str(tmp_path / "obsolete.json")
    old_pointer = store.builder_paths(project.project_id, "network_builder").builder_dir / "runtime" / "active_run.json"
    atomic_write_json(old_pointer, {"project_id": project.project_id, "attempt_id": "old-attempt"})
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    with (
        mock.patch.object(ui.st, "session_state", state),
        mock.patch.object(ui, "_network_project_context", return_value=(store, project)),
        mock.patch.object(ui, "_repo_root_path", return_value=tmp_path),
        mock.patch.object(ui, "_ensure_network_result_dir", return_value=legacy),
        mock.patch.object(api, "launch_network_worker", side_effect=AssertionError("worker launch")),
        mock.patch.object(sandbox_module.NetworkSandbox, "run_movement", side_effect=AssertionError("movement")),
    ):
        paths = ui._export_standalone_population()
        assert store.load_project(project.project_id).execution_lock is None
        assert api.read_active_network_run_id(store, project.project_id) is None
        exported = api.read_network_export(store, project.project_id)
        assert exported["export_only_request"]["design"] == req.design
        assert all(str(path).endswith(".json.gz") for path in paths.values())
        payloads = [load_json(Path(path), expected_type=dict) for path in paths.values()]
        assert payloads[0] == payloads[1] == payloads[2]
        assert state.network_project_publication["unified_network_json"].endswith(
            ".json.gz"
        )
        published = load_json(
            Path(state.network_project_publication["unified_network_json"]),
            expected_type=dict,
        )
        assert published == payloads[0]
        state.clear()
        ui._restore_network_request_configuration(exported["export_only_request"])
        assert ui._network_export_only()
        assert state.network_inter_layer_orders_locked


def test_export_does_not_write_while_another_execution_owns_project(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.ensure_default_project()
    token = store.acquire_execution(project.project_id, "network_builder")
    with (
        mock.patch.object(ui.st, "session_state", state_for(request())),
        mock.patch.object(ui, "_network_project_context", return_value=(store, project)),
        mock.patch.object(ui, "_network_headless_request_from_locked_state") as freeze,
    ):
        with pytest.raises(Exception, match="already running"):
            ui._export_standalone_population()
        freeze.assert_not_called()
    assert store.load_project(project.project_id).execution_lock["token"] == token


def app(types=("A", "B"), assignments=None):
    req = request(types=types)
    rules = assignments or req.design["contract_assignments"]
    script = f'''
import json
from pre_simulation.network_builder import interface_network_toolbox as ui
ui.ensure_llm_session_state()
if not ui.st.session_state.get("test_initialized"):
    ui.st.session_state.test_initialized = True
    ui.st.session_state.network_csv_validation = ui.eval_uploaded_grounding_manifest(
        ui._ProjectGroundingUpload(json.dumps({req.source_manifest!r}).encode(), "agents.json"))
    ui.st.session_state.network_csv_locked = True
    ui.st.session_state.network_contract_assignments = {rules!r}
    ui.st.session_state.network_prompts_locked = True
ui.render_network_prompt_workbench()
ui.render_network_movement_config()
ui.render_network_inter_layer_orders_config()
'''
    result = AppTest.from_string(script, default_timeout=20).run()
    assert not result.exception
    return result


@pytest.mark.parametrize("types", [("A",), ("A", "B")])
def test_ui_skips_movement_and_build_and_shows_existing_export(types):
    at = app(types)
    assert not at.number_input
    assert not at.selectbox
    labels = [button.label for button in at.button]
    assert "Lock movement" not in labels
    assert "Continue without between-type connections" in labels
    next(button for button in at.button if button.label == "Continue without between-type connections").click().run()
    assert not at.exception
    assert "Build network" not in [button.label for button in at.button]
    export = next(button for button in at.button if button.label == "Export to Simulation Engine")
    assert not export.disabled
    at.run()
    assert not at.exception
    assert not at.number_input


def test_ui_mixed_types_only_show_active_movement():
    with mock.patch.object(ui, "_render_movement_module_media_row"):
        at = app(assignments={"A": {"name": "no_network"}, "B": {"name": "no_llm"}})
    keys = [select.key for select in at.selectbox]
    assert "movement_module_select_A" not in keys
    assert "movement_module_select_B" in keys
    assert at.session_state.network_preview_payload["layer_order"] == ["B"]


def test_unsaved_cross_editor_does_not_change_export_mode():
    at = app()
    next(button for button in at.button if button.label == "Add connection").click().run()
    assert not at.exception
    assert "Source" in [select.label for select in at.selectbox]
    # Default draft is an LLM rule, but it has not been saved.
    next(button for button in at.button if button.label == "Continue without between-type connections").click().run()
    assert not at.exception
    assert "Export to Simulation Engine" in [button.label for button in at.button]
    assert "Build network" not in [button.label for button in at.button]
    assert not at.number_input


def test_rule_edit_clears_previous_result_and_committed_export():
    state = state_for(request())
    state.network_headless_attempt_id = "old-attempt"
    state.network_run_result = object()
    state.network_headless_committed_unified_path = "old.json"
    with mock.patch.object(ui.st, "session_state", state):
        ui._reset_network_movement_state()
    assert state.network_run_result is None
    assert state.network_headless_committed_unified_path is None
    assert state.network_headless_ignored_attempt_id == "old-attempt"
    assert not state.network_inter_layer_orders_locked


@pytest.mark.parametrize("rule", ["no_llm", "homophily", "no_network"])
def test_saved_cross_rule_controls_build_and_llm_requirements(rule):
    at = app()
    next(button for button in at.button if button.label == "Add connection").click().run()
    contract = next(select for select in at.selectbox if select.label == "Connection rule")
    contract.select(rule).run()
    assert not at.exception
    if rule == "no_network":
        assert not at.number_input
        assert not any("movement" in select.label.lower() for select in at.selectbox)
    else:
        assert "World and zone size" in [select.label for select in at.selectbox]
    next(button for button in at.button if button.label == "Save connection").click().run()
    assert not at.exception
    next(button for button in at.button if button.label == "Lock between-type connections").click()
    # Avoid project access for the normal build UI; test its preflight and dispatch independently.
    with mock.patch.object(ui, "_render_network_run_preflight_summary"), mock.patch.object(ui, "_network_project_context", return_value=(mock.Mock(), mock.Mock(project_id="1"))), mock.patch.object(ui, "read_active_network_run_id", return_value=None):
        at.run()
    assert not at.exception
    labels = [button.label for button in at.button]
    if rule == "no_network":
        assert "Export to Simulation Engine" in labels
        assert "Build network" not in labels
    else:
        build = next(button for button in at.button if button.label == "Build network")
        assert build.disabled == (rule == "homophily")
    assert "Lock movement" not in labels


def test_export_failure_releases_lock_without_replacing_old_attempt(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.ensure_default_project()
    state = state_for(request())
    pointer = store.builder_paths(project.project_id, "network_builder").builder_dir / "runtime" / "active_run.json"
    atomic_write_json(pointer, {"project_id": project.project_id, "attempt_id": "old-attempt"})
    with (
        mock.patch.object(ui.st, "session_state", state),
        mock.patch.object(ui, "_network_project_context", return_value=(store, project)),
        mock.patch.object(ui, "_publish_network_project_result", side_effect=OSError("export failed")),
    ):
        with pytest.raises(OSError, match="export failed"):
            ui._export_standalone_population()
    assert store.load_project(project.project_id).execution_lock is None
    assert api.read_active_network_run_id(store, project.project_id) == "old-attempt"


def test_workspace_does_not_restore_ignored_attempt(tmp_path):
    store = PreSimulationProjectStore(tmp_path / "projects")
    project = store.ensure_default_project()
    state = state_for(request())
    state.network_headless_attempt_id = "old-attempt"
    state.network_headless_ignored_attempt_id = "old-attempt"
    with (
        mock.patch.object(ui.st, "session_state", state),
        mock.patch.object(ui, "_network_project_context", return_value=(store, project)),
        mock.patch.object(ui, "read_active_network_run_id", return_value="old-attempt"),
        mock.patch.object(ui, "read_network_run_view") as restore,
        mock.patch.object(ui, "_ensure_network_result_dir", return_value=tmp_path),
        mock.patch.object(ui, "render_upload_network_data"),
        mock.patch.object(ui, "render_network_prompt_workbench"),
        mock.patch.object(ui, "render_network_movement_config"),
        mock.patch.object(ui, "render_network_inter_layer_orders_config"),
    ):
        ui.render_project_workspace()
    restore.assert_not_called()
    assert state.network_contract_assignments == request().design["contract_assignments"]
