"""Coordinator integration: real button → real service → real restore.

Every scenario drives the production page (FragmentAppTest) with temporary
project/artifact storage; simulation dispatch is stubbed to fail loudly.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from simulation_artifacts import ArtifactRepository
from simulation_engine.interface_designs import checkpoint_action_view as cav
from tests.test_dashboard_topology_integration import button
from tests.test_dashboard_workflow_integration import (  # noqa: F401
    advance_to_policies, lock_spawn, workflow_app,
)

PAGE_BUTTON = cav.BUTTON_KEYS[cav.SURFACE_PAGE]
APPLIED_KEYS = (
    "is_network_locked", "grid_lock", "abm_design_locked", "locked_abm_payload",
    "lifecycle_locked", "lifecycle_locked_payload", "exposure_locked",
    "exposure_locked_payload", "sim_engine_llm_configuration", "llm_locked",
    "sim_loop_locked", "sim_loop_ordered_tags", "locked_execution_plan",
    "conditional_execution_rows", "locked_conditional_execution",
    "locked_decision_point_hooks", "agent_descriptors", "generator_descriptors",
)


TOASTS = []


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    TOASTS.clear()
    original_toast = cav.toast_success

    def recorded_toast(message):
        TOASTS.append(message)
        return original_toast(message)

    monkeypatch.setattr(cav, "toast_success", recorded_toast)
    monkeypatch.setenv("SIMULATION_CONTINUATION_STORE_ROOT", str(tmp_path / "continuation"))
    monkeypatch.setattr(
        "simulation_engine.headless.start_simulation_run",
        lambda *args, **kwargs: pytest.fail("A checkpoint must never launch a simulation"),
    )


def repository(app):
    return ArtifactRepository(Path(app.session_state["_test_runtime_root"]))


def applied(app):
    return {key: deepcopy(app.session_state[key]) for key in APPLIED_KEYS}


def checkpoints(repo, project_id):
    records = repo.discover(project_id).records
    return sorted((r for r in records if r.schema_version == 2),
                  key=lambda r: r.checkpoint_sequence)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def click_checkpoint(app):
    app.button(key=PAGE_BUTTON).click().run()
    assert not app.exception, app.exception


def restore(app, artifact_id):
    button(app, "Layer view").click().run()
    button(app, "Project & artefacts").click().run()
    app.selectbox(key="artifact_catalog_selector").set_value(artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception and not app.error
    assert app.session_state["last_loaded_artifact_id"] == artifact_id


@pytest.mark.parametrize('provider,model,mode,required_fields', [
    ('OpenRouter', 'nousresearch/hermes-4-405b', 'on', {'final_answer_boundary'}),
    ('Ollama', 'qwen3.8:27b', 'xhigh', {'top_k', 'min_p', 'repetition_penalty'}),
    ('OpenRouter', 'qwen/qwen3.8-flash', 'on', {'reasoning_max_tokens'}),
])
def test_locked_new_model_settings_checkpoint_and_restore_on_llm_page(
    workflow_app, tmp_path, monkeypatch, provider, model, mode, required_fields,
):
    from simulation_engine.interface_designs import llm_workspace_view as llm
    from simulation_engine.llm import llm_config_panel_sim_engine as panel

    def offline(*args, **kwargs):
        raise AssertionError('Live provider network is forbidden in checkpoint tests')

    monkeypatch.setattr('requests.sessions.Session.request', offline)
    monkeypatch.setattr(panel, '_test_ollama_connection', lambda *args: (True, 'Fixture model metadata'))
    # workflow_app binds CONFIG_DIR to this test's temporary provider store.
    panel.CONFIG_DIR.relative_to(tmp_path)
    (panel.CONFIG_DIR / 'openrouter.json').write_text('{"apikey":"fixture-key"}')
    app = workflow_app
    app.session_state['_test_runtime_root'] = str(tmp_path / 'runtime')
    lock_spawn(app)
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    button(app, 'LLM Models').click().run()
    ns = panel.AGENT_NAMESPACES['task_planner']
    app.selectbox(key=panel._key('provider_selectbox', ns)).set_value(provider).run()
    app.selectbox(key=panel._key('model_selectbox', ns)).set_value(model).run()
    if 'reasoning_max_tokens' in required_fields:
        budget = panel._qwen_parameter_key(ns, provider.lower(), model, mode, 'reasoning_max_tokens')
        app.selectbox(key=budget + '_mode').set_value('Custom').run()
        app.number_input(key=budget).set_value(1024).run()
    assert not app.exception
    app.button(key='preview_llm_lock_agent').click().run()
    assert not app.exception and app.session_state['llm_locked']
    bundle = deepcopy(app.session_state['sim_engine_llm_configuration'])
    assert required_fields <= set(bundle['agent']['task_planner']['request_kwargs'])
    app.radio(key='preview_llm_role').set_value('agent.summary').run()
    before = applied(app)
    click_checkpoint(app)
    assert app.session_state[cav.CHECKPOINT_REQUEST_KEY]['status'] == cav.STATUS_COMMITTED
    assert applied(app) == before
    repo = repository(app)
    saved, = checkpoints(repo, app.session_state['active_simulation_project_id'])
    assert repo.load(saved.artifact_id).snapshot.llm_configuration == bundle
    app.button(key='preview_llm_unlock_agent').click().run()
    assert not app.session_state['llm_locked']
    restore(app, saved.artifact_id)
    assert app.session_state['sim_engine_llm_configuration'] == bundle
    assert app.session_state['simulation_dashboard_view'] == 'LLM Models'
    assert app.session_state['preview_llm_role'] == 'agent.summary'
    assert '#### Agent' in [row.value for row in app.markdown]
    assert '#### Generator' not in [row.value for row in app.markdown]


@pytest.fixture
def execution_page(workflow_app, tmp_path):
    """Applied A: ABM, LLM, Lifecycle and Exposure locked; Execution open."""
    app = workflow_app
    app.session_state["_test_runtime_root"] = str(tmp_path / "runtime")
    advance_to_policies(app)
    button(app, "Lock Lifecycle Configuration").click().run()
    button(app, "Lock Exposure Design").click().run()
    button(app, "Execution").click().run()
    assert not app.exception
    return app


def stage_execution_draft(app):
    """Draft B: one unfinished Execution stage with an agent condition chosen."""
    app.button(key="sim_loop_add_tag_btn").click().run()
    app.selectbox(key="sim_loop_agent_type").set_value("fixture").run()
    assert app.session_state["sim_loop_agent_type"] == "fixture"


def test_applied_a_draft_b_save_change_restore_and_files_immutable(execution_page):
    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    stage_execution_draft(app)
    applied_a = applied(app)
    draft_b = deepcopy(app.session_state["sim_loop_draft_stages"])

    click_checkpoint(app)
    # Capture changes neither applied configuration nor execution inputs.
    assert applied(app) == applied_a
    assert app.session_state["sim_loop_draft_stages"] == draft_b
    assert app.session_state["sim_loop_agent_type"] == "fixture"

    saved = checkpoints(repo, pid)
    assert [r.checkpoint_sequence for r in saved] == [1]
    first = saved[0]
    assert first.name.startswith("Checkpoint 001 · Execution · ")
    loaded = repo.load(first.artifact_id)
    assert loaded.payload["checkpoint"]["includes_drafts"] is True
    assert loaded.payload["checkpoint"]["origin_page"] == "Execution"
    assert loaded.snapshot.status == "draft"
    assert loaded.snapshot.simulation_loop["sim_loop_locked"] is False
    assert TOASTS == ["Checkpoint 001 saved · Execution · Includes unfinished edits"]
    # The page, route and locks survive the save.
    assert app.session_state["simulation_dashboard_view"] == "ABM view"
    first_digest = file_digest(first.path)

    # Ordinary reruns never create checkpoints or replay the toast.
    app.run()
    app.run()
    assert len(checkpoints(repo, pid)) == 1
    assert len(TOASTS) == 1  # the toast is never replayed

    # Later changes: commit the draft condition and move to LLM Models.
    app.button(key="sim_loop_commit_agent_condition_btn").click().run()
    assert app.session_state["sim_loop_draft_stages"] != draft_b
    later_drafts = deepcopy(app.session_state["sim_loop_draft_stages"])
    button(app, "LLM Models").click().run()
    click_checkpoint(app)
    saved = checkpoints(repo, pid)
    assert [r.checkpoint_sequence for r in saved] == [1, 2]
    second = saved[1]
    assert second.name.startswith("Checkpoint 002 · LLM Models · ")
    # Drafts from the previously visited Execution page are included.
    second_drafts = repo.load(second.artifact_id).payload["authoring"]["drafts"]
    assert second_drafts["execution"], second_drafts
    second_digest = file_digest(second.path)

    restore(app, first.artifact_id)
    assert applied(app) == applied_a
    assert app.session_state["sim_loop_draft_stages"] == draft_b
    assert app.session_state["sim_loop_agent_type"] == "fixture"
    assert app.session_state["sim_loop_locked"] is False  # drafts never became applied
    assert app.session_state["simulation_dashboard_view"] == "ABM view"
    assert app.session_state["preview_workflow_stage"] == "Conditional Execution"
    app.run()  # widgets mount; generation cleanup must keep the restored drafts
    assert app.session_state["sim_loop_draft_stages"] == draft_b

    restore(app, second.artifact_id)
    assert app.session_state["sim_loop_draft_stages"] == later_drafts
    assert app.session_state["simulation_dashboard_view"] == "LLM Models"
    # Restoring and later edits never modified or removed either file.
    assert file_digest(first.path) == first_digest
    assert file_digest(second.path) == second_digest
    assert [r.checkpoint_sequence for r in checkpoints(repo, pid)] == [1, 2]


def test_numbering_survives_rename_and_delete(execution_page):
    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    click_checkpoint(app)
    click_checkpoint(app)  # a deliberate click on an unchanged project is new
    first, second = checkpoints(repo, pid)
    repo.rename_artifact(second.artifact_id, "My custom title")
    renamed = next(r for r in checkpoints(repo, pid) if r.artifact_id == second.artifact_id)
    assert renamed.checkpoint_sequence == 2
    repo.delete_artifact(second.artifact_id)
    click_checkpoint(app)
    assert [r.checkpoint_sequence for r in checkpoints(repo, pid)] == [1, 3]
    assert checkpoints(repo, pid)[-1].name.startswith("Checkpoint 003 · Execution · ")


def test_unverifiable_ownership_blocks_at_consumption(execution_page):
    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    pointer = Path(app.session_state["_test_runtime_root"]) / "simulation_headless" / pid / "runtime" / "active_run.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text("not json")
    assert not app.button(key=PAGE_BUTTON).disabled  # render never reads disk
    before = applied(app)
    click_checkpoint(app)
    assert checkpoints(repo, pid) == []
    assert applied(app) == before
    assert any("could not be verified" in e.value for e in app.error) or any(
        "could not be verified" in str(getattr(c, "value", "")) for c in app.caption)
    pointer.unlink()
    # The earlier refusal left no request behind: a fresh click now saves.
    click_checkpoint(app)
    assert [r.checkpoint_sequence for r in checkpoints(repo, pid)] == [1]


def test_version_one_restore_clears_drafts_and_malformed_v2_fails_before_mutation(execution_page, monkeypatch):
    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    click_checkpoint(app)
    v2 = checkpoints(repo, pid)[0]
    # Legacy Save still writes version 1.
    button(app, "Layer view").click().run()
    button(app, "Project & artefacts").click().run()
    app.text_input(key=f"simulation_artifact_name_{pid}").set_value("Legacy v1").run()
    app.button(key="save_artifact_btn").click().run()
    v1 = next(r for r in repo.discover(pid).records if r.schema_version == 1)
    assert Path(v1.path).name.startswith("simulation_design_artifact_v1_")

    button(app, "ABM view").click().run()
    button(app, "Execution").click().run()
    stage_execution_draft(app)
    restore(app, v1.artifact_id)
    assert app.session_state.filtered_state.get("sim_loop_agent_type") in (None, "")
    assert not app.session_state.filtered_state.get("sim_loop_draft_stages")

    # Metadata browsing keeps the registered v2 checkpoint visible after payload
    # corruption. Only explicit strict Load may inspect and reject its contents.
    button(app, "Layer view").click().run()
    button(app, "Project & artefacts").click().run()
    app.selectbox(key="artifact_catalog_selector").set_value(v2.artifact_id).run()
    valid_listing = repo.list_metadata(pid)
    payload = json.loads(Path(v2.path).read_text())
    payload["authoring"]["drafts"]["execution"] = {"sim_loop_agent_type": "tampered"}
    Path(v2.path).write_text(json.dumps(payload))
    before = applied(app)
    run_before = app.session_state["active_run_id"]
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception
    assert app.session_state.filtered_state.get("artifact_catalog_selector") == v2.artifact_id
    assert any("could not be loaded" in item.value.lower() for item in app.error)
    assert applied(app) == before
    assert app.session_state["active_run_id"] == run_before
    assert app.session_state.filtered_state.get("sim_loop_agent_type") != "tampered"

    # Also exercise strict Load with a stale, previously valid listing.
    # A listing/cache hit must never authorise a corrupt payload.
    monkeypatch.setattr(ArtifactRepository, "list_metadata", lambda *a, **k: valid_listing)
    app.run()
    app.selectbox(key="artifact_catalog_selector").set_value(v2.artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception
    assert any("could not be loaded" in item.value.lower() for item in app.error)
    assert applied(app) == before
    assert app.session_state["active_run_id"] == run_before
    assert app.session_state["last_loaded_artifact_id"] == v1.artifact_id


def test_checkpoint_restores_through_original_then_preview(execution_page):
    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    stage_execution_draft(app)
    draft_b = deepcopy(app.session_state["sim_loop_draft_stages"])
    click_checkpoint(app)
    saved = checkpoints(repo, pid)[0]
    applied_a = applied(app)
    app.button(key="sim_loop_commit_agent_condition_btn").click().run()
    button(app, "Layer view").click().run()
    app.session_state["_simulation_dashboard_layout_override"] = "Original"
    app.run()
    app.selectbox(key="artifact_catalog_selector").set_value(saved.artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception and not app.error
    assert applied(app) == applied_a
    from simulation_engine.interface_designs.authoring_checkpoint_adapters import RETAINED_ENVELOPE_KEY
    retained = app.session_state[RETAINED_ENVELOPE_KEY]["prepared"].loaded
    original = retained.snapshot.sections()
    node = app.session_state["layer_"][0].nodes[0]
    node.data["isolation_probe"] = True
    dp = app.session_state["decision_points"][0]
    dp["isolation_probe"] = True
    assert retained.snapshot.sections() == original
    assert repo.load(saved.artifact_id).snapshot.sections() == original
    del dp["isolation_probe"], node.data["isolation_probe"]
    app.session_state["_simulation_dashboard_layout_override"] = "Preview"
    app.run()
    assert not app.exception
    assert app.session_state["sim_loop_draft_stages"] == draft_b
    assert app.session_state["sim_loop_agent_type"] == "fixture"

def test_dropped_draft_notice_does_not_enter_credentials_error_path(workflow_app, tmp_path, monkeypatch):
    """A valid checkpoint with an orphan draft must restore incomplete models safely."""
    from simulation_artifacts.validation import payload_checksum
    from simulation_engine.interface_designs import ui_feedback

    app = workflow_app
    repo = ArtifactRepository(tmp_path / "runtime")
    pid = app.session_state["active_simulation_project_id"]
    assert not app.session_state["llm_locked"]
    click_checkpoint(app)
    record, = checkpoints(repo, pid)
    payload = repo.load(record.artifact_id).payload
    payload["authoring"]["drafts"]["element_design"] = {
        "runtime": {"deleted-agent": {"memory_token_limit": 321}}
    }
    payload["checkpoint"]["includes_drafts"] = True
    payload["meta"]["checksum"] = payload_checksum(payload)
    record.path.write_text(json.dumps(payload))  # explicit stale-owner fixture
    notices = []
    monkeypatch.setattr(ui_feedback, "toast_success", notices.append)
    restore(app, record.artifact_id)
    button(app, "Layer view").click().run()
    button(app, "Project & artefacts").click().run()
    assert not app.exception
    assert not app.error
    assert not app.session_state.filtered_state.get("artifact_restore_notice")
    assert "deleted-agent" not in app.session_state.filtered_state.get("preview_element_runtime_drafts", {})
    assert any("Some unfinished edits" in text for text in notices)


def _open_elements_and_select(app, monkeypatch):
    """Layer view with one agent's branch open, row-selected window and draft."""
    from simulation_engine.interface_designs import preview_element_workspace as pew
    from tests.test_dashboard_topology_integration import open_tree_branch

    def inline_window(**kwargs):
        pass

    monkeypatch.setattr(pew, "element_window", inline_window)
    button(app, "Layer view").click().run()
    agent = sorted(app.session_state["agent_descriptors"])[0]
    open_tree_branch(app, agent)
    branches = pew.load_expanded(app.session_state)
    assert branches
    next(
        item for item in app.button
        if str(item.key or "") == f"preview_element_select_{agent}"
    ).click().run()
    assert not app.exception
    assert pew.window_requested(app.session_state)
    return agent, branches


def test_restore_recovers_selection_draft_and_window_but_starts_closed(execution_page, monkeypatch):
    """Restore recovers the selection, drafts and the design window,
    while the Elements tree always starts closed — including for older
    checkpoints saved with open branches, and a failed restore keeps the
    current branches untouched."""
    from simulation_artifacts.validation import payload_checksum
    from simulation_engine.interface_designs import preview_element_workspace as pew

    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    agent, branches = _open_elements_and_select(app, monkeypatch)
    pew.stage_runtime_input(app.session_state, agent, "memory_token_limit", 321)

    # Capture from Layer view so the design window is still open.
    click_checkpoint(app)
    saved = checkpoints(repo, pid)[0]
    assert repo.load(saved.artifact_id).payload["authoring"]["editing_context"][
        "design_window_open"] is True

    # Collapse the tree and close the window so the restore has work to do.
    button(app, "Layer view").click().run()
    pew.close_element_window(app.session_state)
    pew.save_expanded(app.session_state, set())
    app.run()
    assert pew.load_expanded(app.session_state) == set()
    assert not pew.window_requested(app.session_state)

    restore(app, saved.artifact_id)
    assert pew.load_expanded(app.session_state) == set()
    assert app.session_state["element_settings_selected_element_id"] == agent
    assert pew.load_runtime_draft(app.session_state, agent)["memory_token_limit"] == 321
    assert pew.window_requested(app.session_state) is True

    # An older checkpoint saved with open branches starts closed too.
    payload = repo.load(saved.artifact_id).payload
    payload["authoring"]["editing_context"]["hierarchy"] = [
        {"layer_ref": {"index": 0, "layer_id": 1, "layer_key": ""}},
        {"cluster": "cluster-1"},
    ]
    payload["meta"]["checksum"] = payload_checksum(payload)
    Path(saved.path).write_text(json.dumps(payload))
    pew.close_element_window(app.session_state)
    app.run()
    restore(app, saved.artifact_id)
    assert pew.load_expanded(app.session_state) == set()
    assert app.session_state["element_settings_selected_element_id"] == agent

    # A restore that fails checksum validation leaves the current branches.
    pew.save_expanded(app.session_state, branches)
    app.run()
    assert pew.load_expanded(app.session_state) == branches
    payload["authoring"]["drafts"]["execution"] = {"sim_loop_agent_type": "tampered"}
    Path(saved.path).write_text(json.dumps(payload))
    button(app, "Layer view").click().run()
    button(app, "Project & artefacts").click().run()
    app.selectbox(key="artifact_catalog_selector").set_value(saved.artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert any("could not be loaded" in item.value.lower() for item in app.error)
    assert pew.load_expanded(app.session_state) == branches
    assert app.session_state["element_settings_selected_element_id"] == agent


def test_restore_through_original_to_preview_starts_the_tree_closed(execution_page, monkeypatch):
    """The retained envelope applied when switching Original to
    Preview also starts with the tree closed and the drafts intact."""
    from simulation_engine.interface_designs import preview_element_workspace as pew
    from tests.test_dashboard_topology_integration import open_tree_branch

    app = execution_page
    pid = app.session_state["active_simulation_project_id"]
    repo = repository(app)
    button(app, "Layer view").click().run()
    agent = sorted(app.session_state["agent_descriptors"])[0]
    open_tree_branch(app, agent)
    assert pew.load_expanded(app.session_state)
    pew.stage_runtime_input(app.session_state, agent, "memory_token_limit", 654)

    button(app, "ABM view").click().run()
    button(app, "Execution").click().run()
    click_checkpoint(app)
    saved = checkpoints(repo, pid)[0]

    button(app, "Layer view").click().run()
    app.session_state["_simulation_dashboard_layout_override"] = "Original"
    app.run()
    app.selectbox(key="artifact_catalog_selector").set_value(saved.artifact_id).run()
    app.button(key="load_saved_artifact_btn").click().run()
    assert not app.exception and not app.error
    app.session_state["_simulation_dashboard_layout_override"] = "Preview"
    app.run()
    assert not app.exception
    assert pew.load_expanded(app.session_state) == set()
    assert pew.load_runtime_draft(app.session_state, agent)["memory_token_limit"] == 654

