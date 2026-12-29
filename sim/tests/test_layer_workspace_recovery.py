"""Production Layer recovery journeys: temporary storage, no dispatch/network."""
from copy import deepcopy
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from simulation_engine.interface_designs import workspace_session_state as workspace
from simulation_engine.shared import pre_simulation_project_reader as reader
from tests.test_dashboard_project_integration import count_calls, fresh_app, toggle_project_panel, layers_snapshot
from tests.test_dashboard_topology_integration import button, preview
from tests.test_dashboard_workflow_integration import advance_to_policies, workflow_app
from tests.llm_lock_steps import set_group_provider


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from simulation_engine import headless
    from simulation_engine.headless import api, process_manager
    def blocked(*args, **kwargs):
        pytest.fail('Network requests and worker dispatch are forbidden in recovery tests')
    monkeypatch.setattr(socket.socket, 'connect', blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(process_manager, 'launch_simulation_worker', blocked)
    monkeypatch.setattr(api, 'launch_simulation_worker', blocked)
    monkeypatch.setattr(headless, 'start_simulation_run', blocked)
    # Chart export is unrelated to recovery and would launch local Chrome.
    from simulation_engine.interface_designs import preview_static_chart
    import base64
    png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==')
    monkeypatch.setattr(preview_static_chart, 'export_png', lambda *_: png)


def design_snapshot(app):
    state = app.session_state.filtered_state
    keys = (
        'agent_descriptors', 'generator_descriptors', 'element_import_context',
        'signaling_payload_batch', 'flow_state', 'grid_lock', 'abm_design_locked',
        'locked_abm_payload', 'abm_spawn_design_locked', 'abm_spawn_initial_positions',
        'lifecycle_locked', 'lifecycle_locked_payload', 'exposure_locked', 'exposure_locked_payload',
        'sim_loop_locked', 'sim_loop_ordered_tags', 'conditional_execution_rows',
        'locked_execution_plan', 'locked_conditional_execution', 'locked_decision_point_hooks',
        'sim_engine_llm_configuration', 'llm_locked', 'provider_locked', 'llm_role_editor_drafts',
    )
    result = {k: deepcopy(state[k]) for k in keys if k in state}
    if 'flow_state' in result:
        result['flow_state'] = result['flow_state'].asdict()
    return result


def test_llm_to_layer_recovers_missing_lock_without_losing_design(workflow_app):
    from simulation_engine.llm import llm_config_panel_sim_engine as panel
    app = workflow_app
    advance_to_policies(app, configure_llm=False)
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    button(app, 'Execution').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.selectbox(key='sim_loop_agent_type').set_value('fixture').run()
    app.button(key='sim_loop_commit_agent_condition_btn').click().run()
    app.button(key='sim_loop_commit_agent_condition_btn').click().run()
    app.button(key='sim_loop_add_flow_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    button(app, 'LLM Models').click().run()
    set_group_provider(app, 'agent', 'Ollama')
    namespace = panel.AGENT_NAMESPACES['task_planner']
    app.number_input(key=panel._key('param_ollama_max_tokens', namespace)).set_value(8192).run()
    app.radio(key='preview_llm_role').set_value('agent.summary').run()
    summary = panel.AGENT_NAMESPACES['summary']
    app.number_input(key=panel._key('param_ollama_max_tokens', summary)).set_value(4096).run()
    button(app, 'Lock Agent LLM Configuration').click().run()
    assert not app.exception
    app.radio(key='preview_llm_role').set_value('agent.summary').run()
    assert app.session_state['preview_llm_role'] == 'agent.summary'
    before = design_snapshot(app)
    topology = deepcopy(layers_snapshot(app))
    del app.session_state['is_network_locked']
    with count_calls() as counts:
        button(app, 'Layer view').click().run()
    assert not app.exception
    assert counts['full_app_runs'] == 1
    assert 'is_network_locked' not in app.session_state.filtered_state
    assert app.session_state['simulation_dashboard_layout'] == 'Preview'
    assert app.session_state['simulation_dashboard_view'] == 'Layer view'
    assert app.session_state['preview_llm_role'] == 'agent.summary'
    assert design_snapshot(app) == before
    assert any(h.value == 'Network lock needs revalidation' for h in app.subheader)
    assert not any(b.label in ('Run', 'Add Layer', 'Lock') for b in app.button)
    with count_calls() as counts:
        app.run()
    assert counts['full_app_runs'] == 1 and not app.exception
    assert design_snapshot(app) == before
    button(app, 'Revalidate Network Lock').click().run()
    assert not app.exception
    assert app.session_state['is_network_locked'] is True
    assert app.session_state['simulation_dashboard_layout'] == 'Preview'
    assert app.session_state['simulation_dashboard_view'] == 'Layer view'
    assert design_snapshot(app) == before
    assert layers_snapshot(app) == topology
    button(app, 'LLM Models').click().run()
    assert app.radio(key='preview_llm_role').value == 'agent.summary'
    assert not button(app, 'Run').disabled
    button(app, 'Unlock Agent LLM Configuration').click().run()
    app.radio(key='preview_llm_role').set_value('agent.summary').run()
    assert app.number_input(key=panel._key('param_ollama_max_tokens', summary)).value == 4096
    app.radio(key='preview_llm_role').set_value('agent.task_planner').run()
    assert app.number_input(key=panel._key('param_ollama_max_tokens', namespace)).value == 8192


def test_project_fragment_promotes_missing_state_once_and_preserves_topology(preview):
    app, _ = preview
    before = design_snapshot(app)
    layers = app.session_state['layer_']
    del app.session_state['is_network_locked']
    with count_calls() as counts:
        button(app, "Project & artefacts").click().run()
    assert not app.exception and counts['full_app_runs'] == 1
    assert counts['manager_renders'] == 0
    assert app.session_state['layer_'] is layers
    assert design_snapshot(app) == before
    assert 'is_network_locked' not in app.session_state.filtered_state


def test_original_fragment_validation_failure_retains_work(fresh_app):
    app = fresh_app.run()
    button(app, 'Add Layer').click().run()
    button(app, 'Add Agent Node').click().run()
    before = design_snapshot(app)
    del app.session_state['is_network_locked']
    button(app, 'Add Layer').click().run()
    assert not app.exception
    button(app, 'Revalidate Network Lock').click().run()
    assert not app.exception
    assert 'is_network_locked' not in app.session_state.filtered_state
    assert design_snapshot(app) == before
    assert any('Complete the required Agent settings' in e.value for e in app.error)


@pytest.mark.parametrize('status', ['active', 'unavailable'])
def test_ownership_blocks_recovery_without_mutation(preview, monkeypatch, status):
    from simulation_engine import headless
    app, _ = preview
    if status == 'active':
        monkeypatch.setattr(headless, 'read_active_simulation_attempt_id', lambda *_: 'fixture-attempt')
        monkeypatch.setattr(headless, 'read_simulation_run_view', lambda *_a, **_k: SimpleNamespace(state=SimpleNamespace(is_terminal=False)))
    else:
        def unreadable(*_a, **_k):
            raise OSError('fixture unavailable run status')
        monkeypatch.setattr(headless, 'read_active_simulation_attempt_id', unreadable)
    before = design_snapshot(app)
    del app.session_state['is_network_locked']
    app.run()
    assert not app.exception
    assert button(app, 'Revalidate Network Lock').disabled
    assert design_snapshot(app) == before
    assert 'is_network_locked' not in app.session_state.filtered_state


def test_unexpected_project_issue_record_cannot_crash_layer_view(preview, monkeypatch):
    app, _ = preview
    monkeypatch.setattr(reader, 'list_network_publication_metadata', lambda *_a, **_k: SimpleNamespace(publications=(), issues=(object(),), project_root=Path('/nonexistent-fixture')))
    toggle_project_panel(app, True)
    assert not app.exception
    # The current picker renders publications only, never raw issue objects.
    assert app.selectbox(key="project_network_selector").disabled
    assert not app.selectbox(key="project_network_selector").options
    assert app.button(key="load_project_network_btn").disabled
    assert not app.button(key="refresh_project_networks_btn").disabled
    assert not any("object at 0x" in c.value for c in app.caption)


@pytest.mark.parametrize('intent', ['switch', 'artifact'])
def test_pending_replacement_finishes_before_missing_lock_is_classified(preview, intent):
    from tests.test_dashboard_project_integration import open_project_panel, repository
    from tests.test_project_popup_rerun_ownership import dismiss
    app, _ = preview
    open_project_panel(app)
    project_id = app.session_state['active_simulation_project_id']
    button(app, 'Save').click().run()
    assert not app.exception
    record = repository().discover(project_id).records[0]
    saved_layers = deepcopy(layers_snapshot(app))
    dismiss(app)
    button(app, 'Add Layer').click().run()
    created = repository().create_project('Replacement')
    app.run()
    if intent == 'switch':
        app.session_state['pending_simulation_project_switch'] = created.project_id
    else:
        app.session_state['pending_simulation_artifact_load'] = {
            'project_id': project_id, 'artifact': repository().load(record.artifact_id),
        }
    del app.session_state['is_network_locked']
    with count_calls() as counts:
        app.run()
    assert not app.exception and counts['full_app_runs'] == 1
    assert app.session_state['is_network_locked'] is False
    assert not any(h.value == 'Network lock needs revalidation' for h in app.subheader)
    assert not any(k in app.session_state.filtered_state for k in workspace.PENDING_KEYS)
    if intent == 'switch':
        assert app.session_state['active_simulation_project_id'] == created.project_id
        assert app.session_state['layer_'] == []
    else:
        assert app.session_state['active_simulation_project_id'] == project_id
        assert layers_snapshot(app) == saved_layers
        assert app.session_state['last_loaded_artifact_id'] == record.artifact_id


def test_missing_nonlock_default_is_initialized_without_changing_valid_lock(preview):
    app, _ = preview
    app.session_state['is_network_locked'] = True
    before = design_snapshot(app)
    del app.session_state['canvas_layout']
    with count_calls() as counts:
        toggle_project_panel(app, True)
    assert not app.exception and counts['full_app_runs'] == 1
    assert app.session_state['is_network_locked'] is True
    assert 'canvas_layout' in app.session_state.filtered_state
    assert design_snapshot(app) == before
