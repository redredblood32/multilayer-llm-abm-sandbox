"""Mounted new-dashboard journeys using native authoring and temporary storage."""
from copy import deepcopy
import pytest

from tests.fragment_app_test import FragmentAppTest
from tests.llm_lock_steps import set_group_provider
from tests.test_simulation_interface_lock_flow import INTERFACE, _make_ready_project
from tests.test_dashboard_topology_integration import button
from simulation_engine.interface_designs import dashboard_workflow_view as workflow


@pytest.fixture
def workflow_app(tmp_path, monkeypatch):
    from simulation_engine.llm import llm_config_panel_sim_engine as panel
    provider_store = tmp_path / 'provider_configs'
    provider_store.mkdir()
    monkeypatch.setattr(panel, 'CONFIG_DIR', provider_store)
    _make_ready_project(tmp_path)
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path/'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path/'runtime'))
    app=FragmentAppTest.from_file(INTERFACE, default_timeout=45).run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_layout']=='Preview'
    button(app, 'Project & artefacts').click().run()
    app.selectbox(key='project_network_selector').select('1').run()
    app.button(key='load_project_network_btn').click().run()
    app.run()
    button(app,'Lock').click().run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_view']=='Layer view'
    button(app,'ABM view').click().run()
    assert app.session_state[workflow.STAGE_KEY]=='Parameters'
    return app


def lock_spawn(app):
    button(app,'Lock grid size').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Parameters'
    button(app,'Spawn & Colour').click().run()
    assert app.session_state[workflow.STAGE_KEY]=='Spawn & Color'
    button(app,'Save Layer Spawn').click().run()
    button(app,'Lock Spawn Design').click().run()
    assert not app.exception


def test_new_dashboard_authors_abm_before_llm_and_original_remains_available(workflow_app):
    app=workflow_app
    assert not app.session_state['llm_locked']
    assert not app.session_state['provider_locked']
    lock_spawn(app)
    positions=deepcopy(app.session_state['abm_spawn_initial_positions'])
    app.session_state["_simulation_dashboard_layout_override"] = 'Original'
    app.run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_layout']=='Original'
    assert app.session_state['abm_spawn_initial_positions']==positions
    app.session_state["_simulation_dashboard_layout_override"] = 'Preview'
    app.run()
    assert not app.exception
    assert app.session_state['abm_spawn_initial_positions']==positions
    assert not app.session_state['llm_locked']


def test_stage_navigation_preserves_saved_spawn_and_does_not_publish_llm(workflow_app):
    app=workflow_app
    lock_spawn(app)
    positions=deepcopy(app.session_state['abm_spawn_initial_positions'])
    button(app,'Parameters').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Parameters'
    button(app,'Spawn & Colour').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Spawn & Color'
    assert app.session_state['abm_spawn_initial_positions']==positions
    assert not app.session_state['llm_locked']
    # Unavailable stages are now shown disabled instead of hidden.
    assert button(app,'LLM Models').disabled


def configure_models(app):
    button(app,'LLM Models').click().run()
    set_group_provider(app, 'agent', 'Ollama')
    assert not app.exception
    button(app,'Lock Agent LLM Configuration').click().run()
    assert not app.exception
    assert app.session_state['llm_locked'] and app.session_state['provider_locked']
    assert app.session_state[workflow.STAGE_KEY]=='LLM Models'


def advance_to_policies(app, *, configure_llm=True):
    lock_spawn(app)
    button(app,'Save DP grid').click().run()
    button(app,'Lock ABM Design').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Spawn & Color'
    if configure_llm:
        configure_models(app)
        button(app,'ABM view').click().run()
    button(app,'Lifecycle & Exposure').click().run()
    assert app.session_state[workflow.STAGE_KEY]=='Exposure & Lifecycle'


def test_llm_editor_refreshes_overview_and_retains_independent_role_values(workflow_app, monkeypatch):
    from simulation_engine.interface_designs import abm_workspace_view as abm
    from simulation_engine.llm import llm_config_panel_sim_engine as panel
    app=workflow_app
    lock_spawn(app)
    button(app,'Save DP grid').click().run()
    button(app,'Lock ABM Design').click().run()
    assert not app.exception
    button(app,'LLM Models').click().run()
    def no_canvas(*args, **kwargs):
        raise AssertionError('Inactive ABM canvas rebuilt from LLM editing')
    monkeypatch.setattr(abm,'_render_canvas',no_canvas)
    set_group_provider(app, 'agent', 'Ollama')
    assert not app.exception
    assert not button(app,'Lock Agent LLM Configuration').disabled
    assert all('generator' not in str(w.key).lower() for w in app.radio if w.label=='Model roles')
    namespace=panel.AGENT_NAMESPACES['task_planner']
    app.number_input(key=panel._key('param_ollama_max_tokens',namespace)).set_value(8192).run()
    assert not app.exception
    assert any('8192' in str(w.value) for w in app.markdown)
    app.radio(key='preview_llm_role').set_value('agent.summary').run()
    summary=panel.AGENT_NAMESPACES['summary']
    assert app.number_input(key=panel._key('param_ollama_max_tokens',summary)).value==90000
    app.radio(key='preview_llm_role').set_value('agent.task_planner').run()
    assert app.number_input(key=panel._key('param_ollama_max_tokens',namespace)).value==8192
    button(app,'Lock Agent LLM Configuration').click().run()
    assert not app.exception
    bundle=app.session_state['sim_engine_llm_configuration']
    assert bundle['agent']['task_planner']['request_kwargs']['max_tokens']==8192
    assert bundle['agent']['summary']['request_kwargs']['max_tokens']==90000
    assert len(bundle['agent'])==6 and len(bundle['generator'])==3


def test_complete_new_dashboard_journey_to_native_run_without_dispatch(workflow_app):
    app=workflow_app
    advance_to_policies(app, configure_llm=False)
    assert not app.session_state['llm_locked'] and not app.session_state['provider_locked']
    button(app,'Lock Exposure Design').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Exposure & Lifecycle'
    button(app,'Lock Lifecycle Configuration').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Exposure & Lifecycle'
    button(app,'Execution').click().run()
    assert app.session_state[workflow.STAGE_KEY]=='Conditional Execution'
    app.button(key='sim_loop_add_tag_btn').click().run()
    # Author a real two-stage conditional flow before any models are locked.
    app.selectbox(key='sim_loop_agent_type').set_value('fixture').run()
    app.button(key='sim_loop_commit_agent_condition_btn').click().run()
    app.button(key='sim_loop_commit_agent_condition_btn').click().run()
    app.button(key='sim_loop_add_flow_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    assert not app.exception
    assert app.session_state[workflow.STAGE_KEY]=='Conditional Execution'
    assert app.session_state['locked_conditional_execution']['flows']
    assert button(app,'Run').disabled
    assert not app.session_state['llm_locked'] and not app.session_state['provider_locked']
    configure_models(app)
    assert not button(app,'Run').disabled
    assert app.session_state[workflow.STAGE_KEY]=='LLM Models'
    button(app,'Run').click().run()
    assert app.session_state[workflow.STAGE_KEY]=='Run'
    assert app.session_state['simulation_dashboard_view']=='Run'
    assert not app.button(key='run_simulation_btn').disabled
    # No dispatch: reaching the unchanged native readiness/launch control is
    # sufficient. Preserve all committed data across layout switching.
    keys=('locked_abm_payload','sim_engine_llm_configuration',
          'exposure_locked_payload','lifecycle_locked_payload','locked_execution_plan')
    frozen={key:deepcopy(app.session_state[key]) for key in keys}
    app.session_state["_simulation_dashboard_layout_override"] = 'Original'
    app.run()
    assert not app.exception
    assert not app.button(key='run_simulation_btn').disabled
    app.session_state["_simulation_dashboard_layout_override"] = 'Preview'
    app.run()
    assert not app.exception
    assert {key:app.session_state[key] for key in keys}==frozen


def test_llm_unlock_edit_and_relock_preserves_locked_execution(workflow_app):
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
    assert not app.exception
    assert app.session_state['locked_conditional_execution']['flows']
    keys = ('grid_lock', 'abm_spawn_design_locked', 'abm_design_locked',
            'lifecycle_locked', 'exposure_locked', 'sim_loop_locked',
            'locked_abm_payload', 'exposure_locked_payload', 'lifecycle_locked_payload',
            'sim_loop_ordered_tags', 'conditional_execution_rows',
            'locked_execution_plan', 'locked_conditional_execution',
            'locked_decision_point_hooks')
    frozen = {key: deepcopy(app.session_state[key]) for key in keys}
    configure_models(app)
    namespace = panel.AGENT_NAMESPACES['task_planner']
    planner_keys = panel._state_keys(namespace)
    draft = deepcopy(app.session_state[planner_keys['payload']])
    assert not button(app, 'Run').disabled
    assert not button(app, 'Unlock Agent LLM Configuration').disabled

    button(app, 'Unlock Agent LLM Configuration').click().run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_view'] == 'LLM Models'
    assert app.session_state[workflow.STAGE_KEY] == 'LLM Models'
    assert not app.session_state['llm_locked'] and not app.session_state['provider_locked']
    assert app.session_state[planner_keys['payload']] == draft
    assert {key: app.session_state[key] for key in keys} == frozen
    assert button(app, 'Run').disabled

    app.number_input(key=panel._key('param_ollama_max_tokens', namespace)).set_value(8192).run()
    assert not app.exception
    assert button(app, 'Run').disabled
    button(app, 'Lock Agent LLM Configuration').click().run()
    assert not app.exception
    assert app.session_state['sim_engine_llm_configuration']['agent']['task_planner'][
        'request_kwargs']['max_tokens'] == 8192
    assert app.session_state['llm_locked'] and app.session_state['provider_locked']
    assert app.session_state['simulation_dashboard_view'] == 'LLM Models'
    assert app.session_state[workflow.STAGE_KEY] == 'LLM Models'
    assert {key: app.session_state[key] for key in keys} == frozen
    assert not button(app, 'Run').disabled
    button(app, 'Run').click().run()
    assert not app.exception
    assert not app.button(key='run_simulation_btn').disabled


def test_complete_locked_design_artifact_roundtrip(workflow_app):
    from tests.test_dashboard_project_integration import repository
    app=workflow_app
    advance_to_policies(app)
    button(app,'Lock Exposure Design').click().run()
    button(app,'Lock Lifecycle Configuration').click().run()
    button(app,'Execution').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    assert not app.exception
    keys=('locked_abm_payload','sim_engine_llm_configuration','exposure_locked_payload',
          'lifecycle_locked_payload','locked_execution_plan','locked_conditional_execution')
    frozen={key:deepcopy(app.session_state[key]) for key in keys}
    app.session_state["_simulation_dashboard_layout_override"] = 'Original'
    app.run()
    button(app,'Save').click().run()
    assert not app.exception
    records=repository().discover(app.session_state['active_simulation_project_id']).records
    assert records
    artifact_id=records[-1].artifact_id
    app.button(key='unlock_sim_loop_btn').click().run()
    assert not app.session_state['sim_loop_locked']
    app.selectbox(key='artifact_catalog_selector').set_value(artifact_id).run()
    button(app,'Load artifact').click().run()
    assert not app.exception
    app.session_state["_simulation_dashboard_layout_override"] = 'Preview'
    app.run()
    assert not app.exception
    assert {key:app.session_state[key] for key in keys}==frozen
    assert app.session_state['sim_loop_locked']
    button(app,'ABM view').click().run()
    assert app.session_state['simulation_dashboard_view']=='ABM view'
    button(app,'Run').click().run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_view']=='Run'
    assert app.session_state[workflow.STAGE_KEY]=='Run'
    assert not app.button(key='run_simulation_btn').disabled


def test_native_run_handoff_saves_before_substituted_dispatch(workflow_app, monkeypatch):
    from simulation_engine import headless
    from tests.test_dashboard_project_integration import repository
    app=workflow_app
    advance_to_policies(app)
    button(app,'Lock Exposure Design').click().run()
    button(app,'Lock Lifecycle Configuration').click().run()
    button(app,'Execution').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    button(app,'Run').click().run()
    assert not app.exception
    submitted=[]
    def substitute(runtime_root, package_root, project_id, plan, *, save_design_artifact,
                   continuation_storage_root, watcher_enabled):
        assert continuation_storage_root
        assert watcher_enabled is True
        artifact_id=save_design_artifact()
        record=repository().load(artifact_id)
        assert record is not None
        submitted.append((deepcopy(plan),artifact_id))
        return None  # never launch a worker or fabricate active ownership
    monkeypatch.setattr(headless,'start_simulation_run',substitute)
    # Full app rerun refreshes the original module's imported callable.
    app.run()
    app.button(key='run_simulation_btn').click().run()
    assert not app.exception
    assert len(submitted)==1
    assert submitted[0][0]==app.session_state['simulation_last_step_0_plan']
    assert repository().discover(app.session_state['active_simulation_project_id']).records
