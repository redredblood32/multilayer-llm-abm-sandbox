from copy import deepcopy
import pytest
from simulation_engine.interface_designs import dashboard_workflow_view as workflow


def test_successful_locks_enable_stages_without_moving_manual_navigation():
    state={'active_simulation_project_id':'p','simulation_dashboard_view':'Layer view'}
    workflow.reconcile_navigation(state)
    assert state[workflow.STAGE_KEY]=='Parameters'
    workflow.route(state, 'Parameters')
    for key in (*workflow.LOCKS, 'provider_locked'):
        state[key]=True
        workflow.reconcile_navigation(state)
        assert state[workflow.STAGE_KEY]=='Parameters'
        assert state['simulation_dashboard_view']=='ABM view'
    assert workflow.available_stages(state) == workflow.STAGES
    frozen=deepcopy(state)
    workflow.reconcile_navigation(state)
    assert state==frozen


def test_presentation_navigation_never_creates_runtime_locks():
    state={'is_network_locked':True,'grid_lock':True,'active_simulation_project_id':'p'}
    workflow.reconcile_navigation(state)
    assert workflow.available_stages(state)==('Parameters','Spawn & Color')
    assert state[workflow.STAGE_KEY]=='Spawn & Color'
    assert not state.get('llm_locked') and not state.get('provider_locked')


def test_original_llm_first_artifact_resumes_at_missing_abm_stage():
    state={'is_network_locked':True,'llm_locked':True,'provider_locked':True}
    workflow.reconcile_navigation(state)
    assert state[workflow.STAGE_KEY]=='Parameters'
    assert 'LLM Models' in workflow.available_stages(state)
    assert not workflow.llm_unlock_blocked(state)


def test_project_reset_drops_route_without_touching_restored_payloads():
    state={'active_simulation_project_id':'old','grid_lock':True,'abm_design_locked':True,
           'locked_abm_payload':{'dp_colors':{'dp1':{0:'red'}}}}
    workflow.reconcile_navigation(state)
    state[workflow.STAGE_KEY]='LLM Models'
    state['active_simulation_project_id']='new';state['grid_lock']=False;state['abm_design_locked']=False
    payload=deepcopy(state['locked_abm_payload'])
    workflow.reconcile_navigation(state)
    assert state[workflow.STAGE_KEY]=='Parameters'
    assert state['locked_abm_payload']==payload


def test_reverse_unlock_sibling_policies_and_run_guards():
    state={'grid_lock':True,'abm_spawn_design_locked':True,'abm_design_locked':True,'llm_locked':True}
    assert workflow.abm_unlock_blocked(state)
    assert not workflow.llm_unlock_blocked(state)
    for key in ('exposure_locked','lifecycle_locked','sim_loop_locked'):
        state[key]=True
        assert not workflow.llm_unlock_blocked(state)
    state['simulation_headless_project_active']=True
    assert workflow.llm_unlock_blocked(state)
    state['simulation_headless_project_active']=False
    for key in ('exposure_locked','lifecycle_locked','sim_loop_locked'):
        state[key]=False
    state['llm_locked']=False
    assert not workflow.abm_unlock_blocked(state)


def test_locked_restored_execution_and_active_run_remain_inspectable():
    state={'sim_loop_locked':True}
    assert workflow.available_stages(state)==workflow.STAGES[:-1]
    assert workflow.available_stages({'simulation_headless_project_active':True})==workflow.STAGES


def test_unlock_execution_returns_to_execution_controls():
    state={key:True for key in workflow.LOCKS}
    state['provider_locked'] = True
    workflow.reconcile_navigation(state)
    assert state[workflow.STAGE_KEY]=='Run'
    state['sim_loop_locked']=False
    workflow.reconcile_navigation(state)
    assert state[workflow.STAGE_KEY]=='Conditional Execution'


@pytest.mark.parametrize('llm,provider', [(False,False),(False,True),(True,False),(True,True)])
def test_abm_policy_and_execution_availability_are_independent_of_models(llm,provider):
    state = dict(is_network_locked=True, grid_lock=True, abm_spawn_design_locked=True,
                 abm_design_locked=True, llm_locked=llm, provider_locked=provider)
    assert 'Exposure & Lifecycle' in workflow.available_stages(state)
    assert 'Conditional Execution' in workflow.available_stages(state)
    state['lifecycle_locked'] = True
    assert 'Conditional Execution' in workflow.available_stages(state)
    state['exposure_locked'] = True
    assert 'Conditional Execution' in workflow.available_stages(state)
    assert 'Run' not in workflow.available_stages(state)
    state['sim_loop_locked'] = True
    assert ('Run' in workflow.available_stages(state)) == (llm and provider)


def test_provider_readiness_refreshes_rows_without_moving_execution():
    state = dict.fromkeys(workflow.LOCKS, True)
    state.update(provider_locked=False, simulation_dashboard_view='ABM view',
                 preview_workflow_stage='Conditional Execution')
    workflow.reconcile_navigation(state)
    assert 'Run' not in workflow.available_stages(state)
    state['provider_locked'] = True
    assert workflow.reconcile_navigation(state)
    assert 'Run' in workflow.available_stages(state)
    assert state[workflow.STAGE_KEY] == 'Conditional Execution'
    assert not workflow.reconcile_navigation(state)


def test_abm_guidance_uses_abm_dependencies_instead_of_model_configuration():
    state = dict(is_network_locked=True, grid_lock=True, simulation_dashboard_view='ABM view',
                 preview_workflow_stage='Spawn & Color')
    available = workflow.available_stages(state)
    assert 'Exposure & Lifecycle' not in available and 'LLM Models' not in available
    state['abm_design_locked'] = True
    available = workflow.available_stages(state)
    assert 'Exposure & Lifecycle' in available and 'Conditional Execution' in available


def test_abm_event_from_previous_stage_is_discarded():
    from simulation_engine.interface_designs import abm_workspace_view as canvas
    from tests.test_abm_workspace_view import state as canvas_state
    state=canvas_state()
    state['preview_workflow_stage']='Spawn & Color'
    canvas.reconcile_context(state)
    state['preview_abm_pending']={
        'context':'manual','context_token':canvas.event_token(state),'dp_id':'dp1',
        'selected_ids':[0,1],'is_box':True,'agent_id':None,
    }
    state['preview_workflow_stage']='Exposure & Lifecycle'
    assert canvas.canvas_context(state)==('inspection',None)
    assert canvas.consume_pending_event(state) is False
    assert not state.get('subgrid_multiselect_dp1')
    assert state['dp_colors']=={'dp1':{}}


def test_policy_canvas_inspection_never_changes_manual_or_seed_selections():
    from simulation_engine.interface_designs import abm_workspace_view as canvas
    from tests.test_abm_workspace_view import state as canvas_state
    state=canvas_state()
    state.update(preview_workflow_stage='Exposure & Lifecycle',abm_design_locked=True,
                 subgrid_multiselect_dp1=[2],spread_abm_seed_state={0:True})
    canvas.reconcile_context(state)
    token=canvas.event_token(state)
    assert canvas.inspect_canvas_event(state,{'selected_ids':[3],'agent_id':'a'},expected_token=token)
    assert state['preview_abm_inspected_subgrid']==3
    assert state['preview_abm_inspected_agent']=='a'
    assert state['subgrid_multiselect_dp1']==[2] and state['spread_abm_seed_state']=={0:True}
    state['active_run_id']='restored'
    canvas.reconcile_context(state)
    assert not canvas.inspect_canvas_event(state,{'selected_ids':[1]},expected_token=token)
