"""Behavioural coverage for sibling locks, frozen state and retaining unlock."""
from copy import deepcopy
from itertools import permutations, product
from types import SimpleNamespace

import pytest
from simulation_engine.interface_designs import sim_loop_config as loop
from simulation_engine.interface_designs import lifecycle_config_section as lifecycle
from simulation_engine.interface_designs import exposure_ui as exposure
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from simulation_engine.interface_designs.lock_flow import runtime_authoring_context

class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

@pytest.fixture
def state(monkeypatch):
    state = State(is_network_locked=True, abm_design_locked=True,
        active_simulation_project_id='p', active_run_id='r',
        agent_descriptors={'a': {'id':'a', 'agent_type':'resident', 'profile':{'age':7, 'narrative':'hello'}}},
        generator_descriptors={}, signaling_payload_batch=[],
        lifecycle_rule_rows=[{'enabled':True, 'agent_type':'resident', 'color':'red', 'budget':4, 'action':'activate', 'reason':''}],
        sim_loop_ordered_tags=['a','a'], conditional_execution_rows=[],
        sim_loop_draft_stages=[{'agent_type':'resident','action':'dock_and_send'}])
    ui=SimpleNamespace(session_state=state, toast=lambda *args,**kw:None)
    for module in (loop,lifecycle,exposure):
        monkeypatch.setattr(module,'st',ui)
    return state

CONTENT=loop.SimLoopContent(
    blocks=(loop.SimLoopBlockContent('a','agent',('a',)),),
    agents=(loop.SimLoopAgentContent('a',(1,),'resident'),),
    lifecycle_colors=('red',), execution_options=('a',))

@pytest.mark.parametrize('locks', list(product((False,True), repeat=3)))
def test_every_lock_combination_keeps_both_tabs_available(state,locks):
    state.update(zip(('lifecycle_locked','exposure_locked','sim_loop_locked'),locks))
    available=workflow.available_stages(state)
    assert 'Exposure & Lifecycle' in available and 'Conditional Execution' in available
    assert 'Run' not in available

@pytest.mark.parametrize('order', list(permutations(('lifecycle','exposure','execution'))))
def test_all_locking_orders_and_policy_edits_preserve_execution(state,order):
    actions={'lifecycle':lifecycle.lock_lifecycle_configuration,
             'exposure':exposure.lock_exposure_design,
             'execution':lambda:loop._on_sim_loop_lock(CONTENT)}
    for item in order:
        actions[item]()
    frozen=deepcopy(state['locked_execution_plan'])
    flows=deepcopy(state['locked_conditional_execution'])
    for unlock,lock in ((lifecycle.unlock_lifecycle_configuration,lifecycle.lock_lifecycle_configuration),
                        (exposure.unlock_exposure_design,exposure.lock_exposure_design)):
        unlock();lock()
        assert state['sim_loop_locked'] is True
        assert state['locked_execution_plan']==frozen
        assert state['locked_conditional_execution']==flows

@pytest.mark.parametrize('active', (False,True))
def test_native_operations_enforce_own_lock_and_run_guard(state,active):
    lifecycle.lock_lifecycle_configuration();exposure.lock_exposure_design();loop._on_sim_loop_lock(CONTENT)
    state['simulation_headless_project_active']=active
    before=deepcopy(dict(state))
    for action in (lifecycle.lock_lifecycle_configuration,exposure.lock_exposure_design,lambda:loop._on_sim_loop_lock(CONTENT)):
        with pytest.raises(ValueError): action()
        assert state==before
    if active:
        for action in (lifecycle.unlock_lifecycle_configuration,exposure.unlock_exposure_design,loop.unlock_sim_loop_for_edit):
            with pytest.raises(ValueError): action()
            assert state==before
        loop._on_sim_loop_clear_execution_tags()
        assert state==before


def test_retaining_unlock_duplicate_order_frozen_flows_and_unfinished_draft(state):
    state['conditional_execution_rows']=[{'flow_id':'f','stage_index':i,'agent_type':'resident','action':'dock_and_send'} for i in range(2)]
    for _ in range(3):
        loop._on_sim_loop_lock(CONTENT)
        frozen=deepcopy(state['locked_conditional_execution'])
        draft=deepcopy(state['sim_loop_draft_stages'])
        loop.unlock_sim_loop_for_edit()
        assert state['sim_loop_ordered_tags']==['a','a']
        assert loop.conditional_execution_config_from_rows(state['conditional_execution_rows'])==frozen
        assert state['sim_loop_draft_stages']==draft
        before=deepcopy(dict(state));loop.unlock_sim_loop_for_edit();assert state==before
    loop.reset_sim_loop_configuration_state()
    assert state['sim_loop_ordered_tags']==[] and state['conditional_execution_rows']==[]


def test_restored_missing_order_is_recovered_and_unrecoverable_legacy_is_atomic(state):
    loop._on_sim_loop_lock(CONTENT)
    state['sim_loop_ordered_tags']=[]
    loop.unlock_sim_loop_for_edit();assert state['sim_loop_ordered_tags']==['a','a']
    loop._on_sim_loop_lock(CONTENT)
    state['sim_loop_ordered_tags']=[]
    state['locked_execution_plan'][0]['step_id']='legacy'
    before=deepcopy(dict(state))
    with pytest.raises(ValueError,match='recovered'): loop.unlock_sim_loop_for_edit()
    assert state==before


def test_durable_status_failure_after_render_blocks_native_commit(state):
    before=deepcopy(dict(state))
    def unavailable(): raise OSError('unreadable status')
    with runtime_authoring_context(unavailable), pytest.raises(ValueError,match='status'):
        lifecycle.lock_lifecycle_configuration()
    assert state.pop('simulation_headless_project_active') is True
    assert state==before


def test_failed_execution_validation_never_publishes_lock(state):
    state['sim_loop_ordered_tags']=['missing']
    before=deepcopy(dict(state))
    with pytest.raises(ValueError):loop._on_sim_loop_lock(CONTENT)
    assert state==before
