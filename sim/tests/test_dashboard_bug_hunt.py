"""Mounted regression tests for the Preview dashboard."""
from copy import deepcopy

import pytest

from tests.fragment_app_test import FragmentAppTest
from tests.test_llm_workspace_view import APP, PROVIDER_KEY, PLANNER_NS
from tests.llm_lock_steps import set_group_provider
from simulation_engine.interface_designs import llm_workspace_view as llm
from simulation_engine.llm import llm_config_panel_sim_engine as panel


@pytest.mark.parametrize('damage', ['missing_model', 'null_kwargs', 'list_kwargs', 'unsupported_model'])
def test_invalid_llm_draft_remains_recoverable_in_overview(tmp_path, monkeypatch, damage):
    # Simulate an invalid in-memory/legacy draft; use only an isolated key store.
    monkeypatch.setattr(panel, 'CONFIG_DIR', tmp_path)
    source = tmp_path / 'llm.py'
    source.write_text(APP)
    app = FragmentAppTest.from_file(source).run()
    set_group_provider(app, 'generator', 'Ollama')
    assert not app.exception
    key = panel._state_keys(PLANNER_NS)['payload']
    draft = deepcopy(app.session_state[key])
    if damage == 'missing_model':
        draft.pop('model')
    elif damage == 'unsupported_model':
        draft['model'] = 'unavailable-restored-model'
    else:
        draft['request_kwargs'] = None if damage == 'null_kwargs' else []
    app.session_state[key] = draft
    app.run()
    assert not app.exception
    assert app.session_state[key] == draft
    if damage in ('null_kwargs', 'list_kwargs'):
        # Live model controls rebuild empty request options before validation.
        descriptor, error = llm.validated_role_draft(
            app.session_state.filtered_state, 'generator.planner'
        )
        assert error is None and isinstance(descriptor['request_kwargs'], dict)
        assert descriptor['model'] == draft['model']
        assert not app.button(key=llm.PREFIX + 'lock_generator').disabled
    else:
        assert app.button(key=llm.PREFIX + 'lock_generator').disabled
    assert app.error
    app.button(key=llm.PREFIX + 'repair_role').click().run()
    assert not app.exception
    assert not app.button(key=llm.PREFIX + 'lock_generator').disabled


EXECUTION_APP = '''
import streamlit as st
from simulation_engine.interface_designs import execution_canvas_view as canvas
from simulation_engine.interface_designs import execution_canvas_layout as layout
from simulation_engine.interface_designs import execution_workspace_view as workspace
from tests.test_execution_canvas_view import _content
ss = st.session_state
ss['sim_loop_ordered_tags'] = ['agent-1', 'cluster-1']
ss['conditional_execution_rows'] = [
 {'flow_id':'flow_0','stage_index':0,'agent_type':'citizen','action':'dock_and_send'},
 {'flow_id':'flow_0','stage_index':1,'layer_id':2,'action':'dock_and_send'},
]
ss.setdefault('preview_execution_full_open', True)
ss.setdefault('preview_execution_full_details', True)
content = _content()
order, flows = canvas.draft_canvas_inputs()
model = canvas.cached_execution_model(content, order, flows)
ss[canvas.SELECTION_KEY] = (layout.FLOW, 'flow_0', 0, model['revision'], model['token'])
canvas.render_execution_canvas(content, order=order, flows=flows, locked=False)
'''


def test_full_view_is_chart_only_and_preserves_selection(tmp_path):
    source = tmp_path / 'execution.py'
    source.write_text(EXECUTION_APP)
    app = FragmentAppTest.from_file(source).run()
    assert not app.exception
    from simulation_engine.interface_designs import execution_canvas_view as canvas
    assert not any(h.value == 'Execution inspector' for h in app.subheader)
    assert len(app.get('plotly_chart')) == 2
    selection = app.session_state[canvas.SELECTION_KEY]
    app.session_state['preview_execution_full_open'] = False
    app.run()
    assert not app.exception
    assert len(app.get('plotly_chart')) == 1
    assert app.session_state[canvas.SELECTION_KEY] == selection


@pytest.mark.parametrize('changed,expected', [
    ({'simulation_headless_project_active': True}, 'status is unavailable'),
    ({'sim_loop_locked': True}, 'unlock Conditional Execution'),
    ({'abm_design_locked': False}, 'lock ABM Design'),
    ({'active_simulation_project_id': 'replacement'}, None),
])
def test_rejected_execution_commit_notifies_current_workspace_only(monkeypatch, changed, expected):
    from simulation_engine.interface_designs import execution_workspace_view as workspace
    from simulation_engine.interface_designs.dashboard_workflow_view import action_generation
    from tests.test_execution_canvas_view import _content
    state = dict(is_network_locked=True, abm_design_locked=True, llm_locked=True,
                 provider_locked=True, exposure_locked=True, lifecycle_locked=True,
                 active_simulation_project_id='project')
    calls, messages = [], []
    state[workspace.PREFIX + 'pending'] = (action_generation(state), lambda: calls.append(True), (), {})
    state.update(changed)
    monkeypatch.setattr(workspace.st, 'session_state', state)
    monkeypatch.setattr(workspace.st, 'toast', messages.append)
    workspace._consume_action(_content())
    assert not calls
    assert workspace.PREFIX + 'pending' not in state
    if expected:
        assert len(messages) == 1 and expected in messages[0]
    else:
        assert not messages  # obsolete project callbacks stay silent


def test_original_partial_llm_lock_survives_return_to_preview(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, 'CONFIG_DIR', tmp_path)
    source = tmp_path / 'layouts.py'
    source.write_text('''
import streamlit as st
from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.interface_designs.dashboard_preview import retain_editor_values
from simulation_engine.llm import llm_config_panel_sim_engine as panel
st.session_state.setdefault('is_network_locked', True)
st.session_state.setdefault('abm_design_locked', True)
st.session_state.setdefault('generator_descriptors', {'gen-1': {}})
retain_editor_values()
mode=st.radio('Layout', ['Preview','Original'], key='layout')
if mode=='Preview':
 view.render_llm_workspace(navigation=lambda: None, synchronize=lambda: None)
else:
 panel.render_sim_engine_llm_configuration()
''')
    app = FragmentAppTest.from_file(source).run()
    assert not app.exception
    app.radio(key='layout').set_value('Original').run()
    set_group_provider(app, 'generator', 'Ollama')
    app.button(key=llm.PREFIX + 'lock_generator').click().run()
    assert not app.exception
    before = deepcopy(app.session_state['sim_engine_llm_configuration'])
    assert not before['all_locked'] and before['generator']['planner'] is not None
    app.radio(key='layout').set_value('Preview').run()
    assert not app.exception
    assert app.session_state['sim_engine_llm_configuration'] == before


def test_provider_reconciliation_cannot_reset_drafts_during_unavailable_run_state(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, 'CONFIG_DIR', tmp_path)
    state = {PROVIDER_KEY: 'OpenRouter', 'preview_llm_provider_generation': 'openrouter'}
    llm.ensure_role_drafts(state, 'openrouter')
    state[PROVIDER_KEY] = 'Ollama'  # widget change just before durable status fails
    state['simulation_headless_project_active'] = True
    before = deepcopy(state)
    monkeypatch.setattr(llm.st, 'session_state', state)
    assert llm.reconcile_provider_change(state) is None
    assert state == before
    state['simulation_headless_project_active'] = False
    # A global seed change cannot overwrite existing role-local drafts.
    assert llm.reconcile_provider_change(state) is None
    assert llm.staged_provider(state) == 'ollama'
    assert all(state[panel._state_keys(ns)['payload']]['provider'] == 'openrouter'
               for ns in llm.ROLE_NAMESPACES.values())
