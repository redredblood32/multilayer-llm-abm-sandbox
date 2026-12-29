from pathlib import Path
import ast
from copy import deepcopy
import pytest
from tests.fragment_app_test import FragmentAppTest
from simulation_engine.interface_designs import dashboard_preview as view

HARNESS = '''
import streamlit as st
from simulation_engine.interface_designs import dashboard_preview as v
ss=st.session_state
ss['app_runs']=ss.get('app_runs',0)+1
ss.setdefault('layer_', [{'id':1}])
ss.setdefault('is_network_locked',True)
def hit(name):ss[name]=ss.get(name,0)+1
def toolbox():
 hit('toolbox_runs')
 st.number_input('Cluster count',key='interface_plotly_topology_cluster_agent_count',value=5)
def architecture():hit('canvas_runs');st.text('CANVAS')
def element():
 hit('element_runs')
 st.text_input('Identity',key='element_identity_fixture_agent_1_label')
 st.button('Save',key='element_identity_fixture_agent_1_save')
def configuration():
 hit('configuration_runs')
 st.number_input('Timeout',key='timeout_sim_engine_agent_summary',value=120)
 st.slider('Temperature',key='param_openrouter_temperature_sim_engine_agent_summary',value=0.6)
 st.text_input('API key',key='api_key_test_sim_engine_shared_provider')
 st.data_editor([{'budget':1}],key='lifecycle_rule_editor__fixture')
 st.button('Lock',key='lock_llm_sim_engine_agent_summary')
def replace():
 for key in list(ss):
  if v.owns_draft_key(key):del ss[key]
 ss['layer_']=[{'id':2}]
 ss['is_network_locked']=False
 st.rerun()
if v.render_layout_selector()=='Original':
 toolbox();architecture();element();configuration()
else:
 v.render_preview(toolbox=toolbox,architecture=architecture,element=element,
 configuration=configuration,upstream_signature=lambda:('project',True,False,False))
st.button('Replace project',on_click=replace)
'''

@pytest.fixture
def app(tmp_path):
 p=tmp_path/'shell.py';p.write_text(HARNESS)
 app=FragmentAppTest.from_file(p)
 app.session_state['_simulation_dashboard_layout_override'] = 'Original'
 app.run()
 assert not app.exception
 return app

def choose(app,key,value):
 if key == view.LAYOUT_KEY:
  app.session_state['_simulation_dashboard_layout_override'] = value
  app.run()
  assert app.session_state[key] == value
 else:
  app.radio(key=key).set_value(value).run()
 assert not app.exception


def test_routes_are_exclusive_and_canonical_state_survives(app):
 before=deepcopy(app.session_state['layer_'])
 assert app.session_state[view.LAYOUT_KEY]=='Original'
 assert not any(r.key==view.LAYOUT_KEY for r in app.radio)
 choose(app,view.LAYOUT_KEY,'Preview')
 config=app.session_state.configuration_runs
 canvas=app.session_state.canvas_runs
 choose(app,view.VIEW_KEY,'Configuration')
 assert app.session_state.canvas_runs==canvas
 assert app.session_state.configuration_runs==config+1
 assert app.session_state['layer_']==before
 assert app.session_state.is_network_locked
 assert not any(t.value=='CANVAS' for t in app.text)
 choose(app,view.VIEW_KEY,'Layer view')
 assert app.session_state.canvas_runs==canvas+1
 assert app.session_state.configuration_runs==config+1
 choose(app,view.LAYOUT_KEY,'Original')
 assert app.session_state['layer_']==before
 assert app.session_state.is_network_locked


def test_navigation_preserves_editor_values_without_replaying_buttons(app):
 app.number_input(key='timeout_sim_engine_agent_summary').set_value(173).run()
 app.slider(key='param_openrouter_temperature_sim_engine_agent_summary').set_value(0.3).run()
 app.text_input(key='element_identity_fixture_agent_1_label').set_value('New label').run()
 choose(app,view.LAYOUT_KEY,'Preview')
 choose(app,view.VIEW_KEY,'Configuration')
 assert app.number_input(key='timeout_sim_engine_agent_summary').value==173
 assert app.slider(key='param_openrouter_temperature_sim_engine_agent_summary').value==0.3
 choose(app,view.VIEW_KEY,'Layer view')
 assert app.text_input(key='element_identity_fixture_agent_1_label').value=='New label'
 assert not app.button(key='element_identity_fixture_agent_1_save').value


def test_replacement_cannot_resurrect_deleted_values(app):
 app.number_input(key='timeout_sim_engine_agent_summary').set_value(173).run()
 choose(app,view.LAYOUT_KEY,'Preview')
 app.button[-1].click().run()
 assert not app.exception
 choose(app,view.VIEW_KEY,'Configuration')
 assert app.number_input(key='timeout_sim_engine_agent_summary').value==120
 assert app.session_state['layer_']==[{'id':2}]
 assert not app.session_state.is_network_locked


def test_local_navigation_does_not_execute_app_or_hidden_canvas(app):
 choose(app,view.LAYOUT_KEY,'Preview')
 runs=app.session_state.app_runs
 canvas=app.session_state.canvas_runs
 choose(app,view.VIEW_KEY,'Configuration')
 assert app.session_state.app_runs==runs
 assert app.session_state.canvas_runs==canvas
 app.number_input(key='timeout_sim_engine_agent_summary').set_value(190).run()
 assert app.session_state.app_runs==runs
 assert app.session_state.canvas_runs==canvas

@pytest.mark.parametrize('key',[
 'interface_plotly_topology_chart','api_key_OpenAI_sim_engine_shared_provider',
 'element_settings_cluster_profile_uploader_x','unrelated_widget',
])
def test_non_drafts_excluded(key):
 assert not view.owns_draft_key(key)


def test_main_routes_to_production_owners():
 # Replace the obsolete pre-migration source snapshot with an explicit ownership check.
 path = Path(__file__).resolve().parents[1] / 'simulation_engine/interface_designs/interface_v0.0004_1.py'
 tree = ast.parse(path.read_text(encoding='utf-8'))
 calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and
          isinstance(n.func,ast.Attribute) and n.func.attr=='render_preview']
 assert len(calls)==1
 keywords = {k.arg:ast.unparse(k.value) for k in calls[0].keywords}
 assert keywords['workflow_view']=='_render_new_dashboard_workflow'
 assert keywords['abm_synchronize']=='_synchronize_configuration_upstream_controls'
 assert keywords['abm_view']=='abm_workspace_view.render_abm_workspace'
 assert {'toolbox','architecture','element','configuration'} <= keywords.keys()
 assert not any(isinstance(n,ast.ImportFrom) and 'mocks' in (n.module or '') for n in ast.walk(tree))


def test_actual_page_preview_reuses_production_gates_and_preserves_topology(tmp_path,monkeypatch):
 from tests.test_simulation_interface_lock_flow import _make_ready_project, INTERFACE
 from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot
 from simulation_engine.shared.pre_simulation_project_reader import PROJECT_ROOT_ENV
 _make_ready_project(tmp_path)
 monkeypatch.setenv(PROJECT_ROOT_ENV,str(tmp_path/'projects'))
 monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT',str(tmp_path/'artifacts'))
 app=FragmentAppTest.from_file(INTERFACE).run()
 next(b for b in app.button if b.label=='Project & artefacts').click().run()
 app.selectbox(key='project_network_selector').select('1').run()
 app.button(key='load_project_network_btn').click().run()
 assert not app.exception
 before=canonical_toolbox_snapshot(app.session_state['interface_plotly_topology_state'])
 choose(app,view.LAYOUT_KEY,'Preview')
 next(b for b in app.button if b.label=='Lock').click().run()
 assert not app.exception
 assert app.session_state.is_network_locked
 # The production Preview route is scalar state behind native main tabs.
 assert app.session_state[view.VIEW_KEY]=='Layer view'
 next(b for b in app.button if b.label=='ABM view').click().run()
 assert app.session_state[view.VIEW_KEY]=='ABM view'
 assert not any(r.key==view.VIEW_KEY for r in app.radio)
 assert app.session_state['preview_workflow_stage']=='Parameters'
 assert any(b.label=='Lock grid size' for b in app.button)
 assert not any(h.value=='System Architecture' for h in app.header)
 assert not any(h.value=='ABM Design' for h in app.header)
 assert canonical_toolbox_snapshot(app.session_state['interface_plotly_topology_state'])==before
 next(b for b in app.button if b.key=='preview_workflow_main_0').click().run()
 assert not app.exception and app.session_state[view.VIEW_KEY]=='Layer view'
 assert any(b.label=='Unlock' for b in app.button)
 choose(app,view.LAYOUT_KEY,'Original')
 assert any(h.value=='System Architecture' for h in app.header)
 assert any(h.value=='LLM Configuration' for h in app.header)
 assert app.session_state.is_network_locked


def test_artifact_generation_drops_ui_only_values_but_keeps_restored_parameters():
 state={
  '_dashboard_draft_generation':('p','old-run'),
  '_dashboard_retained_widget_keys':('element_identity_old_agent_label','param_openrouter_temperature_sim_engine_agent_summary'),
  'active_simulation_project_id':'p','active_run_id':'restored-run',
  'element_identity_old_agent_label':'obsolete',
  'param_openrouter_temperature_sim_engine_agent_summary':0.4,
  view.VIEW_KEY:'Configuration',
  '_simulation_configuration_action':('simulation_configuration','lock'),
 }
 view.reconcile_draft_generation(state)
 assert 'element_identity_old_agent_label' not in state
 assert state['param_openrouter_temperature_sim_engine_agent_summary']==0.4
 assert '_simulation_configuration_action' not in state
 assert state[view.VIEW_KEY]=='Layer view'
