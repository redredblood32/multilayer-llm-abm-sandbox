from pathlib import Path
import ast
import pytest
from tests.fragment_app_test import FragmentAppTest
from simulation_engine.interface_designs import dashboard_preview as view

HARNESS = '''
import streamlit as st
from simulation_engine.interface_designs import dashboard_preview as v
ss=st.session_state
for name in ('toolbox_runs','canvas_runs','element_runs','configuration_runs','abm_runs'):
 ss.setdefault(name,0)
def hit(name):ss[name]=ss.get(name,0)+1
def toolbox():hit('toolbox_runs')
def architecture():hit('canvas_runs');st.text('CANVAS')
def element():hit('element_runs')
def configuration():
 hit('configuration_runs')
 st.number_input('Timeout',key='timeout_sim_engine_agent_summary',value=120)
def synchronize_probe():ss['abm_synchronize_called']=True
@st.fragment(key='test_abm_nested')
def abm_view(navigation,synchronize):
 hit('abm_runs')
 ss['abm_synchronize_injected']=callable(synchronize)
 synchronize()
 navigation()
 st.radio('ABM stage',['Parameters','Spawn & Color'],key='preview_abm_stage',horizontal=True)
 st.radio('Decision point',['dp-1','dp-2'],key='preview_abm_dp_id')
def replace():
 ss['active_simulation_project_id']='project-2'
 ss['active_run_id']='run-2'
 ss['preview_abm_figure_cache']=('stale','figure')
 ss['preview_abm_pending']={'selected_ids':[7]}
 ss['abm_spawn_initial_positions']={'agent-1':(0,0)}
 st.rerun()
if v.render_layout_selector()=='Original':
 toolbox();architecture();element();configuration()
else:
 v.render_preview(toolbox=toolbox,architecture=architecture,element=element,
 configuration=configuration,upstream_signature=lambda:('project',True,False,False),
 abm_view=abm_view,abm_synchronize=synchronize_probe)
st.button('Replace project',key='abm_fixture_replace',on_click=replace)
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


def test_only_intentional_abm_preview_keys_are_drafts():
 for key in ('preview_abm_stage','preview_abm_dp_id','preview_abm_spread_view',
             'preview_abm_selection_mode','preview_abm_locate'):
  assert view.owns_draft_key(key)
 for key in ('preview_abm_figure_cache','preview_abm_spawn_cache','preview_abm_pending',
             'preview_abm_nonce','preview_abm_generation','preview_abm_seed_selection',
             'preview_abm_inspected_agent','preview_abm_inspected_subgrid',
             'preview_abm_chart_0_abcdef'):
  assert not view.owns_draft_key(key)


def test_generation_replacement_reconciles_abm_preview_without_touching_restored_state():
 state={
  '_dashboard_draft_generation':('p1','run-1'),
  '_dashboard_retained_widget_keys':('preview_abm_stage','preview_abm_locate'),
  'active_simulation_project_id':'p2','active_run_id':None,
  'preview_abm_stage':'Spawn & Color','preview_abm_locate':'agent-9',
  'preview_abm_figure_cache':('stale','figure'),
  'preview_abm_pending':{'selected_ids':[7]},
  'preview_abm_generation':(('p1','run-1'),),
  'abm_spawn_initial_positions':{'agent-1':(0,0)},
  'spread_abm_seed_state':{'1':True},
  view.VIEW_KEY:'ABM view',
 }
 view.reconcile_draft_generation(state)
 assert not [key for key in state if str(key).startswith('preview_abm_')]
 assert state['abm_spawn_initial_positions']=={'agent-1':(0,0)}
 assert state['spread_abm_seed_state']=={'1':True}
 assert state[view.VIEW_KEY]=='Layer view'
 assert state['_dashboard_draft_generation']==('p2',None)
 assert state['_dashboard_retained_widget_keys']==()


def test_same_project_new_run_reconciles_abm_preview_values():
 state={
  '_dashboard_draft_generation':('p1','run-1'),
  '_dashboard_retained_widget_keys':(),
  'active_simulation_project_id':'p1','active_run_id':'run-2',
  'preview_abm_stage':'Spawn & Color',
 }
 view.reconcile_draft_generation(state)
 assert 'preview_abm_stage' not in state


def test_first_run_on_same_project_keeps_abm_preview_drafts():
 state={
  '_dashboard_draft_generation':('p1',None),
  'active_simulation_project_id':'p1','active_run_id':'run-1',
  'preview_abm_stage':'Spawn & Color',
 }
 view.reconcile_draft_generation(state)
 assert state['preview_abm_stage']=='Spawn & Color'
 assert state['_dashboard_draft_generation']==('p1','run-1')


def test_abm_fragment_mounts_only_for_abm_view_without_hidden_canvas(app):
 assert app.session_state['abm_runs']==0
 choose(app,view.LAYOUT_KEY,'Preview')
 assert app.session_state['abm_runs']==0
 canvas=app.session_state['canvas_runs']
 config=app.session_state['configuration_runs']
 choose(app,view.VIEW_KEY,'ABM view')
 assert app.session_state['abm_runs']==1
 assert app.session_state['canvas_runs']==canvas
 assert app.session_state['configuration_runs']==config
 assert app.session_state['abm_synchronize_called'] is True
 assert app.session_state['abm_synchronize_injected'] is True
 choose(app,view.VIEW_KEY,'Configuration')
 assert app.session_state['abm_runs']==1
 assert app.session_state['canvas_runs']==canvas


def test_selected_stage_and_dp_survive_view_routes(app):
 choose(app,view.LAYOUT_KEY,'Preview')
 choose(app,view.VIEW_KEY,'ABM view')
 app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
 assert not app.exception
 app.radio(key='preview_abm_dp_id').set_value('dp-2').run()
 assert not app.exception
 choose(app,view.VIEW_KEY,'Configuration')
 assert app.session_state['preview_abm_stage']=='Spawn & Color'
 assert app.session_state['preview_abm_dp_id']=='dp-2'
 choose(app,view.VIEW_KEY,'Layer view')
 choose(app,view.VIEW_KEY,'ABM view')
 assert app.radio(key='preview_abm_stage').value=='Spawn & Color'
 assert app.radio(key='preview_abm_dp_id').value=='dp-2'


def test_abm_navigation_returns_to_configuration(app):
 choose(app,view.LAYOUT_KEY,'Preview')
 choose(app,view.VIEW_KEY,'ABM view')
 app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
 config=app.session_state['configuration_runs']
 app.radio(key=view.VIEW_KEY).set_value('Configuration').run()
 assert not app.exception
 assert app.radio(key=view.VIEW_KEY).value=='Configuration'
 assert view.ROUTE_INTENT_KEY not in app.session_state
 assert app.session_state['configuration_runs']==config+1
 assert app.session_state['preview_abm_stage']=='Spawn & Color'


def test_project_replacement_resets_abm_preview_ui(app):
 choose(app,view.LAYOUT_KEY,'Preview')
 choose(app,view.VIEW_KEY,'ABM view')
 app.radio(key='preview_abm_stage').set_value('Spawn & Color').run()
 assert not app.exception
 app.button(key='abm_fixture_replace').click().run()
 assert not app.exception
 assert app.radio(key=view.VIEW_KEY).value=='Layer view'
 assert 'preview_abm_stage' not in app.session_state
 assert 'preview_abm_figure_cache' not in app.session_state
 assert 'preview_abm_pending' not in app.session_state
 assert app.session_state['abm_spawn_initial_positions']=={'agent-1':(0,0)}
 assert not any(key.startswith('preview_abm_') for key in app.session_state['_dashboard_retained_widget_keys'])
 choose(app,view.VIEW_KEY,'ABM view')
 assert app.radio(key='preview_abm_stage').value=='Parameters'
 assert app.radio(key='preview_abm_dp_id').value=='dp-1'


def test_main_wires_abm_workspace_with_native_synchronize():
 root=Path(__file__).resolve().parents[2]
 tree=ast.parse((root/'sim/simulation_engine/interface_designs/interface_v0.0004_1.py').read_text())
 imported={alias.name.split('.')[-1] for node in ast.walk(tree)
  if isinstance(node,(ast.Import,ast.ImportFrom)) for alias in node.names}
 assert 'abm_workspace_view' in imported
 calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
  and isinstance(node.func,ast.Attribute) and node.func.attr=='render_preview']
 assert len(calls)==1
 keywords={kw.arg:kw.value for kw in calls[0].keywords}
 abm_view=keywords['abm_view']
 assert isinstance(abm_view,ast.Attribute) and abm_view.attr=='render_abm_workspace'
 assert isinstance(abm_view.value,ast.Name) and abm_view.value.id=='abm_workspace_view'
 synchronize=keywords['abm_synchronize']
 assert isinstance(synchronize,ast.Name)
 assert synchronize.id=='_synchronize_configuration_upstream_controls'


def test_real_dashboard_mounts_abm_and_routes_back_without_topology_rebuild(tmp_path,monkeypatch):
 from simulation_engine.interface_designs import topology_canvas_view as canvas
 from tests.test_dashboard_topology_integration import INTERFACE,button
 monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT',str(tmp_path/'projects'))
 monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT',str(tmp_path/'artifacts'))
 calls=[];native=canvas.render_topology_chart
 def counted(*args,**kwargs):
  calls.append(1);return native(*args,**kwargs)
 monkeypatch.setattr(canvas,'render_topology_chart',counted)
 app=FragmentAppTest.from_file(INTERFACE,default_timeout=40).run()
 choose(app,view.LAYOUT_KEY,'Preview')
 button(app,'Add Layer').click().run();button(app,'Add Agent Node').click().run()
 # Test-only Network gate. The new dashboard authors ABM before LLM.
 app.session_state['is_network_locked']=True
 # The production Preview route uses native main tab buttons, not a radio.
 def main_tab(label):
  next(b for b in app.button if b.key=='preview_workflow_main_'+str(('Layer view','ABM view').index(label))).click().run()
  assert not app.exception and app.session_state[view.VIEW_KEY]==label
 main_tab('ABM view')
 assert app.session_state['preview_workflow_stage']=='Parameters'
 count=len(calls)
 button(app,'Lock grid size').click().run();assert not app.exception
 assert app.session_state['preview_workflow_stage']=='Parameters'
 button(app,'Spawn & Colour').click().run()
 assert app.session_state['preview_workflow_stage']=='Spawn & Color'
 assert len(calls)==count
 main_tab('Layer view')
 assert len(calls)==count+1
 main_tab('ABM view')
 assert app.session_state['preview_workflow_stage']=='Spawn & Color'
 assert len(calls)==count+1
