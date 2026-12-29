"""Isolated ABM presentation harness; no provider, persistence or dispatch."""
import streamlit as st
from simulation_engine.interface_designs import abm_workspace_view as view
from simulation_engine.interface_designs import abm_spawn_design as spawn
from simulation_engine.interface_designs.cross_layer_plotly_editor import layer_container,StreamlitFlowNode

st.session_state['preview_harness_runs']=st.session_state.get('preview_harness_runs',0)+1
for key,value in dict(is_network_locked=True,llm_locked=True,provider_locked=True,
    layer_=[layer_container(layer_id=1,layer_key='one',nodes=[StreamlitFlowNode(id='a'),StreamlitFlowNode(id='b')])],
    agent_descriptors={'a':{'id':'a','type':'agent','agent_type':'Resident'},'b':{'id':'b','type':'agent','agent_type':'Worker'}},
    generator_descriptors={},active_run_id='review',active_simulation_project_id='project',
    grid_subgrid_size=(8,4),simulation_type='Bushfires',grid_lock=False,locked_grid_size=None,locked_subgrid_size=None,
    locked_simulation_type=None,abm_authoring_mode='manual',abm_design_locked=False,locked_abm_payload=None,abm_lock_error=None,
    decision_points=[{'id':'dp-1','name':'Decision point 1'}],dp_colors={},dp_is_saved={},
    lifecycle_locked=False,lifecycle_locked_payload=None,lifecycle_rule_rows=[],
    exposure_locked=False,exposure_locked_payload=None,sim_loop_locked=False).items():
    st.session_state.setdefault(key,value)
spawn.ensure_spawn_design_state(st.session_state)
view.render_abm_workspace(navigation=lambda:None,synchronize=lambda:None)
