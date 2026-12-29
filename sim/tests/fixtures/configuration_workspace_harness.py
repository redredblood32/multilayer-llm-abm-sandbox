"""Real production configuration gates/renderers, isolated from projects and LLM I/O.

Set SIM_CONFIGURATION_SOURCE to the preserved interface for before/after runs;
import the matching source modules via PYTHONPATH. Graph work is real topology
normalization, Plotly construction and serialization, not an artificial sleep.
"""
from __future__ import annotations
import ast
import inspect
import logging
import os
from pathlib import Path
import streamlit as st
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import abm_grid_design_section as abm
from simulation_engine.interface_designs.abm_grid_design_section import render_abm_design_section
from simulation_engine.interface_designs.lifecycle_config_section import render_lifecycle_configuration_section, _extract_locked_lifecycle_colors
from simulation_engine.interface_designs.exposure_ui import render_exposure_design_section, ensure_exposure_design_state
from simulation_engine.interface_designs.sim_loop_config import render_sim_loop_config, build_sim_loop_content, ensure_sim_loop_config_state
from simulation_engine.interface_designs.lock_flow import runtime_authoring_context, llm_unlock_is_blocked, abm_progress_is_locked, network_unlock_is_blocked
from simulation_engine.llm import llm_config_panel_sim_engine as llm
from simulation_engine.llm.llm_config_panel_sim_engine import render_sim_engine_llm_configuration

SOURCE = Path(os.environ.get('SIM_CONFIGURATION_SOURCE', str(Path(__file__).resolve().parents[2] / 'simulation_engine/interface_designs/interface_v0.0004_1.py')))
source = SOURCE.read_text()
coordinated = 'def _render_configuration_workspace_fragment' in source
if coordinated:
    from simulation_engine.interface_designs.configuration_fragment_routing import CONFIGURATION_FRAGMENT_KEY, configuration_render_context, flush_configuration_refresh
logger = logging.getLogger(__name__)
ACTIVE_SIMULATION_PROJECT_KEY = '_fixture_active_project'

def _guard_workspace_fragment():
    # This routing fixture seeds its own workspace; bootstrap/recovery is
    # exercised by the production-page integration suite.
    return True

def _require_active_idle_simulation_project(project_id):
    return None

def _read_project_simulation_view(project_id):
    return None

def _simulation_run_is_nonterminal(view):
    return False

def _render_run_section():
    st.subheader('Run Simulation')
    st.button('Run Simulation', key='fixture_run', disabled=True)

def resolve_cluster_membership(layer):
    return layer.cluster_membership

def _is_agent_identifier(identifier, *, node_data=None):
    return identifier.startswith('agent-')

def _is_generator_identifier(identifier, *, node_data=None):
    return identifier.startswith('generator-')

# Credential-free test provider: no calls or writes to the user's provider files.
llm._read_provider_config = lambda provider: {}
llm._write_provider_config = lambda *args: None
llm._test_ollama_connection = lambda host: (True, 'Fixture connection')

st.session_state['fixture_full_runs'] = st.session_state.get('fixture_full_runs', 0) + 1
if not st.session_state.get('_fixture_initialized'):
    graph = pte.TopologyEditorState()
    pte.add_layer(graph)
    requested_agents = int(os.environ.get('SIM_CONFIGURATION_AGENTS', '4'))
    remaining_agents = requested_agents
    while remaining_agents:
        count = min(pte.CLUSTER_AGENT_MAX, remaining_agents)
        pte.add_cluster(graph, agent_count=count)
        remaining_agents -= count
    assert len(graph.agent_descriptors) == requested_agents
    st.session_state.fixture_actual_agents = len(graph.agent_descriptors)
    graph.collapsed_by_layer = {graph.active_layer_id: set()}
    agents = sorted(graph.agent_descriptors)
    for i, agent_id in enumerate(agents):
        graph.agent_descriptors[agent_id]['agent_type'] = 'Resident'
        graph.agent_descriptors[agent_id]['profile'] = {'age': 30+i, 'district': 'north'}
    layer = graph.layer_[0]
    layer.edges.extend(pte.make_edge(a, b, pte.EDGE_WITHIN_LAYER) for a,b in zip(agents, agents[1:]))
    st.session_state.fixture_graph = graph
    st.session_state.layer_ = graph.layer_
    st.session_state.agent_descriptors = graph.agent_descriptors
    st.session_state.generator_descriptors = {}
    st.session_state.signaling_payload_batch = []
    st.session_state.is_network_locked = True
    defaults = dict(simulation_dashboard_layout='Original', grid_subgrid_size=(8,4), simulation_type='Bushfires', grid_lock=False,
        locked_grid_size=None, locked_subgrid_size=None, locked_simulation_type=None,
        abm_authoring_mode=abm.MANUAL_ABM_MODE, abm_design_locked=False, locked_abm_payload=None,
        abm_lock_error=None, decision_points=[{'id':'dp-1','name':'Decision point 1'}],
        dp_colors={}, dp_is_saved={}, lifecycle_locked=False, lifecycle_locked_payload=None,
        lifecycle_rule_rows=[], lifecycle_rule_source_signature=None, lifecycle_lock_error=None,
        simulation_headless_project_active=False)
    for k,v in defaults.items(): st.session_state[k]=v
    ensure_exposure_design_state(); ensure_sim_loop_config_state()
    llm._init_state(llm.SHARED_PROVIDER_NAMESPACE,1)
    llm._lock_provider(llm.SHARED_PROVIDER_NAMESPACE,'ollama')
    st.session_state[llm._key('provider_selectbox',llm.SHARED_PROVIDER_NAMESPACE)]='Ollama'
    if os.environ.get('SIM_CONFIGURATION_STAGE') == 'abm':
        for namespace in llm._role_namespaces():
            llm._restore_locked_descriptor(namespace, {'provider':'ollama','model':'hermes-4:405b','timeout':120,
                'request_kwargs':{'temperature':0.7,'max_tokens':1000}, 'concurrent_requests':1,'api_key_status':'missing'})
    llm.publish_sim_engine_llm_configuration()
    st.session_state['_fixture_initialized'] = True

st.session_state['fixture_topology_runs'] = st.session_state.get('fixture_topology_runs',0)+1
pte.normalize_topology_editor_state(st.session_state.fixture_graph)
figure = pte.build_topology_figure(st.session_state.fixture_graph)
figure.to_json()
if os.environ.get('SIM_CONFIGURATION_SHOW_GRAPH') == '1':
    st.plotly_chart(figure, key='fixture_topology_chart')
st.caption(f"Full app executions: {st.session_state.fixture_full_runs}")

if coordinated:
    names = {'_configuration_upstream_signature','_synchronize_configuration_upstream_controls','_render_configuration_workspace_fragment'}
    nodes = [n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    owner_node = next(n for n in nodes if n.name=='_render_configuration_workspace_fragment')
    counter = ast.parse("st.session_state['fixture_owner_runs'] = st.session_state.get('fixture_owner_runs',0)+1").body[0]
    owner_node.body.insert(1,counter)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(SOURCE),'exec'),globals())
    st.session_state['_configuration_upstream_rendered_signature'] = _configuration_upstream_signature()
    _render_configuration_workspace_fragment()
else:
    bottom = source[source.rindex('\nsim_loop_content = None\n')+1:]
    exec(compile(bottom,str(SOURCE),'exec'),globals())
