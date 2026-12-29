"""Isolated browser harness for the real production page; never imported by it.

Run with Streamlit from the repository root. Storage and provider configuration
are temporary. Simulation dispatch and outbound network calls are prohibited.
Fixtures use production topology factories.
"""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys
import tempfile

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'sim'), str(ROOT)]


@st.cache_resource
def sandbox():
    directory = tempfile.TemporaryDirectory(prefix='dashboard-ui-review-')
    base = Path(directory.name)
    for name in ('projects', 'artifacts', 'providers', 'matplotlib'):
        (base / name).mkdir()
    return directory


base = Path(sandbox().name)
os.environ['PRE_SIMULATION_PROJECT_ROOT'] = str(base / 'projects')
os.environ['SIMULATION_ARTIFACT_RUNTIME_ROOT'] = str(base / 'artifacts')
os.environ['MPLCONFIGDIR'] = str(base / 'matplotlib')

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.llm import llm_config_panel_sim_engine as llm
from simulation_engine import headless

llm.CONFIG_DIR = base / 'providers'


def no_dispatch(*args, **kwargs):
    raise RuntimeError('Simulation dispatch is disabled in the isolated UI review.')


for name in ('start_simulation_run', 'retry_simulation_run', 'retry_simulation_finalization'):
    setattr(headless, name, no_dispatch)

if not getattr(sys, '_dashboard_review_audit_installed', False):
    def audit(event, args):
        if event == 'socket.connect':
            raise RuntimeError('Outbound connections are disabled in the isolated UI review.')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            credentials = ROOT / 'sim/llm API'
            if credentials == path or credentials in path.parents:
                raise RuntimeError('Production credential access is disabled in the UI review.')
    sys.addaudithook(audit)
    sys._dashboard_review_audit_installed = True


def build_fixture(kind):
    state = pte.build_empty_topology_state()
    if kind == 'empty':
        state.layer_.clear()
        state.visible_layer_ids.clear()
        state.active_layer_id = None
        pte.touch_topology(state)
        return state
    count = 5 if kind == 'dense' else 2
    while len(state.layer_) < count:
        pte.add_layer(state)
    by_layer = {}
    for layer in state.layer_:
        for cluster_index in range(4 if kind == 'dense' else 1):
            if kind != 'dense':
                pte.add_cluster(state, layer_id=layer.layer_id, agent_count=5)
                continue
            # The authoring control caps new clusters at 30. An imported dense
            # fixture can have 50 children; use production geometry/factories
            # without changing that authoring limit or copying layout logic.
            x, y = (cluster_index % 2) * 8.0, (cluster_index // 2) * 8.0
            cluster = pte.add_node(state, kind=pte.NODE_CLUSTER,
                                   layer_id=layer.layer_id, x=x, y=y)
            for child_x, child_y in pte.adaptive_cluster_layout(x, y, 50, 1.15).positions:
                child = pte.add_node(state, kind=pte.NODE_AGENT,
                                     layer_id=layer.layer_id, x=child_x, y=child_y)
                child.data['cluster_parent_id'] = cluster.id
                layer.cluster_membership.setdefault(cluster.id, set()).add(child.id)
                layer.edges.append(pte.make_edge(cluster.id, child.id, pte.EDGE_CLUSTER_MEMBERSHIP))
        by_layer[layer.layer_id] = [n.id for n in layer.nodes if pte.node_kind(n) == pte.NODE_AGENT]
    generator = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=2)
    for layer in state.layer_:
        ids = by_layer[layer.layer_id]
        for a, b in zip(ids[::2], ids[1::2]):
            layer.edges.append(pte.make_edge(a, b, pte.EDGE_WITHIN_LAYER))
        next_ids = by_layer[layer.layer_id % count + 1]
        for a, b in zip(ids[:len(ids)//2], next_ids[:len(ids)//2]):
            layer.edges.append(pte.make_edge(a, b, pte.EDGE_CROSS_LAYER))
        layer.edges.append(pte.make_edge(generator.id, ids[0],
                                        pte.EDGE_WITHIN_LAYER if layer.layer_id == 2 else pte.EDGE_CROSS_LAYER))
    for aid, descriptor in state.agent_descriptors.items():
        descriptor.update(agent_type='resident', profile={'age': 35}, role='Resident')
    state.visible_layer_ids = set(by_layer)
    state.active_layer_id = 1
    state.selected_element_id = None
    pte.normalize_topology_editor_state(state)
    pte.touch_topology(state)
    return state


def queue_fixture(kind):
    layout = st.session_state.get('simulation_dashboard_layout', 'Original')
    st.session_state.clear()
    st.session_state['simulation_dashboard_layout'] = 'Preview' if kind in {'abm','dense_abm'} else layout
    st.session_state['_review_pending_fixture'] = kind


if st.session_state.pop('_review_open_abm', False):
    from simulation_engine.interface_designs.dashboard_preview import reconcile_draft_generation
    reconcile_draft_generation(st.session_state)
    st.session_state['simulation_dashboard_view'] = 'ABM view'

# A manual rerun can reuse imported views when the file watcher is
# unavailable. Reload changed presentation modules in this isolated session.
import hashlib
import importlib
_review_sources = getattr(sys, '_dashboard_review_source_hashes', {})
for module_name in (
    'simulation_engine.interface_designs.cross_layer_plotly_editor',
    'simulation_engine.interface_designs.dashboard_preview',
    'simulation_engine.interface_designs.element_settings_card_editor',
    'simulation_engine.interface_designs.preview_element_workspace',
    'simulation_engine.interface_designs.abm_canvas_view',
    'simulation_engine.interface_designs.abm_workspace_view',
    'simulation_engine.llm.llm_config_panel_sim_engine',
    'simulation_engine.interface_designs.sim_loop_config',
    'simulation_engine.interface_designs.execution_canvas_layout',
    'simulation_engine.interface_designs.execution_canvas_view',
    'simulation_engine.interface_designs.execution_workspace_view',
    'simulation_engine.interface_designs.llm_workspace_view',
    'simulation_engine.interface_designs.exposure_ui',
    'simulation_engine.interface_designs.lifecycle_config_section',
    'simulation_engine.interface_designs.policy_workspace_view',
    'simulation_engine.interface_designs.dashboard_workflow_view',
):
    module = sys.modules.get(module_name)
    if module is not None:
        digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if _review_sources.get(module_name) != digest:
            importlib.reload(module)
            _review_sources[module_name] = digest
            for key in ('preview_execution_model_cache', 'preview_execution_figure_cache',
                        'preview_abm_figure_cache'):
                st.session_state.pop(key, None)
sys._dashboard_review_source_hashes = _review_sources
llm.CONFIG_DIR = base / 'providers'

namespace = runpy.run_path(str(ROOT / 'sim/simulation_engine/interface_designs/interface_v0.0004_1.py'))
pending = st.session_state.pop('_review_pending_fixture', None)
if pending:
    state = build_fixture('dense' if pending == 'dense_abm' else 'small' if pending == 'abm' else pending)
    st.session_state['interface_plotly_topology_state'] = state
    namespace['_commit_plotly_topology_to_interface_state'](state, allow_empty_default=True)
    st.session_state['interface_plotly_topology_pending_visible_layers'] = sorted(state.visible_layer_ids)
    st.session_state['_review_fixture_name'] = pending
    if pending in {'abm', 'dense_abm'}:
        # Network-only starting point: the new dashboard authors ABM before
        # the native LLM configuration. No downstream locks are fabricated.
        st.session_state['grid_subgrid_size'] = (20, 5)
        st.session_state['_review_open_abm'] = True
        for index, descriptor in enumerate(st.session_state['agent_descriptors'].values()):
            descriptor['agent_type'] = 'resident' if index % 2 == 0 else 'worker'
        # Use the native lock owner so policy review includes real incoming
        # audiences, rather than a lock flag with an empty signaling batch.
        namespace['lock_network_design_from_interface']()

    st.rerun()

with st.sidebar:
    st.divider()
    st.caption('Isolated production UI review · temporary storage · simulation dispatch disabled')
    for kind, label in (('small', 'Load small review fixture'), ('abm', 'Load ABM review fixture'), ('dense', 'Load 1000-Agent review fixture'), ('dense_abm', 'Load 1000-Agent ABM fixture'), ('empty', 'Load empty review fixture')):
        st.button(label, on_click=queue_fixture, args=(kind,), key=f'review_fixture_{kind}')
    if st.session_state.get('_review_fixture_name'):
        st.caption('Review fixture: ' + st.session_state['_review_fixture_name'])
