"""Cluster draft/publish journey through the production rule editor and owners."""
from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path

from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte


def _cluster_app() -> AppTest:
    interface = Path(esc.__file__).with_name('interface_v0.0004_1.py')
    source = interface.read_text()
    tree = ast.parse(source)
    owners = {
        '_cluster_prompt_required_pages', '_normalize_cluster_prompt_draft',
        '_cluster_prompt_candidate', '_cluster_prompt_page_status_key',
        '_validate_cluster_task_planner_page', '_validate_cluster_simulation_agent_page',
        '_validate_cluster_tool_planner_page', '_cluster_child_grounding_summary',
        '_render_cluster_prompt_editor', '_save_cluster_prompt_draft_transaction',
        '_publish_cluster_prompt_transaction', '_finish_element_editor_commit',
    }
    constants = {
        'CLUSTER_PROMPT_DRAFT_KEY', 'CLUSTER_PROMPT_DRAFT_SCHEMA_VERSION',
        'CLUSTER_PROMPT_PAGE_TASK_PLANNER', 'CLUSTER_PROMPT_PAGE_SIMULATION_AGENT',
        'CLUSTER_PROMPT_PAGE_TOOL_PLANNER', 'CLUSTER_PROMPT_PAGE_TEMPORARY_EXIT',
    }
    extracted = '\n\n'.join(ast.get_source_segment(source, node) for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in owners
    ) or (
        isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants for target in node.targets
        )
    ))
    # Only the app-shell commit/receipt boundary is isolated. Rendering, draft
    # validation, publishing, child settings propagation and rebasing are real.
    harness = '''
from __future__ import annotations
from copy import deepcopy
from collections.abc import Mapping
from typing import Any
import json
import streamlit as st
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs.ui_feedback import render_issue
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import design_window_routing
from simulation_engine.sub_agents.agent_prompt_design import (
    AGENT_PROMPT_DESIGN_SCHEMA_VERSION, AGENT_PROMPT_DESIGN_SCHEMA_VERSION_V4,
    LEGACY_AGENT_PROMPT_FIELDS, AgentPromptDesignError, validate_agent_prompt_design,
    validate_authored_items, validate_temporary_exit_rules,
)
from tests.test_run_readiness import _prompt

def _commit_topology_state_transaction(mutate):
    candidate = deepcopy(st.session_state.topology)
    result = mutate(candidate)
    pte.normalize_topology_editor_state(candidate)
    st.session_state.topology = candidate
    st.session_state.agent_descriptors = deepcopy(candidate.agent_descriptors)
    return result, candidate

def _mark_candidate_settings_saved(candidate, ids):
    st.session_state.saved_ids = ids

def _identity_active_key(element_id): return 'identity_active_' + element_id
def _queue_element_setup_feedback(message): pass

if 'topology' not in st.session_state:
    topology = pte.TopologyEditorState()
    pte.add_layer(topology)
    cluster = pte.add_cluster(topology, agent_count=3)
    pte.save_node_settings(topology, cluster.id, label='Residents', settings={
        'temporary_exit_access': True, 'self_termination_access': False,
    })
    for index, child in enumerate(pte.child_agents_for_cluster(topology, cluster.id)):
        profile = {'age': 30 + index, 'objective': 'Return safely'}
        pathways = [{'kind': 'edge', 'source_var': 'age', 'target_var': 'objective',
                     'mechanism': 'Experience affects the objective.'}]
        pte.save_node_settings(topology, child.id, label=child.id, settings={
            'profile': profile, 'pathways': pathways,
        })
        esc.ensure_agent_state(st.session_state, child.id, profile=profile,
            pathways=pathways, prompt_design=None,
            self_termination_access=False, temporary_exit_access=True)
    children = pte.child_agents_for_cluster(topology, cluster.id)
    dirty = st.session_state[esc.CARD_STATE_REGISTRY_KEY][children[0].id]
    dirty['profile_rows'][0]['value'] = '99'
    dirty['pathway_rows'][0]['mechanisms'] = ['Pending individual relationship.']
    dirty['temporary_exit_rules'] = [{'rule_id': 'old_child_rule',
        'exit_colors': ['white'], 'condition': 'Old action.', 'return_colors': ['blue']}]
    dirty['dirty'] = True
    st.session_state.pending_profile = deepcopy(dirty['profile_rows'])
    st.session_state.pending_pathways = deepcopy(dirty['pathway_rows'])
    st.session_state.topology = topology
    st.session_state.cluster_id = cluster.id
    st.session_state.agent_descriptors = deepcopy(topology.agent_descriptors)
    layer = pte.get_layer(topology, 1)
    layer.cluster_form[cluster.id][pte.CLUSTER_PROMPT_DRAFT_KEY] = {
        'values': _prompt(schema_version='simulation_agent_prompt_design.v4',
                          temporary_exit_rules=[]),
        'saved_pages': ['task_planner', 'simulation_agent'],
    }
# Cluster drafts must save and publish before ABM design exists.
'''
    harness += '\n' + extracted + '''
layer = pte.get_layer(st.session_state.topology, 1)
_render_cluster_prompt_editor(layer, st.session_state.cluster_id,
    layer.cluster_form[st.session_state.cluster_id], active_section=st.session_state.get('test_active_section', 'temporary_exit'))
'''
    return AppTest.from_string(harness).run()


def _button(app, label):
    return next(b for b in app.button if b.label == label)


def test_cluster_rule_draft_publishes_to_all_children_and_rebases_open_editors():
    app = _cluster_app()
    assert not app.exception
    before = deepcopy(app.session_state.topology.agent_descriptors)
    assert _button(app, 'Publish design to child agents').disabled
    for _ in range(2):
        _button(app, 'Add temporary exit rule').click().run()
    conditions = [w for w in app.text_area if w.label == 'Explanation for stopping']
    for index, field in enumerate(conditions):
        field.set_value(f'Completed action {index}.')
    for field in app.multiselect:
        field.set_value(['yellow', 'red'] if field.label == 'Exit colours' else ['blue'])
    _button(app, 'Save Tool Planner draft').click().run()
    assert not app.exception
    cluster_id = app.session_state.cluster_id
    topology = app.session_state.topology
    layer = pte.get_layer(topology, 1)
    draft = layer.cluster_form[cluster_id][pte.CLUSTER_PROMPT_DRAFT_KEY]
    expected = deepcopy(draft['values']['temporary_exit_rules'])
    assert [rule['condition'] for rule in expected] == ['Completed action 0.', 'Completed action 1.']
    assert all(rule['exit_colors'] == ['yellow', 'red'] and rule['return_colors'] == ['blue']
               for rule in expected)
    assert 'temporary_exit' in draft['saved_pages']
    assert topology.agent_descriptors == before  # Saving a draft does not publish it.
    assert not _button(app, 'Publish design to child agents').disabled

    _button(app, 'Publish design to child agents').click().run()
    assert not app.exception
    topology = app.session_state.topology
    cluster_design = pte.get_layer(topology, 1).cluster_form[cluster_id]['agent_prompt_design']
    children = pte.child_agents_for_cluster(topology, cluster_id)
    assert set(app.session_state.saved_ids) == {cluster_id, *(c.id for c in children)}
    for child in children:
        descriptor = topology.agent_descriptors[child.id]
        form = pte.get_layer(topology, pte.node_layer_id(child)).node_form[child.id]
        buffer = app.session_state[esc.CARD_STATE_REGISTRY_KEY][child.id]
        for saved in (descriptor, form, app.session_state.agent_descriptors[child.id]):
            assert saved['temporary_exit_access'] is True
            assert saved['agent_prompt_design'] == cluster_design
            assert saved['profile'] == before[child.id]['profile']
            assert saved['pathways'] == before[child.id]['pathways']
        assert buffer['temporary_exit_rules'] == expected
    dirty = app.session_state[esc.CARD_STATE_REGISTRY_KEY][children[0].id]
    assert dirty['profile_rows'] == app.session_state.pending_profile
    assert dirty['pathway_rows'] == app.session_state.pending_pathways
    assert dirty['dirty'] is True
    assert not app.session_state[esc.CARD_STATE_REGISTRY_KEY][children[1].id]['dirty']
    dirty['temporary_exit_rules'][0]['return_colors'].append('white')
    topology.agent_descriptors[children[0].id]['agent_prompt_design']['temporary_exit_rules'][0]['condition'] = 'Child-only edit'
    assert cluster_design['temporary_exit_rules'] == expected
    assert topology.agent_descriptors[children[1].id]['agent_prompt_design']['temporary_exit_rules'] == expected
    assert pte.get_layer(topology, 1).node_form[children[0].id]['agent_prompt_design']['temporary_exit_rules'] == expected


def test_decomposition_draft_publish_clear_and_rebase_all_children():
    app = _cluster_app()
    _button(app, 'Add temporary exit rule').click().run()
    next(w for w in app.text_area if w.label == 'Explanation for stopping').set_value('I have reached shelter.')
    for field in app.multiselect:
        field.set_value(['red'] if field.label == 'Exit colours' else ['blue'])
    _button(app, 'Save Tool Planner draft').click().run()
    before = deepcopy(app.session_state.topology.agent_descriptors)
    app.session_state.test_active_section = 'decomposition'
    app.run()
    next(w for w in app.text_area if w.label == 'Additional instructions (optional)').set_value('Prioritize transport constraints.')
    _button(app, 'Save decomposition draft').click().run()
    assert not app.exception
    assert app.session_state.topology.agent_descriptors == before
    _button(app, 'Publish design to child agents').click().run()
    assert not app.exception
    topology = app.session_state.topology
    children = pte.child_agents_for_cluster(topology, app.session_state.cluster_id)
    for child in children:
        assert topology.agent_descriptors[child.id]['agent_prompt_design']['decomposition_instructions'] == 'Prioritize transport constraints.'
        assert app.session_state[esc.CARD_STATE_REGISTRY_KEY][child.id]['decomposition_instructions'] == 'Prioritize transport constraints.'
        assert topology.agent_descriptors[child.id]['profile'] == before[child.id]['profile']
    dirty = app.session_state[esc.CARD_STATE_REGISTRY_KEY][children[0].id]
    assert dirty['profile_rows'] == app.session_state.pending_profile
    assert dirty['pathway_rows'] == app.session_state.pending_pathways
    next(w for w in app.text_area if w.label == 'Additional instructions (optional)').set_value('')
    _button(app, 'Save decomposition draft').click().run()
    _button(app, 'Publish design to child agents').click().run()
    assert not app.exception
    for child in children:
        assert 'decomposition_instructions' not in app.session_state.topology.agent_descriptors[child.id]['agent_prompt_design']
        assert app.session_state[esc.CARD_STATE_REGISTRY_KEY][child.id]['decomposition_instructions'] == ''
