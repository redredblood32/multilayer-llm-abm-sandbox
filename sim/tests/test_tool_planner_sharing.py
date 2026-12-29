"""Sharing is prompt guidance, with saved Agent/Cluster settings and no new gate."""
from copy import deepcopy
from itertools import product
import json

import pytest

from simulation_engine.sub_agents.agent_tool_planner import Agent_tool_planner
from simulation_engine.sub_agents.agent_tool_planner_contract import contract
from simulation_engine.runtime.simulation_engine_v1_active_dev import Agent, processor
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from tests.test_tool_planner_prompt_optimization import _variables, _plan
from tests.test_dashboard_topology_integration import (
    preview, button, open_element_editor, close_element_editor,
)


def variables_for(sharing=True, terminate=False, temporary=False):
    variables = _variables()
    variables['allow_sharing'] = sharing
    variables['self_termination'] = {
        'enabled': terminate,
        'condition': 'The response explicitly says I have permanently finished.' if terminate else None,
    }
    if temporary:
        variables['temporary_exit'] = {
            'enabled': True, 'current_color': 'red',
            'rules': [
                {'rule_id': 'sheltered', 'exit_colors': ['red'],
                 'condition': 'The response explicitly confirms I reached shelter.',
                 'return_colors': ['blue']},
                {'rule_id': 'finished', 'exit_colors': ['red'],
                 'condition': 'The response explicitly says I have permanently finished.',
                 'return_colors': ['blue']},
            ],
        }
    return variables


@pytest.mark.parametrize('sharing,terminate,temporary', list(product([False, True], repeat=3)))
def test_actual_prompts_and_examples_for_all_checkbox_combinations(sharing, terminate, temporary):
    variables = variables_for(sharing, terminate, temporary)
    variables['memory_context']['current_active_decision_point']['network_snapshot'] = {
        'connected_elements': [{'id': 'agent_1', 'attributes': {'narrative': 'Receiver'}}],
    }
    planner = Agent_tool_planner(variables)
    prompt, _ = planner.read_contract()
    assert '{{task}}' not in prompt
    assert prompt.count('ALLOW SHARING') == 1
    assert prompt.count('SELF-TERMINATION') == 1
    assert prompt.count('TEMPORARY EXIT') == 1
    assert ('Check completed responses for an explicit, current intention' in prompt) is sharing
    assert ('Do not plan outgoing communication.' in prompt) is not sharing
    assert ('evaluate self_termination.condition against' in prompt) is terminate
    assert ('Permanent termination takes precedence.' in prompt) is temporary
    assert planner._prompt_context()['allow_sharing'] is sharing
    # The schema example itself must be parseable for every flag combination.
    example, _ = json.JSONDecoder().raw_decode(prompt.split('Return only:\n', 1)[1])
    parsed = planner.parse_response(example)
    assert bool(parsed['tasks']) is sharing
    if temporary:
        assert parsed['temporary_exit_decision']['decision'] == 'continue'


def test_sharing_off_is_prompt_only_and_does_not_reject_a_model_communication():
    planner = Agent_tool_planner(variables_for(False))
    parsed = planner.parse_response(_plan())
    assert parsed['tasks'][0]['kind'] == 'dock'
    assert parsed['tasks'][0]['receiver_id'] == 17


def test_sharing_off_does_not_prevent_enabled_termination():
    planner = Agent_tool_planner(variables_for(False, True))
    response = _plan(terminate=True)
    plan = response['tool_plan']
    plan['tasks'] = [plan['tasks'][-1]]
    plan['tasks'][0]['tool_task_id'] = 'TP1'
    plan['groups'] = []
    plan['dispositions'][0].update(decision='no_action', group_id=None, reason='Sharing disabled.')
    plan['no_action_reason'] = 'Sharing disabled.'
    plan['termination_decision']['tool_task_id'] = 'TP1'
    assert planner.parse_response(response)['tasks'][0]['kind'] == 'terminate_self'


def test_legacy_missing_flag_defaults_on_and_agent_state_retains_false():
    planner = Agent_tool_planner(_variables())
    assert planner._prompt_context()['allow_sharing'] is True
    agent = Agent('a', profile={'age': 35}, allow_sharing=False)
    assert agent.allow_sharing is False
    assert agent.json_task['allow_sharing'] is False
    assert Agent('old', profile={'age': 35}).allow_sharing is True


def test_topology_cluster_propagation_and_network_round_trip():
    state = pte.build_empty_topology_state()
    cluster = pte.add_cluster(state, agent_count=2)
    standalone = pte.add_node(state, kind=pte.NODE_AGENT)
    children = pte.child_agents_for_cluster(state, cluster.id)
    before = deepcopy(state.agent_descriptors[standalone.id])
    pte.save_node_settings(state, cluster.id, label=pte.node_label(cluster),
                           settings={'allow_sharing': False}, field_names={'allow_sharing'})
    for child in children:
        assert state.agent_descriptors[child.id]['allow_sharing'] is False
    assert state.agent_descriptors[standalone.id] == before
    exported = pte.to_unified_network_json(state)
    restored = pte.from_unified_network_json(exported)
    for child in children:
        assert restored.agent_descriptors[child.id]['allow_sharing'] is False
    assert exported['isolated_layers'][0]['meta']['editor_cluster_form'][cluster.id]['allow_sharing'] is False
    # Network import flattens clusters; native topology restoration keeps editor forms.
    restored = pte.from_layer_containers(
        deepcopy(state.layer_), agent_descriptors=deepcopy(state.agent_descriptors),
        generator_descriptors=deepcopy(state.generator_descriptors),
    )
    assert pte.get_layer(restored, pte.node_layer_id(cluster)).cluster_form[cluster.id]['allow_sharing'] is False
    # Original submits partial settings without a new checkbox: retain the value.
    pte.save_node_settings(restored, cluster.id, label=pte.node_label(cluster),
                           settings={'memory_token_limit': 1234}, field_names={'memory_token_limit'})
    assert all(restored.agent_descriptors[c.id]['allow_sharing'] is False for c in children)
    pte.save_node_settings(restored, children[0].id, label=pte.node_label(children[0]),
                           settings={'allow_sharing': True}, field_names={'allow_sharing'})
    assert restored.agent_descriptors[children[1].id]['allow_sharing'] is False


def sharing_box(app):
    return next(w for w in app.checkbox if w.label == 'Allow sharing')


def test_mounted_agent_checkbox_order_draft_save_and_original_switch(preview):
    app, _ = preview
    first, second = sorted(app.session_state['agent_descriptors'])
    open_element_editor(app, first)
    assert sharing_box(app).value is True
    labels = [w.label for w in app.checkbox]
    assert labels.index('Allow sharing') < labels.index('Self-termination') < labels.index('Temporary exit')
    sharing_box(app).set_value(False).run()
    assert app.session_state['agent_descriptors'][first]['allow_sharing'] is True
    close_element_editor(app)
    open_element_editor(app, first)
    assert sharing_box(app).value is False
    button(app, 'Save agent runtime settings').click().run()
    assert not app.exception
    assert app.session_state['agent_descriptors'][first]['allow_sharing'] is False
    assert app.session_state['agent_descriptors'][second]['allow_sharing'] is True
    button(app, 'Identity').click().run()
    button(app, 'Agent runtime').click().run()
    assert sharing_box(app).value is False
    close_element_editor(app)
    app.session_state['_simulation_dashboard_layout_override'] = 'Original'
    app.run()
    assert not app.exception
    assert not any(w.label == 'Allow sharing' for w in app.checkbox)
    assert app.session_state['agent_descriptors'][first]['allow_sharing'] is False
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    open_element_editor(app, first)
    assert sharing_box(app).value is False


def test_mounted_cluster_save_syncs_children_without_affecting_generator(preview):
    app, _ = preview
    standalone = sorted(app.session_state['agent_descriptors'])[0]
    button(app, 'Add Generator Node').click().run()
    generator = next(iter(app.session_state['generator_descriptors']))
    before = deepcopy(app.session_state['generator_descriptors'][generator])
    button(app, 'Add Agent Cluster').click().run()
    state = app.session_state['interface_plotly_topology_state']
    cluster = next(n for n in pte.all_nodes(state) if pte.node_kind(n) == pte.NODE_CLUSTER)
    children = [n.id for n in pte.child_agents_for_cluster(state, cluster.id)]
    open_element_editor(app, cluster.id)
    assert sharing_box(app).value is True
    sharing_box(app).set_value(False).run()
    button(app, 'Save shared runtime settings').click().run()
    assert not app.exception
    for child in children:
        assert app.session_state['agent_descriptors'][child]['allow_sharing'] is False
    assert app.session_state['agent_descriptors'][standalone]['allow_sharing'] is True
    open_element_editor(app, children[0])
    assert sharing_box(app).value is False
    sharing_box(app).set_value(True).run()
    button(app, 'Save agent runtime settings').click().run()
    assert app.session_state['agent_descriptors'][children[1]]['allow_sharing'] is False
    open_element_editor(app, cluster.id)
    sharing_box(app).set_value(True).run()
    button(app, 'Save shared runtime settings').click().run()
    assert all(app.session_state['agent_descriptors'][c]['allow_sharing'] is True for c in children)
    open_element_editor(app, generator)
    assert not any(w.label == 'Allow sharing' for w in app.checkbox)
    assert app.session_state['generator_descriptors'][generator] == before


@pytest.mark.parametrize('sharing', [True, False])
def test_runtime_materialization_and_agent_invocation_pass_setting_to_prompt(sharing):
    from tests.test_agent_reflection_envelope_v2 import _agent, _roles
    from tests.test_lifecycle_execution_budget_finalization import _minimal_plan
    authored = _agent(1)
    plan = _minimal_plan('sharing-propagation')
    plan['elements'] = [{
        'id': authored.id, 'type': 'agent', 'agent_type': authored.agent_type,
        'memory_summarize': True, 'memory_token_limit': 65000,
        'profile': authored.profile, 'pathways': authored.pathways,
        'agent_prompt_design': authored.agent_prompt_design,
        'allow_sharing': sharing,
    }]
    engine = processor(plan, llm=lambda _: {})
    engine._materialize_elements()
    agent = engine.elements[authored.id]
    assert agent.allow_sharing is sharing
    assert agent.json_task['allow_sharing'] is sharing
    agent.network = authored.network
    agent.ABM_snapshot = authored.ABM_snapshot
    agent.ABM_snapshot_temporal = authored.ABM_snapshot_temporal
    roles = _roles(1)
    original = roles['tool_planner']
    captured = []
    def capture(payload):
        captured.append(payload)
        return original(payload)
    roles['tool_planner'] = capture
    agent.configure_agentic_runtime(run_id='sharing-invocation', llm_roles=roles)
    result = agent.dock_and_send()
    assert result['tools_total'] == 0
    assert len(captured) == 1
    assert ('Do not plan outgoing communication.' in captured[0]['prompt']) is not sharing
    assert ('Check completed responses for an explicit, current intention' in captured[0]['prompt']) is sharing
