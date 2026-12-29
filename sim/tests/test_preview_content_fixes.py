"""Preview editor regression journeys for pending edits and concise presentation."""
from __future__ import annotations

from copy import deepcopy
import pytest
from streamlit.testing.v1 import AppTest
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import contract_builder_helpers as cbh


def _button(app, label):
    return next(w for w in app.button if w.label == label)


def _field(app, label):
    return next(w for w in app.text_area if w.label == label)


def _state(app, kind):
    assert not app.exception
    return app.session_state[esc.CARD_STATE_REGISTRY_KEY][kind + '-test']


def _cards_app(kind, abm_payload=None):
    return AppTest.from_string('''
import streamlit as st
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import contract_builder_helpers as cbh
kind = KIND
element = kind + "-test"
st.session_state.setdefault("visible", True)
st.session_state["locked_abm_payload"] = ABM_PAYLOAD
if kind == "generator":
    draft = cbh.default_editor_draft("generator")
    state = esc.ensure_generator_state(st.session_state, element, draft=draft)
    sections = list(esc.GENERATOR_CARD_FIELDS)
elif kind == "agent":
    state = esc.ensure_agent_state(st.session_state, element, profile={"age": 30}, pathways=[], prompt_design=None, self_termination_access=True, temporary_exit_access=True)
    sections = list(esc.AGENT_SECTION_LABELS.items())
else:
    draft = {"values": {}, "saved_pages": []}
    state = esc.ensure_cluster_state(st.session_state, element, draft=draft, self_termination_access=True, temporary_exit_access=True)
    sections = [(key, label) for key,label in esc.CLUSTER_SECTION_LABELS.items() if key != esc.CLUSTER_SECTION_CHILD_GROUNDING]
for section,label in sections:
    st.button("Open " + label, on_click=esc.set_expanded_section, args=(element, section))
def hide(): st.session_state.visible = False
def show(): st.session_state.visible = True
st.button("Close editor", on_click=hide)
st.button("Reopen editor", on_click=show)
if st.session_state.visible:
    active = state["expanded_section"]
    if kind == "generator":
        result = esc.render_generator_contract_cards(st.session_state, element, draft=draft, active_section=active)
    elif kind == "agent":
        result = esc.render_agent_contract_cards(st.session_state, element, profile={"age": 30}, pathways=[], prompt_design=None, self_termination_access=True, temporary_exit_access=True, active_section=active)
    else:
        result = esc.render_cluster_contract_cards(st.session_state, element, draft=draft, self_termination_access=True, temporary_exit_access=True, saved_pages=set(), invalid_pages=set(), child_grounding=[], ready_to_publish=False, active_section=active)
'''.replace('KIND', repr(kind)).replace('ABM_PAYLOAD', repr(abm_payload))).run()


@pytest.mark.parametrize('field,section,label', [
    ('role_operational_scope', 'Role', 'Role'),
    ('tool_planning_policy', 'When to send', 'When to send'),
    ('content_requirements', 'What to send', 'Message requirements'),
])
@pytest.mark.parametrize('destination', ['section', 'close'])
def test_generator_pending_text_survives_unmount_without_extra_blur(field, section, label, destination):
    app = _cards_app('generator')
    _button(app, 'Open ' + section).click().run()
    _field(app, label).set_value('Pending ' + field)
    if destination == 'section':
        other = 'When to send' if section != 'When to send' else 'Role'
        _button(app, 'Open ' + other).click().run()
    else:
        _button(app, 'Close editor').click().run()
        assert not app.text_area
        _button(app, 'Reopen editor').click().run()
    assert next(c['value'] for c in _state(app,'generator')['cards'] if c['field'] == field) == 'Pending ' + field
    _button(app, 'Open ' + section).click().run()
    assert _field(app, label).value == 'Pending ' + field
    assert 'Unsaved changes' in [c.value for c in app.caption]
    assert 'Saves all Generator design sections.' not in [c.value for c in app.caption]
    assert '**' + section + '**' in [m.value for m in app.markdown]


@pytest.mark.parametrize('policy', cbh.GENERATOR_BROADCAST_POLICY_OPTIONS)
def test_generator_recipient_policy_staged_before_section_navigation(policy):
    app = _cards_app('generator')
    _button(app,'Open What to send').click().run()
    app.selectbox[0].set_value(policy)
    _button(app,'Open Role').click().run()
    assert next(c['value'] for c in _state(app,'generator')['cards'] if c['field']=='broadcast_policy') == policy
    _button(app,'Open What to send').click().run()
    assert app.selectbox[0].value == policy


@pytest.mark.parametrize('channel', ['trend','snapshot'])
def test_generator_tracking_pending_directive_survives_and_disabled_data_clears(channel):
    app = _cards_app('generator')
    _button(app,'Open Tracking').click().run()
    next(c for c in app.checkbox if c.label == 'Allow ' + channel + ' tracking').set_value(True).run()
    directive_label = channel.title() + ' tracking directive'
    _field(app,directive_label).set_value('Retained ' + channel)
    _button(app,'Open Role').click().run()
    tracking = next(c['value'] for c in _state(app,'generator')['cards'] if c['field']=='tracking')
    assert tracking[channel] == {'enabled':True,'directive':'Retained ' + channel}
    _button(app,'Open Tracking').click().run()
    assert _field(app,directive_label).value == 'Retained ' + channel
    next(c for c in app.checkbox if c.label == 'Allow ' + channel + ' tracking').set_value(False)
    _button(app,'Open Role').click().run()
    tracking = next(c['value'] for c in _state(app,'generator')['cards'] if c['field']=='tracking')
    assert tracking[channel] == {'enabled':False,'directive':''}
    _button(app,'Open Tracking').click().run()
    next(c for c in app.checkbox if c.label == 'Allow ' + channel + ' tracking').set_value(True).run()
    assert _field(app,directive_label).value == ''


@pytest.mark.parametrize('kind,section,label,field', [
    ('agent','Tasks and outcomes','Task context','authored_task'),
    ('agent','Behaviour instructions','Behaviour instructions','responder_instructions'),
    ('agent','Task selection rules','Task selection rules','task_planner_instructions'),
    ('agent',esc.AGENT_SECTION_LABELS[esc.AGENT_SECTION_TOOL_PLANNING],'Stopping condition','termination_condition'),
    ('cluster','Tasks and behaviour','Task context','authored_task'),
    ('cluster','Tasks and behaviour','Behaviour instructions','responder_instructions'),
    ('cluster','Task selection rules','Task selection rules','task_planner_instructions'),
    ('cluster',esc.CLUSTER_SECTION_LABELS[esc.CLUSTER_SECTION_TOOL_PLANNING],'Stopping condition','termination_condition'),
])
def test_agent_cluster_pending_scalar_is_retained_on_close(kind, section, label, field):
    app = _cards_app(kind)
    _button(app,'Open ' + section).click().run()
    _field(app,label).set_value('Retained pending ' + field)
    _button(app,'Close editor').click().run()
    assert _state(app,kind)[field] == 'Retained pending ' + field
    _button(app,'Reopen editor').click().run()
    assert _field(app,label).value == 'Retained pending ' + field


@pytest.mark.parametrize('kind', ['agent','cluster'])
@pytest.mark.parametrize('abm_payload', [
    None,
    {'default_color': 'white'},
    {'dp_colors': {1: {0: 'red'}}},
    {'dp_colors': {1: {0: 'green'}}},
])
def test_temporary_exit_offers_engine_palette_before_grid_design(kind, abm_payload):
    app = _cards_app(kind, abm_payload)
    _button(app, 'Open Tool Planner').click().run()
    _button(app, 'Add temporary exit rule').click().run()
    assert not app.exception and not app.error
    colors = [field for field in app.multiselect
              if field.label in ('Exit colours', 'Return colours')]
    assert len(colors) == 2
    expected = ['white', 'yellow', 'orange', 'red', 'blue']
    if abm_payload and abm_payload.get('dp_colors') == {1: {0: 'green'}}:
        expected.append('green')
    for field in colors:
        assert field.options == expected
        assert field.proto.help == 'Choose an engine colour. The grid can be configured later.'


@pytest.mark.parametrize('kind', ['agent','cluster'])
def test_temporary_exit_pending_rule_survives_navigation_and_row_actions(kind):
    app = _cards_app(kind)
    label = esc.AGENT_SECTION_LABELS[esc.AGENT_SECTION_TOOL_PLANNING] if kind=='agent' else esc.CLUSTER_SECTION_LABELS[esc.CLUSTER_SECTION_TOOL_PLANNING]
    _button(app,'Open ' + label).click().run()
    _button(app,'Add temporary exit rule').click().run()
    _field(app,'Explanation for stopping').set_value('Completed a pending action')
    next(w for w in app.multiselect if w.label=='Exit colours').set_value(['yellow', 'red'])
    next(w for w in app.multiselect if w.label=='Return colours').set_value(['blue'])
    _button(app,'Add temporary exit rule').click().run()
    rules = _state(app,kind)['temporary_exit_rules']
    assert rules[0]['condition'] == 'Completed a pending action'
    assert rules[0]['exit_colors'] == ['yellow', 'red']
    assert rules[0]['return_colors'] == ['blue']
    assert len(rules) == 2
    _field(app,'Explanation for stopping').set_value('Another pending change')
    _button(app,'Close editor').click().run()
    assert _state(app,kind)['temporary_exit_rules'][0]['condition'] == 'Another pending change'
    _button(app,'Reopen editor').click().run()
    assert _field(app,'Explanation for stopping').value == 'Another pending change'
    assert next(w for w in app.multiselect if w.label == 'Exit colours').value == ['yellow', 'red']
    assert next(w for w in app.multiselect if w.label == 'Return colours').value == ['blue']
    assert not app.error


@pytest.mark.parametrize('kind', ['agent', 'cluster'])
def test_temporary_exit_middle_removal_keeps_pending_values_with_their_rules(kind):
    app = _cards_app(kind)
    _button(app, 'Open Tool Planner').click().run()
    assert len([b for b in app.button if b.label == 'Add temporary exit rule']) == 1
    for _ in range(3):
        _button(app, 'Add temporary exit rule').click().run()
    ids = [w for w in app.text_input if w.label == 'Rule ID']
    conditions = [w for w in app.text_area if w.label == 'Explanation for stopping']
    exits = [w for w in app.multiselect if w.label == 'Exit colours']
    returns = [w for w in app.multiselect if w.label == 'Return colours']
    for index in range(3):
        ids[index].set_value(f'rule_{index}')
        conditions[index].set_value(f'Completed action {index}')
        exits[index].set_value(['yellow'])
        returns[index].set_value(['blue'])
    [b for b in app.button if b.label == 'Remove rule'][1].click().run()
    expected = [
        {'rule_id': f'rule_{index}', 'condition': f'Completed action {index}',
         'exit_colors': ['yellow'], 'return_colors': ['blue']}
        for index in (0, 2)
    ]
    assert _state(app, kind)['temporary_exit_rules'] == expected
    _button(app, 'Close editor').click().run()
    _button(app, 'Reopen editor').click().run()
    assert [w.value for w in app.text_input if w.label == 'Rule ID'] == ['rule_0', 'rule_2']
    assert [w.value for w in app.text_area if w.label == 'Explanation for stopping'] == [
        'Completed action 0', 'Completed action 2',
    ]
    assert '**Temporary exit**' in [m.value for m in app.markdown]
    assert 'Preview exit instructions' not in [e.label for e in app.expander]
    for _ in range(2):
        [b for b in app.button if b.label == 'Remove rule'][0].click().run()
    assert _state(app, kind)['temporary_exit_rules'] == []
    _button(app, 'Add temporary exit rule').click().run()
    assert _state(app, kind)['temporary_exit_rules'] == [
        {'rule_id': 'exit_1', 'condition': '', 'exit_colors': [], 'return_colors': []},
    ]


@pytest.mark.parametrize('kind', ['agent', 'cluster'])
def test_self_termination_guidance_is_a_placeholder_and_does_not_become_content(kind):
    from simulation_engine.sub_agents.agent_prompt_design import (
        AgentPromptDesignError, validate_agent_prompt_design,
    )
    from tests.test_run_readiness import _prompt

    app = _cards_app(kind)
    _button(app, 'Open Tool Planner').click().run()
    field = _field(app, 'Stopping condition')
    assert field.proto.placeholder == esc.SELF_TERMINATION_PLACEHOLDER
    assert field.value == ''
    _button(app, 'Close editor').click().run()
    assert _state(app, kind)['termination_condition'] == ''
    design = _prompt(termination_condition=_state(app, kind)['termination_condition'])
    with pytest.raises(AgentPromptDesignError, match='termination_condition'):
        validate_agent_prompt_design(design, self_termination_access=True)


def test_original_cards_keep_numbering_and_native_default():
    from tests.test_element_settings_card_editor import GENERATOR_CARD_APP
    app = AppTest.from_string(GENERATOR_CARD_APP).run()
    assert not app.exception
    assert '**1. Role**' in [m.value for m in app.markdown]
    assert 'Saves all Generator design sections.' not in [c.value for c in app.caption]


@pytest.mark.parametrize('kind', ['agent','cluster'])
def test_pending_task_and_outcome_fields_survive_navigation_and_collection_actions(kind):
    app = _cards_app(kind)
    section = 'Tasks and outcomes' if kind=='agent' else 'Tasks and behaviour'
    _button(app,'Open ' + section).click().run()
    _button(app,'Add task or question').click().run()
    next(w for w in app.text_input if w.label=='Reference ID').set_value('A17')
    _field(app,'Task or question text').set_value('What evidence supports the conclusion?')
    _field(app,'Task context').set_value('Retain context before adding another task.')
    next(w for w in app.selectbox if w.label=='Type').set_value('task')
    _button(app,'Add task or question').click().run()
    state = _state(app,kind)
    assert state['authored_item_rows'][0]['item_id'] == 'A17'
    assert state['authored_item_rows'][0]['kind'] == 'task'
    assert state['authored_item_rows'][0]['text'] == 'What evidence supports the conclusion?'
    assert state['authored_task'] == 'Retain context before adding another task.'
    assert len(state['authored_item_rows']) == 2
    next(w for w in app.selectbox if w.label=='Edit task or question').set_value(state['authored_item_rows'][1]['row_id']).run()
    next(w for w in app.selectbox if w.label=='Response format').set_value('catalogue').run()
    next(w for w in app.text_input if w.label=='Saved value').set_value('evidence verified')
    next(w for w in app.text_input if w.label=='Display label').set_value('Evidence verified')
    _button(app,'Close editor').click().run()
    options = _state(app,kind)['authored_item_rows'][1]['options']
    assert options[0] == {'key':'EVIDENCE_VERIFIED','label':'Evidence verified'}
    _button(app,'Reopen editor').click().run()
    assert next(w for w in app.text_input if w.label=='Display label').value == 'Evidence verified'
    _button(app,'Add allowed response').click().run()
    next(w for w in app.text_input if w.label=='Display label').set_value('Second option pending')
    _button(app,'Open Task selection rules').click().run()
    assert any(option['label']=='Second option pending' for option in _state(app,kind)['authored_item_rows'][1]['options'])


@pytest.mark.parametrize('kind', ['agent', 'cluster'])
def test_decomposition_pending_text_survives_navigation_close_and_clear(kind):
    app = _cards_app(kind)
    _button(app, 'Open Decomposition subagent').click().run()
    _field(app, 'Additional instructions (optional)').set_value('Prioritize transport constraints.')
    _button(app, 'Open Task selection rules').click().run()
    assert _state(app, kind)['decomposition_instructions'] == 'Prioritize transport constraints.'
    _button(app, 'Open Decomposition subagent').click().run()
    _button(app, 'Close editor').click().run()
    _button(app, 'Reopen editor').click().run()
    assert _field(app, 'Additional instructions (optional)').value == 'Prioritize transport constraints.'
    _field(app, 'Additional instructions (optional)').set_value('')
    _button(app, 'Close editor').click().run()
    assert _state(app, kind)['decomposition_instructions'] == ''
