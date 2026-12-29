"""Generator Design: four sections over the unchanged stored draft fields."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.sub_agents.generator_main import Generator
from simulation_engine.sub_agents.generator_settings import (
    DEFAULT_GENERATOR_MAX_TOOL_TASKS,
    validate_generator_task_limit,
)


def legacy_draft():
    draft = cbh.default_editor_draft(cbh.CONTRACT_KIND_GENERATOR, narrative='Inspectorate')
    draft.update(
        behaviour_domain_context='Prefer verified reports.',
        role_operational_scope='Notify affected reachable parties.',
        tool_planning_policy='Act on a visible hazard.',
        content_requirements='Include hazard and area.',
    )
    return draft


def card_value(state, field):
    return next(card['value'] for card in state['cards'] if card['field'] == field)


def test_saved_two_field_design_shows_merged_role_without_changes():
    session, draft = {}, legacy_draft()
    stored = deepcopy(draft)
    state = esc.ensure_generator_state(session, 'generator-1', draft=draft)
    assert card_value(state, 'role_operational_scope') == (
        'Prefer verified reports.\n\nNotify affected reachable parties.')
    assert card_value(state, 'behaviour_domain_context') == ''
    assert not state['dirty'] and draft == stored
    # A rerun with the same stored draft keeps the clean state.
    assert esc.ensure_generator_state(session, 'generator-1', draft=draft) is state


def test_save_writes_role_once_and_contract_still_parses():
    state = esc.ensure_generator_state({}, 'generator-1', draft=legacy_draft())
    saved = esc.generator_candidate_from_state(state, narrative='Inspectorate')
    assert saved['role_operational_scope'] == (
        'Prefer verified reports.\n\nNotify affected reachable parties.')
    assert saved['behaviour_domain_context'] == ''
    contract = cbh.compile_contract_markdown(cbh.CONTRACT_KIND_GENERATOR, saved)
    assert cbh.detect_unsupported_contract(cbh.CONTRACT_KIND_GENERATOR, contract) is None
    assert cbh.load_canonical_editor_state(
        cbh.CONTRACT_KIND_GENERATOR, contract, stored_draft=saved)['status'] == 'loaded'
    runtime = Generator._parse_contract_payload(contract)
    assert runtime['prompt'].count('Notify affected reachable parties.') == 1
    assert 'Prefer verified reports.' in runtime['prompt']
    assert 'Act on a visible hazard.' in runtime['task']


def test_restored_six_card_checkpoint_folds_context_into_role():
    old_cards = [
        {'field': field, 'label': label, 'value': value}
        for field, label, value in (
            ('role_operational_scope', 'Role and boundaries', 'Unsaved role.'),
            ('behaviour_domain_context', 'Operating context', 'Unsaved context.'),
            ('tool_planning_policy', 'Decision rules', 'Rules.'),
            ('broadcast_policy', 'Recipient policy', cbh.GENERATOR_BROADCAST_NEVER),
            ('content_requirements', 'Message requirements', 'Fields.'),
            ('tracking', 'Tracking', cbh.default_generator_tracking()),
        )
    ]
    restored = {'kind': 'generator', 'version': 2, 'source_fingerprint': 'old', 'dirty': True,
                'expanded_section': 'behaviour_domain_context', 'cards': old_cards}
    session = {esc.CARD_STATE_REGISTRY_KEY: {'generator-1': restored}}
    state = esc.ensure_generator_state(session, 'generator-1', draft=legacy_draft())
    assert state is restored and state['dirty'] and state['version'] == 3
    assert card_value(state, 'role_operational_scope') == 'Unsaved context.\n\nUnsaved role.'
    assert card_value(state, 'behaviour_domain_context') == ''
    assert card_value(state, 'broadcast_policy') == cbh.GENERATOR_BROADCAST_NEVER
    assert [card['field'] for card in state['cards']] == list(esc.GENERATOR_FIELD_LABELS)


@pytest.mark.parametrize('old,new', [
    ('behaviour_domain_context', 'role_operational_scope'),
    ('broadcast_policy', 'content_requirements'),
    ('Operating context', 'role_operational_scope'),
    ('Role and boundaries', 'role_operational_scope'),
    ('Decision rules', 'tool_planning_policy'),
    ('Recipient policy', 'content_requirements'),
    ('Message requirements', 'content_requirements'),
    ('Behaviour and Domain Context', 'role_operational_scope'),
    ('Broadcast Policy', 'content_requirements'),
    ('tracking', 'tracking'),
])
def test_old_section_ids_and_labels_open_the_current_section(old, new):
    assert esc.normalize_section_id('generator', old) == new


WHAT_TO_SEND_APP = """
import streamlit as st
from simulation_engine.interface_designs import contract_builder_helpers as cbh
from simulation_engine.interface_designs import element_settings_card_editor as esc
draft = cbh.default_editor_draft(cbh.CONTRACT_KIND_GENERATOR)
esc.render_generator_contract_cards(
    st.session_state, 'generator-1', draft=draft, active_section='broadcast_policy')
"""


def test_what_to_send_stages_policy_and_message_fields_separately():
    app = AppTest.from_string(WHAT_TO_SEND_APP).run()
    assert not app.exception
    assert '**What to send**' in [m.value for m in app.markdown]
    assert [w.label for w in app.selectbox] == ['Recipient policy']
    assert [w.label for w in app.text_area] == ['Message requirements']
    # The limit renders between the policy and the message fields.
    assert [w.label for w in app.text_input] == ['Maximum tool tasks per activation']
    assert app.text_input[0].value == '50'
    assert not app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1']['dirty']
    app.selectbox[0].set_value(cbh.GENERATOR_BROADCAST_NEVER)
    app.text_area[0].set_value('Include hazard and area.').run()
    assert not app.exception
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1']
    assert state['dirty'] and state['expanded_section'] == 'content_requirements'
    assert card_value(state, 'broadcast_policy') == cbh.GENERATOR_BROADCAST_NEVER
    assert card_value(state, 'content_requirements') == 'Include hazard and area.'
    # Switching recipient policy keeps the limit visible with its value.
    assert app.text_input[0].value == '50'
    assert card_value(state, 'max_tool_tasks') == '50'


def test_task_limit_text_entry_round_trips_and_validates():
    app = AppTest.from_string(WHAT_TO_SEND_APP).run()
    assert not app.exception
    limit_input = app.text_input[0]

    # Invalid input shows the inline error and keeps the raw draft text.
    limit_input.set_value('0').run()
    assert not app.exception
    assert [m.value for m in app.error] == ['Enter a whole number of 1 or greater']
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1']
    assert card_value(state, 'max_tool_tasks') == '0'

    # A corrected value converts once to the exact saved integer.
    limit_input.set_value('150').run()
    assert not app.exception and not app.error
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1']
    assert card_value(state, 'max_tool_tasks') == '150'
    saved = esc.generator_candidate_from_state(state, narrative='N', generator_id='generator-1')
    assert saved['max_tool_tasks'] == 150 and type(saved['max_tool_tasks']) is int

    # Fraction, empty and text values never become integers on save.
    for bad in ('1.5', '', 'hundred', '-4'):
        limit_input.set_value(bad).run()
        assert not app.exception
        state = app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1']
        with pytest.raises(ValueError):
            esc.generator_candidate_from_state(
                state, narrative='N', generator_id='generator-1')

    # The card boundary parses text; the shared validator rejects explicit
    # nulls, booleans and strings at the typed boundary.
    from simulation_engine.sub_agents.generator_settings import validate_generator_task_limit
    for bad in (None, True, 1.5, '100', 0, -1):
        with pytest.raises(ValueError):
            validate_generator_task_limit(bad, generator_id='generator-1')


def test_task_limit_survives_javascript_integer_boundary_and_save_reopen():
    # 9007199254740993 = 2**53 + 1 is not exactly representable as a JS
    # number; text entry must round-trip it exactly with no float conversion.
    big = 9007199254740993
    session = {}
    draft = legacy_draft()
    draft['max_tool_tasks'] = big
    state = esc.ensure_generator_state(session, 'generator-1', draft=draft)
    assert card_value(state, 'max_tool_tasks') == str(big)
    saved = esc.generator_candidate_from_state(
        state, narrative='N', generator_id='generator-1')
    assert saved['max_tool_tasks'] == big and type(saved['max_tool_tasks']) is int

    # A saved design reopens with the same exact value and stays clean.
    reopened = esc.ensure_generator_state(session, 'generator-1', draft=saved)
    assert not reopened['dirty']
    assert card_value(reopened, 'max_tool_tasks') == str(big)
    again = esc.generator_candidate_from_state(
        reopened, narrative='N', generator_id='generator-1')
    assert again['max_tool_tasks'] == big


def test_restored_card_state_without_limit_field_is_seeded_once():
    old_cards = [
        {'field': field, 'label': label, 'value': value}
        for field, label, value in (
            ('role_operational_scope', 'Role', 'Role text.'),
            ('tool_planning_policy', 'When to send', 'Rules.'),
            ('broadcast_policy', 'Recipient policy', cbh.GENERATOR_BROADCAST_NEVER),
            ('content_requirements', 'Message requirements', 'Fields.'),
            ('tracking', 'Tracking', cbh.default_generator_tracking()),
        )
    ]
    restored = {'kind': 'generator', 'version': 1, 'source_fingerprint': 'old',
                'dirty': True, 'expanded_section': 'content_requirements',
                'cards': old_cards}
    session = {esc.CARD_STATE_REGISTRY_KEY: {'generator-1': restored}}
    draft = legacy_draft()
    state = esc.ensure_generator_state(session, 'generator-1', draft=draft)
    # The restored dirty state keeps its edits and gains the saved limit.
    assert state is restored and state['dirty']
    assert card_value(state, 'max_tool_tasks') == '50'
    # An operator who clears the input keeps the cleared draft (seeded once).
    state['cards'][next(i for i, c in enumerate(state['cards'])
                        if c['field'] == 'max_tool_tasks')]['value'] = ''
    esc.ensure_generator_state(session, 'generator-1', draft=draft)
    assert card_value(state, 'max_tool_tasks') == ''


def test_combined_preview_renders_all_sections_and_tracks_independent_channels():
    source = WHAT_TO_SEND_APP[:WHAT_TO_SEND_APP.index('draft =')]
    source += f'draft = {legacy_draft()!r}\n'
    source += "esc.render_generator_contract_cards(st.session_state, 'generator-1', draft=draft, preview_design=True)"
    app = AppTest.from_string(source).run()
    assert not app.exception

    assert [m.value for m in app.markdown] == [
        '**Role**', '**When to send**', '**What to send**', '**Tracking**']
    assert [b.label for b in app.button] == ['Save generator design']
    assert [w.label for w in app.text_area] == ['Role', 'When to send', 'Message requirements']
    assert app.text_area[0].value == 'Prefer verified reports.\n\nNotify affected reachable parties.'
    assert app.selectbox[0].options == ['Never broadcast', 'Allow ALL only for identical broadcasts']
    for policy in cbh.GENERATOR_BROADCAST_POLICY_OPTIONS:
        app.selectbox[0].set_value(policy).run()
        assert card_value(app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1'], 'broadcast_policy') == policy
    for channel in ('trend', 'snapshot'):
        next(w for w in app.checkbox if w.label == f'Allow {channel} tracking').check().run()
        next(w for w in app.text_area if w.label == f'{channel.title()} tracking directive').set_value(f'{channel} directive').run()
    # Turning either channel off must leave the other channel untouched.
    for channel, other in (('trend', 'snapshot'), ('snapshot', 'trend')):
        next(w for w in app.checkbox if w.label == f'Allow {channel} tracking').uncheck().run()
        tracking = card_value(app.session_state[esc.CARD_STATE_REGISTRY_KEY]['generator-1'], 'tracking')
        assert tracking[channel] == {'enabled': False, 'directive': ''}
        assert tracking[other]['enabled']
        assert f'{channel.title()} tracking directive' not in [w.label for w in app.text_area]
        next(w for w in app.checkbox if w.label == f'Allow {channel} tracking').check().run()
    assert not app.exception


@pytest.mark.parametrize('include_identity', [False, True])
def test_combined_submission_updates_identity_only_when_requested(include_identity):
    from tests.test_preview_element_workspace import _source_of
    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
    state = pte.build_default_state()
    layer = pte.add_layer(state)
    node = pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=layer.layer_id)
    for stored in (state.generator_descriptors[node.id], layer.node_form[node.id]):
        stored['narrative'] = 'Separately saved identity'
    commits = []
    def commit(mutate):
        commits.append(node.id)
        mutate(state)
        return None, state
    namespace = {'Any': object, 'cbh': cbh, 'pte': pte, 'deepcopy': deepcopy,
                 'validate_generator_task_limit': validate_generator_task_limit,
                 'DEFAULT_GENERATOR_MAX_TOOL_TASKS': DEFAULT_GENERATOR_MAX_TOOL_TASKS,
                 '_commit_topology_state_transaction': commit}
    for name in ('_publish_generator_contract_transaction', '_persist_direct_contract_editor_submission'):
        exec(_source_of(name), namespace)
    draft = legacy_draft()
    draft['narrative'] = 'Latest combined identity'
    namespace['_persist_direct_contract_editor_submission'](
        layer, node.id, cbh.CONTRACT_KIND_GENERATOR, {}, draft,
        include_identity=include_identity)
    assert commits == [node.id]
    for stored in (state.generator_descriptors[node.id], layer.node_form[node.id]):
        assert stored['narrative'] == ('Latest combined identity' if include_identity else 'Separately saved identity')
        assert stored[cbh.BUILDER_STATE_KEY] == draft
        assert stored['contract'] == cbh.compile_contract_markdown(cbh.CONTRACT_KIND_GENERATOR, draft)


@pytest.mark.parametrize('former_section', ['identity', 'role_operational_scope', 'tool_planning_policy', 'content_requirements', 'tracking'])
def test_restored_generator_context_always_reports_combined_design(former_section):
    from tests.test_preview_element_workspace import _source_of
    target = {'element_id': 'generator-1', 'element_type': 'Generator',
              'active_layer': object(), 'layer_idx': 0}
    namespace = {
        'Any': object,
        'st': SimpleNamespace(session_state={}),
        '_resolve_element_settings_target': lambda *args: target,
        '_preview_element_settings_view': lambda element: 'design',
        'ELEMENT_SETTINGS_VIEW_SETTINGS': 'runtime',
        '_is_generator_identifier': lambda element: True,
        '_element_window_identity_only': lambda target: former_section == 'identity',
        '_element_window_active_section': lambda target: former_section,
        '_layer_option_label': lambda *args: 'Layer 1',
        '_element_window_target_label': lambda target: 'Generator 1',
    }
    exec(_source_of('_preview_element_window_context'), namespace)
    assert namespace['_preview_element_window_context']()['section'] == 'generator_design'
