"""Combined-lock LLM workspace keeps native validation and credential owners."""
from copy import deepcopy
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest
from tests.fragment_app_test import FragmentAppTest

from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.llm_config_panel_sim_engine import (
    AGENT_NAMESPACES,
    GENERATOR_ROLE_NAMESPACES,
    SHARED_PROVIDER_NAMESPACE,
    _key,
)

APP = '''
import streamlit as st
from simulation_engine.interface_designs import llm_workspace_view as view

ss = st.session_state
ss.setdefault('is_network_locked', True)
ss.setdefault('abm_design_locked', True)
ss.setdefault('generator_descriptors', {'gen-1': {}})

def navigation():
    st.radio('Workspace', ['Layer view', 'LLM view'], key='simulation_dashboard_view')

def synchronize():
    pass

view.render_llm_workspace(navigation=navigation, synchronize=synchronize)
'''

PROVIDER_KEY = _key('provider_selectbox', SHARED_PROVIDER_NAMESPACE)
PLANNER_NS = GENERATOR_ROLE_NAMESPACES['planner']
SUMMARY_NS = AGENT_NAMESPACES['summary']


def state(**overrides):
    base = dict(
        is_network_locked=True,
        abm_design_locked=True,
        generator_descriptors={'gen-1': {}},
        active_simulation_project_id='p',
        active_run_id='r',
    )
    base[PROVIDER_KEY] = 'OpenRouter'
    base.update(overrides)
    return base


def ollama_state(**overrides):
    value = state(**overrides)
    value[PROVIDER_KEY] = 'Ollama'
    return value


@pytest.fixture
def cloud_keys():
    """Temporary credential store; production keys are never read."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for provider in ('openai', 'openrouter'):
            (root / f'{provider}.json').write_text('{"apikey": "test-key"}')
        with patch.object(panel, 'CONFIG_DIR', root):
            yield root


def test_role_labels_namespaces_and_overview_follow_production_contract():
    assert list(view.ROLE_LABELS) == [
        'generator.planner', 'generator.responder', 'generator.tool',
        'agent.task_planner', 'agent.decomposition', 'agent.responder',
        'agent.summary', 'agent.tool_planner', 'agent.tool_execution',
    ]
    assert view.ROLE_NAMESPACES['generator.responder'] == 'sim_engine_generator_responder'
    assert view.ROLE_NAMESPACES['agent.responder'] == 'sim_engine_agent_responder'
    assert view.topology_has_generator(state())
    assert len(view.applicable_role_keys(state())) == 9
    hidden = state(generator_descriptors={})
    assert view.applicable_role_keys(hidden) == (
        'agent.task_planner', 'agent.decomposition', 'agent.responder',
        'agent.summary', 'agent.tool_planner', 'agent.tool_execution',
    )


@pytest.mark.parametrize('provider,expectations', [
    ('openrouter', [
        ('generator.planner', 'qwen/qwen3.8-27b', 90000, 0.1, 'medium'),
        ('generator.responder', 'qwen/qwen3.8-27b', 90000, 0.6, 'xhigh'),
        ('generator.tool', 'qwen/qwen3.5-9b', 80000, 0.1, 'on'),
        ('agent.task_planner', 'qwen/qwen3.8-27b', 90000, 0.1, 'medium'),
        ('agent.summary', 'qwen/qwen3.8-27b', 90000, 0.1, 'medium'),
        ('agent.tool_execution', 'qwen/qwen3.5-9b', 80000, 0.1, 'on'),
    ]),
    ('openai', [
        ('generator.planner', 'gpt-5.2', 90000, 0.1, 'off'),
        ('agent.responder', 'gpt-5.2', 90000, 0.6, 'off'),
    ]),
    ('ollama', [
        ('generator.planner', 'hermes-4:405b', 90000, 0.1, 'on'),
        ('agent.responder', 'hermes-4:405b', 90000, 0.6, 'on'),
        ('agent.tool_planner', 'hermes-4:405b', 80000, 0.1, 'on'),
    ]),
])
def test_default_drafts_match_native_defaults_and_validate(provider, expectations, cloud_keys):
    for role_key, model, max_tokens, temperature, reasoning in expectations:
        draft = view.default_role_draft(*role_key.split('.', 1), provider)
        assert draft['model'] == model
        assert draft['request_kwargs']['max_tokens'] == max_tokens
        assert draft['request_kwargs']['temperature'] == temperature
        assert draft['request_kwargs']['reasoning_effort'] == reasoning
        assert draft['timeout'] == 300 and draft['concurrent_requests'] == 1
        descriptor, issue = view.validated_role_draft(
            {panel._state_keys(view.ROLE_NAMESPACES[role_key])['payload']: draft}, role_key, provider)
        assert issue is None and descriptor['api_key_status'] == 'available'
    responder = view.default_role_draft('generator', 'responder', 'openrouter')
    assert 'final_answer_boundary' not in responder['request_kwargs']
    qwen = view.default_role_draft('generator', 'tool', 'openrouter')
    assert 'final_answer_boundary' not in qwen['request_kwargs']


def test_hidden_generator_roles_still_seed_the_nine_descriptor_contract(cloud_keys):
    hidden = state(generator_descriptors={})
    view.ensure_role_drafts(hidden, 'openrouter')
    payload_keys = [panel._state_keys(ns)['payload'] for ns in view.ROLE_NAMESPACES.values()]
    assert all(isinstance(hidden[key], dict) for key in payload_keys)
    published, issues = view.commit_configuration(hidden)
    assert issues == []
    assert published['all_locked'] is True
    assert set(published['generator']) == {'planner', 'responder', 'tool'}
    assert set(published['agent']) == {
        'task_planner', 'decomposition', 'responder', 'summary', 'tool_planner', 'tool_execution'}


def test_combined_commit_publishes_every_lock_and_is_atomic_on_failure():
    value = ollama_state()
    view.ensure_role_drafts(value, 'ollama')
    published, issues = view.commit_configuration(value)
    assert issues == [] and published['all_locked'] is True
    for role_key, namespace in view.ROLE_NAMESPACES.items():
        keys = panel._state_keys(namespace)
        section, role = role_key.split('.', 1)
        assert value[keys['llm_locked']] is True
        assert value[keys['locked']] == published[section][role]
        assert value[keys['locked_provider']] == 'ollama'
        assert value[keys['concurrency']] == 1
    shared = panel._state_keys(SHARED_PROVIDER_NAMESPACE)
    assert value[shared['provider_locked']] is True
    assert value[shared['locked_provider']] == 'ollama'
    assert value['llm_locked'] is True and value['provider_locked'] is True
    assert view.configuration_locked(value)

    # Invalid draft: validation fails before any mutation, no partial lock.
    stale = ollama_state()
    view.ensure_role_drafts(stale, 'ollama')
    stale[panel._state_keys(SUMMARY_NS)['payload']]['timeout'] = 5
    published, issues = view.commit_configuration(stale)
    assert published is None and any('Summary' in issue for issue in issues)
    assert 'llm_locked' not in stale
    assert all(not stale.get(panel._state_keys(ns)['llm_locked']) for ns in view.ROLE_NAMESPACES.values())

    # Publication failure rolls the complete prior lock state back.
    guarded = ollama_state()
    view.ensure_role_drafts(guarded, 'ollama')
    with patch.object(panel, 'publish_sim_engine_llm_configuration', side_effect=RuntimeError):
        published, issues = view.commit_configuration(guarded)
    assert published is None and issues == ['The combined lock could not be published; no role was changed.']
    assert 'llm_locked' not in guarded and 'sim_engine_llm_configuration' not in guarded


def test_commit_without_stored_cloud_key_reports_validation_without_mutation():
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(panel, 'CONFIG_DIR', Path(tmp)):  # empty store: no key
            value = state()
            issues = view.configuration_issues(value)
            assert any('stored API key' in issue for issue in issues)
            assert any('Planner (Decision)' in issue for issue in issues)
            ready, ready_issues = view.configuration_ready(value)
            assert not ready and ready_issues == issues
            published, commit_issues = view.commit_configuration(value)
            assert published is None and commit_issues == issues
            assert 'llm_locked' not in value


def test_provider_selection_is_role_local_and_legacy_shared_value_is_only_a_seed(cloud_keys):
    value = state()
    view.ensure_role_drafts(value)
    before = deepcopy(value)
    namespace = view.ROLE_NAMESPACES['agent.summary']
    value[panel._key('provider_selectbox', namespace)] = 'Ollama'
    assert view.staged_provider(value, 'agent.summary') == 'ollama'
    assert view.staged_provider(value, 'generator.planner') == 'openrouter'
    assert view.reconcile_provider_change(value) is None
    for role, ns in view.ROLE_NAMESPACES.items():
        assert value[panel._state_keys(ns)['payload']] == before[panel._state_keys(ns)['payload']]


ABM_LOCK_KEYS = ('grid_lock', 'abm_spawn_design_locked', 'abm_design_locked',
                 'lifecycle_locked', 'exposure_locked', 'sim_loop_locked')


@pytest.mark.parametrize('locks', [(key,) for key in ABM_LOCK_KEYS] + [ABM_LOCK_KEYS])
def test_unlock_preserves_abm_locks_and_all_role_drafts(locks):
    value = ollama_state()
    view.ensure_role_drafts(value, 'ollama')
    published, _ = view.commit_configuration(value)
    assert published is not None
    value.update({key: key in locks for key in ABM_LOCK_KEYS})
    drafts = {role: deepcopy(value[panel._state_keys(namespace)['payload']])
              for role, namespace in view.ROLE_NAMESPACES.items()}
    locks_before = {key: value[key] for key in ABM_LOCK_KEYS}
    assert view.unlock_blocked_reason(value) is None
    done, issues = view.unlock_configuration(value)
    assert done and issues == []
    assert {key: value[key] for key in ABM_LOCK_KEYS} == locks_before
    for role, namespace in view.ROLE_NAMESPACES.items():
        keys = panel._state_keys(namespace)
        assert value[keys['llm_locked']] is False and value[keys['locked']] is None
        assert value[keys['payload']] == drafts[role]
    shared = panel._state_keys(SHARED_PROVIDER_NAMESPACE)
    assert value[shared['provider_locked']] is False and value[shared['locked_provider']] is None
    assert value['llm_locked'] is False and value['provider_locked'] is False
    assert not view.unlock_configuration(value)[0]


def test_active_or_unknown_run_blocks_unlock_without_mutation():
    value = ollama_state()
    view.ensure_role_drafts(value, 'ollama')
    published, _ = view.commit_configuration(value)
    assert published is not None
    value.update(dict.fromkeys(ABM_LOCK_KEYS, True))
    value['simulation_headless_project_active'] = True
    before = deepcopy(value)
    done, issues = view.unlock_configuration(value)
    assert not done and issues == [
        'Read-only while a run is active or its status is unavailable.']
    assert value == before


def test_generation_reconcile_clears_presentation_keys_only():
    value = ollama_state()
    view.ensure_role_drafts(value, 'ollama')
    with patch.object(view.st, 'session_state', value):
        view._reconcile_generation(value)
        value[view.PREFIX + 'role'] = 'agent.summary'
        payload = value[panel._state_keys(SUMMARY_NS)['payload']]
        value['active_run_id'] = 'next'
        view._reconcile_generation(value)
        assert view.PREFIX + 'role' not in value
        assert value[panel._state_keys(SUMMARY_NS)['payload']] == payload


def test_staged_provider_reads_native_selectbox_only():
    assert view.staged_provider(state()) == 'openrouter'
    assert view.staged_provider({}) == 'openrouter'  # native default before first render
    assert view.staged_provider({PROVIDER_KEY: 'Ollama'}) == 'ollama'
    assert view.staged_provider({PROVIDER_KEY: 'Not real'}) is None


def test_native_flags_are_optional_and_default_to_original_rendering():
    import inspect
    panel_role = inspect.signature(panel.render_llm_config_panel_sim_engine).parameters
    panel_stage = inspect.signature(panel._render_shared_provider_stage).parameters
    assert panel_role['render_lock_control'].default is True
    assert panel_role['on_interaction'].default is None
    assert panel_stage['render_lock_control'].default is True
    assert panel_stage['on_provider_change'].default is None
    workspace = inspect.signature(view.render_llm_workspace).parameters
    assert set(workspace) == {'navigation', 'synchronize'}
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in workspace.values())


def test_view_module_never_touches_credentials_providers_or_mocks():
    source = Path(view.__file__).read_text(encoding='utf-8')
    assert 'import requests' not in source and 'requests.' not in source
    assert '_write_provider_config' not in source and 'json.dump' not in source
    assert 'open(' not in source and 'CONFIG_DIR =' not in source
    assert 'interface_designs.mocks' not in source
    # Native individual locks and the stage provider lock are never exposed.
    assert 'Lock Provider' not in source and "'Unlock Provider'" not in source
    assert "group=group" in source
    assert '@st.fragment(key=FRAGMENT_KEY)' in source
    assert 'render_lock_control=False' in source
    assert 'on_interaction=on_interaction' in source
    assert 'render_lock_control=False' in source


def test_mounted_workspace_group_lock_journey(tmp_path, cloud_keys):
    app_file = tmp_path / 'llm_workspace_fixture.py'
    app_file.write_text(APP)
    app = FragmentAppTest.from_file(app_file).run()
    assert not app.exception
    assert not [button for button in app.button if button.label == 'Lock Provider']
    provider_key = panel._key('provider_selectbox', PLANNER_NS)
    app.selectbox(key=provider_key).set_value('Ollama').run()
    app.button(key=view.PREFIX + 'lock_generator').click().run()
    assert not app.exception
    assert not app.session_state['llm_locked']
    assert app.session_state['sim_engine_llm_configuration']['generator']['planner']['model'] == 'hermes-4:405b'
    assert app.selectbox(key=provider_key).disabled
    assert app.number_input(key=_key('timeout', PLANNER_NS)).disabled
    app.radio(key=view.PREFIX + 'group').set_value('Agent').run()
    app.button(key=view.PREFIX + 'lock_agent').click().run()
    assert not app.exception and app.session_state['llm_locked']
    app.button(key=view.PREFIX + 'unlock_agent').click().run()
    assert not app.exception and not app.session_state['llm_locked']
    assert app.session_state[panel._state_keys(SUMMARY_NS)['payload']]['provider'] == 'openrouter'
    assert app.session_state[panel._state_keys(SUMMARY_NS)['locked']] is None
    assert app.session_state[panel._state_keys(PLANNER_NS)['llm_locked']]


def test_restored_unsupported_draft_is_preserved_and_blocks_combined_lock(cloud_keys):
    value=ollama_state()
    view.ensure_role_drafts(value,'ollama')
    keys=panel._state_keys(view.ROLE_NAMESPACES['agent.summary'])
    unsupported=deepcopy(value[keys['payload']]);unsupported['model']='unavailable-restored-model'
    value[keys['payload']]=unsupported
    view.ensure_role_drafts(value,'ollama')
    assert value[keys['payload']]==unsupported
    descriptor, issue=view.validated_role_draft(value,'agent.summary','ollama')
    assert descriptor is None and issue
    assert not view.configuration_ready(value)[0]
