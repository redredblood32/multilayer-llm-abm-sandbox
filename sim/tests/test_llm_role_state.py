"""Offline regressions for role-local model drafts and group configuration locks."""
from copy import deepcopy
from pathlib import Path
import json
from unittest.mock import patch

import pytest

from tests.fragment_app_test import FragmentAppTest
from tests.test_llm_workspace_view import APP, cloud_keys, state
from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.interface_designs.authoring_checkpoint_adapters import (
    ADAPTERS_BY_OWNER, RestoreContext, snapshot_identity,
)
from simulation_engine.llm import llm_config_panel_sim_engine as panel


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Live provider calls and worker dispatch are forbidden in UI tests')
    monkeypatch.setattr('requests.sessions.Session.request', forbidden)
    monkeypatch.setattr(panel, '_test_ollama_connection', forbidden)
    monkeypatch.setattr('simulation_engine.headless.start_simulation_run', forbidden)


def mount(tmp_path, script=APP):
    path = tmp_path / 'role_state_app.py'
    path.write_text(script)
    app = FragmentAppTest.from_file(path).run()
    assert not app.exception
    return app


def choose_role(app, role):
    group = role.split('.')[0].title()
    if app.radio(key='preview_llm_group').value != group:
        app.radio(key='preview_llm_group').set_value(group).run()
    if app.radio(key='preview_llm_role').value != role:
        app.radio(key='preview_llm_role').set_value(role).run()
    assert not app.exception


def payload(app, role):
    return deepcopy(app.session_state[panel._state_keys(view.ROLE_NAMESPACES[role])['payload']])


@pytest.mark.parametrize('role', view.ALL_ROLE_KEYS)
def test_every_role_survives_widget_eviction_navigation_and_full_rerun(tmp_path, cloud_keys, role):
    app = mount(tmp_path)
    choose_role(app, role)
    ns = view.ROLE_NAMESPACES[role]
    app.selectbox(key=panel._key('model_selectbox', ns)).set_value('nousresearch/hermes-4-405b').run()
    next(widget for widget in app.number_input if widget.label == 'Max tokens').set_value(8192).run()
    app.number_input(key=panel._key('timeout', ns)).set_value(240).run()
    expected = payload(app, role)
    other = 'agent.summary' if role != 'agent.summary' else 'generator.tool'
    choose_role(app, other)
    # Reproduce the cleanup/remount failure rather than relying on AppTest's
    # widget lifetime being identical to a browser's.
    for key in panel.role_editor_keys(app.session_state.filtered_state, ns):
        del app.session_state[key]
    choose_role(app, role)
    assert payload(app, role) == expected
    app.run()
    assert not app.exception
    assert payload(app, role) == expected
    assert app.number_input(key=panel._key('timeout', ns)).value == 240


def test_provider_and_model_contexts_are_independent_and_group_remembers_role(tmp_path, cloud_keys):
    app = mount(tmp_path)
    role = 'generator.responder'
    choose_role(app, role)
    ns = view.ROLE_NAMESPACES[role]
    next(widget for widget in app.number_input if widget.label == 'Max tokens').set_value(8192).run()
    cloud = payload(app, role)
    provider_key = panel._key('provider_selectbox', ns)
    app.selectbox(key=provider_key).set_value('Ollama').run()
    app.selectbox(key=panel._key('model_selectbox', ns)).set_value('hermes-4:70b').run()
    app.number_input(key=panel._key('param_ollama_max_tokens', ns)).set_value(16384).run()
    local = payload(app, role)
    app.selectbox(key=panel._key('model_selectbox', ns)).set_value('hermes-4:405b').run()
    app.selectbox(key=panel._key('model_selectbox', ns)).set_value('hermes-4:70b').run()
    assert payload(app, role) == local
    app.selectbox(key=provider_key).set_value('OpenRouter').run()
    assert payload(app, role) == cloud
    choose_role(app, 'agent.summary')
    agent = payload(app, 'agent.summary')
    app.radio(key='preview_llm_group').set_value('Generator').run()
    assert app.radio(key='preview_llm_role').value == role
    assert payload(app, role) == cloud
    app.selectbox(key=provider_key).set_value('Ollama').run()
    assert payload(app, role) == local
    assert payload(app, 'agent.summary') == agent


@pytest.mark.parametrize('group', ['generator', 'agent'])
def test_typing_then_switching_role_and_locking_commits_latest_controls(tmp_path, cloud_keys, group):
    app = mount(tmp_path)
    role, other = view.group_role_keys(group)[:2]
    choose_role(app, role)
    ns = view.ROLE_NAMESPACES[role]
    next(widget for widget in app.number_input if widget.label == 'Max tokens').set_value(8192)
    app.radio(key='preview_llm_role').set_value(other).run()
    app.button(key='preview_llm_lock_' + group).click().run()
    assert not app.exception
    descriptor = app.session_state['sim_engine_llm_configuration'][group][role.split('.')[1]]
    assert descriptor['request_kwargs']['max_tokens'] == 8192


@pytest.mark.parametrize('selection', ['provider', 'model'])
def test_selection_delivered_with_navigation_survives_widget_eviction(tmp_path, cloud_keys, selection):
    app = mount(tmp_path)
    role = 'generator.planner'
    ns = view.ROLE_NAMESPACES[role]
    if selection == 'provider':
        app.selectbox(key=panel._key('provider_selectbox', ns)).set_value('Ollama')
    else:
        app.selectbox(key=panel._key('model_selectbox', ns)).set_value('nousresearch/hermes-4-405b')
    app.radio(key='preview_llm_group').set_value('Agent').run()
    for key in panel.role_editor_keys(app.session_state.filtered_state, ns):
        del app.session_state[key]
    choose_role(app, role)
    assert not app.exception
    if selection == 'provider':
        assert payload(app, role)['provider'] == 'ollama'
    else:
        assert payload(app, role)['model'] == 'nousresearch/hermes-4-405b'


@pytest.mark.parametrize('model,mode', [('qwen/qwen3.8-flash', 'on'), ('z-ai/glm-5.3', 'high')])
def test_model_specific_optional_text_numeric_and_reasoning_values_survive_cleanup(tmp_path, cloud_keys, model, mode):
    app = mount(tmp_path)
    role = 'generator.planner'
    ns = view.ROLE_NAMESPACES[role]
    app.selectbox(key=panel._key('model_selectbox', ns)).set_value(model).run()
    if model == 'z-ai/glm-5.3':
        app.selectbox(key=panel._key('reasoning_openrouter_z_ai_glm_5_3', ns)).set_value(mode).run()
    top_k = panel._qwen_parameter_key(ns, 'openrouter', model, mode, 'top_k')
    stop = panel._qwen_parameter_key(ns, 'openrouter', model, mode, 'stop')
    app.selectbox(key=top_k + '_mode').set_value('Custom').run()
    app.number_input(key=top_k).set_value(31).run()
    app.selectbox(key=stop + '_mode').set_value('Custom').run()
    app.text_input(key=stop).set_value('END, STOP').run()
    expected = payload(app, role)
    assert expected['request_kwargs']['top_k'] == 31
    assert expected['request_kwargs']['stop'] == ['END', 'STOP']
    assert expected['request_kwargs']['reasoning_effort'] == mode
    choose_role(app, 'agent.summary')
    for key in panel.role_editor_keys(app.session_state.filtered_state, ns):
        del app.session_state[key]
    choose_role(app, role)
    assert not app.exception and payload(app, role) == expected
    assert app.selectbox(key=top_k + '_mode').value == 'Custom'
    assert app.text_input(key=stop).value == 'END, STOP'


@pytest.mark.parametrize('first,second', [('generator', 'agent'), ('agent', 'generator')])
def test_group_locks_are_independent_atomic_and_have_success_toasts(tmp_path, cloud_keys, first, second):
    app = mount(tmp_path)
    # A cloud responder and local planner in the same group must coexist.
    ns = view.ROLE_NAMESPACES[first + '.' + view.group_role_keys(first)[0].split('.')[1]]
    choose_role(app, view.group_role_keys(first)[0])
    app.selectbox(key=panel._key('provider_selectbox', ns)).set_value('Ollama').run()
    other_drafts = {role: payload(app, role) for role in view.group_role_keys(second)}
    with patch.object(view.ui_feedback, 'toast_success') as toast:
        app.button(key='preview_llm_lock_' + first).click().run()
        assert not app.exception
        toast.assert_called_once_with(f'{first.title()} LLM configuration locked.')
    assert not app.session_state['llm_locked']
    first_bundle = deepcopy(app.session_state['sim_engine_llm_configuration'][first])
    assert {role: payload(app, role) for role in other_drafts} == other_drafts
    choose_role(app, view.group_role_keys(second)[0])
    app.button(key='preview_llm_lock_' + second).click().run()
    assert not app.exception and app.session_state['llm_locked']
    app.button(key='preview_llm_unlock_' + second).click().run()
    assert not app.exception and not app.session_state['llm_locked']
    assert app.session_state['sim_engine_llm_configuration'][first] == first_bundle
    choose_role(app, view.group_role_keys(first)[0])
    assert app.selectbox(key=panel._key('provider_selectbox', ns)).disabled
    assert app.number_input(key=panel._key('timeout', ns)).disabled


def test_group_validation_and_publication_failure_do_not_mutate_other_group(cloud_keys):
    value = state()
    view.ensure_role_drafts(value)
    assert view.commit_configuration(value, group='generator')[0] is not None
    agent_ns = view.ROLE_NAMESPACES['agent.summary']
    value[panel._state_keys(agent_ns)['payload']]['timeout'] = 5
    before = deepcopy(value)
    assert view.commit_configuration(value, group='agent')[0] is None
    assert value == before
    value[panel._state_keys(agent_ns)['payload']]['timeout'] = 120
    before = deepcopy(value)
    with patch.object(panel, 'publish_sim_engine_llm_configuration', side_effect=RuntimeError):
        assert view.commit_configuration(value, group='agent')[0] is None
        assert value == before
        assert not view.unlock_configuration(value, group='generator')[0]
        assert value == before
    value['simulation_headless_project_active'] = True
    before = deepcopy(value)
    assert not view.unlock_configuration(value, group='generator')[0]
    assert value == before


def test_mixed_provider_restore_and_checkpoint_preserve_inactive_settings(tmp_path, cloud_keys):
    app = mount(tmp_path)
    ns = view.ROLE_NAMESPACES['generator.planner']
    app.selectbox(key=panel._key('provider_selectbox', ns)).set_value('Ollama').run()
    app.number_input(key=panel._key('param_ollama_max_tokens', ns)).set_value(8192).run()
    local = payload(app, 'generator.planner')
    app.selectbox(key=panel._key('provider_selectbox', ns)).set_value('OpenRouter').run()
    app.button(key='preview_llm_lock_generator').click().run()
    choose_role(app, 'agent.summary')
    app.selectbox(key=panel._key('provider_selectbox', view.ROLE_NAMESPACES['agent.summary'])).set_value('Ollama').run()
    app.button(key='preview_llm_lock_agent').click().run()
    bundle = deepcopy(app.session_state['sim_engine_llm_configuration'])
    adapter = ADAPTERS_BY_OWNER['llm_models']
    captured = adapter.capture(app.session_state.filtered_state)
    serialized = json.dumps(captured)
    assert 'test-key' not in serialized and 'api_key_status' not in serialized
    ctx = RestoreContext(sections={}, identity=snapshot_identity({}))
    restored = adapter.restore(json.loads(serialized), ctx)
    with patch.object(panel.st, 'session_state', {}):
        panel.restore_sim_engine_llm_artifact_state(bundle)
        assert panel.collect_sim_engine_llm_configuration(panel.st.session_state) == bundle
        panel.st.session_state.update(restored)
        assert view.unlock_configuration(panel.st.session_state, group='generator')[0]
        panel.prepare_role_editor(ns, 'ollama')
        assert panel.st.session_state[panel._state_keys(ns)['payload']] == {
            key: value for key, value in local.items() if key != 'api_key_status'}


def test_agent_only_ui_has_one_group_and_keeps_existing_internal_configuration(tmp_path, cloud_keys):
    app = mount(tmp_path, APP.replace("{'gen-1': {}}", '{}'))
    assert app.radio(key='preview_llm_group').options == ['Agent']
    assert not any('Generator LLM' in b.label for b in app.button)
    app.button(key='preview_llm_lock_agent').click().run()
    assert not app.exception and app.session_state['llm_locked']
    assert set(app.session_state['sim_engine_llm_configuration']['generator']) == {'planner', 'responder', 'tool'}
    app.button(key='preview_llm_unlock_agent').click().run()
    assert not app.exception
    assert not app.session_state['llm_locked'] and not app.session_state['provider_locked']


def test_original_layout_uses_the_same_role_provider_state_and_group_controls(tmp_path, cloud_keys):
    script = APP.replace('view.render_llm_workspace(navigation=navigation, synchronize=synchronize)',
        'from simulation_engine.llm import llm_config_panel_sim_engine as panel\npanel.render_sim_engine_llm_configuration()')
    app = mount(tmp_path, script)
    ns = view.ROLE_NAMESPACES['generator.planner']
    app.selectbox(key=panel._key('provider_selectbox', ns)).set_value('Ollama').run()
    app.button(key='preview_llm_lock_generator').click().run()
    assert not app.exception
    assert app.session_state['sim_engine_llm_configuration']['generator']['planner']['provider'] == 'ollama'
    assert not app.session_state['llm_locked']


def test_legacy_unlocked_role_provider_flags_do_not_disable_the_provider_editor(tmp_path, cloud_keys):
    script = APP.replace('view.render_llm_workspace(',
        "ss.setdefault('provider_locked_sim_engine_generator_planner', True)\nview.render_llm_workspace(")
    app = mount(tmp_path, script)
    ns = view.ROLE_NAMESPACES['generator.planner']
    key = panel._key('provider_selectbox', ns)
    assert not app.selectbox(key=key).disabled
    app.selectbox(key=key).set_value('Ollama').run()
    assert not app.exception and payload(app, 'generator.planner')['provider'] == 'ollama'


def test_first_run_binding_preserves_role_navigation_and_project_reset_clears_banks(tmp_path, cloud_keys):
    from simulation_engine.interface_designs.artifact_adapter import clear_project_workspace
    app = mount(tmp_path)
    choose_role(app, 'agent.summary')
    value = dict(app.session_state.filtered_state)
    value['active_simulation_project_id'] = 'p'
    value['active_run_id'] = None
    value[view.PREFIX + 'generation'] = ('p', None)
    value['active_run_id'] = 'first-run'
    before = deepcopy(value[panel.EDITOR_DRAFTS_KEY])
    view._reconcile_generation(value)
    assert value[view.PREFIX + 'role'] == 'agent.summary'
    assert value[panel.EDITOR_DRAFTS_KEY] == before
    clear_project_workspace(value)
    assert panel.EDITOR_DRAFTS_KEY not in value
    assert not any(key.startswith('llm_payload_descriptor_') for key in value)


def test_invalid_restored_provider_remains_visible_until_explicit_repair(tmp_path, cloud_keys):
    app = mount(tmp_path)
    role = 'generator.planner'
    key = panel._state_keys(view.ROLE_NAMESPACES[role])['payload']
    invalid = payload(app, role)
    invalid['provider'] = 'unsupported-provider'
    app.session_state[key] = invalid
    app.run()
    assert not app.exception and app.error
    assert app.session_state[key] == invalid
    assert app.button(key='preview_llm_lock_generator').disabled
    app.button(key='preview_llm_repair_role').click().run()
    assert not app.exception
    assert payload(app, role)['provider'] == 'openrouter'


def test_glm_to_gemini_citizen_responder_locks_valid_settings(tmp_path, cloud_keys):
    app = mount(tmp_path)
    role = 'agent.responder'
    choose_role(app, role)
    ns = view.ROLE_NAMESPACES[role]
    model_key = panel._key('model_selectbox', ns)
    app.selectbox(key=model_key).set_value('z-ai/glm-5.3-flash').run()
    next(w for w in app.number_input if w.label == 'Max tokens').set_value(90000).run()
    app.selectbox(key=model_key).set_value('google/gemini-3.8-flash').run()
    assert not app.exception
    tokens = next(w for w in app.number_input if w.label == 'Max tokens')
    assert 1 <= tokens.value <= 65536
    tokens.set_value(65536).run()
    expected = payload(app, role)
    assert expected['request_kwargs'] == {'max_tokens': 65536, 'reasoning_effort': 'medium'}
    app.button(key='preview_llm_lock_agent').click().run()
    assert app.session_state['sim_engine_llm_configuration']['agent']['responder'] == expected
