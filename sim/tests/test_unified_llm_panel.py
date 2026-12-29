"""Shared model-control presentation, upgrade compatibility, and omission semantics."""
from copy import deepcopy
import json

import pytest
from streamlit.testing.v1 import AppTest

from simulation_engine.interface_designs.authoring_checkpoint_adapters import (
    ADAPTERS_BY_OWNER, RestoreContext, snapshot_identity,
)
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm import llm_model_capabilities_sim_engine as caps

NS = panel.AGENT_NAMESPACES['task_planner']
PAYLOAD = panel._state_keys(NS)['payload']
CATALOG = [(provider, model) for provider, models in panel.PROVIDER_MODELS.items() for model in models]
ORDER = ('temperature', 'max_tokens', 'reasoning_max_tokens', 'top_p', 'top_k', 'min_p',
         'presence_penalty', 'frequency_penalty', 'repetition_penalty', 'seed', 'stop')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail('Provider calls and simulation dispatch are forbidden')
    monkeypatch.setattr(panel, '_read_provider_config', lambda provider: {'apikey': 'fixture-key'})
    monkeypatch.setattr('requests.sessions.Session.request', blocked)
    monkeypatch.setattr('simulation_engine.headless.start_simulation_run', blocked)


def mount(provider, model, descriptor=None, widgets=None, locked=False):
    source = f'''
import streamlit as st
from simulation_engine.llm import llm_config_panel_sim_engine as panel
if not st.session_state.get('seeded'):
    if {descriptor is not None!r}:
        panel._restore_locked_descriptor({NS!r}, {descriptor!r})
        if not {locked!r}:
            panel._unlock_llm({NS!r})
    from simulation_engine.interface_designs.authoring_checkpoint_adapters import ADAPTERS_BY_OWNER, RestoreContext, snapshot_identity
    st.session_state.update(ADAPTERS_BY_OWNER['llm_models'].restore(
        {{'agent.task_planner': {{'widgets': {widgets or {}!r}}}}},
        RestoreContext(sections={{}}, identity=snapshot_identity({{}}))))
    st.session_state['seeded'] = True
panel.render_llm_config_panel_sim_engine('Role', namespace={NS!r},
    fixed_provider={provider!r}, default_model={model!r},
    fixed_concurrent_requests=1, render_lock_control=False)
'''
    app = AppTest.from_string(source).run()
    assert not app.exception
    return app


def descriptor(model='qwen/qwen3.8-flash', provider='openrouter', **kwargs):
    capability = caps.get_model_capability(provider, model)
    if capability.reasoning:
        kwargs.setdefault('reasoning_effort', capability.reasoning.default)
    return dict(provider=provider, model=model, timeout=120, concurrent_requests=1,
                api_key_status='available', request_kwargs=kwargs)


@pytest.mark.parametrize('provider,model', CATALOG)
def test_every_selectable_model_has_common_order_and_control_types(provider, model):
    app = mount(provider, model)
    payload = app.session_state[PAYLOAD]
    effort = payload['request_kwargs'].get('reasoning_effort')
    capability = caps.get_model_capability(provider, model)
    # Compare the actual rendered tree, including controls nested in columns.
    controls = [node for node in app if getattr(node, 'key', None)]
    value_keys = {panel._parameter_key(NS, provider, model, effort, field): field for field in ORDER}
    rendered = [value_keys[node.key] for node in controls if node.key in value_keys]
    expected = set(caps.generation_fields_for_model(provider, model)) if caps.uses_model_specific_controls(provider, model) else set(
        caps.request_fields_for_model(provider, model, list(panel.OLLAMA_OPTION_MAP) if provider == 'ollama' else panel.OPENAI_OPENROUTER_PARAMS))
    if capability.reasoning_budget and effort != 'off':
        expected.add('reasoning_max_tokens')
    assert rendered == [name for name in ORDER if name in expected]
    assert not app.toggle and not app.checkbox
    assert controls[0].label == 'Model'
    if capability.reasoning:
        assert controls[1].label == 'Reasoning effort'
        assert app.selectbox(key=panel._reasoning_key(NS, provider, model)).options == [choice.title() for choice in capability.reasoning.choices]
    else:
        assert not any(node.label == 'Reasoning effort' for node in controls)
    caps.validate_sim_engine_llm_descriptor(payload)


@pytest.mark.parametrize('model', ['qwen/qwen3.8-flash', 'z-ai/glm-5.3', 'nousresearch/hermes-4-405b'])
def test_sparse_restoration_keeps_visible_disabled_controls_and_exact_descriptor(model):
    item = descriptor(model=model, max_tokens=8192)
    if model == 'nousresearch/hermes-4-405b':
        item['request_kwargs']['final_answer_boundary'] = 'hermes_final_answer.v1'
    app = mount('openrouter', model, item)
    mode = item['request_kwargs']['reasoning_effort']
    temperature = panel._parameter_key(NS, 'openrouter', model, mode, 'temperature')
    assert app.slider(key=temperature).disabled
    assert app.selectbox(key=temperature + '_mode').value == 'Default'
    assert app.session_state[PAYLOAD] == item
    app.run()
    assert not app.exception and app.session_state[PAYLOAD] == item


def test_optional_zero_custom_default_and_reenable_preserve_the_value():
    model = 'qwen/qwen3.8-flash'
    app = mount('openrouter', model)
    key = panel._parameter_key(NS, 'openrouter', model, 'on', 'top_k')
    assert app.number_input(key=key).disabled
    assert 'top_k' not in app.session_state[PAYLOAD]['request_kwargs']
    app.selectbox(key=key + '_mode').set_value('Custom').run()
    app.number_input(key=key).set_value(0).run()
    assert app.session_state[PAYLOAD]['request_kwargs']['top_k'] == 0
    app.selectbox(key=key + '_mode').set_value('Default').run()
    assert app.number_input(key=key).disabled
    assert app.number_input(key=key).value == 0
    assert 'top_k' not in app.session_state[PAYLOAD]['request_kwargs']
    app.selectbox(key=key + '_mode').set_value('Custom').run()
    assert app.session_state[PAYLOAD]['request_kwargs']['top_k'] == 0


@pytest.mark.parametrize('enabled', [False, True])
def test_legacy_checkbox_and_boolean_reasoning_restore_to_selectors(enabled):
    model = 'qwen/qwen3.8-flash'
    item = descriptor(model=model, max_tokens=4096)
    legacy_effort = panel._reasoning_key(NS, 'openrouter', model, legacy=True)
    parameter = panel._parameter_key(NS, 'openrouter', model, 'on', 'top_k')
    widgets = {legacy_effort: True, parameter + '_enabled': enabled, parameter: 0}
    app = mount('openrouter', model, item, widgets)
    assert app.selectbox(key=panel._reasoning_key(NS, 'openrouter', model)).value == 'on'
    assert app.selectbox(key=parameter + '_mode').value == ('Custom' if enabled else 'Default')
    assert ('top_k' in app.session_state[PAYLOAD]['request_kwargs']) == enabled
    if enabled:
        assert app.session_state[PAYLOAD]['request_kwargs']['top_k'] == 0
    # Once converted, stale boolean controls must not override a newer selector.
    app.selectbox(key=panel._reasoning_key(NS, 'openrouter', model)).set_value('off').run()
    assert app.session_state[PAYLOAD]['request_kwargs']['reasoning_effort'] == 'off'


def test_selector_changes_delivered_with_checkpoint_capture_restore_latest_choices():
    model = 'qwen/qwen3.8-flash'
    item = descriptor(model=model, max_tokens=4096)
    key = panel._parameter_key(NS, 'openrouter', model, 'on', 'top_k')
    state = {PAYLOAD: item, key: 0, key + '_mode': 'Custom',
             'sim_engine_llm_configuration': {'agent': {'task_planner': deepcopy(item)}}}
    adapter = ADAPTERS_BY_OWNER['llm_models']
    captured = adapter.capture(state)
    restored = adapter.restore(json.loads(json.dumps(captured)), RestoreContext(sections={}, identity=snapshot_identity({})))
    assert restored[key + '_mode'] == 'Custom'
    assert panel.role_draft_from_controls(restored, NS, item)['request_kwargs']['top_k'] == 0
    state[key + '_mode'] = 'Default'
    assert adapter.capture(state) == {}


def test_canonical_controls_win_over_legacy_state_in_checkpoint_comparison():
    item = descriptor(max_tokens=4096)
    model = item['model']
    key = panel._parameter_key(NS, 'openrouter', model, 'on', 'top_k')
    widgets = {key + '_mode': 'Default', key + '_enabled': True,
               panel._reasoning_key(NS, 'openrouter', model): 'on',
               panel._reasoning_key(NS, 'openrouter', model, legacy=True): False}
    adapter = ADAPTERS_BY_OWNER['llm_models']
    assert not adapter._widgets_diverge(item, widgets, panel._suffix(NS))


@pytest.mark.parametrize('enabled', [False, True])
def test_existing_session_boolean_reasoning_is_seeded_without_changing_its_choice(monkeypatch, enabled):
    item = descriptor()
    legacy = panel._reasoning_key(NS, 'openrouter', item['model'], legacy=True)
    state = {legacy: enabled}
    monkeypatch.setattr(panel.st, 'session_state', state)
    panel.seed_role_editor(NS, item)
    assert state[panel._reasoning_key(NS, 'openrouter', item['model'])] == ('on' if enabled else 'off')
    # Repeated initialization must preserve subsequent dropdown edits.
    state[panel._reasoning_key(NS, 'openrouter', item['model'])] = 'off' if enabled else 'on'
    panel.seed_role_editor(NS, item)
    assert state[panel._reasoning_key(NS, 'openrouter', item['model'])] == ('off' if enabled else 'on')


def test_locked_panel_preserves_committed_descriptor_and_disables_all_controls():
    item = descriptor(max_tokens=4096, temperature=.8, top_k=0)
    app = mount('openrouter', item['model'], item, locked=True)
    committed = deepcopy(app.session_state[panel._state_keys(NS)['locked']])
    for kind in ('selectbox', 'slider', 'number_input', 'text_input'):
        assert all(widget.disabled for widget in app.get(kind))
    app.run()
    assert app.session_state[panel._state_keys(NS)['locked']] == committed == item
