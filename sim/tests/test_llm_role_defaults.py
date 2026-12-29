"""Default profile rollout without overwriting authored or restored models."""
from copy import deepcopy
from unittest.mock import patch
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from simulation_artifacts import ArtifactRepository, AUTHORING_ENVELOPE_SCHEMA
from simulation_artifacts.models import ArtifactSnapshot
from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.llm_model_capabilities_sim_engine import validate_sim_engine_llm_descriptor
from tests.test_authoring_checkpoint_service import _sections, _state
from tests.test_llm_role_state import choose_role, mount, payload
from tests.test_llm_workspace_view import APP, cloud_keys, state

PROFILES = (
    ('generator.planner', 'qwen/qwen3.8-27b', 90000, .1, 'medium'),
    ('generator.responder', 'qwen/qwen3.8-27b', 90000, .6, 'xhigh'),
    ('generator.tool', 'qwen/qwen3.5-9b', 80000, .1, 'on'),
    ('agent.task_planner', 'qwen/qwen3.8-27b', 90000, .1, 'medium'),
    ('agent.decomposition', 'qwen/qwen3.8-27b', 90000, .1, 'medium'),
    ('agent.responder', 'qwen/qwen3.8-27b', 90000, .6, 'xhigh'),
    ('agent.summary', 'qwen/qwen3.8-27b', 90000, .1, 'medium'),
    ('agent.tool_planner', 'qwen/qwen3.5-9b', 80000, .1, 'on'),
    ('agent.tool_execution', 'qwen/qwen3.5-9b', 80000, .1, 'on'),
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail('Defaults tests must not call providers or dispatch workers')
    monkeypatch.setattr('requests.sessions.Session.request', blocked)
    monkeypatch.setattr('simulation_engine.headless.start_simulation_run', blocked)


def assert_profile(item, model, tokens, temperature, effort):
    assert item['provider'] == 'openrouter'
    assert item['model'] == model
    assert item['request_kwargs']['max_tokens'] == tokens
    assert item['request_kwargs']['temperature'] == temperature
    assert item['request_kwargs']['reasoning_effort'] == effort
    assert 'final_answer_boundary' not in item['request_kwargs']
    validate_sim_engine_llm_descriptor(item)


def layout_script(layout):
    script = APP.replace('ss = st.session_state', f"ss = st.session_state\nss.setdefault('simulation_dashboard_layout', {layout!r})")
    if layout == 'Original':
        script = script.replace(
            'view.render_llm_workspace(navigation=navigation, synchronize=synchronize)',
            'from simulation_engine.llm import llm_config_panel_sim_engine as panel\npanel.render_sim_engine_llm_configuration()')
    return script


@pytest.mark.parametrize('layout', ['Original', 'Preview'])
@pytest.mark.parametrize('role,model,tokens,temperature,effort', PROFILES)
def test_every_role_default_matches_factory_and_controls_in_both_layouts(
    tmp_path, cloud_keys, layout, role, model, tokens, temperature, effort,
):
    item = view.default_role_draft(*role.split('.'), panel.DEFAULT_LLM_PROVIDER)
    assert_profile(item, model, tokens, temperature, effort)
    app = mount(tmp_path, layout_script(layout))
    choose_role(app, role)
    ns = view.ROLE_NAMESPACES[role]
    assert_profile(payload(app, role), model, tokens, temperature, effort)
    assert app.selectbox(key=panel._key('provider_selectbox', ns)).value == 'OpenRouter'
    assert app.selectbox(key=panel._key('model_selectbox', ns)).value == model
    assert app.selectbox(key=panel._reasoning_key(ns, 'openrouter', model)).value == effort
    assert app.slider(key=panel._parameter_key(ns, 'openrouter', model, effort, 'temperature')).value == temperature
    assert app.number_input(key=panel._parameter_key(ns, 'openrouter', model, effort, 'max_tokens')).value == tokens
    before = payload(app, role)
    app.run()
    assert not app.exception and payload(app, role) == before


@pytest.mark.parametrize('role,model,tokens,temperature,effort', PROFILES)
def test_native_panel_without_preseeded_payload_honors_role_overrides(
    cloud_keys, role, model, tokens, temperature, effort,
):
    section, name = role.split('.')
    defaults = (panel.GENERATOR_LLM_DEFAULTS if section == 'generator' else panel.AGENT_LLM_DEFAULTS)[name]
    ns = view.ROLE_NAMESPACES[role]
    script = f'''
from simulation_engine.llm import llm_config_panel_sim_engine as panel
panel.render_llm_config_panel_sim_engine('Role', namespace={ns!r},
    fixed_provider='openrouter', render_lock_control=False, **{defaults!r})
'''
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert_profile(app.session_state[panel._state_keys(ns)['payload']], model, tokens, temperature, effort)


def test_reasoning_mode_changes_preserve_edits_to_the_default_profile(tmp_path, cloud_keys):
    app = mount(tmp_path)
    ns = view.ROLE_NAMESPACES['generator.planner']
    model = 'qwen/qwen3.8-27b'
    effort = panel._reasoning_key(ns, 'openrouter', model)
    temperature = panel._parameter_key(ns, 'openrouter', model, 'medium', 'temperature')
    tokens = panel._parameter_key(ns, 'openrouter', model, 'medium', 'max_tokens')
    app.slider(key=temperature).set_value(.25).run()
    app.number_input(key=tokens).set_value(65536).run()
    app.selectbox(key=effort).set_value('off').run()
    assert not app.exception
    app.selectbox(key=effort).set_value('medium').run()
    assert not app.exception
    assert app.slider(key=temperature).value == .25
    assert app.number_input(key=tokens).value == 65536


@pytest.mark.parametrize('role,model,tokens,temperature,effort', PROFILES)
def test_explicit_reset_reseeds_only_its_role(cloud_keys, role, model, tokens, temperature, effort):
    value = state()
    view.ensure_role_drafts(value)
    ns = view.ROLE_NAMESPACES[role]
    key = panel._state_keys(ns)['payload']
    value[key]['request_kwargs']['max_tokens'] = 4096
    value[panel._key('timeout', ns)] = 240
    value[panel.EDITOR_DRAFTS_KEY] = {ns: {'provider': 'openrouter', 'drafts': {}}}
    others = {name: deepcopy(value[panel._state_keys(namespace)['payload']])
              for name, namespace in view.ROLE_NAMESPACES.items() if name != role}
    with patch.object(panel.st, 'session_state', value):
        panel.reset_llm_config_panel_sim_engine(ns)
        view.ensure_role_drafts(value)
    assert_profile(value[key], model, tokens, temperature, effort)
    assert {name: value[panel._state_keys(view.ROLE_NAMESPACES[name])['payload']] for name in others} == others


LEGACY = (
    ('z-ai/glm-5.2', 40000, .7, 'high'),
    ('nousresearch/hermes-4-405b', 30000, .6, 'on'),
    ('qwen/qwen3.5-9b', 30000, .1, 'off'),
)


@pytest.mark.parametrize('layout', ['Original', 'Preview'])
@pytest.mark.parametrize('locked', [False, True])
@pytest.mark.parametrize('model,tokens,temperature,effort', LEGACY)
def test_existing_authored_and_restored_settings_survive_default_update(
    tmp_path, cloud_keys, layout, locked, model, tokens, temperature, effort,
):
    role = 'generator.planner'
    ns = view.ROLE_NAMESPACES[role]
    item = dict(provider='openrouter', model=model, timeout=240, concurrent_requests=1,
                api_key_status='available', request_kwargs={
                    'max_tokens': tokens, 'temperature': temperature, 'reasoning_effort': effort})
    if model == 'nousresearch/hermes-4-405b':
        item['request_kwargs']['final_answer_boundary'] = 'hermes_final_answer.v1'
    script = layout_script(layout).replace('def navigation():', f'''
from simulation_engine.llm import llm_config_panel_sim_engine as panel
if not ss.get('legacy_seeded'):
    panel._restore_locked_descriptor({ns!r}, {item!r})
    if not {locked!r}:
        panel._unlock_llm({ns!r})
    ss['legacy_seeded'] = True
def navigation():''')
    app = mount(tmp_path, script)
    assert payload(app, role) == item
    app.radio(key='preview_llm_group').set_value('Agent').run()
    choose_role(app, role)
    assert payload(app, role) == item
    assert bool(app.session_state[panel._state_keys(ns)['llm_locked']]) == locked
    if locked:
        assert app.session_state[panel._state_keys(ns)['locked']] == item


@pytest.mark.parametrize('save_kind', ['save', 'checkpoint'])
def test_all_nine_new_defaults_save_restore_and_keep_group_locks(tmp_path, cloud_keys, save_kind):
    repo = ArtifactRepository(tmp_path / 'runtime')
    pid = repo.create_project('Default profiles').project_id
    value = state(active_simulation_project_id=pid)
    view.ensure_role_drafts(value)
    bundle, issues = view.commit_configuration(value)
    assert bundle and not issues and bundle['all_locked']
    sections = _sections(_state(pid))
    sections['llm_configuration'] = bundle
    snapshot = ArtifactSnapshot(source_run_id='default_profiles', status='draft', **sections)
    if save_kind == 'save':
        record = repo.save(snapshot, project_id=pid, name='Default profiles')
    else:
        record, _, _ = repo.save_checkpoint(snapshot, project_id=pid, request_id=str(uuid4()),
            origin_page='LLM Models', capture_fingerprint='b' * 64, includes_drafts=False,
            authoring={'schema': AUTHORING_ENVELOPE_SCHEMA, 'drafts': {}, 'editing_context': {}})
    loaded = repo.load(record.artifact_id)
    assert loaded.snapshot.llm_configuration == bundle
    with patch.object(panel.st, 'session_state', {}):
        panel.restore_sim_engine_llm_artifact_state(loaded.snapshot.llm_configuration)
        assert panel.collect_sim_engine_llm_configuration(panel.st.session_state) == bundle
        for role, model, tokens, temperature, effort in PROFILES:
            item = panel.st.session_state[panel._state_keys(view.ROLE_NAMESPACES[role])['locked']]
            assert_profile(item, model, tokens, temperature, effort)
