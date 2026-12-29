"""Offline storage contracts for locked model settings accepted by the engine."""
from copy import deepcopy
from unittest.mock import patch
from uuid import uuid4

import pytest
from jsonschema import Draft202012Validator

from simulation_artifacts import ArtifactRepository, AUTHORING_ENVELOPE_SCHEMA
from simulation_artifacts.validation import _LLM_DESCRIPTOR_SCHEMA
from simulation_artifacts.models import ArtifactSnapshot
from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    GENERATION_REQUEST_FIELDS, MODEL_CAPABILITIES, generation_defaults_for_model,
    generation_fields_for_model, reasoning_budget_supported, validate_sim_engine_llm_descriptor,
)
from tests.test_authoring_checkpoint_service import _sections, _state
from tests.test_llm_workspace_view import cloud_keys, state


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Live provider requests and worker dispatch are forbidden')
    monkeypatch.setattr('requests.sessions.Session.request', forbidden)
    monkeypatch.setattr('simulation_engine.headless.api.launch_simulation_worker', forbidden)
    monkeypatch.setattr(panel, '_test_ollama_connection', lambda *args: (True, 'Fixture model metadata'))


def descriptor(profile):
    provider, model, mode = {
        'gemini38': ('openrouter', 'google/gemini-3.8-flash', 'medium'),
        'hermes_on': ('openrouter', 'nousresearch/hermes-4-405b', 'on'),
        'hermes_off': ('openrouter', 'nousresearch/hermes-4-405b', 'off'),
        'qwen_local_on': ('ollama', 'qwen3.8:27b', 'xhigh'),
        'qwen_local_off': ('ollama', 'qwen3.8:27b', 'off'),
        'qwen_hosted_budget': ('openrouter', 'qwen/qwen3.8-flash', 'on'),
    }[profile]
    options = {**generation_defaults_for_model(provider, model, mode),
               'max_tokens': 8192, 'reasoning_effort': mode}
    if profile == 'hermes_on':
        options['final_answer_boundary'] = 'hermes_final_answer.v1'
    if profile == 'qwen_hosted_budget':
        options['reasoning_max_tokens'] = 1024
    return validate_sim_engine_llm_descriptor({
        'provider': provider, 'model': model, 'timeout': 120,
        'request_kwargs': options, 'concurrent_requests': 1, 'api_key_status': 'available',
    })


def test_storage_schema_covers_every_declared_model_parameter():
    supported = set(GENERATION_REQUEST_FIELDS) | {'reasoning_effort', 'final_answer_boundary'}
    for capability in MODEL_CAPABILITIES:
        supported.update(generation_fields_for_model(capability.provider, capability.model))
        if reasoning_budget_supported(capability.provider, capability.model):
            supported.add('reasoning_max_tokens')
    stored = _LLM_DESCRIPTOR_SCHEMA['properties']['request_kwargs']
    assert stored['additionalProperties'] is False
    assert supported <= set(stored['properties']), sorted(supported - set(stored['properties']))


@pytest.mark.parametrize('profile', [
    'hermes_on', 'hermes_off', 'qwen_local_on', 'qwen_local_off', 'qwen_hosted_budget', 'mixed',
])
@pytest.mark.parametrize('completion', ['generator', 'agent', 'both', 'agent_only'])
@pytest.mark.parametrize('save_kind', ['save', 'checkpoint'])
def test_locked_model_parameters_save_load_and_restore_without_changes(tmp_path, cloud_keys, profile, completion, save_kind):
    repo = ArtifactRepository(tmp_path / 'runtime')
    pid = repo.create_project('Offline model settings').project_id
    value = state(active_simulation_project_id=pid,
                  generator_descriptors={} if completion == 'agent_only' else {'generator-1': {}})
    view.ensure_role_drafts(value, 'ollama')
    for index, (role, namespace) in enumerate(view.ROLE_NAMESPACES.items()):
        selected = ('hermes_on', 'qwen_local_on', 'qwen_hosted_budget', 'gemini38')[index % 4] if profile == 'mixed' else profile
        value[panel._state_keys(namespace)['payload']] = descriptor(selected)
    for group in (('generator', 'agent') if completion == 'both' else
                  ('agent',) if completion == 'agent_only' else (completion,)):
        bundle, issues = view.commit_configuration(value, group=group)
        assert bundle is not None and not issues
    bundle = deepcopy(value['sim_engine_llm_configuration'])
    assert bundle['all_locked'] == (completion in ('both', 'agent_only'))
    sections = _sections(_state(pid))
    sections['llm_configuration'] = bundle
    snapshot = ArtifactSnapshot(source_run_id='offline_models', status='draft', **sections)
    before = deepcopy(value)
    if save_kind == 'save':
        record = repo.save(snapshot, project_id=pid, name='Locked models')
        assert record.schema_version == 1
    else:
        record, sequence, replayed = repo.save_checkpoint(
            snapshot, project_id=pid, request_id=str(uuid4()), origin_page='LLM Models',
            capture_fingerprint='a' * 64, includes_drafts=False,
            authoring={'schema': AUTHORING_ENVELOPE_SCHEMA, 'drafts': {}, 'editing_context': {}},
        )
        assert record.schema_version == 2 and sequence == 1 and not replayed
    assert value == before
    loaded = repo.load(record.artifact_id)
    assert loaded.snapshot.llm_configuration == bundle
    assert loaded.snapshot.sections() == snapshot.sections()
    with patch.object(panel.st, 'session_state', {}):
        panel.restore_sim_engine_llm_artifact_state(loaded.snapshot.llm_configuration)
        assert panel.collect_sim_engine_llm_configuration(panel.st.session_state) == bundle


@pytest.mark.parametrize('field,value', [
    ('top_k', '20'), ('top_k', True), ('top_k', 1.5),
    ('min_p', '0.1'), ('min_p', False), ('repetition_penalty', '1.0'),
    ('reasoning_max_tokens', 1.5), ('reasoning_max_tokens', True),
    ('final_answer_boundary', 'unknown-policy'), ('final_answer_boundary', {}),
    ('unknown_parameter', 1), ('api_key', 'fixture-never-persist'),
])
def test_storage_rejects_invalid_types_unknown_fields_and_credentials(field, value):
    draft = descriptor('hermes_on')
    draft['request_kwargs'][field] = value
    assert not Draft202012Validator(_LLM_DESCRIPTOR_SCHEMA).is_valid(draft)
