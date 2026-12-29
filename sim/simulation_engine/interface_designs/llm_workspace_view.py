"""Role-scoped LLM workspace over native provider/model controls.

Presentation adapter only: the native panel keeps the model catalog, role
defaults, parameter rendering, credential storage, descriptor validation and
publication. This module owns navigation, the 4:5:4 placement, independent Generator/Agent
configuration lock/unlock actions and bounded display state. Provider requests,
credential reads/writes and persistence formats remain with their production
owners.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import streamlit as st

from simulation_engine.sub_agents.pathway_retrieval import (
    OPENROUTER_EMBEDDING_MODEL,
    OPENROUTER_OPENAI_EMBEDDING_MODEL,
    normalize_pathway_embeddings,
)
from simulation_engine.interface_designs import ui_feedback
from simulation_engine.interface_designs.configuration_fragment_routing import (
    configuration_action_triggered,
    configuration_render_context,
    flush_configuration_refresh,
    request_configuration_refresh,
    route_configuration_event,
)
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.final_answer_boundary import (
    BOUNDARY_MODEL,
    POLICY as FINAL_ANSWER_BOUNDARY_POLICY,
)
from simulation_engine.llm.llm_model_capabilities_sim_engine import (
    get_model_capability,
    request_fields_for_model,
    validate_sim_engine_llm_descriptor,
)

FRAGMENT_KEY = 'simulation_llm_preview'
PREFIX = 'preview_llm_'

EMBEDDING_EDITOR = 'agent.pathway_embeddings'
EMBEDDING_LABELS = {
    OPENROUTER_EMBEDDING_MODEL: 'Qwen · Qwen3 Embedding 8B',
    OPENROUTER_OPENAI_EMBEDDING_MODEL: 'OpenAI · Text Embedding 3 Large',
}


# Production role order and labels (contract 09): three Generator stages, six
# Agent roles. generator.responder and agent.responder stay distinct roles.
GENERATOR_ROLE_LABELS = (
    ('planner', 'Planner (Decision)'),
    ('responder', 'Responder (Tool Planning)'),
    ('tool', 'Tool (Tool Builder)'),
)
AGENT_ROLE_LABELS = (
    ('task_planner', 'Task Planner'),
    ('decomposition', 'Decomposition'),
    ('responder', 'Responder / Narrator'),
    ('summary', 'Summary'),
    ('tool_planner', 'Tool Planner'),
    ('tool_execution', 'Tool Execution'),
)
ROLE_LABELS = {
    f'{section}.{role}': label
    for section, labels in (
        ('generator', GENERATOR_ROLE_LABELS),
        ('agent', AGENT_ROLE_LABELS),
    )
    for role, label in labels
}
ROLE_NAMESPACES = {
    **{
        f'generator.{role}': namespace
        for role, namespace in panel.GENERATOR_ROLE_NAMESPACES.items()
    },
    **{
        f'agent.{role}': namespace
        for role, namespace in panel.AGENT_NAMESPACES.items()
    },
}
ALL_ROLE_KEYS = tuple(ROLE_LABELS)

_WORKSPACE_CSS = """
<style>
.st-key-preview_llm_toolbox { max-height:520px; overflow-y:auto; }
@media(max-width:700px) {
 .st-key-preview_llm_columns > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
 flex-direction:column;
 }
 .st-key-preview_llm_columns > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
 width:100%; flex:1 1 100%; min-width:0;
 }
}
</style>
"""


def topology_has_generator(state: Any) -> bool:
    """Whether an authored Generator exists; display mirrors are not stored here."""
    return bool(state.get('generator_descriptors'))


def applicable_role_keys(state: Any) -> tuple[str, ...]:
    """Roles shown for editing/overview; all nine still form the lock contract."""
    roles = [key for key in ALL_ROLE_KEYS if not key.startswith('generator.')]
    if topology_has_generator(state):
        roles = [key for key in ALL_ROLE_KEYS if key.startswith('generator.')] + roles
    return tuple(roles)


def staged_provider(state: Any = None, role_key: str | None = None) -> str | None:
    """Resolve one role's provider; shared selection is only a legacy seed."""
    target = st.session_state if state is None else state
    if role_key is not None:
        namespace = ROLE_NAMESPACES[role_key]
        display = target.get(panel._key('provider_selectbox', namespace))
        if display is not None:
            return panel.PROVIDER_DISPLAY_MAP.get(display)
        bank = target.get(panel.EDITOR_DRAFTS_KEY, {}).get(namespace, {})
        selected = bank.get('selected_provider', bank.get('provider'))
        if selected in panel.PROVIDER_MODELS:
            return selected
        keys = panel._state_keys(namespace)
        descriptor = target.get(keys['locked']) or target.get(keys['payload'])
        if isinstance(descriptor, dict) and descriptor.get('provider') in panel.PROVIDER_MODELS:
            return descriptor['provider']
    value = target.get(panel._key('provider_selectbox', panel.SHARED_PROVIDER_NAMESPACE))
    return panel.DEFAULT_LLM_PROVIDER if value is None else panel.PROVIDER_DISPLAY_MAP.get(value)


def group_role_keys(group: str | None) -> tuple[str, ...]:
    if group is None:
        return ALL_ROLE_KEYS
    normalized = group.lower()
    if normalized not in ('generator', 'agent'):
        raise ValueError('Unknown LLM role group.')
    return tuple(role for role in ALL_ROLE_KEYS if role.startswith(normalized + '.'))


def active_group(state: Any) -> str:
    return str(state.get(PREFIX + 'group', 'Agent')).lower()


def credential_status(provider: str) -> str:
    """Ask the native credential owner for availability only, never contents."""
    if provider not in panel.PROVIDER_MODELS:
        return 'missing'
    if provider == 'ollama':
        return 'available'
    try:
        config = panel._read_provider_config(provider)
    except (OSError, ValueError):
        return 'missing'
    return 'available' if str(config.get('apikey', '')).strip() else 'missing'


def provider_ready(state: Any, provider: str | None) -> bool:
    return provider is not None and credential_status(provider) == 'available'


def default_role_draft(section: str, role: str, provider: str) -> dict[str, Any] | None:
    """One production-default draft, mirroring the native panel's widget defaults."""
    defaults = (
        panel.GENERATOR_LLM_DEFAULTS if section == 'generator' else panel.AGENT_LLM_DEFAULTS
    )[role]
    models = panel.PROVIDER_MODELS.get(provider, [])
    default_model = defaults['default_model']
    model = default_model if default_model in models else (models[0] if models else None)
    capability = get_model_capability(provider, model) if model else None
    if capability is None or not capability.selectable:
        return None
    if provider == 'ollama':
        fallback = [
            source
            for source, native in panel.OLLAMA_OPTION_MAP.items()
            if native in panel.OLLAMA_MODEL_ALLOWLIST.get(model, set())
        ]
    else:
        fallback = list(panel.OPENAI_OPENROUTER_PARAMS)
    request_kwargs: dict[str, Any] = {}
    for name in request_fields_for_model(provider, model, fallback):
        requested = defaults['default_request_kwargs'].get(name)
        if name == 'temperature':
            value = float(1.0 if requested is None else requested)
        elif name == 'max_tokens':
            value = int(4096 if requested is None else requested)
        elif name == 'top_p':
            value = float(1.0 if requested is None else requested)
        elif name in ('presence_penalty', 'frequency_penalty'):
            value = float(0.0 if requested is None else requested)
        elif name == 'seed':
            value = int(0 if requested is None else requested)
        elif name == 'stop':
            raw = requested if isinstance(requested, list) else str(requested or '').split(',')
            value = [str(item).strip() for item in raw if str(item).strip()]
        else:
            continue
        if name == 'seed' and value <= 0:
            continue
        if name == 'stop' and not value:
            continue
        request_kwargs[name] = value
    if capability.reasoning is not None:
        request_kwargs['reasoning_effort'] = panel._default_reasoning_choice(
            capability.reasoning,
            selected_model=model,
            default_model=default_model,
            requested=defaults.get('default_reasoning_effort'),
        )
    if (
        provider == 'openrouter'
        and model == BOUNDARY_MODEL
        and request_kwargs.get('reasoning_effort') == 'on'
    ):
        request_kwargs['final_answer_boundary'] = FINAL_ANSWER_BOUNDARY_POLICY
    return {
        'provider': provider,
        'model': model,
        'timeout': panel.DEFAULT_TIMEOUT_SECONDS,
        'request_kwargs': request_kwargs,
        'concurrent_requests': 1,
        'api_key_status': credential_status(provider),
    }


def ensure_role_drafts(state: Any, provider: str | None = None) -> None:
    """Seed only missing payloads, using each role's own provider."""
    for role_key in ALL_ROLE_KEYS:
        keys = panel._state_keys(ROLE_NAMESPACES[role_key])
        if isinstance(state.get(keys['payload']), dict) and state[keys['payload']]:
            continue
        if state.get(keys['llm_locked']) and isinstance(state.get(keys['locked']), dict):
            state[keys['payload']] = deepcopy(state[keys['locked']])
            continue
        selected = provider or staged_provider(state, role_key)
        draft = default_role_draft(*role_key.split('.', 1), selected) if selected else None
        if draft is not None:
            state[keys['payload']] = deepcopy(draft)


def validated_role_draft(
    state: Any,
    role_key: str,
    provider: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate one role draft (or its default) and return the frozen descriptor."""
    section, role = role_key.split('.', 1)
    provider = provider or staged_provider(state, role_key)
    if provider is None:
        return None, f'{ROLE_LABELS[role_key]}: select an inference provider.'
    keys = panel._state_keys(ROLE_NAMESPACES[role_key])
    payload = state.get(keys['payload'])
    draft = (
        deepcopy(payload)
        if isinstance(payload, dict)
        else default_role_draft(section, role, provider)
    )
    if draft is None:
        return None, f'{ROLE_LABELS[role_key]}: the provider catalog has no selectable model.'
    if draft.get('provider') != provider:
        return None, (
            f'{ROLE_LABELS[role_key]}: draft provider {draft.get("provider")!r} does not '
            'match the staged provider; it was not silently replaced.'
        )
    draft['api_key_status'] = credential_status(provider)
    try:
        draft = panel.role_draft_from_controls(state, ROLE_NAMESPACES[role_key], draft)
        descriptor = validate_sim_engine_llm_descriptor(
            draft, label=ROLE_LABELS[role_key]
        )
    except (TypeError, ValueError) as exc:
        return None, f'{ROLE_LABELS[role_key]}: {exc}'
    return descriptor, None


def configuration_issues(state: Any = None, group: str | None = None) -> list[str]:
    """Validate only the requested group, with a provider per role."""
    target = st.session_state if state is None else state
    issues = []
    if not target.get('is_network_locked'):
        issues.append('Lock Network Design before locking the LLM configuration.')
    if target.get('simulation_dashboard_layout', 'Preview') == 'Preview' and not target.get('abm_design_locked'):
        issues.append('Lock ABM Design before locking the LLM configuration.')
    reason = unlock_blocked_reason(target)
    if reason:
        issues.append(reason)
    if (group in (None, 'agent') and _embedding_descriptor(target)['model_name'] == OPENROUTER_OPENAI_EMBEDDING_MODEL
            and not provider_ready(target, 'openrouter')):
        issues.append('Pathway embeddings requires an OpenRouter API key.')
    for role_key in group_role_keys(group):
        provider = staged_provider(target, role_key)
        if provider and not provider_ready(target, provider):
            issues.append(f'{ROLE_LABELS[role_key]}: a stored API key is required for {provider.title()}.')
        _, issue = validated_role_draft(target, role_key, provider)
        if issue:
            issues.append(issue)
    return issues


def configuration_ready(state: Any = None, group: str | None = None) -> tuple[bool, list[str]]:
    """Whether the combined lock may run now, with every blocking reason."""
    issues = configuration_issues(state, group)
    return not issues, issues


def configuration_locked(state: Any = None) -> bool:
    """Canonical completion: all nine committed descriptors form a valid bundle."""
    target = st.session_state if state is None else state
    try:
        bundle = panel.collect_sim_engine_llm_configuration(target)
    except (TypeError, ValueError):
        return False
    return bool(bundle.get('all_locked'))


def shared_provider_lock_state(state: Any = None) -> tuple[bool, str | None]:
    """Current native shared-provider lock without rendering its controls."""
    target = st.session_state if state is None else state
    keys = panel._state_keys(panel.SHARED_PROVIDER_NAMESPACE)
    locked = bool(target.get(keys['provider_locked'])) and bool(
        target.get(keys['locked_provider'])
    )
    return locked, target.get(keys['locked_provider'])


def unlock_blocked_reason(state: Any = None) -> str | None:
    """Models unlock independently of ABM; active or unknown runs stay read-only."""
    target = st.session_state if state is None else state
    if target.get('simulation_headless_project_active'):
        return 'Read-only while a run is active or its status is unavailable.'
    return None


def _lock_snapshot(state: Any) -> dict[str, tuple[bool, Any]]:
    namespaces = [ROLE_NAMESPACES[key] for key in ALL_ROLE_KEYS]
    namespaces.append(panel.SHARED_PROVIDER_NAMESPACE)
    watched = [
        name
        for keys in map(panel._state_keys, namespaces)
        for name in keys.values()
    ]
    watched += ['sim_engine_llm_configuration', 'llm_locked', 'provider_locked', panel.EDITOR_DRAFTS_KEY]
    return {
        key: (key in state, deepcopy(state[key]) if key in state else None)
        for key in dict.fromkeys(watched)
    }


def _restore_lock_state(state: Any, snapshot: dict[str, tuple[bool, Any]]) -> None:
    for key, (present, value) in snapshot.items():
        if present:
            state[key] = deepcopy(value)
        else:
            try:
                del state[key]
            except KeyError:
                pass


def _publish_provider_mirror(target: Any) -> None:
    """Maintain the existing provider-ready mirror without fixing role providers."""
    committed = [target.get(panel._state_keys(ns)['locked'])
                 for ns in ROLE_NAMESPACES.values()
                 if target.get(panel._state_keys(ns)['llm_locked'])]
    keys = panel._state_keys(panel.SHARED_PROVIDER_NAMESPACE)
    target[keys['provider_locked']] = bool(committed)
    target[keys['locked_provider']] = next((d['provider'] for d in committed if isinstance(d, dict)), None)


def commit_configuration(state: Any = None, *, group: str | None = None) -> tuple[dict[str, Any] | None, list[str]]:
    """Atomically freeze a group, leaving every other group's settings intact."""
    target = st.session_state if state is None else state
    issues = configuration_issues(target, group)
    if issues:
        return None, issues
    descriptors = {}
    for role_key in group_role_keys(group):
        descriptor, issue = validated_role_draft(target, role_key)
        if issue:
            return None, [issue]
        descriptors[role_key] = descriptor
    for descriptor in descriptors.values():
        if descriptor['provider'] == 'ollama' and descriptor['model'] == 'qwen3.8:27b':
            host = panel._read_provider_config('ollama').get('host', 'http://localhost:11434')
            ok, message = panel._test_ollama_connection(host, descriptor['model'],
                descriptor['request_kwargs'].get('reasoning_effort', 'xhigh'))
            if not ok:
                return None, [message]
    # Keep the existing nine-role runtime contract for Agent-only designs.
    # These hidden slots need no extra user action or unrelated provider key.
    if group == 'agent' and not topology_has_generator(target):
        for key in group_role_keys('generator'):
            keys = panel._state_keys(ROLE_NAMESPACES[key])
            if not target.get(keys['llm_locked']):
                descriptors[key] = deepcopy(descriptors['agent.task_planner'])
    snapshot = _lock_snapshot(target)
    try:
        banks = deepcopy(target.get(panel.EDITOR_DRAFTS_KEY, {}))
        for role_key, descriptor in descriptors.items():
            keys = panel._state_keys(ROLE_NAMESPACES[role_key])
            target[keys['provider_locked']] = True
            target[keys['locked_provider']] = descriptor['provider']
            target[keys['llm_locked']] = True
            target[keys['payload']] = deepcopy(descriptor)
            target[keys['locked']] = deepcopy(descriptor)
            target[keys['concurrency']] = 1
            entry = banks.get(ROLE_NAMESPACES[role_key], {}).get('drafts', {}).get(
                descriptor['provider'], {}).get(descriptor['model'])
            if entry is not None:
                entry['payload'] = {key: deepcopy(value) for key, value in descriptor.items()
                                    if key != 'api_key_status'}
        if panel.EDITOR_DRAFTS_KEY in target:
            target[panel.EDITOR_DRAFTS_KEY] = banks
        if group in (None, 'agent'):
            bundle = dict(target.get('sim_engine_llm_configuration') or {})
            bundle['pathway_embeddings'] = normalize_pathway_embeddings(bundle.get('pathway_embeddings'))
            target['sim_engine_llm_configuration'] = bundle
        _publish_provider_mirror(target)
        published = panel.publish_sim_engine_llm_configuration(target)
        if group is None and not published.get('all_locked'):
            raise ValueError('Combined lock is incomplete')
    except Exception:
        _restore_lock_state(target, snapshot)
        return None, ['The combined lock could not be published; no role was changed.']
    return published, []


def unlock_configuration(state: Any = None, *, group: str | None = None) -> tuple[bool, list[str]]:
    """Unlock the requested group and retain its provider/model editor drafts."""
    target = st.session_state if state is None else state
    reason = unlock_blocked_reason(target)
    if reason:
        return False, [reason]
    roles = group_role_keys(group)
    if group == 'agent' and not topology_has_generator(target):
        roles += group_role_keys('generator')
    if not any(target.get(panel._state_keys(ROLE_NAMESPACES[role])['llm_locked']) for role in roles):
        return False, ['The LLM configuration is not locked.']
    snapshot = _lock_snapshot(target)
    try:
        for role in roles:
            keys = panel._state_keys(ROLE_NAMESPACES[role])
            target[keys['llm_locked']] = False
            target[keys['locked']] = None
            target[keys['provider_locked']] = False
            target[keys['locked_provider']] = None
        _publish_provider_mirror(target)
        panel.publish_sim_engine_llm_configuration(target)
    except Exception:
        _restore_lock_state(target, snapshot)
        return False, ['The configuration could not be unlocked; no role was changed.']
    return True, []


def _reconcile_generation(state: Any) -> None:
    """Presentation keys die with the project/run generation, never canonical state."""
    generation = (
        state.get('active_simulation_project_id'),
        state.get('active_run_id'),
    )
    previous = state.get(PREFIX + 'generation')
    if previous is not None and previous != generation and (
        previous[0] != generation[0] or previous[1] is not None
    ):
        for key in list(state):
            if str(key).startswith(PREFIX):
                state.pop(key, None)
        pending = state.get('_simulation_configuration_action')
        if pending and pending[0] == FRAGMENT_KEY:
            state.pop('_simulation_configuration_action', None)
    state[PREFIX + 'generation'] = generation


def reconcile_provider_change(state: Any = None) -> str | None:
    """Provider changes are role-local; no group-wide draft reset is allowed."""
    return None


def _role_changed() -> None:
    state = st.session_state
    group = active_group(state)
    state[PREFIX + 'last_role_' + group] = state.get(PREFIX + 'role')


def _group_changed() -> None:
    state = st.session_state
    group = active_group(state)
    state[PREFIX + 'role'] = state.get(PREFIX + 'last_role_' + group, group_role_keys(group)[0])


def _render_role_navigation(state: Any) -> None:
    groups = ['Generator', 'Agent'] if topology_has_generator(state) else ['Agent']
    if state.get(PREFIX + 'group') not in groups:
        state[PREFIX + 'group'] = groups[0]
    st.radio('Role group', groups, key=PREFIX + 'group', horizontal=True, on_change=_group_changed)
    group = str(state.get(PREFIX + 'group'))
    roles = [
        key
        for key in applicable_role_keys(state)
        if key.split('.', 1)[0] == group.lower()
    ]
    if group == 'Agent':
        roles.append(EMBEDDING_EDITOR)
    if state.get(PREFIX + 'role') not in roles:
        state[PREFIX + 'role'] = roles[0]
    st.radio('Model roles', roles, format_func={**ROLE_LABELS, EMBEDDING_EDITOR: 'Pathway embeddings'}.get, key=PREFIX + 'role', on_change=_role_changed)


def _render_issues(issues: list[str]) -> None:
    for issue in issues[:4]:
        st.warning(issue)
    if len(issues) > 4:
        st.caption(f'+{len(issues) - 4} more issues not shown.')


def _render_lock_control(state: Any) -> None:
    """One lock/unlock action for the selected Generator or Agent group."""
    group = active_group(state)
    roles = group_role_keys(group)
    label = group.title()
    has_locks = any(state.get(panel._state_keys(ROLE_NAMESPACES[key])['llm_locked']) for key in roles)
    ready = sum(validated_role_draft(state, role)[1] is None for role in roles)
    st.caption(f'{label}: {ready}/{len(roles)} roles ready')
    action = 'unlock' if has_locks else 'lock'
    key = PREFIX + action + '_' + group
    issues = [unlock_blocked_reason(state)] if has_locks else configuration_issues(state, group)
    issues = [issue for issue in issues if issue]
    if configuration_action_triggered(
        st.button(f'{action.title()} {label} LLM Configuration', disabled=bool(issues),
            key=key, use_container_width=True, on_click=route_configuration_event,
            args=(FRAGMENT_KEY, key), kwargs={
                'rerun_target': state.get('_simulation_configuration_llm_parent'),
            }), key, allowed=not issues,
    ):
        if has_locks:
            success, errors = unlock_configuration(group=group)
        else:
            published, errors = commit_configuration(group=group)
            success = published is not None
        if success:
            ui_feedback.toast_success(f'{label} LLM configuration {"unlocked" if has_locks else "locked"}.')
            request_configuration_refresh(FRAGMENT_KEY,
                parent_fragment_key=state.get('_simulation_configuration_llm_parent'))
        else:
            _render_issues(errors)
    elif issues:
        _render_issues(issues)


def _render_overview_row(
    state: Any,
    role_key: str,
    provider: str,
    bundle: dict[str, Any] | None,
) -> None:
    section, role = role_key.split('.', 1)
    keys = panel._state_keys(ROLE_NAMESPACES[role_key])
    descriptor = state.get(keys['locked']) if state.get(keys['llm_locked']) else None
    locked = isinstance(descriptor, dict)
    issue = None
    if not locked:
        descriptor, issue = validated_role_draft(state, role_key, provider)
    if descriptor is None:
        descriptor = state.get(panel._state_keys(ROLE_NAMESPACES[role_key])['payload'])
    if not isinstance(descriptor, dict):
        status, summary = 'Needs attention', issue or 'No draft yet.'
    else:
        # Invalid restored drafts must remain inspectable and repairable. The
        # validator owns rejection; the overview must not assume its shape.
        kwargs = descriptor.get('request_kwargs')
        if not isinstance(kwargs, dict):
            kwargs = {}
        status = 'Locked' if locked else 'Needs attention' if issue else 'Ready'
        summary = (
            f"{descriptor.get('provider', 'Provider unavailable')} · {descriptor.get('model') or 'Model unavailable'} · max_tokens {kwargs.get('max_tokens', 'unavailable')} · "
            f"reasoning {kwargs.get('reasoning_effort', 'unsupported')}"
        )
    # Rows are display-only: the left toolbox radio is the sole role selector.
    with st.container(border=True, key=PREFIX + 'row_' + role_key):
        st.markdown(f'**{ROLE_LABELS[role_key]}** · {status}')
        st.markdown(summary)


def _render_role_overview(state: Any, provider: str) -> None:
    st.subheader('Role overview')
    bundle = None
    if configuration_locked(state):
        bundle = panel.collect_sim_engine_llm_configuration(state)
    roles = applicable_role_keys(state)
    for group in ('generator', 'agent'):
        grouped_roles = [role for role in roles if role.startswith(group + '.')]
        if not grouped_roles:
            continue
        with st.container(key=PREFIX + 'overview_' + group):
            st.markdown(f'#### {group.title()}')
            for role_key in grouped_roles:
                _render_overview_row(state, role_key, staged_provider(state, role_key), bundle)
            if group == 'agent':
                model = _embedding_descriptor(state)['model_name']
                with st.container(border=True, key=PREFIX + 'row_pathway_embeddings'):
                    st.markdown('**Pathway embeddings**')
                    st.markdown(f'OpenRouter · {EMBEDDING_LABELS[model]}')


def _embedding_descriptor(state: Any) -> dict[str, Any]:
    bundle = state.get('sim_engine_llm_configuration') or {}
    return bundle.get('pathway_embeddings') or normalize_pathway_embeddings()


def _embedding_editor_locked(state: Any) -> bool:
    keys = panel._state_keys(ROLE_NAMESPACES['agent.decomposition'])
    return bool(state.get(keys['llm_locked']) or state.get('simulation_headless_project_active'))


def _save_embedding_selection() -> None:
    state = st.session_state
    if _embedding_editor_locked(state):
        return
    model = state[PREFIX + 'embedding_model']
    bundle = dict(state.get('sim_engine_llm_configuration') or {})
    bundle['pathway_embeddings'] = normalize_pathway_embeddings({'model_name': model})
    state['sim_engine_llm_configuration'] = bundle
    route_configuration_event(FRAGMENT_KEY)


def _render_pathway_embeddings(state: Any) -> None:
    st.subheader('Pathway embeddings')
    st.caption('OpenRouter · Applies to every agent in this run.')
    model = _embedding_descriptor(state)['model_name']
    models = list(EMBEDDING_LABELS)
    locked = _embedding_editor_locked(state)
    st.selectbox(
        'Embedding model', models, index=models.index(model),
        format_func=EMBEDDING_LABELS.get, key=PREFIX + 'embedding_model',
        disabled=locked, on_change=_save_embedding_selection,
    )
    if not locked and credential_status('openrouter') == 'missing':
        panel.render_embedding_api_key_input()


def _promote_workspace_rerun(namespace: str | None = None) -> None:
    """Draft/provider edits rerun this workspace only, never other canvases."""
    if namespace is not None:
        panel.remember_role_editor(namespace, from_callback=True)
    route_configuration_event(FRAGMENT_KEY)


def _render_role_editor(role_key: str, provider: str) -> None:
    section, role = role_key.split('.', 1)
    namespace = ROLE_NAMESPACES[role_key]
    keys = panel._state_keys(namespace)
    provider_key = panel._key('provider_selectbox', namespace)
    if provider_key not in st.session_state:
        st.session_state[provider_key] = next(display for display, value in panel.PROVIDER_DISPLAY_MAP.items() if value == provider)
    from functools import partial
    on_interaction = partial(_promote_workspace_rerun, namespace)
    provider = panel._render_role_provider_stage(
        namespace, panel._init_state(namespace, 1), default_provider=provider,
        fully_locked=bool(st.session_state.get(keys['llm_locked']) or st.session_state.get('simulation_headless_project_active')),
        render_lock_control=False, on_interaction=on_interaction)
    restored = st.session_state.get(keys['payload']) or {}
    if restored.get('provider') in (None, *panel.PROVIDER_MODELS):
        panel.prepare_role_editor(namespace, provider)
    # Missing credentials block locking, not model authoring. Validate the
    # restored structure separately without changing its credential status.
    draft = deepcopy(st.session_state.get(panel._state_keys(ROLE_NAMESPACES[role_key])['payload']) or {})
    issue = None
    if draft:
        draft['api_key_status'] = 'available'
        try:
            if draft.get('provider') != provider:
                raise ValueError('Restored provider differs from the selected provider.')
            validate_sim_engine_llm_descriptor(draft, label=ROLE_LABELS[role_key])
        except (TypeError, ValueError) as exc:
            issue = str(exc)
    if issue:
        st.error(issue)
        st.json(st.session_state.get(panel._state_keys(ROLE_NAMESPACES[role_key])['payload']) or {})
        if not st.session_state.get(keys['llm_locked']) and not st.session_state.get('simulation_headless_project_active'):
            if st.button('Reset this role to provider defaults', key=PREFIX+'repair_role'):
                panel.reset_llm_config_panel_sim_engine(ROLE_NAMESPACES[role_key])
                ensure_role_drafts(st.session_state, provider)
                st.toast('Role reset to provider defaults.')
                request_configuration_refresh(FRAGMENT_KEY)
        return
    if section == 'generator':
        defaults = panel.GENERATOR_LLM_DEFAULTS[role]
        description = (
            'Model used by the Generator internal '
            f'{ROLE_LABELS[role_key]} step.'
        )
    else:
        defaults = panel.AGENT_LLM_DEFAULTS[role]
        description = (
            f'Independent model configuration for Agent {ROLE_LABELS[role_key]}.'
        )
    panel.render_llm_config_panel_sim_engine(
        ROLE_LABELS[role_key],
        namespace=ROLE_NAMESPACES[role_key],
        description=description,
        concurrent_requests_default=1,
        fixed_concurrent_requests=1,
        default_provider=panel.DEFAULT_LLM_PROVIDER,
        fixed_provider=provider,
        configuration_fragment_key=None,
        render_lock_control=False,
        on_interaction=on_interaction,
        **defaults,
    )


@st.fragment(key=FRAGMENT_KEY)
def render_llm_workspace(*, navigation, synchronize) -> None:
    """Mount the combined-lock LLM workspace (4:5:4) over native owners.

    ``navigation`` renders the shell's workspace selector in the left column;
    ``synchronize`` performs the shell's cross-owner control synchronization.
    """
    synchronize()
    from simulation_engine.interface_designs.dashboard_preview import retain_editor_values

    retain_editor_values()
    state = st.session_state
    if state.get('simulation_dashboard_layout', 'Preview') != 'Original':
        state.pop('_simulation_configuration_llm_parent', None)
    _reconcile_generation(state)
    with configuration_render_context(FRAGMENT_KEY):
        st.markdown(_WORKSPACE_CSS, unsafe_allow_html=True)
        with st.container(key='preview_llm_columns'):
            left, middle, right = st.columns([4, 5, 4], gap='small')
            with left:
                navigation()
                if not state.get('is_network_locked'):
                    st.info('Lock Network Design in Layer view first.')
                    return
                with st.container(key='preview_llm_toolbox'):
                    _render_role_navigation(state)
            role_key = state.get(PREFIX + 'role')
            if not state.get('simulation_headless_project_active'):
                ensure_role_drafts(state)
            if role_key == EMBEDDING_EDITOR:
                provider = 'openrouter'
                with middle:
                    _render_pathway_embeddings(state)
            else:
                if role_key not in applicable_role_keys(state):
                    role_key = applicable_role_keys(state)[0]
                provider = staged_provider(state, role_key)
                with middle:
                    if provider is None:
                        st.info('Select an inference provider for this role.')
                    elif state.get('simulation_headless_project_active') and not configuration_locked(state):
                        st.subheader(ROLE_LABELS[role_key])
                        st.json(state.get(panel._state_keys(ROLE_NAMESPACES[role_key])['payload']) or {})
                    else:
                        _render_role_editor(role_key, provider)
            with right:
                _render_role_overview(state, provider)
            with left:
                _render_lock_control(state)
        panel.publish_sim_engine_llm_configuration()
        flush_configuration_refresh()


__all__ = [
    'AGENT_ROLE_LABELS',
    'ALL_ROLE_KEYS',
    'FRAGMENT_KEY',
    'GENERATOR_ROLE_LABELS',
    'PREFIX',
    'ROLE_LABELS',
    'ROLE_NAMESPACES',
    'applicable_role_keys',
    'commit_configuration',
    'configuration_issues',
    'configuration_locked',
    'configuration_ready',
    'credential_status',
    'default_role_draft',
    'group_role_keys',
    'ensure_role_drafts',
    'provider_ready',
    'reconcile_provider_change',
    'render_llm_workspace',
    'shared_provider_lock_state',
    'staged_provider',
    'topology_has_generator',
    'unlock_blocked_reason',
    'unlock_configuration',
    'validated_role_draft',
]
