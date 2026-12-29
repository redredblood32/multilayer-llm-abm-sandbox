"""Shared AppTest driver for the engine LLM configuration lock flow.

The ABM Design section renders only after the LLM configuration is fully
locked (shared provider stage plus every Generator/Agent role panel), so any
test that drives past the network lock must complete this stage first.
"""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

SHARED_PROVIDER_SELECTBOX_KEY = "provider_selectbox_sim_engine_shared_provider"
LOCK_PROVIDER_LABEL = "Lock Provider"
LOCK_LLM_LABEL = "Lock LLM Configuration"
ROLE_PANEL_COUNT = 9


def set_group_provider(app: AppTest, group: str, provider: str, *, timeout: int = 30) -> None:
    from simulation_engine.interface_designs import llm_workspace_view as view
    from simulation_engine.llm import llm_config_panel_sim_engine as panel
    app.radio(key='preview_llm_group').set_value(group.title()).run(timeout=timeout)
    for role in view.group_role_keys(group):
        app.radio(key='preview_llm_role').set_value(role).run(timeout=timeout)
        app.selectbox(key=panel._key('provider_selectbox', view.ROLE_NAMESPACES[role])).set_value(provider).run(timeout=timeout)
    app.radio(key='preview_llm_role').set_value(view.group_role_keys(group)[0]).run(timeout=timeout)


def lock_llm_configuration(app: AppTest, *, timeout: int = 30) -> None:
    """Configure fixture roles with Ollama without testing a live connection."""
    if any(str(b.key).startswith('preview_llm_lock_') for b in app.button):
        groups = list(app.radio(key='preview_llm_group').options)
        for group in groups:
            set_group_provider(app, group.lower(), 'Ollama', timeout=timeout)
            app.button(key='preview_llm_lock_' + group.lower()).click().run(timeout=timeout)
        assert app.session_state['llm_locked'] is True
        return
    app.selectbox(key=SHARED_PROVIDER_SELECTBOX_KEY).set_value('Ollama').run(timeout=timeout)
    next(b for b in app.button if b.label == LOCK_PROVIDER_LABEL).click().run(timeout=timeout)
    for _ in range(ROLE_PANEL_COUNT):
        next(b for b in app.button if b.label == LOCK_LLM_LABEL).click().run(timeout=timeout)
    assert app.session_state['llm_locked'] is True
