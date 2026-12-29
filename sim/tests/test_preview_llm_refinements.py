"""Mounted regression coverage for the Preview LLM overview refinement.

The Role overview rows no longer render Selected/Inspect/Edit buttons: the
left toolbox radio is the sole role-selection mechanism. These tests mount
the real fragment with stub navigation/synchronize and a temporary credential
store, reusing the fixtures from ``test_llm_workspace_view``. They assert the
overview stays informative (name/status/model/max_tokens/reasoning), radio
navigation still drives the middle editor, and locked, read-only and
malformed-draft states keep their existing behavior.
"""
from __future__ import annotations

from tests.fragment_app_test import FragmentAppTest

from simulation_engine.interface_designs import llm_workspace_view as view
from simulation_engine.llm import llm_config_panel_sim_engine as panel
from simulation_engine.llm.llm_config_panel_sim_engine import _key

from tests.test_llm_workspace_view import APP, PLANNER_NS, SUMMARY_NS, cloud_keys

TASK_PLANNER_NS = panel.AGENT_NAMESPACES['task_planner']

# Same mount with the Generator absent: applicable-role filtering keeps the
# six Agent roles and never renders Generator rows.
AGENT_ONLY_APP = '''
import streamlit as st
from simulation_engine.interface_designs import llm_workspace_view as view

ss = st.session_state
ss.setdefault('is_network_locked', True)
ss.setdefault('abm_design_locked', True)
ss.setdefault('generator_descriptors', {})

def navigation():
    st.radio('Workspace', ['Layer view', 'LLM view'], key='simulation_dashboard_view')

def synchronize():
    pass

view.render_llm_workspace(navigation=navigation, synchronize=synchronize)
'''


def mounted_app(tmp_path, script=APP) -> FragmentAppTest:
    app_file = tmp_path / ('agent_only_fixture.py' if script is AGENT_ONLY_APP
                           else 'llm_overview_fixture.py')
    app_file.write_text(script)
    return FragmentAppTest.from_file(app_file).run()


def assert_no_role_selection_buttons(app) -> None:
    labels = {button.label for button in app.button}
    assert not labels & {'Selected', 'Inspect', 'Edit'}
    assert not [button for button in app.button
                if str(button.key or '').startswith(view.PREFIX + 'edit_')]


def overview_markdown(app) -> str:
    return '\n'.join(item.value for item in app.markdown)


def subheader_values(app) -> list[str]:
    return [item.value for item in app.subheader]


def assert_grouped_overview(app, *, generator=True, locked_group=None):
    values = [item.value for item in app.markdown]
    assert '#### Agent' in values
    agent_at = values.index('#### Agent')
    if generator:
        assert values.count('#### Generator') == 1
        generator_at = values.index('#### Generator')
        assert generator_at < agent_at
        generator_rows = values[generator_at + 1:agent_at]
    else:
        assert '#### Generator' not in values
        generator_rows = []
    agent_rows = values[agent_at + 1:]
    for role, label in view.ROLE_LABELS.items():
        group = role.split('.')[0]
        row = f'**{label}** · {"Locked" if group == locked_group else "Ready"}'
        own, other = (generator_rows, agent_rows) if group == 'generator' else (agent_rows, generator_rows)
        if group == 'generator' and not generator:
            assert row not in values
        else:
            assert row in own and row not in other


def has_timeout_widget(app, namespace) -> bool:
    key = _key('timeout', namespace)
    return any(widget.key == key for widget in app.number_input)


def test_mounted_overview_rows_carry_no_role_selection_buttons(tmp_path, cloud_keys):
    app = mounted_app(tmp_path)
    assert not app.exception
    assert_no_role_selection_buttons(app)
    assert_grouped_overview(app)
    # The left radios survive as the sole selection mechanism.
    assert app.radio(key=view.PREFIX + 'group').options == ['Generator', 'Agent']
    assert app.radio(key=view.PREFIX + 'role').options == [
        'Planner (Decision)', 'Responder (Tool Planning)', 'Tool (Tool Builder)']
    assert app.radio(key=view.PREFIX + 'role').value == 'generator.planner'
    # Every applicable role keeps its name/status and the model summary row.
    rendered = overview_markdown(app)
    for role_key, label in view.ROLE_LABELS.items():
        assert f'**{label}** · Ready' in rendered, role_key
    assert 'qwen/qwen3.8-27b · max_tokens 90000 · reasoning medium' in rendered
    assert 'qwen/qwen3.8-27b · max_tokens 90000 · reasoning xhigh' in rendered


def test_mounted_overview_filters_roles_when_generator_is_absent(tmp_path, cloud_keys):
    app = mounted_app(tmp_path, AGENT_ONLY_APP)
    assert not app.exception
    assert_no_role_selection_buttons(app)
    assert_grouped_overview(app, generator=False)
    assert app.radio(key=view.PREFIX + 'group').options == ['Agent']
    assert app.radio(key=view.PREFIX + 'role').options == [
        'Task Planner', 'Decomposition', 'Responder / Narrator',
        'Summary', 'Tool Planner', 'Tool Execution', 'Pathway embeddings']
    rendered = overview_markdown(app)
    for role_key, label in view.ROLE_LABELS.items():
        row_present = f'**{label}** · ' in rendered
        if role_key.startswith('generator.'):
            assert not row_present, role_key  # hidden roles render no rows
        else:
            assert row_present, role_key


def test_left_radio_role_change_updates_middle_editor_and_overview(tmp_path, cloud_keys):
    app = mounted_app(tmp_path)
    assert 'Planner (Decision)' in subheader_values(app)
    assert has_timeout_widget(app, PLANNER_NS)
    # The group radio alone retargets the editor to the first Agent role.
    app.radio(key=view.PREFIX + 'group').set_value('Agent').run()
    assert not app.exception
    assert_grouped_overview(app)
    assert app.radio(key=view.PREFIX + 'role').value == 'agent.task_planner'
    assert 'Task Planner' in subheader_values(app)
    assert not has_timeout_widget(app, PLANNER_NS)
    assert has_timeout_widget(app, TASK_PLANNER_NS)
    # The role radio selects within the group; the overview rows stay complete.
    app.radio(key=view.PREFIX + 'role').set_value('agent.summary').run()
    assert not app.exception
    assert app.radio(key=view.PREFIX + 'role').value == 'agent.summary'
    assert 'Summary' in subheader_values(app)
    assert 'Independent model configuration for Agent Summary.' in [
        item.value for item in app.caption]
    assert has_timeout_widget(app, SUMMARY_NS)
    assert not has_timeout_widget(app, TASK_PLANNER_NS)
    for role_key, label in view.ROLE_LABELS.items():
        assert f'**{label}** · Ready' in overview_markdown(app), role_key
    assert_no_role_selection_buttons(app)
    # Navigation state is retained: a later rerun that is not driven by the
    # radios keeps the selected role editor and the button-free overview.
    app.run()
    assert not app.exception
    assert app.radio(key=view.PREFIX + 'group').value == 'Agent'
    assert app.radio(key=view.PREFIX + 'role').value == 'agent.summary'
    assert 'Summary' in subheader_values(app)
    assert has_timeout_widget(app, SUMMARY_NS)
    assert_no_role_selection_buttons(app)


def test_locked_overview_stays_frozen_without_role_buttons(tmp_path, cloud_keys):
    app = mounted_app(tmp_path)
    app.button(key=view.PREFIX + 'lock_generator').click().run()
    assert not app.exception
    assert app.session_state['llm_locked'] is False
    assert_no_role_selection_buttons(app)
    assert_grouped_overview(app, locked_group='generator')
    rendered = overview_markdown(app)
    for role_key, label in view.ROLE_LABELS.items():
        status = 'Locked' if role_key.startswith('generator.') else 'Ready'
        assert f'**{label}** · {status}' in rendered, role_key
    # The selected role editor is frozen inspection; the combined unlock runs.
    assert has_timeout_widget(app, PLANNER_NS)
    assert app.number_input(key=_key('timeout', PLANNER_NS)).disabled
    assert not [button for button in app.button if button.label == 'Lock LLM Configuration']
    assert not app.button(key=view.PREFIX + 'unlock_generator').disabled


def test_read_only_run_state_keeps_radio_navigation_and_overview_rows(tmp_path, cloud_keys):
    app = mounted_app(tmp_path)
    app.session_state['simulation_headless_project_active'] = True
    app.run()
    assert not app.exception
    assert_no_role_selection_buttons(app)
    # The middle column shows the read-only JSON snapshot for the selected role.
    assert 'Planner (Decision)' in subheader_values(app)
    assert 'qwen/qwen3.8-27b' in '\n'.join(item.value for item in app.json)
    # The radio remains the sole selection mechanism and retargets the snapshot.
    app.radio(key=view.PREFIX + 'role').set_value('generator.responder').run()
    assert not app.exception
    assert 'Responder (Tool Planning)' in subheader_values(app)
    responder_json = '\n'.join(item.value for item in app.json)
    assert 'qwen/qwen3.8-27b' in responder_json
    assert '"reasoning_effort": "xhigh"' in responder_json
    assert_no_role_selection_buttons(app)
    rendered = overview_markdown(app)
    for role_key, label in view.ROLE_LABELS.items():
        assert f'**{label}** · Ready' in rendered, role_key
    # Locking is refused while the run state is active.
    assert app.button(key=view.PREFIX + 'lock_generator').disabled


def test_malformed_selected_draft_keeps_row_inspectable_and_recoverable(tmp_path, cloud_keys):
    app = mounted_app(tmp_path)
    payload_key = panel._state_keys(PLANNER_NS)['payload']
    app.session_state[payload_key] = {'provider': 'openrouter', 'model': 'not-a-real-model'}
    app.run()
    assert not app.exception
    assert_no_role_selection_buttons(app)
    # The row stays inspectable with its status and degraded summary.
    rendered = overview_markdown(app)
    assert '**Planner (Decision)** · Needs attention' in rendered
    assert 'not-a-real-model · max_tokens unavailable · reasoning unsupported' in rendered
    assert '**Summary** · Ready' in rendered  # other roles are unaffected
    # The editor keeps the existing recovery path for the malformed draft.
    assert app.error
    assert 'not-a-real-model' in '\n'.join(item.value for item in app.json)
    assert app.button(key=view.PREFIX + 'repair_role').disabled is False
    assert app.button(key=view.PREFIX + 'lock_generator').disabled  # blocked by the bad draft
    app.button(key=view.PREFIX + 'repair_role').click().run()
    assert not app.exception
    assert app.session_state[payload_key]['model'] == 'qwen/qwen3.8-27b'
    assert not app.error
    rendered = overview_markdown(app)
    assert '**Planner (Decision)** · Ready' in rendered
    assert 'qwen/qwen3.8-27b · max_tokens 90000 · reasoning medium' in rendered
    assert not app.button(key=view.PREFIX + 'lock_generator').disabled
