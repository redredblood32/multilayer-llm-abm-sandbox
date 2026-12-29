"""Preview design-window rerun ownership, measured with call counters.

Each scenario runs the production page through AppTest with the real native
dialog, temporary project/artefact storage and blocked dispatch. The
workspace has one layer with an Agent, a Generator and an Agent Cluster.
Counters cover full-app execution, workspace and hierarchy rendering, chart
builds and mounts, window host/body runs, topology transactions and
repository writes.

``python -m tests.test_design_window_rerun_ownership`` prints the scenarios
as JSON; the before/after report runs it against both trees.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.test_dashboard_project_integration import count_calls
from tests.test_dashboard_topology_integration import hierarchy_row, open_tree_branch
from tests.test_project_popup_rerun_ownership import (
    INTERFACE, PAGE, button, environment, initialized, workspace_state,
)

AGENT, GENERATOR, CLUSTER = 'agent-001', 'generator-001', 'cluster-001'
TARGETS = {
    (PAGE, '<module>'): 'full_app_runs',
    ('dashboard_preview.py', 'render_preview'): 'workspace_renders',
    (PAGE, '_render_preview_element_hierarchy_card'): 'hierarchy_renders',
    ('cross_layer_plotly_editor.py', 'build_topology_figure'): 'chart_builds',
    ('cross_layer_plotly_editor.py', 'build_camera_persistent_plotly_html'): 'chart_html_builds',
    ('cross_layer_plotly_editor.py', '_mount_camera_persistent_plotly_html'): 'chart_mounts',
    ('preview_static_chart.py', 'render_static_chart'): 'static_chart_renders',
    ('preview_static_chart.py', 'export_png'): 'static_exports',
    ('preview_element_workspace.py', 'render_window_host'): 'host_runs',
    ('preview_element_workspace.py', '_render_window_body'): 'content_runs',
    (PAGE, '_render_preview_element_window_content'): 'window_body_renders',
    (PAGE, '_commit_topology_state_transaction'): 'transactions',
    ('authoring_checkpoint_service.py', 'capture_checkpoint'): 'checkpoint_captures',
    **{('repository.py', name): 'repository_writes' for name in (
        'save', 'save_checkpoint', 'create_project', 'rename_project', 'delete_project',
        'rename_artifact_metadata', 'delete_artifact', 'repair_metadata')},
}
# Work an ordinary Close or a successful nonvisual save must never do.
PAGE_WORK = ('full_app_runs', 'workspace_renders', 'hierarchy_renders', 'chart_builds',
             'chart_html_builds', 'chart_mounts', 'static_chart_renders', 'static_exports')
SAVE_WORK = (*PAGE_WORK, 'checkpoint_captures', 'repository_writes')


def nav(app, label):
    next(b for b in app.button if b.label == label and str(b.key).startswith('preview_element_nav')).click().run()


def text_area(app, label):
    return next(w for w in app.text_area if w.label == label)


def open_window(app, element_id):
    open_tree_branch(app, element_id)
    hierarchy_row(app, element_id).click().run()
    assert pew.window_requested(app.session_state) and not app.exception


def close_window(app):
    app.button(key='preview_element_window_close').click().run()


def workspace():
    """Idle Preview workspace: one layer, one Agent, one Generator, one Cluster."""
    app = initialized()
    for label in ('Add Agent Node', 'Add Generator Node', 'Add Agent Cluster'):
        button(app, label).click().run()
    assert not app.exception
    return app


# --- Scenario preparation (unmeasured) and action (measured) -------------

def p_agent(app):
    open_window(app, AGENT)


def p_agent_design(app):
    open_window(app, AGENT)
    nav(app, 'Identity')
    button(app, 'Add variable').click().run()
    next(w for w in app.text_input if w.label == 'Variable name').set_value('review_criterion')
    button(app, 'Save identity').click().run()
    nav(app, 'Tasks and outcomes')
    text_area(app, 'Task context').set_value('Assess the supplied evidence.')
    button(app, 'Add task or question').click().run()
    text_area(app, 'Task or question text').set_value('What does the evidence support?')
    nav(app, 'Behaviour instructions')
    text_area(app, 'Behaviour instructions').set_value('Use evidence and identify uncertainty.')
    nav(app, 'Task selection rules')
    text_area(app, 'Task selection rules').set_value('Choose the applicable authored question.').run()


def p_cluster_draft(app):
    open_window(app, CLUSTER)
    nav(app, 'Tasks and behaviour')
    text_area(app, 'Task context').set_value('Assess the shared evidence.')
    button(app, 'Add task or question').click().run()
    text_area(app, 'Task or question text').set_value('Which shared finding is supported?')
    text_area(app, 'Behaviour instructions').set_value('Respond using the shared evidence.').run()


def p_cluster_publish(app):
    p_cluster_draft(app)
    button(app, 'Save tasks and behaviour draft').click().run()
    nav(app, 'Task selection rules')
    text_area(app, 'Task selection rules').set_value('Select the supported shared question.')
    button(app, 'Save task-selection draft').click().run()
    assert not button(app, 'Publish design to child agents').disabled


def p_generator_design(app):
    from simulation_engine.interface_designs import contract_builder_helpers as cbh
    open_window(app, GENERATOR)
    nav(app, 'Generator design')
    for label, value in (('Public description', 'Regional incident coordinator.'),
                         ('Role', 'Coordinate visible incident reports.'),
                         ('When to send', 'Act when authored thresholds are met.'),
                         ('Message requirements', 'Include evidence and intended action.')):
        text_area(app, label).set_value(value).run()
    next(w for w in app.selectbox if w.label == 'Recipient policy').set_value(cbh.GENERATOR_BROADCAST_NEVER).run()
    for channel in ('trend', 'snapshot'):
        next(w for w in app.checkbox if w.label == f'Allow {channel} tracking').check().run()
        text_area(app, f'{channel.title()} tracking directive').set_value(f'Track {channel} evidence.').run()


def p_agent_identity(app):
    open_window(app, AGENT)
    nav(app, 'Identity')
    button(app, 'Add variable').click().run()
    next(w for w in app.text_input if w.label == 'Variable name').set_value('review_criterion')
    next(w for w in app.text_area if w.label == 'Public description').set_value('Saved description').run()


def p_agent_runtime(app):
    open_window(app, AGENT)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(1234).run()


def p_cluster_runtime(app):
    open_window(app, CLUSTER)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(4321).run()


def p_generator_runtime(app):
    open_window(app, GENERATOR)
    app.selectbox(key=f'generator_abm_snapshot_access_{GENERATOR}').set_value('all').run()


def p_generator_inactive(app):
    open_window(app, GENERATOR)
    next(w for w in app.checkbox if w.label == 'Generator is active').set_value(False).run()


def a_close(app):
    close_window(app)


def a_rapid_open_close(app):
    close_window(app)
    for _ in range(2):
        hierarchy_row(app, AGENT).click().run()
        close_window(app)


def a_open(app):
    hierarchy_row(app, AGENT).click().run()


def a_navigate(app):
    for label in ('Identity', 'Tasks and outcomes', 'Tool Planner', 'Agent runtime'):
        nav(app, label)


def a_type_runtime(app):
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(2222).run()


def a_agent_runtime_save(app):
    button(app, 'Save agent runtime settings').click().run()


def a_cluster_runtime_save(app):
    button(app, 'Save shared runtime settings').click().run()


def a_generator_runtime_save(app):
    button(app, 'Save generator runtime settings').click().run()


def a_agent_design_save(app):
    button(app, 'Save agent design').click().run()


def a_agent_design_invalid(app):
    nav(app, 'Tasks and outcomes')
    button(app, 'Save agent design').click().run()


def a_cluster_draft_save(app):
    button(app, 'Save tasks and behaviour draft').click().run()


def a_cluster_publish(app):
    button(app, 'Publish design to child agents').click().run()


def a_generator_design_save(app):
    button(app, 'Save generator design').click().run()


def a_identity_save(app):
    button(app, 'Save identity').click().run()


SCENARIOS = {  # name -> (preparation, measured action)
    'open': (lambda app: None, a_open),
    'close': (p_agent, a_close),
    'rapid_open_close': (p_agent, a_rapid_open_close),
    'navigate_sections': (p_agent, a_navigate),
    'type_runtime_field': (p_agent, a_type_runtime),
    'agent_runtime_save': (p_agent_runtime, a_agent_runtime_save),
    'cluster_runtime_save': (p_cluster_runtime, a_cluster_runtime_save),
    'generator_runtime_save': (p_generator_runtime, a_generator_runtime_save),
    'generator_deactivate_save': (p_generator_inactive, a_generator_runtime_save),
    'agent_design_save': (p_agent_design, a_agent_design_save),
    'agent_design_invalid': (p_agent, a_agent_design_invalid),
    'cluster_draft_save': (p_cluster_draft, a_cluster_draft_save),
    'cluster_publish': (p_cluster_publish, a_cluster_publish),
    'generator_design_save': (p_generator_design, a_generator_design_save),
    'identity_save': (p_agent_identity, a_identity_save),
}
LOCAL = ('close', 'navigate_sections', 'type_runtime_field')
NONVISUAL_SAVES = ('agent_runtime_save', 'cluster_runtime_save', 'generator_runtime_save',
                   'agent_design_save', 'cluster_draft_save', 'cluster_publish', 'generator_design_save')


def run_scenario(name):
    app = workspace()
    prepare, act = SCENARIOS[name]
    prepare(app)
    assert not app.exception, app.exception
    before = workspace_state(app)
    with count_calls(TARGETS) as counts:
        act(app)
    assert not app.exception, app.exception
    return app, dict(counts), before, workspace_state(app)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated():
    with environment() as root:
        yield root


@pytest.mark.parametrize('name', LOCAL)
def test_close_and_local_interactions_leave_the_page_mounted(name):
    app, counts, before, after = run_scenario(name)
    assert {key: counts[key] for key in PAGE_WORK} == dict.fromkeys(PAGE_WORK, 0), counts
    assert counts['transactions'] == counts['repository_writes'] == 0
    if name == 'close':
        from simulation_engine.interface_designs import dashboard_transition_view as transition
        assert not pew.window_requested(app.session_state)
        # Close reruns only the host: no chart-reuse grant, no Close cover.
        for key in (pew.CLOSE_CHART_REUSE_KEY, pew.CLOSE_CHART_REUSE_GRANT_KEY, transition.STATE_KEY):
            assert key not in app.session_state


def test_close_sends_the_open_dialog_block_closed_once(monkeypatch):
    """A fragment run never prunes event-container dialogs, so the host
    closes the one it left mounted, at its own path, in the Close run only."""
    from simulation_engine.interface_designs import design_window_routing as routing
    sent = []
    monkeypatch.setattr(routing, 'enqueue_message', sent.append)
    app = workspace()
    open_window(app, AGENT)
    path, _ = app.session_state[routing.DIALOG_SLOT_KEY]
    close_window(app)
    assert [(tuple(m.metadata.delta_path), m.delta.add_block.dialog.title,
             m.delta.add_block.dialog.is_open) for m in sent] == [(path, 'Design window', False)]
    assert routing.DIALOG_SLOT_KEY not in app.session_state
    app.run()  # A later full run sends nothing; it clears stale dialogs itself.
    open_window(app, AGENT)
    app.run()
    assert len(sent) == 1


@pytest.mark.parametrize('element_id', [AGENT, CLUSTER, GENERATOR])
def test_opening_from_a_row_shows_the_shared_loader_until_the_editor_renders(monkeypatch, element_id):
    from simulation_engine.interface_designs import dashboard_transition_view as transition
    calls = []
    cover_dialog, signal = transition.cover_dialog, transition.signal_replacement
    monkeypatch.setattr(transition, 'cover_dialog',
                        lambda slot, **kw: (calls.append('window'), cover_dialog(slot, **kw)))
    monkeypatch.setattr(transition, 'signal_replacement',
                        lambda slot, **kw: (calls.append(('bridge', kw)), signal(slot, **kw)))
    app = workspace()
    # Topology setup and expanding the containing branch have their own
    # loader. Measure only the row click that opens the design window.
    open_tree_branch(app, element_id)
    calls.clear()
    hierarchy_row(app, element_id).click().run()
    assert pew.window_requested(app.session_state) and not app.exception
    # The bootstrap bridge (window kept visible), then the window's own cover.
    assert calls == [('bridge', {'opening': True}), 'window'], calls
    assert pew.WINDOW_OPENING_KEY not in app.session_state
    # Both are cleared in the same run once the editor has rendered.
    assert not [h for h in app.get('html') if transition.POPUP_COVER_CLASS in str(h.proto.body)
                or transition.REPLACING_CLASS in str(h.proto.body)]
    assert any(b.key == 'preview_element_window_close' for b in app.button)

    # Window-local runs and Close never show it again.
    calls.clear()
    nav(app, {AGENT: 'Identity', CLUSTER: 'Shared identity', GENERATOR: 'Generator design'}[element_id])
    close_window(app)
    app.run()
    assert calls == [], calls


def test_rapid_open_close_costs_only_the_opens():
    # Opening from a row keeps its selection-synchronising page run.
    app, counts, *_ = run_scenario('rapid_open_close')
    assert counts['full_app_runs'] == 2 and counts['host_runs'] >= 5, counts
    assert counts['transactions'] == 0 and not pew.window_requested(app.session_state)


@pytest.mark.parametrize('name', NONVISUAL_SAVES)
def test_nonvisual_saves_commit_once_and_refresh_only_the_window(name):
    app, counts, before, after = run_scenario(name)
    assert {key: counts[key] for key in SAVE_WORK} == dict.fromkeys(SAVE_WORK, 0), counts
    assert counts['transactions'] == 1, counts
    # The commit run plus one refresh run of the window body.
    assert counts['content_runs'] == 2 and counts['host_runs'] == 0, counts
    assert pew.window_requested(app.session_state)
    assert not app.error
    with count_calls(TARGETS) as settled:
        app.run()
    assert settled['transactions'] == 0, 'a consumed action must never replay'


def test_visible_runtime_change_keeps_one_page_refresh():
    app, counts, *_ = run_scenario('generator_deactivate_save')
    assert counts['transactions'] == 1
    assert counts['full_app_runs'] == 1 and counts['chart_builds'] + counts['static_chart_renders'] == 1, counts
    assert app.session_state['generator_descriptors'][GENERATOR]['element_active'] is False
    assert pew.window_requested(app.session_state)


def test_identity_save_keeps_its_page_refresh():
    app, counts, *_ = run_scenario('identity_save')
    assert counts['transactions'] == 1 and counts['full_app_runs'] == 1, counts
    assert app.session_state['agent_descriptors'][AGENT]['narrative'] == 'Saved description'
    assert pew.window_requested(app.session_state) and not app.error


def test_failed_save_retains_input_and_shows_one_error():
    app, counts, before, after = run_scenario('agent_design_invalid')
    assert counts['transactions'] == 0 and counts['full_app_runs'] == 0, counts
    assert len(app.error) == 1
    assert after['agent_descriptors'] == before['agent_descriptors']


def test_saved_results_match_the_canonical_journeys():
    app, *_ = run_scenario('agent_design_save')
    saved = app.session_state['agent_descriptors'][AGENT]
    assert saved['agent_prompt_design']['responder_instructions'] == 'Use evidence and identify uncertainty.'
    assert 'review_criterion' in saved['profile']

    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
    from simulation_engine.interface_designs import element_settings_card_editor as esc
    app, *_ = run_scenario('cluster_publish')
    topology = app.session_state['interface_plotly_topology_state']
    children = [n.id for n in pte.child_agents_for_cluster(topology, CLUSTER)]
    assert children and all(
        app.session_state['agent_descriptors'][child]['agent_prompt_design']['responder_instructions']
        == 'Respond using the shared evidence.' for child in children)
    assert app.session_state[esc.CARD_STATE_REGISTRY_KEY][CLUSTER]['expanded_section'] == esc.CLUSTER_SECTION_TASK_PLANNER
    # Rebased child buffers are clean: reopening a child shows the published design.
    close_window(app)
    open_window(app, children[0])
    assert not app.exception

    app, *_ = run_scenario('generator_design_save')
    from simulation_engine.interface_designs import contract_builder_helpers as cbh
    descriptor = app.session_state['generator_descriptors'][GENERATOR]
    assert descriptor[cbh.BUILDER_STATE_KEY]['role_operational_scope'] == 'Coordinate visible incident reports.'
    assert not app.session_state[esc.CARD_STATE_REGISTRY_KEY][GENERATOR]['dirty']


def test_close_retains_unsaved_drafts_and_reopen_restores_them():
    app = workspace()
    open_window(app, GENERATOR)
    nav(app, 'Generator design')
    text_area(app, 'Role').set_value('Unsaved role').run()
    text_area(app, 'Public description').set_value('Unsaved description').run()
    nav(app, 'Generator runtime')
    app.selectbox(key=f'generator_abm_snapshot_access_{GENERATOR}').set_value('local').run()
    saved = deepcopy(app.session_state['generator_descriptors'][GENERATOR])
    with count_calls(TARGETS) as counts:
        close_window(app)
    assert counts['transactions'] == 0 and counts['full_app_runs'] == 0, counts
    assert app.session_state['generator_descriptors'][GENERATOR] == saved
    open_window(app, AGENT)
    close_window(app)
    open_window(app, GENERATOR)
    assert app.selectbox(key=f'generator_abm_snapshot_access_{GENERATOR}').value == 'local'
    nav(app, 'Generator design')
    assert text_area(app, 'Role').value == 'Unsaved role'
    assert text_area(app, 'Public description').value == 'Unsaved description'


def generator_saved_form(app):
    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
    topology = app.session_state['interface_plotly_topology_state']
    node = pte.get_node(topology, GENERATOR)
    return pte.get_layer(topology, pte.node_layer_id(node)).node_form[GENERATOR]


@pytest.fixture
def generator_toasts(isolated):
    """Restore the dialog stub before the outer fixture restores Streamlit."""
    import streamlit as st
    toasts = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(st, 'toast', lambda message, **kw: toasts.append(str(message)))
        yield toasts


def test_generator_combined_save_latest_identity_both_mirrors_and_one_toast(generator_toasts):
    from simulation_engine.interface_designs import contract_builder_helpers as cbh
    from simulation_engine.interface_designs import element_settings_card_editor as esc
    toasts = generator_toasts
    app = workspace()
    p_generator_design(app)
    assert [b.label for b in app.button if str(b.key).startswith('preview_element_nav')] == [
        'Generator runtime', 'Generator design']
    assert sum(b.label == 'Save generator design' for b in app.button) == 1
    assert not any(b.label == 'Save identity' for b in app.button)
    toasts.clear()
    # Commit an identity edit in the very same interaction as the Save click.
    text_area(app, 'Public description').set_value('Latest public identity')
    with count_calls(TARGETS) as counts:
        a_generator_design_save(app)
    assert not app.exception and not app.error
    assert counts['transactions'] == 1 and counts['content_runs'] == 2
    assert toasts == ['Generator design saved']
    saved = app.session_state['generator_descriptors'][GENERATOR]
    form = generator_saved_form(app)
    for key in ('narrative', 'contract', cbh.BUILDER_STATE_KEY):
        assert saved[key] == form[key]
    assert saved['narrative'] == saved[cbh.BUILDER_STATE_KEY]['narrative'] == 'Latest public identity'
    assert saved[cbh.BUILDER_STATE_KEY]['tracking'] == {
        'trend': {'enabled': True, 'directive': 'Track trend evidence.'},
        'snapshot': {'enabled': True, 'directive': 'Track snapshot evidence.'}}
    assert not app.session_state[esc.CARD_STATE_REGISTRY_KEY][GENERATOR]['dirty']
    assert not any(c.value == 'Unsaved changes' for c in app.caption)
    with count_calls(TARGETS) as settled:
        app.run()
    assert settled['transactions'] == 0 and toasts == ['Generator design saved']
    close_window(app)
    open_window(app, GENERATOR)
    nav(app, 'Generator design')
    for label, value in (('Public description', 'Latest public identity'),
                         ('Role', 'Coordinate visible incident reports.'),
                         ('When to send', 'Act when authored thresholds are met.'),
                         ('Message requirements', 'Include evidence and intended action.'),
                         ('Trend tracking directive', 'Track trend evidence.'),
                         ('Snapshot tracking directive', 'Track snapshot evidence.')):
        assert text_area(app, label).value == value
    assert next(w for w in app.selectbox if w.label == 'Recipient policy').value == cbh.GENERATOR_BROADCAST_NEVER


@pytest.mark.parametrize('channel', ['trend', 'snapshot'])
def test_generator_invalid_tracking_retains_both_drafts_then_recovers(generator_toasts, channel):
    from simulation_engine.interface_designs import contract_builder_helpers as cbh
    toasts = generator_toasts
    app = workspace()
    p_generator_design(app)
    a_generator_design_save(app)
    toasts.clear()
    saved = deepcopy(app.session_state['generator_descriptors'][GENERATOR])
    saved_form = deepcopy(generator_saved_form(app))
    text_area(app, 'Public description').set_value('Pending identity')
    text_area(app, 'Role').set_value('Pending role')
    text_area(app, f'{channel.title()} tracking directive').set_value('')
    with count_calls(TARGETS) as counts:
        a_generator_design_save(app)
    assert not app.exception and counts['transactions'] == 0 and not toasts
    assert len(app.error) == 1 and f'{channel.title()} tracking directive' in app.error[0].value
    assert app.session_state['generator_descriptors'][GENERATOR] == saved
    assert generator_saved_form(app) == saved_form
    nav(app, 'Generator runtime')
    nav(app, 'Generator design')
    assert text_area(app, 'Public description').value == 'Pending identity'
    assert text_area(app, 'Role').value == 'Pending role'
    assert text_area(app, f'{channel.title()} tracking directive').value == ''
    assert any(c.value == 'Unsaved changes' for c in app.caption)
    text_area(app, f'{channel.title()} tracking directive').set_value('Corrected directive')
    with count_calls(TARGETS) as recovered:
        a_generator_design_save(app)
    assert recovered['transactions'] == 1 and not app.error and not app.exception
    assert toasts == ['Generator design saved']
    descriptor = app.session_state['generator_descriptors'][GENERATOR]
    assert descriptor['narrative'] == 'Pending identity'
    assert descriptor[cbh.BUILDER_STATE_KEY]['tracking'][channel]['directive'] == 'Corrected directive'


def test_generator_write_failure_preserves_saved_values_and_pending_edits(monkeypatch):
    import streamlit as st
    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
    toasts = []
    app = workspace()
    p_generator_design(app)
    a_generator_design_save(app)
    saved = deepcopy(app.session_state['generator_descriptors'][GENERATOR])
    saved_form = deepcopy(generator_saved_form(app))
    text_area(app, 'Public description').set_value('Retry identity')
    text_area(app, 'Role').set_value('Retry role')
    def fail_write(candidate):
        raise OSError('Injected transaction failure')
    with monkeypatch.context() as patch:
        patch.setattr(st, 'toast', lambda message, **kw: toasts.append(str(message)))
        patch.setattr(pte, 'touch_topology', fail_write)
        a_generator_design_save(app)
    assert not app.exception and not toasts
    assert any('could not be saved' in error.value for error in app.error)
    assert app.session_state['generator_descriptors'][GENERATOR] == saved
    assert generator_saved_form(app) == saved_form
    nav(app, 'Generator runtime')
    nav(app, 'Generator design')
    assert text_area(app, 'Public description').value == 'Retry identity'
    assert text_area(app, 'Role').value == 'Retry role'
    with count_calls(TARGETS) as counts:
        a_generator_design_save(app)
    assert counts['transactions'] == 1 and not app.error and not app.exception
    assert app.session_state['generator_descriptors'][GENERATOR]['narrative'] == 'Retry identity'


def test_stale_target_and_workspace_replacement_clear_intents():
    from simulation_engine.interface_designs import design_window_routing as routing
    app = workspace()
    open_window(app, AGENT)
    app.session_state[routing.ACTION_KEY] = ('agent_save_contract', AGENT, ('old-project', None))
    with count_calls(TARGETS) as counts:
        app.run()
    assert routing.ACTION_KEY not in app.session_state and counts['transactions'] == 0
    app.session_state[routing.ACTION_KEY] = ('runtime_save', AGENT, (
        app.session_state['active_simulation_project_id'], app.session_state['active_run_id']))
    app.session_state['active_run_id'] = 'replacement-run'
    app.run()
    assert not app.exception and routing.ACTION_KEY not in app.session_state


def test_popup_handoff_keeps_one_dialog_and_retains_window_drafts():
    app = workspace()
    open_window(app, AGENT)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(3333).run()
    button(app, 'Project & artefacts').click().run()
    assert not pew.window_requested(app.session_state) and not app.exception
    assert not any(b.key == 'preview_element_window_close' for b in app.button)
    assert pew.load_runtime_draft(app.session_state, AGENT) == {'memory_token_limit': 3333}


def test_window_reruns_in_changed_paths_are_classified():
    """Every full-app rerun on the window paths names a registered reason."""
    from simulation_engine.interface_designs import design_window_routing as routing
    tree = ast.parse(Path(INTERFACE).read_text(encoding='utf-8'))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    window_paths = ('_on_preview_element_window_close', '_render_preview_element_window',
                    '_render_preview_element_window_content', '_save_preview_element_runtime_settings',
                    '_finish_element_editor_commit', '_on_preview_element_row_select',
                    '_render_element_window_runtime_field_inputs')
    for name in window_paths:
        for call in ast.walk(functions[name]):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == 'st.rerun' and (
                    not call.args and not call.keywords or ast.unparse(call).endswith("'app')")):
                raise AssertionError(f'{name}: unclassified st.rerun(); use routing.refresh_app(reason)')
            if isinstance(call, ast.Call) and ast.unparse(call.func).endswith('refresh_app'):
                assert ast.literal_eval(call.args[0]) in routing.APP_REFRESH_REASONS, name
    module_source = Path(pew.__file__).read_text(encoding='utf-8')
    assert 'st.rerun()' not in module_source


if __name__ == '__main__':
    report = {}
    for name in SCENARIOS:
        with environment():
            try:
                _, counts, before, after = run_scenario(name)
                counts['workspace_state_changed'] = before != after
                report[name] = counts
            except Exception as exc:  # Report, never hide, a scenario failure.
                report[name] = {'error': f'{type(exc).__name__}: {exc}'[:300]}
        print(name, file=sys.stderr, flush=True)
    print(json.dumps(report, indent=1))
