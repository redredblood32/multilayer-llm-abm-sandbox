"""Production Preview interactions with isolated stores and no dispatch."""
from copy import deepcopy
from unittest.mock import patch

import pytest

from simulation_artifacts import ArtifactRepository
from simulation_engine.interface_designs import project_workspace_view as pwv, project_popup as popup
from tests.test_dashboard_topology_integration import preview, button
from tests.test_dashboard_project_integration import (
    count_calls, toggle_project_panel, repository, EXPENSIVE_PATHS, PANEL_PATHS,
    layers_snapshot, page_namespace, run_view,
)

TARGETS = {**EXPENSIVE_PATHS, **PANEL_PATHS,
    ('repository.py', '_read_payload'): 'payload_reads',
    ('validation.py', 'validate_artifact_payload'): 'validations',
    ('repository.py', 'save'): 'saves',
}


@pytest.fixture(autouse=True)
def no_dispatch(monkeypatch):
    monkeypatch.setattr('simulation_engine.headless.start_simulation_run',
                        lambda *a, **k: pytest.fail('No simulation may start'))


def saved_panel(app):
    toggle_project_panel(app, True)
    button(app, 'Save').click().run()
    assert not app.exception
    project = app.session_state[pwv.ACTIVE_PROJECT_KEY]
    record = repository().discover(project).records[0]
    return project, record


def test_warm_browsing_and_save_avoid_expensive_work_and_preserve_state(preview):
    app, _ = preview
    project, record = saved_panel(app)
    repo = repository()
    snapshot = repo.load(record.artifact_id).snapshot
    for name in ('Historical two', 'Historical three'):
        repo.save(snapshot, project_id=project, name=name)
    toggle_project_panel(app, False)
    toggle_project_panel(app, True)  # inspect only the newly created files
    app.session_state['element_identity_drafts'] = {'agent': {'label': 'Unsaved identity'}}
    app.session_state['preview_element_hierarchy_expanded'] = {'layer-id:2'}
    app.session_state['preview_draft_sentinel'] = {'design': 'not applied'}
    frozen = deepcopy(layers_snapshot(app))
    target = app.session_state['element_settings_selected_element_id']
    with count_calls(TARGETS) as counts:
        toggle_project_panel(app, False)
        toggle_project_panel(app, True)
        app.text_input(key=f'simulation_artifact_name_{project}').set_value('New checkpoint').run()
        app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    assert not app.exception
    assert counts['payload_reads'] == counts['validations'] == 0
    assert counts['full_app_runs'] == counts['chart_builds'] == 0
    with count_calls(TARGETS) as counts:
        button(app, 'Save').click().run()
    assert not app.exception
    assert counts['saves'] == 1
    assert counts['full_app_runs'] == counts['chart_builds'] == counts['chart_html_builds'] == 0
    assert counts['structural_commits'] == 0
    assert counts['payload_reads'] == 0  # Save publishes display notes without reopening snapshots
    assert app.session_state['artifact_catalog_selector'] == record.artifact_id
    assert app.session_state['element_settings_selected_element_id'] == target
    assert layers_snapshot(app) == frozen
    assert app.session_state['element_identity_drafts'] == {'agent': {'label': 'Unsaved identity'}}
    assert app.session_state['preview_draft_sentinel'] == {'design': 'not applied'}
    assert app.session_state['preview_element_hierarchy_expanded'] == {'layer-id:2'}
    assert app.session_state[popup.OPEN_KEY]
    assert pwv.PANEL_REFRESH_REQUEST_KEY not in app.session_state.filtered_state


def test_refresh_reads_metadata_without_chart_or_page_refresh(preview):
    app, _ = preview
    project, record = saved_panel(app)
    repo = repository()
    repo.save(repo.load(record.artifact_id).snapshot, project_id=project, name='Two')
    with count_calls(TARGETS) as counts:
        button(app, 'Refresh checkpoints').click().run()
    assert not app.exception
    assert counts['payload_reads'] == counts['validations'] == 0
    assert counts['full_app_runs'] == counts['chart_builds'] == 0
    with count_calls(TARGETS) as counts:
        app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    assert counts['payload_reads'] == counts['validations'] == 0


def test_failed_save_does_not_refresh_or_write(preview):
    app, _ = preview
    toggle_project_panel(app, True)
    project = app.session_state[pwv.ACTIVE_PROJECT_KEY]
    with patch.object(ArtifactRepository, 'save', side_effect=ValueError('private diagnostic')):
        with count_calls(TARGETS) as counts:
            button(app, 'Save').click().run()
    assert not app.exception and counts['full_app_runs'] == 0
    assert pwv.PANEL_REFRESH_REQUEST_KEY not in app.session_state.filtered_state
    assert not repository().discover(project).records
    assert any('could not be saved' in e.value.lower() for e in app.error)


def test_post_commit_bookkeeping_failure_does_not_repeat_save(page_namespace, preview):
    app, _ = preview
    toggle_project_panel(app, True)
    namespace = page_namespace['globals']
    with patch.dict(namespace, {'_set_simulation_project_notice': lambda *a, **k: (_ for _ in ()).throw(RuntimeError('bookkeeping'))}):
        with count_calls(TARGETS) as counts:
            button(app, 'Save').click().run()
    assert not app.exception and counts['saves'] == 1
    assert counts['full_app_runs'] == 0
    assert pwv.PANEL_REFRESH_REQUEST_KEY not in app.session_state.filtered_state
    assert any('refresh' in w.value.lower() for w in app.warning)
    project = app.session_state[pwv.ACTIVE_PROJECT_KEY]
    assert len(repository().discover(project).records) == 1
    app.run()
    assert len(repository().discover(project).records) == 1


def test_run_restriction_change_after_save_promotes_one_full_refresh(page_namespace, preview, monkeypatch):
    app, _ = preview
    toggle_project_panel(app, True)
    namespace = page_namespace['globals']
    original_save = namespace['_save_current_simulation_design_artifact']
    project = app.session_state[pwv.ACTIVE_PROJECT_KEY]
    def save_then_running(**kwargs):
        record = original_save(**kwargs)
        stubs = {'read_active_simulation_attempt_id': lambda *a, **k: 'test_attempt',
                 'read_simulation_run_view': lambda *a, **k: run_view(project, 'running')}
        for name, function in stubs.items():
            monkeypatch.setattr('simulation_engine.headless.' + name, function)
        namespace.update(stubs)
        pwv.st.session_state[pwv.WORKER_ACTIVE_KEY] = True
        return record
    with patch.dict(namespace, {'_save_current_simulation_design_artifact': save_then_running}):
        with count_calls(TARGETS) as counts:
            button(app, 'Save').click().run()
    assert not app.exception
    assert counts['saves'] == 1 and counts['full_app_runs'] == 1
    assert app.session_state[pwv.WORKER_ACTIVE_KEY]
    assert button(app, 'Save').disabled
    assert pwv.PANEL_REFRESH_REQUEST_KEY not in app.session_state.filtered_state


def test_missing_metadata_api_requires_restart_without_strict_fallback(preview, monkeypatch):
    app, _ = preview
    monkeypatch.setattr(ArtifactRepository, 'list_metadata', None)
    with patch.object(ArtifactRepository, 'discover', wraps=repository().discover) as strict:
        toggle_project_panel(app, True)
    assert not app.exception and strict.call_count == 0
    assert any('Restart' in item.value for item in app.warning)
