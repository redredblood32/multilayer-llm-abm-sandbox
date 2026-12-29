"""Project & artefacts popup rerun ownership, measured with call counters.

Each popup interaction runs against an initialized, idle Preview workspace
with temporary storage, a published project network and blocked dispatch.
Counters cover full-app execution, workspace rendering, topology
synchronization/commits, chart figure/HTML/static builds, catalog discovery,
checkpoint capture and repository writes.

``python -m tests.test_project_popup_rerun_ownership`` prints the same
scenarios as JSON; the before/after report runs it against both trees.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import pytest
import streamlit as st

from simulation_engine.interface_designs import dashboard_transition_view as transition
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import project_popup as popup
from tests.fragment_app_test import FragmentAppTest
from tests.test_dashboard_project_integration import count_calls, layers_snapshot, repository
from tests.test_pre_simulation_project_reader import _make_project

INTERFACE = Path(__file__).resolve().parents[1] / 'simulation_engine/interface_designs/interface_v0.0004_1.py'
ENTRY = INTERFACE.parents[2] / 'sim_entry.py'
PAGE = INTERFACE.name
TARGETS = {
    (PAGE, '<module>'): 'full_app_runs',
    ('dashboard_preview.py', 'render_preview'): 'workspace_renders',
    (PAGE, '_synchronize_configuration_upstream_controls'): 'topology_syncs',
    (PAGE, '_commit_plotly_topology_to_interface_state'): 'topology_commits',
    ('cross_layer_plotly_editor.py', 'normalize_topology_editor_state'): 'topology_normalizations',
    ('cross_layer_plotly_editor.py', 'build_topology_figure'): 'chart_builds',
    ('cross_layer_plotly_editor.py', 'build_camera_persistent_plotly_html'): 'chart_html_builds',
    ('preview_static_chart.py', 'export_png'): 'static_exports',
    ('project_popup.py', 'render_host'): 'host_runs',
    ('project_popup.py', '_render_content'): 'content_runs',
    (PAGE, '_render_simulation_project_manager'): 'manager_renders',
    ('repository.py', 'list_metadata'): 'artifact_listings',
    ('repository.py', '_metadata_record'): 'artifact_record_reads',
    ('pre_simulation_project_reader.py', 'list_network_publication_metadata'): 'network_listings',
    ('pre_simulation_project_reader.py', '_inspect_publication_metadata_candidate'): 'network_inspections',
    ('authoring_checkpoint_service.py', 'capture_checkpoint'): 'checkpoint_captures',
    (PAGE, '_save_current_simulation_design_artifact'): 'design_captures',
    ('artifact_adapter.py', 'clear_project_workspace'): 'project_replacements',
    **{('repository.py', name): 'repository_writes' for name in (
        'save', 'save_checkpoint', 'create_project', 'rename_project', 'delete_project',
        'rename_artifact_metadata', 'delete_artifact', 'repair_metadata')},
}
# Work an ordinary local popup interaction must never do.
WORKSPACE_WORK = ('full_app_runs', 'workspace_renders', 'topology_syncs', 'topology_commits',
                  'topology_normalizations', 'chart_builds', 'chart_html_builds', 'static_exports',
                  'project_replacements', 'checkpoint_captures')
# Popup-owned or popup-displayed keys a popup interaction may legitimately change.
POPUP_OWNED = re.compile(
    r'^(_simulation_project_popup_|simulation_artifact_name_|rename_simulation_project_name_|'
    r'rename_artifact_name_|delete_simulation_project_confirmation_|project_popup_new_name$|'
    r'artifact_catalog_selector$|project_network_selector$|simulation_project_selector$|'
    r'_simulation_artifact_summary_cache$|_simulation_network_publication_|'
    r'_simulation_project_panel_refresh_requested$|_simulation_project_notice$|'
    r'_simulation_project_dialog_error$|open_simulation_project_popup$|last_saved_artifact_path$|'
    r'_dashboard_retained_widget_keys$|_simulation_artifact_name_reset$)')


def button(app, label):
    return next(item for item in app.button if item.label == label)


def workspace_state(app):
    """Topology, ABM, execution, LLM drafts, locks, selection and route."""
    snapshot = {}
    for key, value in app.session_state.filtered_state.items():
        if POPUP_OWNED.match(str(key)):
            continue
        try:
            copied = deepcopy(value)
            comparable = copied == value
        except Exception:
            comparable = False
        snapshot[key] = copied if comparable else re.sub(r' at 0x[0-9a-f]+', '', repr(value))
    snapshot['layers'] = layers_snapshot(app)
    return snapshot


def dialog_ids(app):
    """Native dialog widget ids still mounted in the retained DOM deltas."""
    latest = {tuple(m.metadata.delta_path): m for m in app.fragment_runner.forward_msgs()
              if m.HasField('delta')}  # A later delta at the same path replaces it.
    return [m.delta.add_block.dialog.id for m in latest.values()
            if m.delta.HasField('add_block') and m.delta.add_block.HasField('dialog')
            and m.delta.add_block.dialog.id]


def dismiss(app):
    """Send the dialog's dismiss trigger exactly as ×/Escape/backdrop does."""
    ids = dialog_ids(app)
    assert len(ids) == 1, ids
    states = app._tree.get_widget_states()
    widget = states.widgets.add()
    widget.id = ids[0]
    widget.trigger_value = True
    app._run(states)
    return app


@contextmanager
def environment():
    root = Path(tempfile.mkdtemp(prefix='popup_ownership_'))
    saved = {key: os.environ.get(key) for key in ('PRE_SIMULATION_PROJECT_ROOT', 'SIMULATION_ARTIFACT_RUNTIME_ROOT')}
    os.environ['PRE_SIMULATION_PROJECT_ROOT'] = str(root / 'projects')
    os.environ['SIMULATION_ARTIFACT_RUNTIME_ROOT'] = str(root / 'artifacts')
    import simulation_engine.headless as headless
    patches = [(st, 'toast', lambda *a, **k: None),  # AppTest cannot merge toast/dialog deltas.
               (headless, 'start_simulation_run', lambda *a, **k: pytest.fail('No simulation may start'))]
    originals = [(owner, name, getattr(owner, name)) for owner, name, _ in patches]
    for owner, name, value in patches:
        setattr(owner, name, value)
    try:
        _make_project(root / 'projects', 1, standalone_nodes=[{
            'element_id': 'agent-1', 'element_type': 'agent', 'agent_type': 'resident',
            'label': 'Resident 1', 'profile': {'age': 31}, 'pathways': [], 'x': 100, 'y': 200}])
        yield root
    finally:
        for owner, name, value in originals:
            setattr(owner, name, value)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def initialized(script=INTERFACE):
    """Idle Preview workspace with one layer and one saved artifact, popup closed."""
    app = FragmentAppTest.from_file(script, default_timeout=60).run()
    button(app, 'Add Layer').click().run()
    button(app, 'Project & artefacts').click().run()
    button(app, 'Save').click().run()
    dismiss(app)
    assert not app.exception and not app.session_state.filtered_state.get(popup.OPEN_KEY)
    return app


def measure(app, action):
    before = workspace_state(app)
    with count_calls(TARGETS) as counts:
        action(app)
    assert not app.exception, app.exception
    return dict(counts), before, workspace_state(app)


def _open(app):
    button(app, 'Project & artefacts').click().run()


def _artifact(app):
    record = repository().discover(app.session_state['active_simulation_project_id']).records[0]
    return record


# Each scenario starts with the popup closed unless it says otherwise.
def s_open(app):
    _open(app)


def s_open_close(app):
    _open(app)
    dismiss(app)


def s_rapid_open_close(app):
    for _ in range(3):
        _open(app)
        dismiss(app)


def s_type_field(app):
    project = app.session_state['active_simulation_project_id']
    app.text_input(key=f'simulation_artifact_name_{project}').set_value('Unfinished name').run()


def s_select_artifact(app):
    app.selectbox(key='artifact_catalog_selector').set_value(_artifact(app).artifact_id).run()


def s_select_network(app):
    app.selectbox(key='project_network_selector').set_value('1').run()


def s_form_navigation(app):
    button(app, '+ New project').click().run()
    app.text_input(key='project_popup_new_name').set_value('Draft project').run()
    button(app, 'Back to project').click().run()
    button(app, 'Rename project').click().run()
    button(app, 'Back to project').click().run()
    button(app, 'Delete project').click().run()
    button(app, 'Cancel').click().run()


def s_rename_project(app):
    project = app.session_state['active_simulation_project_id']
    button(app, 'Rename project').click().run()
    app.text_input(key=f'rename_simulation_project_name_{project}').set_value('Renamed project')
    button(app, 'Save').click().run()


def s_rename_artifact(app):
    record = _artifact(app)
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    button(app, 'Rename').click().run()
    app.text_input(key=f'rename_artifact_name_{record.artifact_id}').set_value('Renamed artifact')
    button(app, 'Save').click().run()


def s_delete_artifact(app):
    app.selectbox(key='artifact_catalog_selector').set_value(_artifact(app).artifact_id).run()
    button(app, 'Delete').click().run()
    button(app, 'Delete').click().run()


def s_refresh_catalogs(app):
    button(app, 'Refresh checkpoints').click().run()
    button(app, 'Refresh Networks').click().run()


def s_save(app):
    # Default names have one-second resolution; the setup save may share it.
    project = app.session_state['active_simulation_project_id']
    app.text_input(key=f'simulation_artifact_name_{project}').set_value('Second checkpoint').run()
    button(app, 'Save').click().run()


def s_switch_project(app):
    other = next(p for p in repository().list_projects() if p.name == 'Second project')
    app.selectbox(key='simulation_project_selector').set_value(other.project_id).run()


def s_load_artifact(app):
    app.selectbox(key='artifact_catalog_selector').set_value(_artifact(app).artifact_id).run()
    button(app, 'Load artifact').click().run()


def s_import_network(app):
    app.selectbox(key='project_network_selector').set_value('1').run()
    button(app, 'Import Network').click().run()


def _bridge_markers(app):
    """Bridge markers still present in the retained DOM deltas."""
    return [item for item in app.get('html')
            if transition.REPLACING_CLASS in str(item.proto.body)]


@pytest.fixture
def cover_spy(monkeypatch):
    """Record every cover signal and workspace-replacement request."""
    calls = {'signals': [], 'replacements': 0}
    signal = transition.signal_replacement
    request_replacement = transition.request_replacement

    def recorded_signal(slot, **kwargs):
        calls['signals'].append(kwargs.get('popup', False))
        return signal(slot, **kwargs)

    def recorded_request(state):
        calls['replacements'] += 1
        return request_replacement(state)

    monkeypatch.setattr(transition, 'signal_replacement', recorded_signal)
    monkeypatch.setattr(transition, 'request_replacement', recorded_request)
    return calls


def test_import_network_click_covers_popup_and_replacement_rebuild(cover_spy):
    app = initialized()
    _open(app)
    app.selectbox(key='project_network_selector').set_value('1').run()
    # The setup itself (Add Layer on the empty workspace) uses the cover;
    # only the import click is measured from here.
    cover_spy['signals'].clear()
    cover_spy['replacements'] = 0
    with count_calls(TARGETS) as counts:
        button(app, 'Import Network').click().run()
    assert not app.exception
    # The popup cover paints in the click run, the existing bootstrap bridge
    # covers the deferred apply run, and the bootstrap bridges the covered
    # final rebuild once the committed replacement requests it.
    assert cover_spy['signals'] == [True, False, False]
    assert cover_spy['replacements'] == 1
    assert counts['network_imports'] == 1  # exactly once
    assert app.session_state['loaded_project_network_source']
    for key in (transition.REPLACEMENT_KEY, transition.STATE_KEY, popup.NETWORK_IMPORT_KEY):
        assert key not in app.session_state
    assert not _bridge_markers(app)


def test_import_network_validation_failure_never_queues_or_covers(cover_spy):
    from simulation_engine.interface_designs import project_workspace_view as pwv

    app = initialized()
    _open(app)
    app.selectbox(key='project_network_selector').set_value('1').run()
    # The click passes only with a fresh publication freshness token; a
    # stale one is refused inside the click run, before any queueing.
    token = app.session_state[pwv.PUBLICATION_SELECTION_TOKEN_KEY]
    token['fingerprint'] = 'stale'
    app.session_state[pwv.PUBLICATION_SELECTION_TOKEN_KEY] = token
    cover_spy['signals'].clear()
    cover_spy['replacements'] = 0
    button(app, 'Import Network').click().run()
    assert not app.exception
    # Refused before queueing: no import, no cover, the notice renders inline.
    assert popup.NETWORK_IMPORT_KEY not in app.session_state
    assert 'loaded_project_network_source' not in app.session_state
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert cover_spy == {'signals': [], 'replacements': 0}
    assert not _bridge_markers(app)
    texts = ' '.join(str(item.value) for item in app.warning)
    assert 'Review the publication selection' in texts


def test_import_network_read_failure_clears_the_cover_and_keeps_the_notice(monkeypatch, cover_spy):
    from simulation_engine.shared import pre_simulation_project_reader as reader

    def broken(*args, **kwargs):
        raise RuntimeError('injected publication read failure')

    monkeypatch.setattr(reader, 'load_network_publication', broken)
    app = initialized()
    _open(app)
    app.selectbox(key='project_network_selector').set_value('1').run()
    cover_spy['signals'].clear()
    cover_spy['replacements'] = 0
    with count_calls(TARGETS) as counts:
        button(app, 'Import Network').click().run()
    assert not app.exception
    # The deferred apply failed before the session was replaced: the popup
    # cover cleared with the reload, the durable notice shows, and Import
    # is never re-queued.
    assert counts['network_imports'] == 1
    assert popup.NETWORK_IMPORT_KEY not in app.session_state
    assert app.session_state[popup.OPEN_KEY]
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert cover_spy['replacements'] == 0
    assert not _bridge_markers(app)
    texts = ' '.join(str(item.value) for item in app.error)
    assert 'Project network could not be loaded' in texts
    assert 'workspace was left unchanged' in texts


def test_import_network_rollback_failure_remounts_once_uncovered(monkeypatch, cover_spy):
    from simulation_engine.interface_designs import project_network_loader as loader

    def broken(*args, **kwargs):
        raise RuntimeError('injected session replacement failure')

    monkeypatch.setattr(loader, 'replace_project_network_session', broken)
    app = initialized()
    _open(app)
    app.selectbox(key='project_network_selector').set_value('1').run()
    cover_spy['signals'].clear()
    cover_spy['replacements'] = 0
    with count_calls(TARGETS) as counts:
        button(app, 'Import Network').click().run()
    assert not app.exception
    # The rollback path keeps exactly-once import, its controlled rerun is
    # uncovered, and the durable notice survives it without any marker.
    assert counts['network_imports'] == 1
    assert cover_spy['signals'] == [True, False]
    assert cover_spy['replacements'] == 0
    assert transition.REPLACEMENT_KEY not in app.session_state
    assert popup.NETWORK_IMPORT_KEY not in app.session_state
    assert not _bridge_markers(app)
    texts = ' '.join(str(item.value) for item in app.error)
    assert 'click Import Network again' in texts
    with count_calls(TARGETS) as settled:
        app.run()
    assert settled['network_imports'] == 0 and not app.exception


LOCAL_OPEN = {  # name -> scenario, run with the popup already open
    'type_field': s_type_field, 'select_artifact': s_select_artifact,
    'select_network': s_select_network, 'form_navigation': s_form_navigation,
    'rename_project': s_rename_project, 'rename_artifact': s_rename_artifact,
    'delete_artifact': s_delete_artifact, 'refresh_catalogs': s_refresh_catalogs,
    'save_artifact': s_save,
}
CLOSED = {'open': s_open, 'open_close': s_open_close, 'rapid_open_close': s_rapid_open_close}
REPLACEMENTS = {'switch_project': s_switch_project, 'load_artifact': s_load_artifact,
                'import_network': s_import_network}


def run_scenario(name):
    app = initialized()
    scenario = CLOSED.get(name)
    if name == 'switch_project':
        repository().create_project('Second project')
    if scenario is None:
        _open(app)
        scenario = LOCAL_OPEN.get(name) or REPLACEMENTS[name]
    counts, before, after = measure(app, scenario)
    return app, counts, before, after


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolated():
    with environment() as root:
        yield root


@pytest.mark.parametrize('name', [*CLOSED, *[n for n in LOCAL_OPEN if n != 'save_artifact']])
def test_local_popup_interactions_leave_the_workspace_mounted(name):
    app, counts, before, after = run_scenario(name)
    assert {key: counts[key] for key in WORKSPACE_WORK} == dict.fromkeys(WORKSPACE_WORK, 0), counts
    assert counts['design_captures'] == 0
    assert after == before
    if name in CLOSED:
        # Opening reuses the metadata caches warmed when the popup last opened.
        assert counts['artifact_record_reads'] == counts['network_inspections'] == 0
    if name in ('type_field', 'select_artifact', 'select_network', 'form_navigation'):
        assert counts['artifact_record_reads'] == counts['network_inspections'] == 0
        assert counts['repository_writes'] == 0
    if name in ('rename_project', 'rename_artifact', 'delete_artifact'):
        assert counts['repository_writes'] == 1
        assert not app.session_state.filtered_state.get(popup.VIEW_KEY)
        assert app.session_state[popup.OPEN_KEY]


def test_save_captures_and_writes_once_then_refreshes_locally():
    app, counts, before, after = run_scenario('save_artifact')
    assert counts['design_captures'] == counts['repository_writes'] == 1
    assert {key: counts[key] for key in WORKSPACE_WORK} == dict.fromkeys(WORKSPACE_WORK, 0), counts
    project = app.session_state['active_simulation_project_id']
    assert len(repository().discover(project).records) == 2
    with count_calls(TARGETS) as again:
        app.run()
    assert again['design_captures'] == again['repository_writes'] == 0


def test_closed_popup_interactions_do_no_discovery():
    app = initialized()
    with count_calls(TARGETS) as counts:
        button(app, 'Add Layer').click().run()
        app.run()
    assert counts['host_runs'] == 2 and counts['content_runs'] == counts['manager_renders'] == 0
    assert counts['artifact_listings'] == counts['network_listings'] == 0
    assert counts['artifact_record_reads'] == counts['network_inspections'] == 0


APPLIED = {'switch_project': 'project_replacements', 'load_artifact': 'artifact_restores',
           'import_network': 'network_imports'}
TARGETS.update({(PAGE, '_apply_simulation_design_artifact'): 'artifact_restores',
                (PAGE, '_apply_project_network_import'): 'network_imports'})


@pytest.mark.parametrize('name', list(REPLACEMENTS))
def test_replacements_apply_exactly_once(name):
    app, counts, before, after = run_scenario(name)
    assert counts[APPLIED[name]] == 1, counts
    # The existing replacement flow: one app run applies it; switches and
    # imports add their existing completion/cover run.
    assert 1 <= counts['full_app_runs'] <= 2, counts
    assert not app.session_state.filtered_state.get(popup.OPEN_KEY) and dialog_ids(app) == []
    for key in ('pending_simulation_project_switch', 'pending_simulation_artifact_load',
                popup.NETWORK_IMPORT_KEY):
        assert key not in app.session_state
    with count_calls(TARGETS) as settled:
        app.run()
    assert settled['full_app_runs'] == 1 and settled[APPLIED[name]] == 0


def test_unfinished_form_and_selection_survive_close_and_reopen():
    app = initialized()
    _open(app)
    record = _artifact(app)
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    button(app, '+ New project').click().run()
    app.text_input(key='project_popup_new_name').set_value('Kept project').run()
    dismiss(app)
    assert dialog_ids(app) == []
    _open(app)
    assert app.selectbox(key='artifact_catalog_selector').value == record.artifact_id
    button(app, '+ New project').click().run()
    assert app.text_input(key='project_popup_new_name').value == 'Kept project'


def test_saved_name_reset_is_not_undone_by_retention():
    app = initialized()
    _open(app)
    field = f"simulation_artifact_name_{app.session_state['active_simulation_project_id']}"
    app.text_input(key=field).set_value('Typed checkpoint').run()
    button(app, 'Save').click().run()
    button(app, '+ New project').click().run()
    button(app, 'Back to project').click().run()
    dismiss(app)
    _open(app)
    assert not app.exception and app.text_input(key=field).value != 'Typed checkpoint'


def test_one_dialog_owner_and_popup_state_stays_out_of_checkpoints():
    from simulation_engine.interface_designs import authoring_checkpoint_service as service
    app = initialized()
    _open(app)
    button(app, '+ New project').click().run()
    assert len(dialog_ids(app)) == 1
    app.run()  # A full-app render while open keeps exactly one dialog.
    assert len(dialog_ids(app)) == 1 and not app.exception
    captured = json.dumps(service.capture_drafts(app.session_state.filtered_state), default=str)
    assert '_simulation_project_popup' not in captured and 'project_popup_new_name' not in captured


def test_failed_create_keeps_value_and_settles():
    from simulation_artifacts.repository import ArtifactRepository
    app = initialized()
    _open(app)
    button(app, '+ New project').click().run()
    app.text_input(key='project_popup_new_name').set_value('Will fail')
    original = ArtifactRepository.create_project
    ArtifactRepository.create_project = lambda *a, **k: (_ for _ in ()).throw(OSError('fixture failure'))
    try:
        with count_calls(TARGETS) as counts:
            button(app, 'Create project').click().run()
    finally:
        ArtifactRepository.create_project = original
    assert not app.exception and counts['full_app_runs'] == 0
    assert app.text_input(key='project_popup_new_name').value == 'Will fail'
    assert len(repository().list_projects()) == 1


def test_unavailable_run_status_gates_and_changed_restrictions_sync_once():
    app = initialized()
    project = app.session_state['active_simulation_project_id']
    pointer = (Path(os.environ['SIMULATION_ARTIFACT_RUNTIME_ROOT']) / 'simulation_headless'
               / project / 'runtime' / 'active_run.json')
    pointer.parent.mkdir(parents=True)
    pointer.write_text('invalid fixture pointer')
    with count_calls(TARGETS) as changed:
        _open(app)
    # The popup read changed restrictions: one synchronization of the app.
    assert changed['full_app_runs'] == 1 and not app.exception
    assert button(app, '+ New project').disabled and button(app, 'Rename project').disabled
    assert button(app, 'Add Layer').disabled
    with count_calls(TARGETS) as unchanged:
        button(app, 'Retry simulation status').click().run()
    assert unchanged['full_app_runs'] == 0 and button(app, '+ New project').disabled
    pointer.unlink()
    with count_calls(TARGETS) as released:
        button(app, 'Retry simulation status').click().run()
    assert released['full_app_runs'] == 1 and not button(app, '+ New project').disabled


def test_element_dialog_handoff_is_one_full_app_run():
    app = initialized()
    button(app, 'Add Agent Node').click().run()
    node = app.session_state['layer_'][0].nodes[0]
    app.session_state['element_settings_selected_layer_idx'] = 0
    app.session_state['element_settings_selected_element_id'] = str(node.id)
    pew.open_element_window(app.session_state)
    app.run()
    assert pew.window_requested(app.session_state) and not app.exception
    with count_calls(TARGETS) as counts:
        _open(app)
    assert counts['full_app_runs'] == 1 and not app.exception
    assert not pew.window_requested(app.session_state) and app.session_state[popup.OPEN_KEY]
    assert len(dialog_ids(app)) == 1 and button(app, '+ New project')


def test_original_override_keeps_legacy_panel_and_clears_intent():
    app = initialized()
    _open(app)
    app.session_state['_simulation_dashboard_layout_override'] = 'Original'
    app.run()
    assert not app.exception
    assert not app.session_state.filtered_state.get(popup.OPEN_KEY)
    assert any(e.label == 'Simulation Project' for e in app.expander)
    assert not any(b.label == 'Project & artefacts' for b in app.button)


def test_popup_omits_verify_repair_and_issue_summaries(isolated):
    app = initialized()
    project_dir, _ = _make_project(isolated / "projects", 2)
    (project_dir / 'network_builder_2' / 'publication.json').write_text('corrupt')
    _open(app)
    button(app, 'Refresh Networks').click().run()
    assert not app.exception
    from simulation_engine.shared import pre_simulation_project_reader as reader
    assert reader.list_network_publication_metadata(force_refresh=True).issues  # an unavailable project exists
    labels = {b.label for b in app.button}
    assert not labels & {'Verify artefacts', 'Repair checkpoint metadata'}
    assert not any('Review' in e.label for e in app.expander)
    assert not any('unavailable.' in c.value or 'metadata issues' in c.value for c in app.caption)


def test_simulation_entry_opens_and_dismisses_through_the_host():
    entry = FragmentAppTest.from_file(ENTRY, default_timeout=60).run()
    assert len([b for b in entry.button if b.label == 'Project & artefacts']) == 1
    button(entry, 'Add Layer').click().run()
    with count_calls(TARGETS) as counts:
        button(entry, 'Project & artefacts').click().run()
        dismiss(entry)
    assert not entry.exception and counts['full_app_runs'] == 0 and counts['host_runs'] == 2
    assert not entry.session_state.filtered_state.get(popup.OPEN_KEY)


if __name__ == '__main__':
    report = {}
    for name in [*CLOSED, *LOCAL_OPEN, *REPLACEMENTS]:
        with environment():
            try:
                _, counts, before, after = run_scenario(name)
                counts['workspace_state_changed'] = before != after
                report[name] = counts
            except Exception as exc:  # Report, never hide, a scenario failure.
                report[name] = {'error': f'{type(exc).__name__}: {exc}'[:300]}
        print(name, file=sys.stderr, flush=True)
    print(json.dumps(report, indent=1))
