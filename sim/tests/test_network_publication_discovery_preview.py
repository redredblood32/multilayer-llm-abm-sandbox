"""Preview published-network discovery reuse, with temporary stores and no dispatch."""
import json
from copy import deepcopy
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from simulation_engine.interface_designs import project_workspace_view as pwv
from simulation_engine.shared import pre_simulation_project_reader as reader
from tests.fragment_app_test import FragmentAppTest
from tests.test_dashboard_topology_integration import INTERFACE, preview, button  # noqa: F401
from tests.test_dashboard_project_integration import (  # noqa: F401
    count_calls, toggle_project_panel, layers_snapshot, page_namespace, run_view,
    EXPENSIVE_PATHS, PANEL_PATHS,
)
from tests.test_pre_simulation_project_reader import _make_project, _republish

TARGETS = {**EXPENSIVE_PATHS, **PANEL_PATHS,
    ('pre_simulation_project_reader.py', 'discover_network_publications'): 'strict_discoveries',
    ('pre_simulation_project_reader.py', 'list_network_publication_metadata'): 'cached_discoveries',
    ('pre_simulation_project_reader.py', 'load_network_publication'): 'strict_loads',
}
EDITS = ('Add Layer', 'Add Agent Node', 'Add Generator Node')
AGENT = {'element_id': 'agent-1', 'element_type': 'agent', 'agent_type': 'resident',
         'label': 'Resident 1', 'profile': {'age': 31}, 'pathways': [], 'x': 100, 'y': 200}


@pytest.fixture(autouse=True)
def no_dispatch(monkeypatch):
    monkeypatch.setattr('simulation_engine.headless.start_simulation_run',
                        lambda *a, **k: pytest.fail('No simulation may start'))


@pytest.fixture
def reads(monkeypatch):
    """Publication payload reads, checksums and JSON copies inside the reader."""
    counts = {'payload_reads': 0, 'file_hashes': 0, 'fingerprints': 0, 'json_copies': 0}
    for name, counter in (('load_json', 'payload_reads'), ('_sha256_path', 'file_hashes'),
                          ('_fingerprint', 'fingerprints'), ('_json_copy', 'json_copies')):
        original = getattr(reader, name)

        def counted(*args, _original=original, _counter=counter, **kwargs):
            counts[_counter] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(reader, name, counted)

    def take():
        snapshot = dict(counts)
        counts.update(dict.fromkeys(counts, 0))
        return snapshot
    return take


def root() -> Path:
    return Path(os.environ['PRE_SIMULATION_PROJECT_ROOT'])


def published(app, *project_ids):
    for project_id in project_ids:
        _make_project(root(), project_id, standalone_nodes=[dict(AGENT, element_id=f'agent-{project_id}')])
    toggle_project_panel(app, True)
    assert app.selectbox(key='project_network_selector').options


def unified_path(project_id) -> Path:
    return root() / f'project_{project_id}' / f'network_builder_{project_id}' / 'output' / 'unified_network.json'


@pytest.mark.parametrize('static_chart', [False, True], ids=['interactive', 'static'])
def test_editing_journey_reuses_publication_summaries(preview, reads, static_chart):
    app, _ = preview
    app.session_state['simulation_preview_static_chart'] = static_chart
    app.run()
    published(app, 1, 2)
    first = reads()
    assert first['payload_reads'] == 4  # two projects: record and manifest only
    app.selectbox(key='project_network_selector').set_value('1').run()
    agent_id = next(str(node.id) for layer in app.session_state['layer_'] for node in layer.nodes)
    drafts = {agent_id: {'label': 'Unsaved identity'}}
    app.session_state['element_identity_drafts'] = deepcopy(drafts)
    app.session_state['preview_draft_sentinel'] = {'design': 'not applied'}
    journey = []

    def edit(stage):
        for label in EDITS:
            with count_calls(TARGETS) as counts:
                button(app, label).click().run()
            assert not app.exception
            journey.append((stage, label, counts))

    edit('open')
    assert app.session_state['project_network_selector'] == '1'
    toggle_project_panel(app, False)
    edit('closed')
    toggle_project_panel(app, True)
    with count_calls(TARGETS) as reopen:
        toggle_project_panel(app, False)
        toggle_project_panel(app, True)
    edit('reopened')

    assert reads() == dict.fromkeys(first, 0)
    assert reopen['strict_discoveries'] == 0 and reopen['full_app_runs'] == 0
    for stage, label, counts in journey:
        # Each edit triggers one structural commit, one chart build and one full-app run.
        assert (counts['full_app_runs'], counts['structural_commits'], counts['chart_builds']) == (1, 1, 1), (stage, label)
        assert counts['strict_discoveries'] == 0
        assert counts['cached_discoveries'] == (0 if stage == 'closed' else 1)
    assert app.session_state['element_identity_drafts'] == drafts
    assert app.session_state['preview_draft_sentinel'] == {'design': 'not applied'}
    assert not app.session_state['is_network_locked']
    assert not app.selectbox(key='project_network_selector').disabled


def test_refresh_networks_revalidates_once_without_a_full_app_rerun(preview, reads):
    app, _ = preview
    published(app, 1, 2)
    reads()
    _make_project(root(), 3)
    with count_calls(TARGETS) as counts:
        button(app, 'Refresh Networks').click().run()
    assert not app.exception
    assert reads()['payload_reads'] == 6  # metadata for every candidate, including the new one
    assert counts['full_app_runs'] == counts['chart_builds'] == 0
    assert counts['cached_discoveries'] == 1 and counts['strict_discoveries'] == 0
    assert pwv.PUBLICATION_REFRESH_REQUEST_KEY not in app.session_state.filtered_state
    options = app.selectbox(key='project_network_selector').options
    assert len(options) == 3 and options[2].startswith('Project 3')
    button(app, 'Add Layer').click().run()
    assert reads()['payload_reads'] == 0


def test_publication_changes_surface_on_the_next_edit(preview, reads):
    app, _ = preview
    published(app, 1, 2)
    reads()
    _make_project(root(), 3)
    unified_path(2).write_bytes(unified_path(2).read_bytes() + b' ')
    button(app, 'Add Layer').click().run()
    assert not app.exception
    assert reads()['payload_reads'] == 2  # only the new project's metadata; payload changes do not affect listing
    options = app.selectbox(key='project_network_selector').options
    assert [option.split(' ')[1] for option in options] == ['1', '2', '3']
    assert not any('unavailable' in caption.value for caption in app.caption)


def import_selected(app, project_id='1'):
    app.selectbox(key='project_network_selector').set_value(project_id).run()
    with count_calls(TARGETS) as counts:
        app.button(key='load_project_network_btn').click().run()
    assert not app.exception
    return counts


def test_import_after_a_cache_hit_rereads_and_matches_the_strict_path(preview, reads):
    app, _ = preview
    published(app, 1, 2)
    button(app, 'Add Layer').click().run()
    assert reads()['payload_reads'] == 4
    counts = import_selected(app)
    assert counts['strict_loads'] == 1
    assert reads()['payload_reads'] >= 4  # the strict loader re-read the selected publication
    imported = layers_snapshot(app)
    source = app.session_state['loaded_project_network_source']
    assert source['project_id'] == '1'

    original = FragmentAppTest.from_file(INTERFACE, default_timeout=30)
    original.session_state["_simulation_dashboard_layout_override"] = "Original"
    original.run()
    original.selectbox(key='project_network_selector').set_value('1').run()
    original.button(key='load_project_network_btn').click().run()
    assert not original.exception
    assert layers_snapshot(original) == imported
    assert original.session_state['loaded_project_network_source'] == source


@pytest.mark.parametrize('change', ['corrupted', 'deleted', 'revised'])
def test_stale_listing_cannot_bypass_strict_import(preview, reads, monkeypatch, change):
    app, _ = preview
    published(app, 1, 2)
    app.selectbox(key='project_network_selector').set_value('1').run()
    before = deepcopy(layers_snapshot(app))
    # Simulate a signature collision: the listing keeps the stale summary.
    monkeypatch.setattr(reader, '_dependencies_unchanged', lambda signatures: True)
    project_dir = root() / 'project_1'
    if change == 'corrupted':
        unified_path(1).write_bytes(unified_path(1).read_bytes() + b' ')
    elif change == 'deleted':
        for path in sorted(project_dir.rglob('*'), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
    else:
        publication_path = project_dir / 'network_builder_1' / 'publication.json'
        publication = json.loads(publication_path.read_text())
        publication['revision'] = 9
        _republish(project_dir, publication)
    reads()
    with count_calls(TARGETS) as counts:
        app.button(key='load_project_network_btn').click().run()
    assert counts['strict_loads'] == 1 and reads()['payload_reads'] >= 1
    assert any('could not be loaded' in error.value for error in app.error)
    assert layers_snapshot(app) == before
    assert 'loaded_project_network_source' not in app.session_state.filtered_state
    if change == 'revised':
        app.button(key='load_project_network_btn').click().run()
        assert not app.exception
        assert app.session_state['loaded_project_network_source']['revision'] == 9


def test_import_rechecks_run_state_at_action_time(page_namespace, preview):
    app, _ = preview
    published(app, 1)
    app.selectbox(key='project_network_selector').set_value('1').run()
    before = deepcopy(layers_snapshot(app))
    project = app.session_state[pwv.ACTIVE_PROJECT_KEY]
    reads_of_status = []

    def run_starts_after_render(project_id, **kwargs):
        # Idle while the panel renders, running by the time Import is handled.
        reads_of_status.append(project_id)
        return None if len(reads_of_status) == 1 else run_view(project, 'running')

    namespace = page_namespace['globals']
    with patch.dict(namespace, {'_read_project_simulation_view': run_starts_after_render}):
        with count_calls(TARGETS) as counts:
            app.button(key='load_project_network_btn').click().run()
    assert not app.exception
    assert len(reads_of_status) == 2 and counts['strict_loads'] == 0
    assert any('import is unavailable' in warning.value for warning in app.warning)
    assert layers_snapshot(app) == before
    assert 'loaded_project_network_source' not in app.session_state.filtered_state


def test_locked_network_disables_import_and_keeps_listing(preview, reads):
    app, _ = preview
    published(app, 1)
    reads()
    app.session_state['is_network_locked'] = True
    app.run()
    assert app.button(key='load_project_network_btn').disabled
    assert app.selectbox(key='project_network_selector').disabled
    assert reads()['payload_reads'] == 0


def test_project_switch_replaces_the_publication_context(preview):
    app, _ = preview
    published(app, 1)
    holder = app.session_state[pwv.PUBLICATION_CACHE_KEY]
    assert holder['project_id'] == app.session_state[pwv.ACTIVE_PROJECT_KEY]
    assert set(holder['reader']['entries']) == {'project_1'}
    from tests.test_dashboard_project_integration import repository
    created = repository().create_project('Second project')
    app.run()
    app.selectbox(key='simulation_project_selector').set_value(created.project_id).run()
    assert not app.exception
    assert app.session_state[pwv.ACTIVE_PROJECT_KEY] == created.project_id
    # Switching closes the popup. Its per-project cache is rebuilt on open.
    toggle_project_panel(app, True)
    holder = app.session_state[pwv.PUBLICATION_CACHE_KEY]
    assert holder['project_id'] == created.project_id


def test_original_layout_uses_metadata_discovery(tmp_path, monkeypatch, reads):
    import streamlit
    reruns = []
    original_rerun = streamlit.rerun

    def recorded_rerun(*args, **kwargs):
        reruns.append(kwargs.get('scope', args[0] if args else 'app'))
        return original_rerun(*args, **kwargs)
    monkeypatch.setattr(streamlit, 'rerun', recorded_rerun)
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))
    _make_project(tmp_path / 'projects', 1)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30)
    app.session_state["_simulation_dashboard_layout_override"] = "Original"
    app.run()
    assert not app.exception
    reads()
    with count_calls(TARGETS) as counts:
        button(app, 'Add Layer').click().run()
    assert counts['strict_discoveries'] == 0 and counts['cached_discoveries'] >= 1
    assert reads()['payload_reads'] == 2
    reruns.clear()
    button(app, 'Refresh Networks').click().run()
    assert not app.exception
    assert reruns == []  # the widget's natural app rerun already refreshes metadata
    assert pwv.PUBLICATION_CACHE_KEY not in app.session_state.filtered_state


def test_reader_without_metadata_api_requires_restart(preview, monkeypatch):
    app, _ = preview
    # A running app may still hold the older reader module after a hot reload.
    monkeypatch.delattr(reader, 'list_network_publication_metadata')
    _make_project(root(), 1)
    with count_calls(TARGETS) as counts:
        toggle_project_panel(app, True)
    assert not app.exception
    assert counts['strict_discoveries'] == 0
    assert any('Restart' in item.value for item in app.warning)
