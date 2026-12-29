"""Artifact loading from the project popup under the shared loader.

The popup shows the existing loader over its content before the artifact is
read and validated, then the bootstrap bridge and the workspace cover carry
it through restoration. Failures release every cover and keep the existing
error, rollback and selection behaviour. Runs offline against temporary
storage with blocked dispatch (the popup ownership fixtures).
"""
from __future__ import annotations

import json

import pytest
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

from simulation_artifacts.repository import ArtifactRepository
from simulation_engine.interface_designs import dashboard_transition_view as transition
from simulation_engine.interface_designs import project_popup as popup
from tests.test_dashboard_project_integration import count_calls
from tests.test_project_popup_rerun_ownership import (
    PAGE, TARGETS, _artifact, _open, button, dialog_ids, environment, initialized, layers_snapshot,
)

COUNTS = {**TARGETS, (PAGE, '_apply_simulation_design_artifact'): 'artifact_restores',
          ('repository.py', 'load'): 'repository_loads',
          ('repository.py', '_read_payload'): 'payload_reads',
          ('validation.py', 'validate_artifact_payload'): 'validations',
          ('validation.py', 'payload_checksum'): 'checksums'}


@pytest.fixture(autouse=True)
def isolated():
    with environment() as root:
        yield root


@pytest.fixture
def events(monkeypatch):
    """Ordered loader signals and repository reads."""
    log = []
    signal, load = transition.signal_replacement, ArtifactRepository.load

    def recorded_signal(slot, **kwargs):
        log.append(('signal', kwargs.get('popup', False)))
        signal(slot, **kwargs)

    def recorded_load(self, artifact_id, *args, **kwargs):
        log.append(('load',))
        fail = log_failures.pop(0) if log_failures else None
        if fail is not None:
            raise fail
        return load(self, artifact_id, *args, **kwargs)

    log_failures = []
    monkeypatch.setattr(transition, 'signal_replacement', recorded_signal)
    monkeypatch.setattr(ArtifactRepository, 'load', recorded_load)
    return log, log_failures


def _selected_popup(app):
    _open(app)
    record = _artifact(app)
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    return record


def _html(app):
    return [str(item.proto.body) for item in app.get('html')]


def _assert_no_cover(app):
    for key in (transition.STATE_KEY, transition.REPLACEMENT_KEY, transition.FAILURE_KEY,
                'pending_simulation_artifact_load'):
        assert key not in app.session_state
    assert not [body for body in _html(app) if transition.LOADING_TEXT in body
                or transition.REPLACING_CLASS in body]


def _load(app):
    with count_calls(COUNTS) as counts:
        app.button(key='load_saved_artifact_btn').click().run()
    assert not app.exception, app.exception
    return counts


def test_popup_loader_precedes_validation_and_bridges_to_the_workspace(events):
    log, _ = events
    app = initialized()
    record = _selected_popup(app)
    log.clear()
    counts = _load(app)
    assert log == [('signal', True), ('signal', False), ('load',)]
    assert counts['artifact_restores'] == 1 and counts['full_app_runs'] == 1, counts
    assert counts['repository_loads'] == counts['payload_reads'] == 1
    assert counts['validations'] == counts['checksums'] == 1
    assert counts['repository_writes'] == 0
    assert app.session_state['last_loaded_artifact_id'] == record.artifact_id
    assert not app.session_state.filtered_state.get(popup.OPEN_KEY) and dialog_ids(app) == []
    _assert_no_cover(app)
    with count_calls(COUNTS) as settled:
        app.run()
    assert settled['artifact_restores'] == settled['repository_loads'] == 0


def test_validation_failure_releases_the_popup_and_keeps_the_workspace(events):
    log, failures = events
    app = initialized()
    record = _selected_popup(app)
    layers = layers_snapshot(app)
    failures.append(ValueError('fixture invalid artifact'))
    log.clear()
    counts = _load(app)
    assert log == [('signal', True), ('signal', False), ('load',)]
    assert counts['full_app_runs'] == 1 and counts['artifact_restores'] == 0, counts
    assert 'Artifact could not be loaded' in ' '.join(str(item.value) for item in app.error)
    # The popup stays open with its selection; no cover or pending load.
    assert app.session_state[popup.OPEN_KEY]
    assert app.selectbox(key='artifact_catalog_selector').value == record.artifact_id
    assert layers_snapshot(app) == layers
    _assert_no_cover(app)


def test_restoration_failure_releases_the_cover_without_retrying(events, monkeypatch):
    from simulation_engine.interface_designs import exposure_ui
    log, _ = events
    app = initialized()
    button(app, 'Add Layer').click().run()
    _selected_popup(app)
    layers = layers_snapshot(app)
    run_id = app.session_state['active_run_id']
    def fail_after_session_replacement(_prepared):
        raise ValueError('fixture restore failure')
    monkeypatch.setattr(exposure_ui, 'apply_prepared_exposure_design', fail_after_session_replacement)
    log.clear()
    counts = _load(app)
    assert log == [('signal', True), ('signal', False), ('load',)]
    assert counts['artifact_restores'] == counts['full_app_runs'] == 1, counts
    assert 'Artifact could not be restored' in ' '.join(str(item.value) for item in app.error)
    assert layers_snapshot(app) == layers and app.session_state['active_run_id'] == run_id
    _assert_no_cover(app)
    with count_calls(COUNTS) as settled:
        app.run()
    assert settled['repository_loads'] == settled['artifact_restores'] == 0


def test_interrupted_validation_leaves_no_cover_on_the_next_run(events):
    log, failures = events
    app = initialized()
    record = _selected_popup(app)
    layers = layers_snapshot(app)
    failures.append(StopException())
    log.clear()
    app.button(key='load_saved_artifact_btn').click().run()
    assert log == [('signal', True), ('signal', False), ('load',)]
    assert 'pending_simulation_artifact_load' not in app.session_state
    # The browser's idle safety net releases the stopped run's cover; the
    # next popup run re-sends the empty slot.
    app.run()
    assert not app.exception
    assert app.session_state[popup.OPEN_KEY]
    assert app.selectbox(key='artifact_catalog_selector').value == record.artifact_id
    assert layers_snapshot(app) == layers
    _assert_no_cover(app)


@pytest.mark.parametrize('problem', ['corrupt', 'checksum', 'credential', 'deleted', 'other_project'])
def test_deferred_load_checks_current_file_and_project(problem):
    from simulation_artifacts.validation import payload_checksum
    from tests.test_project_popup_rerun_ownership import repository
    app = initialized()
    record = _artifact(app)
    repo = repository()
    artifact_id = record.artifact_id
    if problem == 'corrupt':
        record.path.write_text('{')
    elif problem in ('checksum', 'credential'):
        payload = json.loads(record.path.read_bytes())
        if problem == 'credential':
            payload['topology']['layers'][0]['layer_meta']['api_key'] = 'fixture'
            payload['meta']['checksum'] = payload_checksum(payload)
        else:
            payload['meta']['checksum'] = '0' * 64
        record.path.write_text(json.dumps(payload))
    elif problem == 'deleted':
        repo.delete_artifact(artifact_id)
    else:
        other = repo.create_project('Other project')
        artifact_id = repo.save(repo.load(artifact_id).snapshot, project_id=other.project_id,
                                name='Other design').artifact_id

    before = layers_snapshot(app)
    run_id = app.session_state['active_run_id']
    app.session_state['pending_simulation_artifact_load'] = {
        'project_id': record.project_id, 'artifact_id': artifact_id,
    }
    with count_calls(COUNTS) as counts:
        app.run()
    assert not app.exception and counts['artifact_restores'] == 0
    assert 'Artifact could not be loaded' in ' '.join(item.value for item in app.error)
    assert layers_snapshot(app) == before and app.session_state['active_run_id'] == run_id
    _assert_no_cover(app)


def test_ordinary_popup_use_never_acquires_the_loader(events):
    log, _ = events
    from tests.test_project_popup_rerun_ownership import dismiss
    app = initialized()
    log.clear()
    _selected_popup(app)
    app.button(key='rename_saved_artifact_btn').click().run()
    dismiss(app)
    _open(app)
    assert log == []
    _assert_no_cover(app)
