"""Unit coverage for the Preview Update checkpoint action (no real storage)."""
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest
from simulation_artifacts import ArtifactValidationError

from simulation_engine.interface_designs import checkpoint_action_view as cav
from simulation_engine.interface_designs import dashboard_preview
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from simulation_engine.interface_designs.authoring_checkpoint_contract import (
    CHECKPOINT_REQUEST_KEY,
    CHECKPOINT_TOOLTIP,
    CheckpointBindings,
    CheckpointBlockedError,
    CheckpointCommittedRefreshError,
    CheckpointReceipt,
    DraftSyncError,
)


class FakeService:
    """Stand-in for authoring_checkpoint_service with a fixed contract.

    Like the real service, capture runs the sync hooks and both capture and
    save perform the authoritative ownership check (``blocked``).
    """

    def __init__(self, blocked):
        self.captures = []
        self.saves = []
        self.fail_with = None
        self.sync_error = None
        self.next_sequence = 7
        self.blocked = blocked

    def _check(self):
        if self.blocked['reason']:
            raise CheckpointBlockedError(self.blocked['reason'])

    def capture_checkpoint(self, state, origin):
        self._check()
        if self.sync_error is not None:
            raise self.sync_error
        capture = SimpleNamespace(
            origin=origin, project_id=state.get('active_simulation_project_id'),
            drafts={'execution': {'rows': [1]}} if state.get('has_drafts') else {},
            includes_drafts=bool(state.get('has_drafts')),
            value=state.get('value'),
        )
        # Serializing may bind the session's first run id.
        state.setdefault('active_run_id', 'run-1')
        self.captures.append(capture)
        return capture

    def save_checkpoint(self, capture, *, project_id, request_id):
        self._check()
        self.saves.append((capture, project_id, request_id))
        if self.fail_with is not None:
            error, self.fail_with = self.fail_with, None
            raise error
        sequence = self.next_sequence
        self.next_sequence += 1
        return receipt(sequence, capture.origin.page, capture.includes_drafts, request_id)


def receipt(sequence, origin_page, includes_drafts, request_id='r'):
    return CheckpointReceipt(
        artifact_id='a', project_id='p', request_id=request_id, sequence=sequence,
        name=f'Checkpoint {sequence:03d} · {origin_page} · 28 Oct 2026, 15:10',
        origin_page=origin_page, created_at='2026-10-28T05:10:00Z',
        includes_drafts=includes_drafts,
    )


@pytest.fixture
def harness(monkeypatch):
    blocked = {'reason': None}
    service = FakeService(blocked)
    bindings = CheckpointBindings(
        repository=None, serialize_applied=lambda: None,
        blocked_reason=lambda project_id: blocked['reason'],
        generation=lambda state: (state.get('active_simulation_project_id'), state.get('active_run_id')),
    )
    toasts = []
    monkeypatch.setattr(cav, '_service', lambda: service)
    monkeypatch.setattr(cav, 'checkpoint_bindings', lambda: bindings)
    monkeypatch.setattr(cav, 'toast_success', toasts.append)
    state = {'active_simulation_project_id': 'p', 'layer_': [object()]}
    return SimpleNamespace(service=service, blocked=blocked, toasts=toasts, state=state)


def click(harness, origin='Execution', surface=cav.SURFACE_PAGE):
    return cav.request_checkpoint(harness.state, surface=surface, origin_page=origin)


def test_render_gate_keeps_incomplete_designs_enabled_but_needs_a_layer(harness):
    state = harness.state
    assert cav.render_blocked_reason(state) is None
    assert cav.render_blocked_reason({**state, 'layer_': []}) == cav.NO_LAYER_REASON
    assert cav.render_blocked_reason({**state, 'simulation_headless_project_active': True}) == cav.RUN_ACTIVE_REASON
    click(harness)
    assert cav.render_blocked_reason(state) == cav.SAVING_REASON


def test_one_click_is_one_request_one_capture_and_one_save(harness):
    request = click(harness)
    assert request['status'] == cav.STATUS_SAVING and len(harness.service.captures) == 1
    # Generation is recorded after capture bound the first run id.
    assert request['generation'] == ('p', 'run-1')
    assert click(harness) is None, 'duplicate event while saving is ignored'
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert len(harness.service.saves) == 1
    assert harness.service.saves[0][2] == request['request_id']
    assert cav.emit_success_once(request) and not cav.emit_success_once(request)
    assert harness.toasts == ['Checkpoint 007 saved · Execution']
    # A later deliberate click is a new request and a new checkpoint.
    second = click(harness)
    assert second['request_id'] != request['request_id']
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    cav.emit_success_once(second)
    assert harness.toasts[-1] == 'Checkpoint 008 saved · Execution'


def test_unfinished_edits_suffix():
    assert cav.success_message(receipt(7, 'Execution', True)) == (
        'Checkpoint 007 saved · Execution · Includes unfinished edits')
    assert cav.success_message(receipt(12, 'Design window', False)) == 'Checkpoint 012 saved · Design window'


def test_other_surface_never_consumes_the_request(harness):
    click(harness, surface=cav.SURFACE_DESIGN_WINDOW, origin='Design window')
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert harness.service.saves == []
    cav.process_request(harness.state, surface=cav.SURFACE_DESIGN_WINDOW)
    assert len(harness.service.saves) == 1


@pytest.mark.parametrize('when', ['click', 'consume'])
def test_ownership_is_rechecked_when_the_action_is_consumed(harness, when):
    if when == 'click':
        harness.blocked['reason'] = 'Run ownership cannot be verified.'
        request = click(harness)
        assert harness.service.captures == []
    else:
        request = click(harness)
        harness.blocked['reason'] = 'Run ownership cannot be verified.'
        cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert harness.service.saves == []
    assert request['status'] == cav.STATUS_BLOCKED
    assert request['feedback']['guidance'] == 'Run ownership cannot be verified.'
    assert not cav.emit_success_once(request)


def test_run_started_after_click_blocks_the_save(harness):
    click(harness)
    harness.state['simulation_headless_project_active'] = True
    request = cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert harness.service.saves == [] and request['status'] == cav.STATUS_BLOCKED


def test_sync_failure_never_reports_a_current_state_checkpoint(harness):
    harness.service.sync_error = DraftSyncError('boom')
    request = click(harness)
    assert request['status'] == cav.STATUS_BLOCKED and request['capture'] is None
    assert harness.service.captures == []
    assert 'latest input could not be read' in request['feedback']['guidance']
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert harness.service.saves == []


def test_failed_write_preserves_work_and_retry_reuses_request_and_capture(harness):
    harness.state['value'] = 'typed'
    request = click(harness)
    harness.service.fail_with = OSError('disk full')
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert request['status'] == cav.STATUS_FAILED and harness.toasts == []
    assert harness.state['value'] == 'typed'
    # Later edits never leak into the retried snapshot.
    harness.state['value'] = 'changed later'
    assert cav.retry_checkpoint(harness.state)
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    first, second = harness.service.saves
    assert first[0] is second[0] and first[2] == second[2] == request['request_id']
    assert second[0].value == 'typed'
    assert len(harness.service.captures) == 1
    cav.emit_success_once(request)
    assert harness.toasts == ['Checkpoint 007 saved · Execution']


def test_validation_failure_preserves_work_and_requires_a_new_capture(harness):
    harness.state.update(value='model settings', llm_locked=True, sim_loop_locked=True)
    request = click(harness, origin='LLM Models')
    capture, request_id = request['capture'], request['request_id']
    harness.service.fail_with = ArtifactValidationError('Unsupported model parameter')
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert request['status'] == cav.STATUS_BLOCKED
    assert 'invalid settings' in request['feedback']['guidance']
    assert 'save a new checkpoint' in request['feedback']['guidance']
    assert request['capture'] is capture and request['request_id'] == request_id
    assert not cav.retry_checkpoint(harness.state)
    assert harness.state['value'] == 'model settings'
    assert harness.state['llm_locked'] and harness.state['sim_loop_locked']
    assert not harness.toasts
    harness.state['value'] = 'corrected settings'
    replacement = click(harness, origin='LLM Models')
    assert replacement['request_id'] != request_id
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert replacement['status'] == cav.STATUS_COMMITTED
    assert replacement['capture'].value == 'corrected settings'


def test_committed_refresh_failure_reports_saved_and_offers_no_retry(harness):
    request = click(harness)
    harness.service.fail_with = CheckpointCommittedRefreshError('panel', receipt(9, 'Execution', False))
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert request['status'] == cav.STATUS_COMMITTED
    assert request['feedback']['title'] == 'Checkpoint 009 saved'
    assert not cav.retry_checkpoint(harness.state)
    assert cav.emit_success_once(request)


def test_project_or_generation_change_drops_pending_request(harness):
    click(harness)
    harness.state['active_run_id'] = 'run-2'  # restored workspace
    assert cav.process_request(harness.state, surface=cav.SURFACE_PAGE) is None
    assert CHECKPOINT_REQUEST_KEY not in harness.state and harness.service.saves == []
    click(harness)
    harness.state['active_simulation_project_id'] = 'other'
    cav.reconcile_request(harness.state)
    assert CHECKPOINT_REQUEST_KEY not in harness.state


def test_navigation_drops_unconsumed_click_but_not_committed_feedback(harness):
    click(harness)
    workflow.discard_pending_actions(harness.state)
    assert CHECKPOINT_REQUEST_KEY not in harness.state
    click(harness)
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    workflow.discard_pending_actions(harness.state)
    assert harness.state[CHECKPOINT_REQUEST_KEY]['status'] == cav.STATUS_COMMITTED


def test_generation_replacement_clears_checkpoint_ui_state():
    state = {'active_simulation_project_id': 'p', 'active_run_id': 'r1',
             '_dashboard_draft_generation': ('p', 'r1'),
             CHECKPOINT_REQUEST_KEY: {'status': 'committed'}, '_authoring_checkpoint_feedback': 1}
    state['active_run_id'] = 'r2'
    dashboard_preview.reconcile_draft_generation(state)
    assert not any(str(key).startswith('_authoring_checkpoint_') for key in state)


def test_checkpoint_widget_keys_are_never_retained_drafts():
    for key in (*cav.BUTTON_KEYS.values(), *cav.RETRY_KEYS.values(), CHECKPOINT_REQUEST_KEY):
        assert not dashboard_preview.owns_draft_key(key)


@pytest.mark.parametrize('state,expected', [
    ({'simulation_dashboard_view': 'Layer view'}, 'Layer view'),
    ({'simulation_dashboard_view': 'ABM view', workflow.STAGE_KEY: 'Parameters'}, 'Parameters'),
    ({'simulation_dashboard_view': 'ABM view', workflow.STAGE_KEY: 'Spawn & Color'}, 'Spawn & Colour'),
    ({'simulation_dashboard_view': 'ABM view', workflow.STAGE_KEY: 'Exposure & Lifecycle'}, 'Lifecycle & Exposure'),
    ({'simulation_dashboard_view': 'ABM view', workflow.STAGE_KEY: 'Conditional Execution'}, 'Execution'),
    ({'simulation_dashboard_view': 'LLM Models', workflow.STAGE_KEY: 'LLM Models'}, 'LLM Models'),
    ({'simulation_dashboard_view': 'Run', workflow.STAGE_KEY: 'Run'}, 'Run'),
])
def test_origin_page_names(state, expected):
    assert workflow.checkpoint_origin(state) == expected


# ---------------------------------------------------------------------------
# Draft sync hook: replay allowlisted staging callbacks of the same interaction
# ---------------------------------------------------------------------------

def stage_name():
    import streamlit as st
    st.session_state.setdefault('draft', {})['name'] = st.session_state['name_input']


def count_other():
    import streamlit as st
    st.session_state['other_calls'] = st.session_state.get('other_calls', 0) + 1


cav.register_draft_staging_callback(stage_name)


def _sync_script():
    import streamlit as st
    from simulation_engine.interface_designs import checkpoint_action_view as cav
    from tests.test_checkpoint_action_view import count_other, stage_name

    def capture():
        st.session_state['replayed'] = cav.replay_interaction_staging_callbacks(st.session_state)
        st.session_state['captured'] = dict(st.session_state.get('draft', {}))

    st.text_input('Name', key='name_input', on_change=stage_name)
    st.text_input('Other', key='other_input', on_change=count_other)
    st.button('Update checkpoint', key='go', on_click=capture)


def test_typing_then_clicking_in_one_interaction_captures_the_last_character():
    app = AppTest.from_function(_sync_script).run()
    app.text_input(key='name_input').set_value('Bushfire Warning')
    app.text_input(key='other_input').set_value('x')
    app.button(key='go').click()
    app.run()
    assert not app.exception
    assert app.session_state['captured'] == {'name': 'Bushfire Warning'}
    # Only allowlisted pure staging handlers are replayed by the hook.
    assert app.session_state['other_calls'] == 1


def test_tooltip_is_frozen_copy():
    assert CHECKPOINT_TOOLTIP == 'Create a new checkpoint of the whole project, including unfinished edits.'


def test_staging_allowlist_is_by_identity_and_idempotent():
    before = set(cav._STAGING_CALLBACKS)
    for _ in range(3):
        cav.register_draft_staging_callback(stage_name)
    assert cav._STAGING_CALLBACKS == before
    assert all(isinstance(item, tuple) for item in cav._STAGING_CALLBACKS)
    with pytest.raises(ValueError):
        cav.register_draft_staging_callback(lambda: None)


def test_replay_hook_ignores_detached_mappings():
    assert cav.replay_interaction_staging_callbacks({'name_input': 'x'}) == 0


def test_pre_capture_failure_remains_visible_when_binding_is_unavailable(harness, monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError('service binding unavailable')

    monkeypatch.setattr(harness.service, 'capture_checkpoint', unavailable)
    monkeypatch.setattr(cav, '_generation', unavailable)
    request = cav.request_checkpoint(harness.state, surface=cav.SURFACE_PAGE, origin_page='Layer view')
    assert request['status'] == cav.STATUS_BLOCKED
    cav.reconcile_request(harness.state)
    assert cav.current_request(harness.state) is request
    assert request['feedback']['title'] == 'Checkpoint not saved'
    harness.state[cav.ACTIVE_PROJECT_KEY] = 'another-project'
    cav.reconcile_request(harness.state)
    assert cav.current_request(harness.state) is None


def test_retry_refreshes_open_panel_after_the_action_without_recapture(harness, monkeypatch):
    request = cav.request_checkpoint(harness.state, surface=cav.SURFACE_PAGE, origin_page='Layer view')
    harness.service.fail_with = OSError('temporary write failure')
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert request['status'] == cav.STATUS_FAILED
    reruns = []
    monkeypatch.setattr(cav.st, 'session_state', harness.state)
    monkeypatch.setattr(cav.st, 'rerun', reruns.append)
    monkeypatch.setattr(cav, '_panel_refresh_target', lambda state, surface: 'project-panel')
    cav._on_retry(cav.SURFACE_PAGE)
    assert reruns == [[cav.FRAGMENT_KEYS[cav.SURFACE_PAGE], 'project-panel']]
    assert len(harness.service.captures) == 1
    cav.process_request(harness.state, surface=cav.SURFACE_PAGE)
    assert request['status'] == cav.STATUS_COMMITTED
    assert harness.service.saves[0][0] is harness.service.saves[1][0]
    assert harness.service.saves[0][2] == harness.service.saves[1][2]
