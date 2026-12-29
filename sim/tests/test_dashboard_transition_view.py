"""Waiting-surface contracts: transition lifecycle, harness and production tabs."""
from pathlib import Path

import pytest
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException
from streamlit.runtime.scriptrunner_utils.script_requests import RerunData

from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_transition_view as transition
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from tests.fragment_app_test import FragmentAppTest
from tests.test_dashboard_topology_integration import button, preview  # noqa: F401
from tests.test_dashboard_workflow_integration import lock_spawn, workflow_app  # noqa: F401

HARNESS = Path(__file__).parent / 'fixtures' / 'dashboard_transition_harness.py'
LAYER, ABM = ('Layer view', None), ('ABM view', 'Parameters')


def _state(**values):
    return {'active_simulation_project_id': 'p', 'active_run_id': None, **values}


def test_request_records_only_genuine_destination_changes():
    state = _state()
    assert transition.request(state, LAYER, LAYER) is None
    assert transition.STATE_KEY not in state
    first = transition.request(state, LAYER, ABM)
    pending = state[transition.STATE_KEY]
    assert pending == {'id': first, 'source': LAYER, 'destination': ABM,
                       'generation': ('p', None), 'phase': 'requested'}
    second = transition.request(state, ABM, LAYER)
    assert second == first + 1
    # A superseded request can no longer complete or clear the newer one.
    assert not transition._finish(state, first)
    assert state[transition.STATE_KEY]['id'] == second
    assert transition._finish(state, second) and transition.STATE_KEY not in state
    assert transition.request(state, LAYER, LAYER, force=True) == second + 1


def test_same_tab_click_on_a_failed_tab_retries():
    state = _state()
    state[transition.FAILURE_KEY] = {'id': 1, 'source': LAYER, 'destination': ABM,
                                     'generation': ('p', None)}
    assert transition.request(state, ABM, ABM) is not None
    assert transition.FAILURE_KEY not in state


def test_reconcile_drops_requests_from_other_generations_or_clamped_routes():
    state = _state()
    transition.request(state, LAYER, ABM)
    assert transition.reconcile(state, ABM)['destination'] == ABM
    assert transition.reconcile(state, LAYER) is None
    assert transition.STATE_KEY not in state
    transition.request(state, LAYER, ABM)
    state['active_simulation_project_id'] = 'other'
    assert transition.reconcile(state, ABM) is None


def test_generation_replacement_and_original_layout_discard_transition_state():
    state = _state(_dashboard_draft_generation=('p', None))
    transition.request(state, LAYER, ABM)
    state[transition.FAILURE_KEY] = {'destination': ABM}
    state['active_simulation_project_id'] = 'q'
    shell.reconcile_draft_generation(state)
    assert transition.STATE_KEY not in state and transition.FAILURE_KEY not in state


def test_transition_state_is_never_an_authoring_draft():
    for key in (transition.STATE_KEY, transition.FAILURE_KEY, transition.SEQUENCE_KEY):
        assert not shell.owns_draft_key(key)


def test_only_reruns_that_render_the_workspace_again_keep_the_cover():
    assert transition._resumes_here(RerunException(RerunData()), 'parent')
    assert transition._resumes_here(RerunException(RerunData(fragment_id_queue=['parent'])), 'parent')
    assert not transition._resumes_here(RerunException(RerunData(fragment_id_queue=['nested'])), 'parent')
    assert not transition._resumes_here(StopException(), 'parent')


def test_cover_markup_has_exact_text_and_polite_status():
    assert transition.LOADING_TEXT == 'Loading content....'
    assert '>Loading content....<' in transition._COVER_HTML
    assert 'role="status"' in transition._COVER_HTML and 'aria-live="polite"' in transition._COVER_HTML
    css = transition.WORKSPACE_CSS
    assert 'prefers-reduced-motion' in css and 'visibility:hidden' in css and '60vh' in css
    # Scoped: no global override of Streamlit's stale-element styling.
    assert 'data-stale' not in css and 'stStale' not in css


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv('DASHBOARD_TRANSITION_DELAY', '0')
    app = FragmentAppTest.from_file(HARNESS).run()
    assert not app.exception
    return app


def _texts(app):
    return [str(item.value) for item in (*app.markdown, *app.caption, *app.subheader)]


def _cover_rendered(app):
    return any('Loading content' in str(item.proto.body) for item in app.get('html'))


def test_harness_initial_render_and_same_tab_do_not_cover(harness):
    app = harness
    assert app.session_state['harness_phases'] == [('Fast', None)]
    button(app, 'Fast').click().run()
    assert app.session_state['harness_phases'][-1] == ('Fast', None)
    assert transition.SEQUENCE_KEY not in app.session_state


def test_harness_transition_renders_once_beneath_cover_and_clears(harness):
    app = harness
    button(app, 'Slow').click().run()
    assert not app.exception
    assert app.session_state['harness_phases'][-1] == ('Slow', 'rendering')
    assert app.session_state['harness_renders']['Slow'] == 1
    assert transition.STATE_KEY not in app.session_state
    assert not _cover_rendered(app)
    # Ordinary editing afterwards renders without a transition.
    app.text_input(key='harness_field_Slow').set_value('draft').run()
    assert app.session_state['harness_phases'][-1] == ('Slow', None)
    assert app.text_input(key='harness_field_Slow').value == 'draft'


def test_harness_failure_clears_partial_content_and_recovers(harness):
    app = harness
    button(app, 'Broken').click().run()
    assert not app.exception
    texts = _texts(app)
    assert 'Couldn’t open Broken.' in ' '.join(texts)
    assert not [item for item in app.button if str(item.key).startswith('harness_Broken_')]
    assert not _cover_rendered(app)
    failure = app.session_state[transition.FAILURE_KEY]
    assert failure['destination'] == ('Broken', None) and failure['source'] == ('Fast', None)
    app.button(key='dashboard_transition_retry').click().run()
    assert app.session_state['harness_renders']['Broken'] == 2
    assert app.session_state[transition.FAILURE_KEY]['source'] == ('Fast', None)
    app.button(key='dashboard_transition_return').click().run()
    assert not app.exception
    assert app.session_state['harness_route'] == ('Fast', None)
    assert transition.FAILURE_KEY not in app.session_state
    assert 'Fast destination' in _texts(app)


def test_production_tabs_complete_transitions_without_leftover_state(workflow_app):
    app = workflow_app
    # The fixture's ABM view click was a transition; it completed in that run.
    assert transition.STATE_KEY not in app.session_state
    sequence = app.session_state[transition.SEQUENCE_KEY]
    lock_spawn(app)
    assert app.session_state[transition.SEQUENCE_KEY] == sequence + 1  # Spawn & Colour subtab
    # Lock actions and field edits are not navigation.
    assert transition.STATE_KEY not in app.session_state
    button(app, 'Spawn & Colour').click().run()
    assert app.session_state[transition.SEQUENCE_KEY] == sequence + 1  # same tab
    button(app, 'Layer view').click().run()
    assert app.session_state[transition.SEQUENCE_KEY] == sequence + 2
    button(app, 'ABM view').click().run()
    assert not app.exception
    # Remembered ABM stage survives, and the route tuple names it.
    assert workflow.current_route(app.session_state.filtered_state) == ('ABM view', 'Spawn & Color')
    assert transition.STATE_KEY not in app.session_state
    assert not _cover_rendered(app)


def test_production_failure_offers_retry_and_return_through_guards(workflow_app, monkeypatch):
    from simulation_engine.interface_designs import abm_workspace_view as abm
    app = workflow_app
    lock_spawn(app)
    button(app, 'Parameters').click().run()
    original = abm.render_abm_workspace

    def broken(**kwargs):
        raise ValueError('injected test failure')
    monkeypatch.setattr(abm, 'render_abm_workspace', broken)
    button(app, 'Spawn & Colour').click().run()
    assert not app.exception
    assert 'Couldn’t open Spawn & Colour.' in ' '.join(_texts(app))
    # Main navigation stays mounted while the failure is shown.
    assert button(app, 'Layer view') is not None
    monkeypatch.setattr(abm, 'render_abm_workspace', original)
    app.button(key='dashboard_transition_retry').click().run()
    assert not app.exception
    assert transition.FAILURE_KEY not in app.session_state
    assert app.session_state[workflow.STAGE_KEY] == 'Spawn & Color'
    assert app.session_state['abm_spawn_design_locked']
    monkeypatch.setattr(abm, 'render_abm_workspace', broken)
    button(app, 'Parameters').click().run()
    monkeypatch.setattr(abm, 'render_abm_workspace', original)
    app.button(key='dashboard_transition_return').click().run()
    assert not app.exception
    assert workflow.current_route(app.session_state.filtered_state) == ('ABM view', 'Spawn & Color')


def test_unavailable_previous_view_returns_to_layer_view(workflow_app, monkeypatch):
    app = workflow_app
    calls = []
    monkeypatch.setattr(workflow, '_select_main_route', lambda *a: calls.append(('main', a)))
    monkeypatch.setattr(workflow, '_select_stage', lambda *a: calls.append(('stage', a)))
    import streamlit as st
    monkeypatch.setattr(st, 'session_state', dict(app.session_state.filtered_state))
    workflow.open_route(('ABM view', 'Conditional Execution'), ABM)
    workflow.open_route(('Run', None), ABM)
    workflow.open_route(('ABM view', 'Parameters'), LAYER)
    assert calls == [('main', ('Layer view', ABM, True)), ('main', ('Layer view', ABM, True)),
                     ('stage', ('Parameters', LAYER, True))]


# --- Workspace replacements: artifact loads and project switches ---------

def test_replacement_marker_survives_generation_reset_but_not_original_layout():
    state = _state(_dashboard_draft_generation=('p', None))
    transition.request_replacement(state)
    state['active_run_id'] = 'restored-run'
    shell.reconcile_draft_generation(state)
    assert state[transition.REPLACEMENT_KEY] is True
    transition.discard(state)
    assert state[transition.REPLACEMENT_KEY] is True
    transition.discard(state, replacement=True)
    assert transition.REPLACEMENT_KEY not in state


def test_replacement_marker_is_never_a_draft_or_artifact_state():
    from simulation_engine.interface_designs.artifact_adapter import (
        clear_project_workspace, is_artifact_managed_session_key)
    assert not shell.owns_draft_key(transition.REPLACEMENT_KEY)
    assert not is_artifact_managed_session_key(transition.REPLACEMENT_KEY)
    state = {transition.REPLACEMENT_KEY: True}
    clear_project_workspace(state)
    assert state[transition.REPLACEMENT_KEY] is True


def test_bridge_css_matches_the_cover_and_yields_to_it():
    css = transition.WORKSPACE_CSS
    assert f"content:'{transition.LOADING_TEXT}'" in css
    assert css.count('.dashboard-workspace-replacing') >= 5
    assert transition.REPLACING_CLASS == 'dashboard-workspace-replacing'
    # The marker may sit anywhere on the page (bootstrap slot) or in the
    # project popup, a native dialog portaled outside .stApp.
    assert '.stApp:has(.dashboard-workspace-replacing)' not in css
    bridge = 'body:has(.dashboard-workspace-replacing) .st-key-dashboard_workspace '
    # The pseudo-element surface yields to the real cover once it arrives.
    assert bridge + '.st-key-dashboard_workspace_cover:not(:has(.dashboard-transition-cover))::after' in css
    # The idle safety net releases bridge-hidden content too.
    assert ('body:has(.dashboard-workspace-replacing) [data-testid="stApp"]:not(:is('
            '[data-test-script-state="running"],[data-test-script-state="rerunRequested"])) '
            '.st-key-dashboard_workspace .st-key-dashboard_workspace_content') in css


def test_popup_signal_reuses_the_shared_loader_and_keeps_the_bridge():
    sent = []
    slot = type('Slot', (), {'html': lambda self, body: sent.append(body)})()
    transition.signal_replacement(slot)
    transition.signal_replacement(slot, popup=True)
    workspace, popup = sent
    assert workspace == f'<div class="{transition.REPLACING_CLASS}" hidden></div>'
    # One shared loader (markup, text, status role), with the workspace
    # marker nested so the marker-slot collapse rule leaves the cover alone.
    assert popup == (f'<div class="{transition.POPUP_COVER_CLASS}">{workspace}'
                     f'{transition._COVER_HTML}</div>')
    assert popup.count(transition.LOADING_TEXT) == 1


def test_popup_cover_css_blocks_covered_controls_and_has_a_safety_net():
    css = transition.WORKSPACE_CSS
    assert '[role="dialog"]:has(.dashboard-popup-cover) > * { visibility:hidden; pointer-events:none; }' in css
    assert '[role="dialog"]:has(.dashboard-popup-cover) > * * { visibility:inherit; }' in css
    cover = ('[role="dialog"] [data-testid="stElementContainer"]:has(> [data-testid="stHtml"] '
             '> .dashboard-popup-cover)')
    assert cover + ' {\n position:absolute; inset:0; z-index:20;' in css
    assert ('.dashboard-popup-cover .dashboard-transition-cover { position:fixed; top:0; left:0; right:0; '
            'pointer-events:none; }') in css
    idle = ('body:has([data-testid="stApp"]:not(:is([data-test-script-state="running"],'
            '[data-test-script-state="rerunRequested"]))) ')
    assert idle + '[role="dialog"]:has(.dashboard-popup-cover) > *' in css
    assert idle + cover in css
    # The bootstrap bridge (inside .stApp) dismisses the stale design window
    # or loading popup; the popup's own marker (outside .stApp) does not, and
    # neither does the opening bridge, whose window covers itself.
    assert ('body:has(.stApp .dashboard-workspace-replacing:not(.dashboard-workspace-opening)) '
            '[data-testid="stDialog"]:is(:has(.preview-element-window), :has(.dashboard-popup-cover))'
            ' { display:none; }') in css
    # No second animation or loading text: the indicator keyframes are shared.
    assert css.count('@keyframes') == 2 and css.count(transition.LOADING_TEXT) == 1


# --- Toolbox action covers: bridge before the work, carry or clear after ----


class _RecordingSlot:
    """Fake bridge slot recording what the cover paints or clears."""

    def __init__(self):
        self.writes = []

    def html(self, body):
        self.writes.append(("html", body))

    def empty(self):
        self.writes.append(("empty", None))


@pytest.fixture
def delivery_yields(monkeypatch):
    """Record the sleeps that let a marker outrace an immediate rerun."""
    sleeps = []
    monkeypatch.setattr(transition, "time",
                        type("Time", (), {"sleep": staticmethod(sleeps.append)})())
    return sleeps


def test_signal_before_rerun_yields_so_the_marker_is_not_discarded(delivery_yields):
    slot = _RecordingSlot()
    transition.signal_replacement(slot)
    assert slot.writes == [("html", f'<div class="{transition.REPLACING_CLASS}" hidden></div>')]
    assert delivery_yields == []
    transition.signal_replacement(slot, popup=True, before_rerun=True)
    assert delivery_yields == [transition._DELIVERY_YIELD_S]
    assert slot.writes[1][0] == "html"
    assert transition.POPUP_COVER_CLASS in slot.writes[1][1]


def test_action_cover_carry_keeps_the_marker_and_requests_the_replacement(delivery_yields):
    slot = _RecordingSlot()
    carried = []
    cover = transition.WorkspaceActionCover(slot, carry_request=lambda: carried.append(True))
    # A finish without a show is a no-op: uncovered actions never gain a cover.
    cover.finish(carry=True)
    cover.finish(carry=False)
    assert slot.writes == [] and carried == [] and delivery_yields == []
    cover.show()
    cover.show()  # Already painted; repeated shows never re-yield.
    assert len(slot.writes) == 1 and delivery_yields == [transition._DELIVERY_YIELD_S]
    cover.finish(carry=True)
    # The marker stays out so the committed rebuild is bridged from its start,
    # and the replacement request marks that rebuild as covered.
    assert slot.writes == [("html", f'<div class="{transition.REPLACING_CLASS}" hidden></div>')]
    assert carried == [True]


def test_action_cover_clear_empties_the_marker_and_yields_before_the_rerun(delivery_yields):
    slot = _RecordingSlot()
    cover = transition.WorkspaceActionCover(slot, carry_request=lambda: pytest.fail("Never carried"))
    cover.show()
    cover.finish(carry=False)
    # A failed or no-change outcome clears the painted marker and yields, so
    # the action's own rerun cannot discard the clear and leave it stuck.
    assert [kind for kind, _ in slot.writes] == ["html", "empty"]
    assert delivery_yields == [transition._DELIVERY_YIELD_S] * 2


# --- Design-window Close: a same-route presentation transition ------------

def test_close_request_is_a_same_route_presentation_transition():
    state = _state(_dashboard_draft_generation=('p', None))
    ident = transition.request_close(state, LAYER)
    assert state[transition.STATE_KEY] == {
        'id': ident, 'source': LAYER, 'destination': LAYER, 'generation': ('p', None),
        'phase': 'requested', 'kind': transition.CLOSE_KIND}
    assert transition.close_pending(state)
    assert transition.REPLACEMENT_KEY not in state
    # Repeated closing supersedes; the obsolete request cannot clear the newer.
    newer = transition.request_close(state, LAYER)
    assert not transition._finish(state, ident) and transition.close_pending(state)
    # Newer navigation supersedes the close; no bridge is left behind.
    transition.request(state, LAYER, ABM)
    assert not transition.close_pending(state) and not transition._finish(state, newer)
    transition.discard_close(state)
    assert state[transition.STATE_KEY]['destination'] == ABM  # Not a close: kept.


def test_close_request_dies_with_its_generation_or_on_departure():
    state = _state(_dashboard_draft_generation=('p', None))
    transition.request_close(state, LAYER)
    state['active_simulation_project_id'] = 'q'
    assert not transition.close_pending(state)  # No bridge for a replaced generation.
    assert transition.reconcile(state, LAYER) is None and transition.STATE_KEY not in state
    state['active_simulation_project_id'] = 'p'
    transition.request_close(state, LAYER)
    transition.discard_close(state)
    assert transition.STATE_KEY not in state
    assert not shell.owns_draft_key(transition.STATE_KEY)


def _request_close(app, route):
    """The Close callback's request, recorded into AppTest session state."""
    state = dict(app.session_state.filtered_state)
    transition.request_close(state, route)
    for key in (transition.STATE_KEY, transition.SEQUENCE_KEY):
        app.session_state[key] = state[key]


def test_harness_close_covers_the_same_route_once_without_replacement(harness):
    app = harness
    generation = transition.generation(app.session_state.filtered_state)
    _request_close(app, app.session_state['harness_route'])
    app.run()
    assert not app.exception
    assert app.session_state['harness_phases'][-1] == ('Fast', 'rendering')
    assert app.session_state['harness_renders']['Fast'] == 2
    for key in (transition.STATE_KEY, transition.REPLACEMENT_KEY, transition.FAILURE_KEY):
        assert key not in app.session_state
    assert transition.generation(app.session_state.filtered_state) == generation
    assert not _cover_rendered(app)
    app.run()
    assert app.session_state['harness_phases'][-1] == ('Fast', None)


def test_harness_close_superseded_by_navigation_renders_only_the_newer(harness):
    app = harness
    _request_close(app, ('Fast', None))
    button(app, 'Slow').click().run()
    assert not app.exception
    assert app.session_state['harness_phases'][-1] == ('Slow', 'rendering')
    assert app.session_state['harness_renders'] == {'Fast': 1, 'Slow': 1}
    assert transition.STATE_KEY not in app.session_state and not _cover_rendered(app)


def test_harness_replacement_covers_the_same_route_once(harness):
    app = harness
    app.session_state[transition.REPLACEMENT_KEY] = True
    app.run()
    assert not app.exception
    assert app.session_state['harness_phases'][-1] == ('Fast', 'rendering')
    assert app.session_state['harness_renders']['Fast'] == 2
    for key in (transition.STATE_KEY, transition.REPLACEMENT_KEY):
        assert key not in app.session_state
    assert not _cover_rendered(app)
    app.run()
    assert app.session_state['harness_phases'][-1] == ('Fast', None)


def test_harness_replacement_failure_offers_only_retry(harness):
    app = harness
    app.session_state['harness_route'] = ('Broken', None)
    app.session_state[transition.REPLACEMENT_KEY] = True
    app.run()
    assert not app.exception
    assert 'Couldn’t open Broken.' in ' '.join(_texts(app))
    failure = app.session_state[transition.FAILURE_KEY]
    assert failure['source'] == failure['destination'] == ('Broken', None)
    assert not [item for item in app.button if item.key == 'dashboard_transition_return']
    app.button(key='dashboard_transition_retry').click().run()
    assert app.session_state['harness_renders']['Broken'] == 2


@pytest.fixture
def replacement_spy(monkeypatch):
    calls = {'requests': [], 'signals': 0}
    request, signal = transition.request, transition.signal_replacement

    def recorded_request(state, source, destination, **kwargs):
        calls['requests'].append((tuple(source), tuple(destination), kwargs.get('kind')))
        return request(state, source, destination, **kwargs)

    def recorded_signal(slot, **kwargs):
        calls['signals'] += 1
        calls.setdefault('popup_signals', []).append(kwargs.get('popup', False))
        signal(slot, **kwargs)
    monkeypatch.setattr(transition, 'request', recorded_request)
    monkeypatch.setattr(transition, 'signal_replacement', recorded_signal)
    return calls


def _assert_replacement_completed(app, calls, *, signals):
    assert not app.exception
    assert (LAYER, LAYER, 'replacement') in calls['requests']
    assert calls['signals'] == signals
    for key in (transition.STATE_KEY, transition.REPLACEMENT_KEY, transition.FAILURE_KEY):
        assert key not in app.session_state
    assert not _cover_rendered(app)


def test_preview_artifact_load_covers_the_replaced_workspace(preview, replacement_spy):
    from tests.test_dashboard_project_integration import open_project_panel, repository
    app, _ = preview
    open_project_panel(app)
    button(app, 'Save').click().run()
    assert not app.exception
    record, = repository().discover(app.session_state['active_simulation_project_id']).records
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    assert replacement_spy['requests'] == [] and replacement_spy['signals'] == 0
    app.button(key='load_saved_artifact_btn').click().run()
    assert app.session_state['last_loaded_artifact_id'] == record.artifact_id
    # Bridged in the popup (with its own loader) while validating, then in
    # the bootstrap slot.
    _assert_replacement_completed(app, replacement_spy, signals=2)
    assert replacement_spy['popup_signals'] == [True, False]
    assert not [item for item in app.get('html')
                if transition.REPLACING_CLASS in str(item.proto.body)]


def test_preview_project_switch_covers_the_replaced_workspace(preview, replacement_spy):
    from tests.test_dashboard_project_integration import open_project_panel, repository
    app, _ = preview
    created = repository().create_project('Second project')
    open_project_panel(app)
    app.selectbox(key='simulation_project_selector').set_value(created.project_id).run()
    assert app.session_state['active_simulation_project_id'] == created.project_id
    # The bootstrap slot bridges the switch until the workspace cover arrives.
    _assert_replacement_completed(app, replacement_spy, signals=1)


def test_original_layout_artifact_load_records_no_replacement(preview, replacement_spy):
    from tests.test_dashboard_project_integration import open_project_panel, repository
    app, _ = preview
    open_project_panel(app)
    button(app, 'Save').click().run()
    record, = repository().discover(app.session_state['active_simulation_project_id']).records
    app.session_state['_simulation_dashboard_layout_override'] = 'Original'
    app.session_state['_simulation_project_popup_open'] = False
    app.run()
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    app.button(key='load_saved_artifact_btn').click().run()
    assert not app.exception
    assert app.session_state['last_loaded_artifact_id'] == record.artifact_id
    assert replacement_spy == {'requests': [], 'signals': 0}
    assert transition.REPLACEMENT_KEY not in app.session_state
