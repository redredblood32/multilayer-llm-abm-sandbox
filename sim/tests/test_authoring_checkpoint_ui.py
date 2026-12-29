"""Mounted Preview Update checkpoint action on the real page (fake service).

The backend service is replaced by a recording fake so these tests pin only
the UI contract: one button per page and in the Design window, one request
per click, consumption-time rechecks, feedback once, Retry semantics, and no
full-app rerun, chart build, normalisation, structural commit or publication
read caused by an ordinary checkpoint click. Storage is temporary.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st

from simulation_engine.interface_designs import checkpoint_action_view as cav
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs.authoring_checkpoint_contract import (
    CHECKPOINT_REQUEST_KEY,
    CHECKPOINT_TOOLTIP,
    CheckpointBindings,
    CheckpointBlockedError,
    CheckpointReceipt,
    run_draft_sync_hooks,
)
from simulation_engine.shared import pre_simulation_project_reader as reader
from tests.fragment_app_test import FragmentAppTest
from tests.test_dashboard_topology_integration import (  # noqa: F401
    INTERFACE, PREFIX, button, open_element_editor, preview, renders,
)
from tests.test_dashboard_workflow_integration import (  # noqa: F401
    advance_to_policies, configure_models, lock_spawn, workflow_app,
)

# The native dialog's own body, captured before any fixture wraps it.
REAL_WINDOW_BODY = pew.element_window.__wrapped__
PAGE_BUTTON = cav.BUTTON_KEYS[cav.SURFACE_PAGE]
WINDOW_BUTTON = cav.BUTTON_KEYS[cav.SURFACE_DESIGN_WINDOW]


class RecordingService:
    """Fake service; capture/save do the authoritative ownership check."""

    def __init__(self, gate):
        self.captures, self.saves, self.fail_next, self.gate = [], [], None, gate

    def capture_checkpoint(self, state, origin):
        if self.gate['reason']:
            raise CheckpointBlockedError(self.gate['reason'])
        run_draft_sync_hooks(state)  # as the real service does before capture
        capture = SimpleNamespace(
            origin=origin,
            agent_count=state.get(PREFIX + 'cluster_agent_count'),
            runtime_drafts=deepcopy(state.get(pew.RUNTIME_DRAFTS_KEY)),
            includes_drafts=False,
        )
        self.captures.append(capture)
        return capture

    def save_checkpoint(self, capture, *, project_id, request_id):
        self.saves.append((capture, project_id, request_id))
        if self.fail_next is not None:
            error, self.fail_next = self.fail_next, None
            raise error
        sequence = len([save for save in self.saves]) + 6
        return CheckpointReceipt(
            artifact_id='a', project_id=project_id, request_id=request_id,
            sequence=sequence, name=f'Checkpoint {sequence:03d}',
            origin_page=capture.origin.page, created_at='2026-10-28T05:10:00Z',
            includes_drafts=False,
        )


@pytest.fixture
def fake(monkeypatch):
    gate = {'reason': None}
    service = RecordingService(gate)
    bindings = CheckpointBindings(
        repository=None, serialize_applied=lambda: None,
        blocked_reason=lambda project_id: gate['reason'],
        generation=lambda state: (state.get('active_simulation_project_id'), state.get('active_run_id')),
    )
    toasts = []
    monkeypatch.setattr(cav, '_service', lambda: service)
    monkeypatch.setattr(cav, 'checkpoint_bindings', lambda: bindings)
    monkeypatch.setattr(cav, 'toast_success', toasts.append)
    return SimpleNamespace(service=service, gate=gate, toasts=toasts)


@pytest.fixture
def extra_counts(monkeypatch, renders):
    """Full-app renders and published-network reads, beside ``renders``."""
    def count(owner, name, label):
        original = getattr(owner, name, None)
        renders[label] = 0
        if original is None:
            return

        def counted(*args, **kwargs):
            renders[label] += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, counted)

    count(pew, 'begin_full_app_render', 'full_app_runs')
    count(reader, 'discover_network_publications_cached', 'publication_discoveries')
    count(reader, 'load_json', 'publication_payload_reads')
    return renders


def page_buttons(app):
    return [item for item in app.button if item.key in cav.BUTTON_KEYS.values()]


def reset(counts):
    counts.update(dict.fromkeys(counts, 0))


def test_layer_view_click_saves_once_without_any_rerender_work(preview, fake, extra_counts):
    app, _calls = preview
    (action,) = page_buttons(app)
    assert action.key == PAGE_BUTTON and action.label == 'Update checkpoint'
    assert action.help == CHECKPOINT_TOOLTIP and not action.disabled
    layers_before = deepcopy(app.session_state[PREFIX + 'state'])
    view_before = app.session_state['simulation_dashboard_view']
    reset(extra_counts)

    app.button(key=PAGE_BUTTON).click().run()

    assert not app.exception
    assert len(fake.service.saves) == 1
    assert fake.service.captures[0].origin.page == 'Layer view'
    assert fake.toasts == ['Checkpoint 007 saved · Layer view']
    assert extra_counts == dict.fromkeys(extra_counts, 0), extra_counts
    assert app.session_state['simulation_dashboard_view'] == view_before
    assert app.session_state[PREFIX + 'state'] == layers_before
    # Ordinary rerenders never replay the toast or create another artifact.
    app.run()
    app.run()
    assert len(fake.service.saves) == 1 and len(fake.toasts) == 1
    assert len(page_buttons(app)) == 1


def test_last_toolbox_edit_and_click_in_one_interaction_is_captured(preview, fake):
    app, _calls = preview
    # The Preview toolbox stages this input live instead of in a form buffer.
    app.number_input(key=PREFIX + 'cluster_agent_count').set_value(9).run()
    assert app.session_state[PREFIX + 'cluster_agent_count'] == 9
    # The Preview toolbox no longer buffers this input in a form.
    app.number_input(key=PREFIX + 'cluster_agent_count').set_value(7)
    app.button(key=PAGE_BUTTON).click()
    app.run()
    assert not app.exception
    assert fake.service.captures[-1].agent_count == 7
    assert len(fake.service.saves) == 1


def test_consumption_recheck_blocks_unverifiable_ownership(preview, fake):
    app, _calls = preview
    fake.gate['reason'] = 'Run ownership cannot be verified. Refresh the project status.'
    app.button(key=PAGE_BUTTON).click().run()
    assert not app.exception
    assert fake.service.saves == [] and fake.toasts == []
    assert any('Checkpoint not saved' in item.value for item in app.error)
    # A blocked click offers no Retry; a later click is a new request.
    assert all(item.key != cav.RETRY_KEYS[cav.SURFACE_PAGE] for item in app.button)


def test_failed_write_preserves_work_and_retry_reuses_the_request(preview, fake):
    app, _calls = preview
    before = deepcopy(app.session_state[PREFIX + 'state'])
    fake.service.fail_next = OSError('disk unavailable')
    app.button(key=PAGE_BUTTON).click().run()
    assert not app.exception
    assert fake.toasts == []
    assert any('Checkpoint not saved' in item.value for item in app.error)
    assert app.session_state[PREFIX + 'state'] == before
    app.button(key=cav.RETRY_KEYS[cav.SURFACE_PAGE]).click().run()
    assert not app.exception
    (first, second) = fake.service.saves
    assert first[0] is second[0] and first[2] == second[2]
    assert len(fake.service.captures) == 1
    assert len(fake.toasts) == 1


def test_no_topology_layer_disables_the_button(tmp_path, monkeypatch, fake):
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    assert not app.exception
    (action,) = page_buttons(app)
    assert action.disabled
    assert cav.NO_LAYER_REASON in action.help


def test_design_window_saves_without_closing_or_rebuilding(monkeypatch, tmp_path, fake, renders, extra_counts):
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))

    @st.fragment
    def inline_window(**kwargs):
        # The production body (header, Close, sections) in a fragment, like
        # the real dialog scope; AppTest cannot parse the native modal.
        extra_counts['window'] += 1
        REAL_WINDOW_BODY(**kwargs)

    monkeypatch.setattr(pew, 'element_window', inline_window)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.session_state['simulation_preview_static_chart'] = False
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    for label in ('Add Layer', 'Add Agent Node'):
        button(app, label).click().run()
        assert not app.exception
    element_id = sorted(app.session_state[PREFIX + 'state'].agent_descriptors)[0]
    open_element_editor(app, element_id)
    assert pew.window_requested(app.session_state)
    keys = [item.key for item in app.button if item.key in cav.BUTTON_KEYS.values()]
    assert keys.count(WINDOW_BUTTON) == 1
    selection = (app.session_state['element_settings_selected_layer_idx'],
                 app.session_state['element_settings_selected_element_id'])
    reset(extra_counts)

    app.button(key=WINDOW_BUTTON).click().run()

    assert not app.exception
    assert len(fake.service.saves) == 1
    assert fake.service.captures[0].origin.page == 'Design window'
    assert fake.toasts == ['Checkpoint 007 saved · Design window']
    assert pew.window_requested(app.session_state), 'saving never dismisses the window'
    assert (app.session_state['element_settings_selected_layer_idx'],
            app.session_state['element_settings_selected_element_id']) == selection
    assert extra_counts['window'] == 0 and extra_counts['full_app_runs'] == 0
    assert extra_counts['chart_builds'] == 0 and extra_counts['chart_html_builds'] == 0
    assert extra_counts['normalizations'] == 0 and extra_counts['structural_commits'] == 0
    assert extra_counts['parent_workspace'] == 0 and extra_counts['elements'] == 0


def test_runtime_field_edit_and_click_in_one_interaction_is_staged(monkeypatch, tmp_path, fake):
    source = Path(INTERFACE).read_text()
    if '_stage_preview_element_runtime_field_by_name' not in source:
        pytest.skip('interface integration patch (ui_interface_patch.diff) not applied yet')
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))

    @st.fragment
    def inline_window(**kwargs):
        REAL_WINDOW_BODY(**kwargs)

    monkeypatch.setattr(pew, 'element_window', inline_window)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    app.session_state['simulation_preview_static_chart'] = False
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    for label in ('Add Layer', 'Add Agent Node'):
        button(app, label).click().run()
    element_id = sorted(app.session_state[PREFIX + 'state'].agent_descriptors)[0]
    open_element_editor(app, element_id)
    runtime_key = f'preview_element_runtime_memory_token_limit_{element_id}'
    if not any(item.key == runtime_key for item in app.number_input):
        app.session_state[f'element_settings_view_{element_id}'] = 'runtime_settings'
        app.run()
    app.number_input(key=runtime_key).set_value(321)
    app.button(key=WINDOW_BUTTON).click()
    app.run()
    assert not app.exception
    assert fake.service.captures[-1].runtime_drafts[element_id]['memory_token_limit'] == 321


def test_every_workflow_page_mounts_exactly_one_action(workflow_app, fake):
    app = workflow_app
    seen = []

    def check_and_click(expected):
        actions = page_buttons(app)
        assert [item.key for item in actions] == [PAGE_BUTTON], expected
        app.button(key=PAGE_BUTTON).click().run()
        assert not app.exception
        seen.append(fake.service.captures[-1].origin.page)

    check_and_click('Parameters')
    lock_spawn(app)
    check_and_click('Spawn & Colour')
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    button(app, 'Lifecycle & Exposure').click().run()
    assert app.session_state[workflow.STAGE_KEY] == 'Exposure & Lifecycle'
    check_and_click('Lifecycle & Exposure')
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    button(app, 'Execution').click().run()
    check_and_click('Execution')
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.selectbox(key='sim_loop_agent_type').set_value('fixture').run()
    app.button(key='sim_loop_commit_agent_condition_btn').click().run()
    app.button(key='sim_loop_commit_agent_condition_btn').click().run()
    app.button(key='sim_loop_add_flow_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    configure_models(app)
    check_and_click('LLM Models')
    button(app, 'Run').click().run()
    assert app.session_state[workflow.STAGE_KEY] == 'Run'
    check_and_click('Run')
    button(app, 'Layer view').click().run()
    check_and_click('Layer view')
    assert seen == ['Parameters', 'Spawn & Colour', 'Lifecycle & Exposure', 'Execution',
                    'LLM Models', 'Run', 'Layer view']
    # Saving never changes locks, stages or route by itself.
    assert app.session_state['sim_loop_locked'] and app.session_state['llm_locked']
    assert app.session_state['simulation_dashboard_view'] == 'Layer view'
    assert len(fake.service.saves) == len(seen) and len(fake.toasts) == len(seen)
    assert app.session_state[CHECKPOINT_REQUEST_KEY]['status'] == cav.STATUS_COMMITTED


# ---------------------------------------------------------------------------
# Real service round trips across the UI boundary
# ---------------------------------------------------------------------------

from simulation_artifacts import ArtifactRepository  # noqa: E402
from tests.test_dashboard_project_integration import toggle_project_panel  # noqa: E402


def _real_window_app(tmp_path, monkeypatch, counts=None):
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))
    monkeypatch.setenv('SIMULATION_CONTINUATION_STORE_ROOT', str(tmp_path / 'continuation'))

    @st.fragment
    def inline_window(**kwargs):
        if counts is not None:
            counts['window'] = counts.get('window', 0) + 1
        REAL_WINDOW_BODY(**kwargs)

    monkeypatch.setattr(pew, 'element_window', inline_window)
    app = FragmentAppTest.from_file(INTERFACE, default_timeout=45).run()
    app.session_state['simulation_preview_static_chart'] = False
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    for label in ('Add Layer', 'Add Agent Node', 'Add Agent Cluster'):
        button(app, label).click().run()
        assert not app.exception
    return app


def _load_artifact(app, artifact_id):
    toggle_project_panel(app, True)
    app.selectbox(key='artifact_catalog_selector').set_value(artifact_id).run()
    button(app, 'Load artifact').click().run()
    assert not app.exception
    assert app.session_state['last_loaded_artifact_id'] == artifact_id


def test_toolbox_and_design_window_drafts_round_trip_through_a_real_checkpoint(tmp_path, monkeypatch):
    app = _real_window_app(tmp_path, monkeypatch)
    state = app.session_state[PREFIX + 'state']
    agent_id = next(i for i in sorted(state.agent_descriptors) if not i.startswith('cluster'))
    applied_layers = deepcopy(app.session_state['layer_'])
    # Draft B on Layer view: a live toolbox input (formerly form-buffered).
    app.number_input(key=PREFIX + 'cluster_agent_count').set_value(7).run()
    # Draft B in the Design window: a staged runtime field, typed then saved
    # with the window's own button in the same interaction.
    open_element_editor(app, agent_id)
    app.session_state[f'element_settings_view_{agent_id}'] = 'runtime_settings'
    app.run()
    runtime_key = f'preview_element_runtime_memory_token_limit_{agent_id}'
    app.number_input(key=runtime_key).set_value(321)
    app.button(key=WINDOW_BUTTON).click()
    app.run()
    assert not app.exception
    project_id = app.session_state['active_simulation_project_id']
    repo = ArtifactRepository(Path(tmp_path / 'artifacts'))
    (record,) = [r for r in repo.discover(project_id).records if r.schema_version == 2]
    assert pew.window_requested(app.session_state)

    # Change both the applied design and the drafts, then leave the window.
    app.number_input(key=PREFIX + 'cluster_agent_count').set_value(3).run()
    app.number_input(key=runtime_key).set_value(999).run()
    pew.close_element_window(app.session_state)
    app.run()
    button(app, 'Add Agent Node').click().run()
    assert len(app.session_state[PREFIX + 'state'].agent_descriptors) != len(state.agent_descriptors)

    _load_artifact(app, record.artifact_id)
    app.run()
    assert not app.exception
    assert [[n.id for n in layer.nodes] for layer in app.session_state['layer_']] == [[n.id for n in layer.nodes] for layer in applied_layers]
    assert app.session_state[PREFIX + 'cluster_agent_count'] == 7
    assert app.number_input(key=PREFIX + 'cluster_agent_count').value == 7
    assert app.session_state[pew.RUNTIME_DRAFTS_KEY][agent_id]['memory_token_limit'] == 321
    # The Design window reopens on the same element and editor, still editable.
    assert pew.window_requested(app.session_state)
    assert app.session_state['element_settings_selected_element_id'] == agent_id
    assert app.number_input(key=runtime_key).value == 321
    assert not app.number_input(key=runtime_key).disabled
    # Unfinished input never became applied configuration.
    descriptor = app.session_state['agent_descriptors'][agent_id]
    assert descriptor.get('memory_token_limit') != 321


def test_hidden_cluster_child_selection_round_trips_editable(tmp_path, monkeypatch):
    app = _real_window_app(tmp_path, monkeypatch)
    state = app.session_state[PREFIX + 'state']
    layer = state.layer_[0] if isinstance(state.layer_, list) else next(iter(state.layer_.values()))
    cluster_id, children = next(iter(layer.cluster_membership.items()))
    child_id = sorted(children)[0]
    app.multiselect(key=PREFIX + 'hide_clusters').set_value([cluster_id]).run()
    app.button(key=PREFIX + 'hide_clusters_apply').click().run()
    assert not app.exception
    open_element_editor(app, child_id)
    assert app.session_state['element_settings_selected_element_id'] == child_id
    app.button(key=WINDOW_BUTTON).click().run()
    project_id = app.session_state['active_simulation_project_id']
    repo = ArtifactRepository(Path(tmp_path / 'artifacts'))
    (record,) = [r for r in repo.discover(project_id).records if r.schema_version == 2]
    pew.close_element_window(app.session_state)
    app.run()
    button(app, 'Add Layer').click().run()
    _load_artifact(app, record.artifact_id)
    app.run()
    assert not app.exception
    assert app.session_state['element_settings_selected_element_id'] == child_id
    assert pew.window_requested(app.session_state)
    collapsed = app.session_state[PREFIX + 'state'].collapsed_by_layer
    assert any(cluster_id in ids for ids in collapsed.values()), 'cluster stays hidden'


def test_saved_subpage_route_restores_through_reconcile_navigation(workflow_app, tmp_path):
    app = workflow_app
    lock_spawn(app)
    assert app.session_state[workflow.STAGE_KEY] == 'Spawn & Color'
    app.button(key=PAGE_BUTTON).click().run()
    assert not app.exception
    project_id = app.session_state['active_simulation_project_id']
    repo = ArtifactRepository(Path(tmp_path / 'runtime'))
    (record,) = [r for r in repo.discover(project_id).records if r.schema_version == 2]
    button(app, 'Layer view').click().run()
    assert app.session_state['simulation_dashboard_view'] == 'Layer view'
    _load_artifact(app, record.artifact_id)
    app.run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_view'] == 'ABM view'
    assert app.session_state[workflow.STAGE_KEY] == 'Spawn & Color'
    assert workflow.reconcile_navigation(dict(app.session_state.filtered_state)) is False
    assert [item.key for item in page_buttons(app)] == [PAGE_BUTTON]
    assert workflow.checkpoint_origin(dict(app.session_state.filtered_state)) == 'Spawn & Colour'


def test_llm_role_input_typed_then_saved_round_trips_without_credentials(workflow_app, tmp_path):
    from simulation_engine.interface_designs import llm_workspace_view as llm
    from simulation_engine.llm import llm_config_panel_sim_engine as panel

    app = workflow_app
    lock_spawn(app)
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    button(app, 'LLM Models').click().run()
    app.selectbox(key='provider_selectbox_sim_engine_agent_task_planner').set_value('Ollama').run()
    assert not app.exception
    role = next(iter(llm.applicable_role_keys(dict(app.session_state.filtered_state))))
    timeout_key = panel._key('timeout', llm.ROLE_NAMESPACES[role])
    payload_key = panel._state_keys(llm.ROLE_NAMESPACES[role])['payload']
    # The current Ollama default is 300. Save a different, supported value.
    assert app.session_state[payload_key]['timeout'] != 240
    # Typed and saved in one interaction: the payload has not been rebuilt yet.
    app.number_input(key=timeout_key).set_value(240)
    app.button(key=PAGE_BUTTON).click()
    app.run()
    assert not app.exception
    project_id = app.session_state['active_simulation_project_id']
    repo = ArtifactRepository(Path(tmp_path / 'runtime'))
    (record,) = [r for r in repo.discover(project_id).records if r.schema_version == 2]
    text = Path(record.path).read_text()
    assert 'api_key_' not in text and 'apikey' not in text
    # FragmentAppTest keeps only the two fragments this interaction reran
    # (the browser keeps the rest of the page); remount the whole page.
    app.session_state['simulation_dashboard_layout'] = 'Preview'
    app.run()
    app.number_input(key=timeout_key).set_value(60).run()
    assert not app.exception
    app.session_state['simulation_dashboard_layout'] = 'Preview'
    app.run()
    button(app, 'Layer view').click().run()
    _load_artifact(app, record.artifact_id)
    app.run()
    assert not app.exception
    assert app.session_state['simulation_dashboard_view'] == 'LLM Models'
    assert app.session_state[timeout_key] == 240
    assert app.number_input(key=timeout_key).value == 240
    assert not app.session_state['llm_locked']


@pytest.mark.parametrize('field', ['reasoning', 'optional_parameter'])
def test_llm_selector_click_captures_and_restores_latest_widget(workflow_app, tmp_path, field):
    """Native model widgets, real checkpoint service and real restore."""
    app = workflow_app
    lock_spawn(app)
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    button(app, 'LLM Models').click().run()
    app.selectbox(key='provider_selectbox_sim_engine_agent_task_planner').set_value('OpenRouter').run()
    suffix = 'sim_engine_agent_task_planner'
    model = 'nousresearch/hermes-4-405b' if field == 'reasoning' else 'z-ai/glm-5.3'
    app.selectbox(key=f'model_selectbox_{suffix}').set_value(model).run()
    assert not app.exception
    if field == 'reasoning':
        widget = app.selectbox(key=f'reasoning_openrouter_nousresearch_hermes_4_405b_{suffix}')
    else:
        app.selectbox(key=f'reasoning_openrouter_z_ai_glm_5_3_{suffix}').set_value('high').run()
        widget = app.selectbox(key=f'param_openrouter_z_ai_glm_5_3_high_min_p_{suffix}_mode')
    key = widget.key
    changed_value = ('off' if widget.value == 'on' else 'on') if field == 'reasoning' else 'Custom'
    original_value = widget.value
    widget.set_value(changed_value)
    app.button(key=PAGE_BUTTON).click().run()
    assert not app.exception
    repo = ArtifactRepository(tmp_path / 'runtime')
    record, = (r for r in repo.discover(app.session_state['active_simulation_project_id']).records
               if r.schema_version == 2)
    saved = repo.load(record.artifact_id)
    assert saved.payload['authoring']['drafts']['llm_models']['agent.task_planner']['widgets'][key] == changed_value
    # AppTest drops sibling layout widgets after a targeted fragment run.
    app.session_state['simulation_dashboard_layout'] = 'Preview'
    app.run()
    target = app.selectbox(key=key)
    target.set_value(original_value).run()
    app.session_state['simulation_dashboard_layout'] = 'Preview'
    app.run()
    button(app, 'Layer view').click().run()
    _load_artifact(app, record.artifact_id)
    app.run()
    assert not app.exception
    restored = app.selectbox(key=key)
    assert restored.value == changed_value
    assert not app.session_state['llm_locked']
