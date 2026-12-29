"""Preview tab hierarchy: four main tabs, four ABM-only subtabs, lock progression.

Pure tests drive the routing helper over plain dictionaries; mounted tests use
the real production page through the Preview layout without any dispatch.
"""
from copy import deepcopy

import pytest

from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from tests.test_dashboard_topology_integration import button
from tests.test_dashboard_workflow_integration import advance_to_policies, lock_spawn, workflow_app  # noqa: F401
from tests.test_preview_navigation_layout import (
    SUB_LABELS, assert_rows_precede_columns, main_tab, selected, sub_tab, switch_layout,
)

VIEW = shell.VIEW_KEY
ABM, LLM, RUN, LAYER = 'ABM view', 'LLM Models', 'Run', 'Layer view'


def _route(state):
    return state.get(VIEW), state.get(workflow.STAGE_KEY)


def _lock(state, key, value=True):
    state[key] = value
    workflow.reconcile_navigation(state)
    return _route(state)


def _fresh():
    state = {'active_simulation_project_id': 'p', VIEW: LAYER}
    workflow.reconcile_navigation(state)
    return state


# --- pure mapping and routing ---------------------------------------------------


def test_display_names_map_onto_unchanged_internal_stages():
    assert workflow.STAGES == ('Parameters', 'Spawn & Color', 'LLM Models',
                               'Exposure & Lifecycle', 'Conditional Execution', 'Run')
    assert workflow.STAGE_KEY == 'preview_workflow_stage' and workflow.VIEW_KEY == VIEW
    assert workflow.MAIN_ROUTES == (LAYER, ABM, LLM, RUN)
    assert tuple(map(workflow.display_name, workflow.ABM_STAGES)) == SUB_LABELS
    assert [workflow.main_route(stage) for stage in workflow.STAGES] == [ABM, ABM, LLM, ABM, ABM, RUN]
    assert workflow.display_name(LLM) == LLM and workflow.display_name(RUN) == RUN


def test_lock_progression_keeps_the_users_main_tab_and_subtab():
    state = _fresh()
    assert _route(state) == (LAYER, 'Parameters')
    for key in (*workflow.LOCKS, 'provider_locked'):
        assert _lock(state, key) == (LAYER, 'Parameters'), key
        frozen = deepcopy(state)
        # Unchanged reruns never move again.
        for _ in range(3):
            assert workflow.reconcile_navigation(state) is False
        assert state == frozen


@pytest.mark.parametrize('first,second', [('exposure_locked', 'lifecycle_locked'),
                                          ('lifecycle_locked', 'exposure_locked')])
def test_both_policy_locks_enable_execution_without_selecting_it(first, second):
    state = _fresh()
    for key in ('is_network_locked', 'grid_lock', 'abm_spawn_design_locked',
                'abm_design_locked', 'llm_locked'):
        _lock(state, key)
    workflow.route(state, 'Exposure & Lifecycle')
    assert _lock(state, first) == (ABM, 'Exposure & Lifecycle')
    assert _lock(state, second) == (ABM, 'Exposure & Lifecycle')
    assert 'Conditional Execution' in workflow.available_stages(state)
    assert state[workflow.ABM_MEMORY_KEY] == 'Exposure & Lifecycle'


def _all_locked():
    state = _fresh()
    for key in workflow.LOCKS:
        _lock(state, key)
    _lock(state, 'provider_locked')
    workflow.route(state, RUN)
    assert _route(state) == (RUN, RUN)
    return state


def test_repeated_loop_lock_and_unlock_alternate_run_and_execution():
    state = _all_locked()
    for _ in range(3):
        assert _lock(state, 'sim_loop_locked', False) == (ABM, 'Conditional Execution')
        assert not workflow.main_route_available(state, RUN)
        assert workflow.reconcile_navigation(state) is False
        assert _lock(state, 'sim_loop_locked', True) == (ABM, 'Conditional Execution')
        assert workflow.main_route_available(state, RUN)
        workflow.route(state, RUN)
    # Unlocking from ABM / Execution (the native control's home) stays put.
    workflow.route(state, ABM)
    assert _route(state) == (ABM, 'Conditional Execution')
    assert _lock(state, 'sim_loop_locked', False) == (ABM, 'Conditional Execution')


def test_abm_reverse_unlocks_clamp_to_next_required_stage_and_its_main_route():
    state = _all_locked()
    # ABM retains its reverse order; Preview models can unlock independently.
    assert not workflow.llm_unlock_blocked(state)
    assert workflow.abm_unlock_blocked(state)
    assert _lock(state, 'sim_loop_locked', False) == (ABM, 'Conditional Execution')
    assert _lock(state, 'lifecycle_locked', False) == (ABM, 'Conditional Execution')
    assert _lock(state, 'exposure_locked', False) == (ABM, 'Conditional Execution')
    assert not workflow.llm_unlock_blocked(state)
    workflow.route(state, LLM)
    assert _lock(state, 'llm_locked', False) == (LLM, LLM)
    _lock(state, 'provider_locked', False)
    assert not workflow.abm_unlock_blocked(state)
    assert _lock(state, 'abm_design_locked', False) == (ABM, 'Spawn & Color')
    assert _lock(state, 'abm_spawn_design_locked', False) == (ABM, 'Spawn & Color')
    assert _lock(state, 'grid_lock', False) == (ABM, 'Spawn & Color')
    assert _lock(state, 'is_network_locked', False) == (ABM, 'Spawn & Color')
    assert not any(state.get(key) for key in workflow.LOCKS)


def test_reverse_unlock_never_leaves_layer_view_and_never_jumps_to_layer():
    state = _all_locked()
    workflow.route(state, LAYER)
    assert _lock(state, 'sim_loop_locked', False) == (LAYER, 'Conditional Execution')
    workflow.route(state, ABM)
    assert _route(state) == (ABM, 'Conditional Execution')
    assert _lock(state, 'lifecycle_locked', False) == (ABM, 'Conditional Execution')


def test_abm_memory_restores_last_or_nearest_earlier_available_subtab():
    state = _all_locked()
    workflow.route(state, 'Exposure & Lifecycle')
    for detour in (LAYER, LLM, RUN, LAYER):
        workflow.route(state, detour)
        assert workflow.reconcile_navigation(state) is False
    # Layer keeps the previous workflow stage (Run) while ABM memory persists.
    assert _route(state) == (LAYER, RUN)
    assert state[workflow.ABM_MEMORY_KEY] == 'Exposure & Lifecycle'
    workflow.route(state, ABM)
    assert _route(state) == (ABM, 'Exposure & Lifecycle')
    # Memory that became unavailable falls back to the nearest earlier subtab.
    memory = {workflow.ABM_MEMORY_KEY: 'Conditional Execution'}
    for locks, expected in (
        (('abm_design_locked', 'llm_locked', 'exposure_locked'), 'Exposure & Lifecycle'),
        (('abm_design_locked',), 'Exposure & Lifecycle'),
        ((), 'Spawn & Color'),
    ):
        assert workflow.remembered_abm_stage({**memory, **dict.fromkeys(locks, True)}) == expected
    assert workflow.remembered_abm_stage({}) == 'Parameters'
    assert workflow.remembered_abm_stage({workflow.ABM_MEMORY_KEY: 'not a stage'}) == 'Parameters'
    assert workflow.remembered_abm_stage({workflow.ABM_MEMORY_KEY: 'Parameters'}) == 'Parameters'


def test_manual_navigation_is_never_overridden_by_reruns():
    state = _all_locked()
    for destination in ('Parameters', 'Spawn & Color', LLM, 'Exposure & Lifecycle', LAYER, RUN):
        workflow.route(state, destination)
        before = deepcopy(state)
        for _ in range(3):
            assert workflow.reconcile_navigation(state) is False
        assert state == before, destination


def test_availability_change_reports_stale_rows_without_moving_the_route():
    state = _all_locked()
    _lock(state, 'sim_loop_locked', False)
    workflow.route(state, 'Exposure & Lifecycle')
    assert workflow.reconcile_navigation(state) is False
    state['exposure_locked'] = False
    assert workflow.reconcile_navigation(state) is False  # Sibling policies do not close Execution
    assert _route(state) == (ABM, 'Exposure & Lifecycle')
    assert workflow.reconcile_navigation(state) is False
    state['exposure_locked'] = True  # Execution remains independently available
    assert workflow.reconcile_navigation(state) is False
    assert _route(state) == (ABM, 'Exposure & Lifecycle')
    state['lifecycle_locked'] = False
    workflow.reconcile_navigation(state)
    state['lifecycle_locked'] = True
    workflow.reconcile_navigation(state)
    workflow.route(state, LAYER)
    state['lifecycle_locked'] = False  # first sibling unlock from Layer: no movement
    assert workflow.reconcile_navigation(state) is False
    assert _route(state) == (LAYER, 'Exposure & Lifecycle')


def test_root_llm_and_run_follow_existing_available_stages_only():
    state = {'is_network_locked': True, 'grid_lock': True}
    assert [workflow.main_route_available(state, item) for item in workflow.MAIN_ROUTES] == [
        True, True, False, False]
    state['abm_design_locked'] = True
    assert workflow.main_route_available(state, LLM) and not workflow.main_route_available(state, RUN)
    # Active runs remain inspectable; a frozen loop alone does not enable Run.
    assert workflow.main_route_available({'simulation_headless_project_active': True}, RUN)
    assert not workflow.main_route_available({'sim_loop_locked': True}, RUN)


def test_unavailable_reasons_use_display_names_without_stage_numbers():
    assert workflow.unavailable_reason(RUN) == (
        'Run opens after Lifecycle, Exposure, Execution, LLM Configuration and the provider are locked.')
    assert 'of 6' not in workflow.unavailable_reason(RUN)
    assert workflow.unavailable_reason('Exposure & Lifecycle') == (
        'Lifecycle & Exposure opens after Spawn & Colour is locked.')


@pytest.mark.parametrize('stage,expected', [
    (LLM, (LLM, LLM)), (RUN, (RUN, RUN)),
    ('Exposure & Lifecycle', (ABM, 'Exposure & Lifecycle')),
])
def test_existing_abm_sessions_migrate_to_the_matching_main_tab(stage, expected):
    state = {key: True for key in workflow.LOCKS}
    state['provider_locked'] = True
    state.update({'active_simulation_project_id': 'p', VIEW: ABM, workflow.STAGE_KEY: stage})
    assert workflow.reconcile_navigation(state) is (expected[0] != ABM)
    assert _route(state) == expected
    # Memory seeds from a valid current ABM substage, otherwise Parameters.
    assert state[workflow.ABM_MEMORY_KEY] == (stage if stage in workflow.ABM_STAGES else 'Parameters')


def test_retired_configuration_route_opens_abm_view():
    state = {'is_network_locked': True, VIEW: 'Configuration'}
    workflow.reconcile_navigation(state)
    assert _route(state) == (ABM, 'Parameters')


def test_route_changes_discard_queued_actions_but_same_route_keeps_them():
    state = _all_locked()
    workflow.route(state, 'Conditional Execution')
    pending = {'preview_execution_pending': ('generation', print, (), {}),
               'preview_abm_pending': {'selected_ids': [1]}}
    state.update(pending)
    workflow.route(state, 'Conditional Execution')
    assert all(key in state for key in pending)
    workflow.route(state, LAYER)
    assert not any(key in state for key in pending)
    state.update(pending)
    workflow.reconcile_navigation(state)  # unchanged rerun keeps a fresh action
    assert all(key in state for key in pending)
    _lock(state, 'sim_loop_locked', False)  # Execution stays selected
    assert all(key in state for key in pending)
    _lock(state, 'lifecycle_locked', False)  # Sibling changes retain Execution and fresh actions
    assert _route(state) == (LAYER, 'Conditional Execution')
    assert all(key in state for key in pending)


def test_genuine_replacement_returns_to_layer_and_clears_ui_memory_only():
    state = _all_locked()
    workflow.route(state, 'Exposure & Lifecycle')
    payload = {'dp_colors': {'dp1': {0: 'red'}}}
    state.update({'_dashboard_draft_generation': ('p', None),
                  '_dashboard_retained_widget_keys': (),
                  'locked_abm_payload': deepcopy(payload),
                  'preview_execution_pending': ('stale',),
                  'active_simulation_project_id': 'replacement'})
    shell.reconcile_draft_generation(state)
    workflow.reconcile_navigation(state)
    assert state[VIEW] == LAYER
    assert state[workflow.ABM_MEMORY_KEY] == 'Parameters'
    assert 'preview_execution_pending' not in state
    assert state['locked_abm_payload'] == payload
    assert all(state[key] for key in workflow.LOCKS)  # canonical locks untouched


def _bound_state(run_id):
    payload = {'flows': [{'flow_id': 'restored', 'stages': []}]}
    state = {key: True for key in workflow.LOCKS}
    state.update({'active_simulation_project_id': 'p', 'active_run_id': run_id,
                  VIEW: ABM, workflow.STAGE_KEY: 'Conditional Execution',
                  '_dashboard_retained_widget_keys': (),
                  'locked_conditional_execution': deepcopy(payload)})
    shell.reconcile_draft_generation(state)
    workflow.reconcile_navigation(state)
    assert _route(state) == (ABM, 'Conditional Execution')
    assert state[workflow.ABM_MEMORY_KEY] == 'Conditional Execution'
    return state, payload


def test_first_run_binding_keeps_manual_route_and_abm_memory():
    state, payload = _bound_state(None)
    state['active_run_id'] = 'first-bound-run'
    for _ in range(2):
        shell.reconcile_draft_generation(state)
        assert workflow.reconcile_navigation(state) is False
        assert _route(state) == (ABM, 'Conditional Execution')
        assert state[workflow.ABM_MEMORY_KEY] == 'Conditional Execution'
    assert state['locked_conditional_execution'] == payload
    # A lock change after binding keeps the manual route as well.
    state['sim_loop_locked'] = False
    workflow.reconcile_navigation(state)
    state['sim_loop_locked'] = True
    assert workflow.reconcile_navigation(state) is False
    assert _route(state) == (ABM, 'Conditional Execution')


@pytest.mark.parametrize('project,run', [('p', 'replacement-run'), ('replacement', 'first-bound-run')])
def test_genuine_run_or_project_replacement_still_returns_to_layer(project, run):
    state, payload = _bound_state('first-bound-run')
    state['active_simulation_project_id'], state['active_run_id'] = project, run
    shell.reconcile_draft_generation(state)
    workflow.reconcile_navigation(state)
    assert state[VIEW] == LAYER
    assert state[workflow.ABM_MEMORY_KEY] == 'Parameters'
    assert state['locked_conditional_execution'] == payload
    assert all(state[key] for key in workflow.LOCKS)
    # Without the shell (pure workflow), a genuine replacement still drops UI memory.
    state.update({VIEW: ABM, workflow.STAGE_KEY: 'Conditional Execution'})
    workflow.reconcile_navigation(state)
    state[workflow.ABM_MEMORY_KEY] = 'Conditional Execution'
    state['active_run_id'] = 'another-run'
    workflow.reconcile_navigation(state)
    assert state[workflow.ABM_MEMORY_KEY] == 'Parameters'
    assert state['locked_conditional_execution'] == payload


# --- mounted production page ------------------------------------------------------

RECORDED = []


def _record(*args):
    RECORDED.append(args)


def _queue_valid_execution_action(app):
    """A queued Execution commit that the native owner would still accept."""
    state = {key: app.session_state[key] for key in (
        'active_simulation_project_id', 'active_run_id', 'locked_grid_size',
        'locked_subgrid_size', 'abm_authoring_mode') if key in app.session_state}
    app.session_state['preview_execution_pending'] = (
        workflow.action_generation(state), _record, ('queued',), {})


@pytest.fixture
def execution_app(workflow_app):
    app = workflow_app
    advance_to_policies(app)
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    sub_tab(app, 'Execution').click().run()
    assert selected(app) == (ABM, 'Execution')
    RECORDED.clear()
    return app


def test_exact_four_main_tabs_and_four_abm_only_subtabs(execution_app):
    app = execution_app
    assert_rows_precede_columns(app, subtabs=True)
    for label, subtabs in ((LLM, False), (LAYER, False), (ABM, True)):
        main_tab(app, label).click().run()
        assert_rows_precede_columns(app, subtabs=subtabs)
        assert selected(app)[0] == label
    # Run is individually disabled (a browser cannot click it) until loop lock.
    assert main_tab(app, RUN).disabled and not main_tab(app, LLM).disabled
    assert main_tab(app, RUN).proto.help == workflow.unavailable_reason(RUN)
    assert selected(app) == (ABM, 'Execution')


def test_stale_valid_execution_action_is_consumed_in_place_but_never_replayed(execution_app):
    app = execution_app
    # Control: on Execution the queued action is valid and runs exactly once.
    _queue_valid_execution_action(app)
    app.run()
    assert not app.exception and RECORDED == [('queued',)]
    app.run()
    assert RECORDED == [('queued',)]
    leave_and_return = (
        lambda: (main_tab(app, LAYER).click().run(), main_tab(app, ABM).click().run()),
        lambda: (main_tab(app, LLM).click().run(), main_tab(app, ABM).click().run()),
        lambda: (sub_tab(app, 'Lifecycle & Exposure').click().run(),
                 sub_tab(app, 'Execution').click().run()),
        lambda: (switch_layout(app, 'Original'),
                 switch_layout(app, 'Preview')),
    )
    for leave in leave_and_return:
        _queue_valid_execution_action(app)
        leave()
        assert not app.exception
        assert selected(app) == (ABM, 'Execution')
        assert 'preview_execution_pending' not in app.session_state
        app.run()
        assert RECORDED == [('queued',)]
    assert not app.session_state['sim_loop_locked']


def test_drafts_survive_main_tabs_and_layout_round_trip(workflow_app):
    app = workflow_app
    draft = (8, 4)
    app.selectbox(key='grid_subgrid_size').set_value(draft).run()
    for label in (LAYER, ABM):
        main_tab(app, label).click().run()
    assert app.selectbox(key='grid_subgrid_size').value == draft
    switch_layout(app, 'Original')
    assert not app.exception
    switch_layout(app, 'Preview')
    assert not app.exception
    assert selected(app) == (ABM, 'Parameters')
    assert app.selectbox(key='grid_subgrid_size').value == draft


def test_mounted_manual_progression_and_saved_values(workflow_app):
    app = workflow_app
    assert selected(app) == (ABM, 'Parameters')
    lock_spawn(app)
    assert selected(app) == (ABM, 'Spawn & Colour')
    positions = deepcopy(app.session_state['abm_spawn_initial_positions'])
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    assert selected(app) == (ABM, 'Spawn & Colour')
    assert_rows_precede_columns(app, subtabs=True)
    app.run()
    assert selected(app) == (ABM, 'Spawn & Colour')
    main_tab(app, LLM).click().run()
    from tests.llm_lock_steps import set_group_provider
    set_group_provider(app, 'agent', 'Ollama')
    button(app, 'Lock Agent LLM Configuration').click().run()
    assert selected(app) == (LLM, None)
    main_tab(app, ABM).click().run()
    sub_tab(app, 'Lifecycle & Exposure').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure')
    button(app, 'Lock Exposure Design').click().run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure')
    assert not sub_tab(app, 'Execution').disabled
    sub_tab(app, 'Execution').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    assert selected(app) == (ABM, 'Execution')
    main_tab(app, RUN).click().run()
    assert not app.button(key='run_simulation_btn').disabled
    # Manual visits never auto-advance and keep the remembered ABM subtab.
    for label, expected in ((LAYER, (LAYER, None)), (LLM, (LLM, None)),
                            (ABM, (ABM, 'Execution')), (RUN, (RUN, None))):
        main_tab(app, label).click().run()
        app.run()
        assert not app.exception and selected(app) == expected, label
    assert app.session_state['abm_spawn_initial_positions'] == positions
    for key in ('locked_abm_payload', 'sim_engine_llm_configuration', 'locked_execution_plan'):
        assert app.session_state[key]
    assert app.session_state[workflow.ABM_MEMORY_KEY] == 'Conditional Execution'


def test_ui_navigation_keys_are_not_artifact_managed():
    from simulation_engine.interface_designs.artifact_adapter import is_artifact_managed_session_key
    for key in (VIEW, workflow.STAGE_KEY, workflow.ABM_MEMORY_KEY, workflow.PREFIX + 'main_0'):
        assert not is_artifact_managed_session_key(key)
        assert not shell.owns_draft_key(key) or key == VIEW


def _enabled(app, label):
    return next(item for item in app.button if item.label == label and not item.disabled)


def test_nested_fragment_unlocks_refresh_unselected_tabs_without_moving(execution_app):
    """Rows mounted above a nested editor fragment follow availability at once.

    The native unlocks below run in their own fragment (fragment-scoped reruns
    in FragmentAppTest); the selected route must not move, but newly closed
    tabs must be disabled with their native prerequisite immediately.
    """
    app = execution_app
    sub_tab(app, 'Lifecycle & Exposure').click().run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure')
    assert not sub_tab(app, 'Execution').disabled
    _enabled(app, 'Unlock Exposure Design').click().run()
    assert not app.exception
    assert not app.session_state['exposure_locked'] and app.session_state['lifecycle_locked']
    assert selected(app) == (ABM, 'Lifecycle & Exposure')
    assert not sub_tab(app, 'Execution').disabled
    assert sub_tab(app, 'Execution').proto.help == ''
    app.run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure') and not sub_tab(app, 'Execution').disabled
    # Unlock the remaining sibling: still no movement.
    _enabled(app, 'Unlock Lifecycle Configuration').click().run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure')
    # Both locks stay on policies; Execution is enabled for a manual visit.
    _enabled(app, 'Lock Lifecycle Configuration').click().run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure') and not sub_tab(app, 'Execution').disabled
    _enabled(app, 'Lock Exposure Design').click().run()
    assert selected(app) == (ABM, 'Lifecycle & Exposure') and not sub_tab(app, 'Execution').disabled
    sub_tab(app, 'Execution').click().run()
    app.run()
    assert selected(app) == (ABM, 'Execution')
    # Loop lock/unlock inside the Execution fragment toggles the Run main tab.
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    assert selected(app) == (ABM, 'Execution') and not main_tab(app, RUN).disabled
    app.button(key='unlock_sim_loop_btn').click().run()
    assert selected(app) == (ABM, 'Execution') and main_tab(app, RUN).disabled
    assert main_tab(app, RUN).proto.help == workflow.unavailable_reason(RUN)


def test_nested_abm_unlock_disables_unselected_llm_main_tab(workflow_app):
    app = workflow_app
    lock_spawn(app)
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    assert selected(app) == (ABM, 'Spawn & Colour')
    assert selected(app) == (ABM, 'Spawn & Colour') and not main_tab(app, LLM).disabled
    _enabled(app, 'Unlock ABM Design').click().run()
    assert not app.exception and not app.session_state['abm_design_locked']
    assert selected(app) == (ABM, 'Spawn & Colour')
    assert main_tab(app, LLM).disabled
    assert main_tab(app, LLM).proto.help == 'LLM Models opens after ABM Design is locked.'
    app.run()
    assert selected(app) == (ABM, 'Spawn & Colour') and main_tab(app, LLM).disabled


def _status_probe_editor(*, navigation, synchronize, workflow_stage=None):
    """A nested owner polling an injected durable-status source."""
    import streamlit as st
    synchronize()
    st.caption('Read only' if st.session_state.get('simulation_headless_project_active')
               else 'Editable')
    st.button('Poll native ownership', key='status_probe_poll')


def test_nested_native_status_refresh_updates_run_tab_without_lock_changes(tmp_path, monkeypatch):
    """Availability can change inside synchronize(), before any native lock moves."""
    import streamlit as st
    from tests.fragment_app_test import FragmentAppTest
    from simulation_engine.interface_designs import abm_workspace_view as abm
    # Replace just the child editor for a focused injected-owner contract test.
    # The production shell, route reconciliation, sync and tab renderers run.
    monkeypatch.setattr(abm, 'render_abm_workspace',
                        st.fragment(key='status_probe_editor')(_status_probe_editor))
    source = tmp_path / 'status_probe.py'
    source.write_text('''import streamlit as st
from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
st.session_state.setdefault(shell.LAYOUT_KEY, 'Preview')
st.session_state.setdefault(shell.VIEW_KEY, 'ABM view')
st.session_state.setdefault(workflow.STAGE_KEY, 'Parameters')
st.session_state.setdefault('active_simulation_project_id', 'status-project')
st.session_state.setdefault('active_run_id', 'status-run')
st.session_state.setdefault('status_probe_backend', 'idle')
st.session_state.setdefault('agent_descriptors', {'a': {'agent_type': 'Citizen'}})
st.session_state['status_probe_full_runs'] = st.session_state.get('status_probe_full_runs', 0) + 1
def synchronize():
    # Native ownership checks map active and unavailable reports to read-only.
    st.session_state['simulation_headless_project_active'] = st.session_state['status_probe_backend'] != 'idle'
def render_workflow():
    workflow.render_workflow(synchronize=synchronize, execution_content=lambda: None,
                             run_view=lambda: st.write('Native Run placeholder'))
shell.render_layout_selector()
shell.render_preview(toolbox=lambda: None, architecture=lambda: None,
    element=lambda: None, configuration=lambda: None, upstream_signature=lambda: (),
    workflow_view=render_workflow)
''')
    app = FragmentAppTest.from_file(source).run()
    assert not app.exception
    assert selected(app) == (ABM, 'Parameters') and main_tab(app, RUN).disabled
    canonical = deepcopy(app.session_state['agent_descriptors'])
    locks = workflow.lock_signature({})
    for status in ('active', 'idle', 'unavailable', 'idle'):
        before = app.session_state['status_probe_full_runs']
        app.session_state['status_probe_backend'] = status
        app.button(key='status_probe_poll').click().run()
        assert not app.exception
        assert app.session_state['simulation_headless_project_active'] == (status != 'idle')
        assert main_tab(app, RUN).disabled == (status == 'idle')
        assert selected(app) == (ABM, 'Parameters')
        assert app.session_state[workflow.ABM_MEMORY_KEY] == 'Parameters'
        assert app.session_state['agent_descriptors'] == canonical
        assert workflow.lock_signature({key: app.session_state[key] for key in workflow.LOCKS
                                        if key in app.session_state}) == locks
        assert app.session_state['status_probe_full_runs'] == before + 1
        # A repeated poll with unchanged status stays in its nested fragment.
        app.button(key='status_probe_poll').click().run()
        assert app.session_state['status_probe_full_runs'] == before + 1
        assert selected(app) == (ABM, 'Parameters')
