"""Mounted regressions for route retention across native loop refreshes."""
from copy import deepcopy

from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from tests.test_dashboard_topology_integration import button
from tests.test_dashboard_workflow_integration import advance_to_policies, workflow_app  # noqa: F401
from tests.test_preview_navigation_layout import main_tab, selected


def _headings(app):
    return {item.value for item in (*app.header, *app.subheader)}


def _assert_execution_editor(app):
    assert not app.exception
    assert app.session_state[shell.VIEW_KEY] == 'ABM view'
    assert selected(app) == ('ABM view', 'Execution')
    assert not [radio for radio in app.radio if radio.key == shell.VIEW_KEY]
    assert app.session_state[workflow.STAGE_KEY] == 'Conditional Execution'
    assert main_tab(app, 'Run').disabled == (not app.session_state['sim_loop_locked'])
    assert {'Regular Execution', 'Conditional Flows'} <= _headings(app)
    assert 'System Architecture' not in _headings(app)


def test_native_unlock_retains_route_and_resets_only_the_loop_across_cycles(workflow_app):
    app = workflow_app
    advance_to_policies(app)
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    button(app, 'Execution').click().run()
    _assert_execution_editor(app)
    preserved_keys = (
        *workflow.LOCKS[:-1], 'provider_locked', 'locked_abm_payload',
        'sim_engine_llm_configuration', 'exposure_locked_payload',
        'lifecycle_locked_payload',
    )
    frozen = {key: deepcopy(app.session_state[key]) for key in preserved_keys}
    generation = tuple(app.session_state[key] for key in (
        'active_simulation_project_id', 'active_run_id',
    ))

    for _ in range(3):
        app.button(key='sim_loop_add_tag_btn').click().run()
        app.button(key='lock_sim_loop_btn').click().run()
        assert not app.exception
        assert selected(app) == ('ABM view', 'Execution')
        main_tab(app, 'Run').click().run()
        assert app.session_state[workflow.STAGE_KEY] == 'Run'
        assert selected(app) == ('Run', None)
        assert {'Run controls', 'Live progress', 'Token usage'} <= _headings(app)
        assert app.session_state['locked_execution_plan']
        main_tab(app, 'ABM view').click().run()
        assert selected(app) == ('ABM view', 'Execution')
        app.button(key='unlock_sim_loop_btn').click().run()
        _assert_execution_editor(app)
        assert not app.session_state['sim_loop_locked']
        assert main_tab(app, 'Run').disabled
        assert app.session_state['sim_loop_ordered_tags']
        assert app.session_state['locked_execution_plan'] is None
        assert app.session_state['conditional_execution_rows'] == []
        assert app.session_state['locked_conditional_execution'] == {'flows': []}
        assert app.session_state['locked_decision_point_hooks'] == {}
        assert all(app.session_state[key] == value for key, value in frozen.items())
        assert tuple(app.session_state[key] for key in (
            'active_simulation_project_id', 'active_run_id',
        )) == generation
        app.run()
        _assert_execution_editor(app)


def test_intentional_workspace_choices_survive_full_refresh(workflow_app):
    app = workflow_app
    main_tab(app, 'Layer view').click().run()
    app.run()
    assert not app.exception
    assert selected(app) == ('Layer view', None)
    assert app.session_state[shell.VIEW_KEY] == 'Layer view'
    assert 'System Architecture' in _headings(app)
    main_tab(app, 'ABM view').click().run()
    app.run()
    assert not app.exception
    assert selected(app) == ('ABM view', 'Parameters')
    assert app.session_state[shell.VIEW_KEY] == 'ABM view'
    assert app.session_state[workflow.STAGE_KEY] == 'Parameters'
    assert 'Parameters' in _headings(app)
    assert 'System Architecture' not in _headings(app)


def test_real_generation_replacement_still_discards_retained_navigation():
    payload = {'flows': [{'flow_id': 'restored', 'stages': []}]}
    state = {
        shell.VIEW_KEY: 'ABM view',
        '_dashboard_draft_generation': ('previous-project', 'previous-run'),
        'active_simulation_project_id': 'replacement-project',
        'active_run_id': 'replacement-run',
        '_dashboard_retained_widget_keys': (shell.VIEW_KEY,),
        workflow.STAGE_KEY: 'Conditional Execution',
        'preview_execution_pending': ('stale-action',),
        'locked_conditional_execution': deepcopy(payload),
    }
    shell.reconcile_draft_generation(state)
    assert state[shell.VIEW_KEY] == 'Layer view'
    assert state['_dashboard_retained_widget_keys'] == ()
    assert workflow.STAGE_KEY not in state
    assert 'preview_execution_pending' not in state
    assert state['locked_conditional_execution'] == payload
