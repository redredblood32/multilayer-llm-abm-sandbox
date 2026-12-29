"""Mounted regressions for the full-width Preview main tab and ABM subtab rows."""
from copy import deepcopy

from streamlit.testing.v1.element_tree import Column

from simulation_engine.interface_designs import dashboard_preview as shell
from simulation_engine.interface_designs import dashboard_workflow_view as workflow
from tests.test_dashboard_topology_integration import button
from tests.test_dashboard_workflow_integration import advance_to_policies, lock_spawn, workflow_app  # noqa: F401

MAIN_KEYS = tuple(workflow.PREFIX + 'main_' + str(index) for index in range(len(workflow.MAIN_ROUTES)))
SUB_KEYS = tuple(workflow.PREFIX + 'nav_' + str(workflow.STAGES.index(stage))
                 for stage in workflow.ABM_STAGES)
SUB_LABELS = ('Parameters', 'Spawn & Colour', 'Lifecycle & Exposure', 'Execution')


def _walk(node, columns=0):
    """Document-order elements with the number of enclosing columns."""
    for child in getattr(node, 'children', {}).values():
        inside = columns + isinstance(child, Column)
        yield child, inside
        yield from _walk(child, inside)


def main_tab(app, label):
    return app.button(key=MAIN_KEYS[workflow.MAIN_ROUTES.index(label)])


def sub_tab(app, label):
    return app.button(key=SUB_KEYS[SUB_LABELS.index(label)])


def main_tabs(app):
    return [item for item in app.button if item.key in MAIN_KEYS]


def sub_tabs(app):
    return [item for item in app.button if item.key in SUB_KEYS]


def selected(app):
    """(selected main tab, selected ABM subtab or None)."""
    main = [item.label for item in main_tabs(app) if item.proto.type == 'primary']
    sub = [item.label for item in sub_tabs(app) if item.proto.type == 'primary']
    assert len(main) == 1 and len(sub) <= 1
    return main[0], (sub[0] if sub else None)


def location(app):
    return [item.value for item in app.caption if str(item.value).startswith('Showing ')]


def headings(app):
    return {item.value for item in (*app.header, *app.subheader)}


def assert_rows_precede_columns(app, *, subtabs):
    assert not app.exception
    order = list(_walk(app.main))
    # The new production path has no Workspace radio; the route is scalar.
    assert not [node for node, _ in order if getattr(node, 'key', None) == shell.VIEW_KEY]
    first_column = next(index for index, (node, _) in enumerate(order) if isinstance(node, Column))
    main = [(index, columns) for index, (node, columns) in enumerate(order)
            if getattr(node, 'key', None) in MAIN_KEYS]
    assert [order[index][0].label for index, _ in main] == list(workflow.MAIN_ROUTES)
    assert all(columns == 0 and index < first_column for index, columns in main)
    sub = [(index, columns) for index, (node, columns) in enumerate(order)
           if getattr(node, 'key', None) in SUB_KEYS]
    if subtabs:
        assert [order[index][0].label for index, _ in sub] == list(SUB_LABELS)
        assert all(columns == 0 and main[-1][0] < index < first_column for index, columns in sub)
    else:
        assert sub == []
    # The retired "Showing …" location line never mounts.
    assert location(app) == []


def test_one_main_row_and_abm_only_subtab_row_precede_the_columns(workflow_app):
    app = workflow_app
    assert_rows_precede_columns(app, subtabs=True)
    assert selected(app) == ('ABM view', 'Parameters')
    main_tab(app, 'Layer view').click().run()
    assert_rows_precede_columns(app, subtabs=False)
    assert selected(app) == ('Layer view', None)
    assert 'System Architecture' in headings(app)


def test_unavailable_tabs_are_disabled_with_native_prerequisite_reasons(workflow_app):
    app = workflow_app
    locks = (*workflow.LOCKS, 'simulation_headless_project_active')
    available = workflow.available_stages(
        {key: app.session_state[key] for key in locks if key in app.session_state})
    assert available == ('Parameters', 'Spawn & Color')
    assert [item.disabled for item in main_tabs(app)] == [False, False, True, True]
    assert [item.disabled for item in sub_tabs(app)] == [False, False, True, True]
    assert main_tab(app, 'LLM Models').proto.help == 'LLM Models opens after ABM Design is locked.'
    assert main_tab(app, 'Run').proto.help == workflow.unavailable_reason('Run')
    assert sub_tab(app, 'Lifecycle & Exposure').proto.help == (
        'Lifecycle & Exposure opens after Spawn & Colour is locked.')
    assert sub_tab(app, 'Execution').proto.help == (
        'Execution opens after Network and ABM Design are locked.')
    assert main_tab(app, 'Layer view').proto.help == '' and sub_tab(app, 'Parameters').proto.help == ''


def test_selection_follows_manual_clicks_and_stays_after_lock(workflow_app):
    app = workflow_app
    lock_spawn(app)
    assert selected(app) == ('ABM view', 'Spawn & Colour')
    sub_tab(app, 'Parameters').click().run()
    assert not app.exception
    assert selected(app) == ('ABM view', 'Parameters')
    sub_tab(app, 'Spawn & Colour').click().run()
    assert selected(app) == ('ABM view', 'Spawn & Colour')
    main_tab(app, 'Layer view').click().run()
    assert not app.exception and sub_tabs(app) == []
    main_tab(app, 'ABM view').click().run()
    assert_rows_precede_columns(app, subtabs=True)
    assert app.session_state[workflow.STAGE_KEY] == 'Spawn & Color'
    assert selected(app) == ('ABM view', 'Spawn & Colour')
    button(app, 'Save DP grid').click().run()
    button(app, 'Lock ABM Design').click().run()
    assert_rows_precede_columns(app, subtabs=True)
    assert selected(app) == ('ABM view', 'Spawn & Colour')
    assert not main_tab(app, 'LLM Models').disabled


def test_drafts_survive_subtab_and_main_navigation(workflow_app):
    app = workflow_app
    draft = (8, 4)
    assert app.selectbox(key='grid_subgrid_size').value != draft
    app.selectbox(key='grid_subgrid_size').set_value(draft).run()
    assert not app.exception
    sub_tab(app, 'Spawn & Colour').click().run()
    sub_tab(app, 'Parameters').click().run()
    assert app.selectbox(key='grid_subgrid_size').value == draft
    main_tab(app, 'Layer view').click().run()
    main_tab(app, 'ABM view').click().run()
    assert not app.exception
    assert app.selectbox(key='grid_subgrid_size').value == draft
    assert selected(app) == ('ABM view', 'Parameters')


def test_loop_lock_run_and_unlock_keep_abm_execution(workflow_app):
    app = workflow_app
    advance_to_policies(app)
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    sub_tab(app, 'Execution').click().run()
    assert selected(app) == ('ABM view', 'Execution')
    assert main_tab(app, 'Run').disabled
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    assert selected(app) == ('ABM view', 'Execution')
    main_tab(app, 'Run').click().run()
    assert_rows_precede_columns(app, subtabs=False)
    assert selected(app) == ('Run', None) and not main_tab(app, 'Run').disabled
    main_tab(app, 'ABM view').click().run()
    assert selected(app) == ('ABM view', 'Execution')
    app.button(key='unlock_sim_loop_btn').click().run()
    assert_rows_precede_columns(app, subtabs=True)
    assert app.session_state[shell.VIEW_KEY] == 'ABM view'
    assert selected(app) == ('ABM view', 'Execution')
    assert main_tab(app, 'Run').disabled
    assert {'Regular Execution', 'Conditional Flows'} <= headings(app)
    app.run()
    assert_rows_precede_columns(app, subtabs=True)
    assert selected(app) == ('ABM view', 'Execution')


def test_full_and_nested_refreshes_on_execution_keep_the_route(workflow_app):
    # Child fragments retain drafts after the shell has mounted the main row;
    # the scalar route is never a widget and survives every refresh scope.
    app = workflow_app
    advance_to_policies(app)
    button(app, 'Lock Exposure Design').click().run()
    button(app, 'Lock Lifecycle Configuration').click().run()
    sub_tab(app, 'Execution').click().run()
    refreshes = (app.run, lambda: app.button(key='sim_loop_add_tag_btn').click().run(), app.run)
    for refresh in refreshes:
        refresh()
        assert_rows_precede_columns(app, subtabs=True)
        assert app.session_state[shell.VIEW_KEY] == 'ABM view'
        assert app.session_state[workflow.ABM_MEMORY_KEY] == 'Conditional Execution'
        assert selected(app) == ('ABM view', 'Execution')
        assert {'Regular Execution', 'Conditional Flows'} <= headings(app)


def test_original_layout_mounts_no_preview_navigation(workflow_app):
    app = workflow_app
    switch_layout(app, 'Original')
    assert not app.exception
    assert main_tabs(app) == [] and sub_tabs(app) == [] and location(app) == []
    switch_layout(app, 'Preview')
    assert_rows_precede_columns(app, subtabs=True)
    assert selected(app) == ('ABM view', 'Parameters')


def test_generation_reset_returns_navigation_to_layer_view():
    payload = {'flows': [{'flow_id': 'restored', 'stages': []}]}
    state = {
        shell.VIEW_KEY: 'ABM view',
        '_dashboard_draft_generation': ('previous-project', 'previous-run'),
        'active_simulation_project_id': 'replacement-project',
        'active_run_id': 'replacement-run',
        '_dashboard_retained_widget_keys': (),
        workflow.STAGE_KEY: 'Conditional Execution',
        workflow.ABM_MEMORY_KEY: 'Conditional Execution',
        SUB_KEYS[3]: False,
        'locked_conditional_execution': deepcopy(payload),
    }
    assert workflow.current_route(state) == ('ABM view', 'Conditional Execution')
    shell.reconcile_draft_generation(state)
    assert workflow.current_route(state) == ('Layer view', None)
    assert workflow.STAGE_KEY not in state and SUB_KEYS[3] not in state
    assert workflow.ABM_MEMORY_KEY not in state
    assert state['locked_conditional_execution'] == payload
    workflow.route(state, 'ABM view')
    workflow.reconcile_navigation(state)
    assert workflow.current_route(state) == ('ABM view', 'Parameters')


def switch_layout(app, layout):
    app.session_state["_simulation_dashboard_layout_override"] = layout
    return app.run()
