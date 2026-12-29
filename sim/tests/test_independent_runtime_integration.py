"""Production UI journey: Execution first, policy edits, save and restore."""
from copy import deepcopy
from tests.test_dashboard_workflow_integration import workflow_app, advance_to_policies  # noqa: F401
from tests.test_dashboard_topology_integration import button
from tests.test_dashboard_project_integration import repository


def test_execution_first_policy_edits_and_partial_artifact_restore(workflow_app):
    app=workflow_app
    advance_to_policies(app)
    button(app,'Execution').click().run()
    assert not app.session_state['lifecycle_locked'] and not app.session_state['exposure_locked']
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.button(key='lock_sim_loop_btn').click().run()
    assert not app.exception and app.session_state['sim_loop_locked']
    order=deepcopy(app.session_state['sim_loop_ordered_tags'])
    keys=('locked_execution_plan','locked_conditional_execution')
    frozen={key:deepcopy(app.session_state[key]) for key in keys}
    assert button(app,'Run').disabled
    button(app,'Lifecycle & Exposure').click().run()
    for label in ('Lifecycle Configuration','Exposure Design'):
        button(app,'Lock '+label).click().run()
        assert not app.exception
        button(app,'Unlock '+label).click().run()
        assert not app.exception and app.session_state['sim_loop_locked']
        assert {key:app.session_state[key] for key in keys}==frozen
    # A draft with locked Execution and unlocked policies must survive the Original save/load path.
    app.session_state["_simulation_dashboard_layout_override"] = 'Original'
    app.run()
    button(app,'Save').click().run()
    assert not app.exception
    record=repository().discover(app.session_state['active_simulation_project_id']).records[-1]
    assert record.status=='draft'
    app.button(key='unlock_sim_loop_btn').click().run()
    assert not app.exception and app.session_state['sim_loop_ordered_tags']==order
    app.selectbox(key='artifact_catalog_selector').set_value(record.artifact_id).run()
    button(app,'Load artifact').click().run()
    assert not app.exception and app.session_state['sim_loop_locked']
    assert not app.session_state['lifecycle_locked'] and not app.session_state['exposure_locked']
    assert {key:app.session_state[key] for key in keys}==frozen
    app.session_state["_simulation_dashboard_layout_override"] = 'Preview'
    app.run()
    button(app,'ABM view').click().run()
    button(app,'Execution').click().run()
    app.button(key='unlock_sim_loop_btn').click().run()
    assert not app.exception and app.session_state['sim_loop_ordered_tags']==order


def test_independent_lock_checkpoint_restores_execution_and_unfinished_flow(workflow_app):
    from simulation_engine.interface_designs import checkpoint_action_view as checkpoint
    app=workflow_app
    advance_to_policies(app)
    button(app,'Execution').click().run()
    app.button(key='sim_loop_add_tag_btn').click().run()
    app.session_state['sim_loop_draft_stages']=[{'agent_type':'fixture','action':'dock_and_send'}]
    app.button(key='lock_sim_loop_btn').click().run()
    frozen=deepcopy(app.session_state['locked_execution_plan'])
    app.button(key=checkpoint.BUTTON_KEYS[checkpoint.SURFACE_PAGE]).click().run()
    assert not app.exception
    saved=next(r for r in repository().discover(app.session_state['active_simulation_project_id']).records if r.schema_version==2)
    assert saved.status=='draft'
    app.button(key='unlock_sim_loop_btn').click().run()
    app.session_state['_simulation_dashboard_layout_override']='Original'
    app.run()
    app.selectbox(key='artifact_catalog_selector').set_value(saved.artifact_id).run()
    button(app,'Load artifact').click().run()
    app.session_state['_simulation_dashboard_layout_override']='Preview'
    app.run()
    assert not app.exception
    assert app.session_state['sim_loop_locked']
    assert not app.session_state['lifecycle_locked'] and not app.session_state['exposure_locked']
    assert app.session_state['locked_execution_plan']==frozen
    assert app.session_state['sim_loop_draft_stages']==[{'agent_type':'fixture','action':'dock_and_send'}]
