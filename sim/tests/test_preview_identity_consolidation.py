"""Mounted Preview saves use disjoint canonical scopes and retain the other draft."""
from copy import deepcopy
import pytest
from tests.test_dashboard_topology_integration import (
    preview, button, open_element_editor, close_element_editor,
)
from simulation_engine.interface_designs import element_settings_card_editor as esc
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte


def field(app, label, kind='text_input'):
    return next(w for w in getattr(app, kind) if w.label == label)


def registry(app, agent):
    return app.session_state[esc.CARD_STATE_REGISTRY_KEY][agent]


def add_profile(app):
    button(app, 'Add variable').click().run()
    field(app, 'Variable name').set_value('age')
    field(app, 'Data type', 'selectbox').set_value('integer').run()
    field(app, 'Integer value', 'number_input').set_value(35)


def agent_identity(preview):
    app, calls = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app, agent)
    button(app, 'Identity').click().run()
    return app, agent, calls


def test_combined_save_is_atomic_scoped_and_keeps_drafts(preview):
    app, agent, calls = agent_identity(preview)
    before = deepcopy(app.session_state['agent_descriptors'])
    add_profile(app)
    field(app, 'Agent role').set_value('resident')
    field(app, 'Public description', 'text_area').set_value('Resident near the river')
    button(app, 'Add direct relationship').click().run()
    field(app, 'Source variable').set_value('age')
    field(app, 'Target variable').set_value('preparedness')
    # Missing mechanism must prevent identity and profile from partially saving.
    count = len(calls)
    button(app, 'Save identity').click().run()
    assert not app.exception
    assert len(app.error) == 1
    assert app.session_state['agent_descriptors'] == before
    assert len(calls) == count
    field(app, 'How the variables influence each other', 'text_area').set_value('Age shapes preparedness.')
    button(app, 'Tasks and outcomes').click().run()
    field(app, 'Task context', 'text_area').set_value('Unfinished task draft')
    button(app, 'Identity').click().run()
    count = len(calls)
    button(app, 'Save identity').click().run()
    assert not app.exception
    assert not app.error
    after = app.session_state['agent_descriptors'][agent]
    assert after['narrative'] == 'Resident near the river'
    assert after['agent_type'] == 'resident'
    assert after['profile'] == {'age': 35}
    assert after['pathways'][0]['mechanism'] == 'Age shapes preparedness.'
    assert after.get('agent_prompt_design') == before[agent].get('agent_prompt_design')
    assert after['memory_token_limit'] == before[agent]['memory_token_limit']
    assert registry(app,agent)['authored_task'] == 'Unfinished task draft'
    assert registry(app,agent)['dirty']
    assert len(calls) == count + 1
    assert sum(w.label == 'Save identity' for w in app.button) == 1
    assert not any(w.label in ('Profile variables','Variable relationships') for w in app.button)
    button(app,'Save identity').click().run()
    assert app.session_state['agent_descriptors'][agent] == after
    assert all(app.session_state['agent_descriptors'][k] == v for k,v in before.items() if k != agent)
    button(app, 'Tasks and outcomes').click().run()
    assert field(app,'Task context','text_area').value == 'Unfinished task draft'


def test_design_save_uses_saved_identity_and_retains_pending_identity(preview):
    app, agent, _ = agent_identity(preview)
    add_profile(app)
    button(app, 'Save identity').click().run()
    assert not app.error
    field(app, 'Integer value','number_input').set_value(99)
    field(app, 'Public description','text_area').set_value('Pending description')
    button(app,'Add direct relationship').click().run()
    field(app,'Source variable').set_value('age')
    # An unfinished relationship must not block the independent design save.
    button(app,'Tasks and outcomes').click().run()
    field(app,'Task context','text_area').set_value('Assess the evidence.')
    button(app,'Add task or question').click().run()
    field(app,'Task or question text','text_area').set_value('What should we do?')
    button(app,'Behaviour instructions').click().run()
    field(app,'Behaviour instructions','text_area').set_value('Use verified evidence.')
    button(app,'Task selection rules').click().run()
    field(app,'Task selection rules','text_area').set_value('Select applicable questions.')
    button(app,'Save agent design').click().run()
    assert not app.exception
    assert not app.error
    canonical = deepcopy(app.session_state['agent_descriptors'][agent])
    assert canonical['profile'] == {'age':35}
    assert canonical['narrative'] != 'Pending description'
    assert canonical.get('pathways') in (None, [])
    assert canonical['agent_prompt_design']['authored_task'] == 'Assess the evidence.'
    assert registry(app,agent)['profile_rows'][0]['value'] == 99
    assert registry(app,agent)['expanded_section'] == esc.AGENT_SECTION_TASK_PLANNER
    close_element_editor(app)
    app.session_state['_simulation_dashboard_layout_override'] = 'Original'
    app.run()
    app.session_state['_simulation_dashboard_layout_override'] = 'Preview'
    app.run()
    open_element_editor(app,agent)
    button(app,'Identity').click().run()
    assert field(app,'Integer value','number_input').value == 99
    assert field(app,'Public description','text_area').value == 'Pending description'
    assert field(app,'Source variable').value == 'age'
    field(app,'Target variable').set_value('risk')
    field(app,'How the variables influence each other','text_area').set_value('Age influences risk.')
    button(app,'Save identity').click().run()
    assert not app.error
    saved = app.session_state['agent_descriptors'][agent]
    assert saved['profile'] == {'age':99}
    assert saved['narrative'] == 'Pending description'
    assert saved['pathways'][0]['target_var'] == 'risk'
    assert saved['agent_prompt_design'] == canonical['agent_prompt_design']
    assert registry(app,agent)['dirty'] is False


@pytest.mark.parametrize('retired', [esc.AGENT_SECTION_PROFILE, esc.AGENT_SECTION_PATHWAYS])
def test_existing_section_routes_migrate_without_losing_drafts(preview, retired):
    app,agent,_ = agent_identity(preview)
    add_profile(app)
    app.run()
    registry(app,agent)['expanded_section'] = retired
    active_key = next(k for k in app.session_state.filtered_state if k.startswith('element_identity_active_') and k.endswith(agent))
    app.session_state[active_key] = False
    app.run()
    assert field(app,'Integer value','number_input').value == 35
    assert sum(w.label == 'Save identity' for w in app.button) == 1
    assert not any(w.label in ('Profile variables','Variable relationships') for w in app.button)
    assert registry(app,agent)['profile_rows'][0]['value'] == 35
    button(app, 'Tasks and outcomes').click().run()
    app.run()
    assert any(w.label == 'Task context' for w in app.text_area)


def test_invalid_profile_and_pending_json_never_partially_commit(preview):
    app,agent,_ = agent_identity(preview)
    before = deepcopy(app.session_state['agent_descriptors'])
    field(app,'Public description','text_area').set_value('Not yet saved')
    button(app,'Save identity').click().run()
    assert len(app.error) == 1
    assert app.session_state['agent_descriptors'] == before
    add_profile(app)
    # Native JSON Apply stays explicit; a pending JSON buffer cannot be silently ignored.
    next(w for w in app.toggle if str(w.key).endswith('profile_advanced_toggle')).set_value(True).run()
    field(app,'Profile JSON','text_area').set_value('{ invalid JSON')
    button(app,'Apply validated JSON').click().run()
    assert len(app.error) == 1
    assert app.session_state['agent_descriptors'] == before
    button(app,'Save identity').click().run()
    assert len(app.error) == 1
    assert app.session_state['agent_descriptors'] == before
    field(app,'Profile JSON','text_area').set_value('{"age": 42}')
    button(app,'Apply validated JSON').click().run()
    button(app,'Save identity').click().run()
    assert not app.exception
    assert not app.error
    assert app.session_state['agent_descriptors'][agent]['profile'] == {'age':42}


def test_child_identity_is_individual_and_cluster_generator_keep_native_fields(preview):
    app,_ = preview
    button(app,'Add Agent Cluster').click().run()
    topology = app.session_state['interface_plotly_topology_state']
    cluster = next(n.id for n in pte.all_nodes(topology) if pte.node_kind(n)==pte.NODE_CLUSTER)
    children = [child.id for child in pte.child_agents_for_cluster(topology, cluster)]
    before = deepcopy(app.session_state['agent_descriptors'])
    open_element_editor(app,children[0])
    button(app,'Identity').click().run()
    add_profile(app)
    button(app,'Save identity').click().run()
    assert not app.error
    assert app.session_state['agent_descriptors'][children[0]]['profile'] == {'age':35}
    assert all(app.session_state['agent_descriptors'][child] == before[child] for child in children[1:])
    open_element_editor(app,cluster)
    button(app,'Shared identity').click().run()
    assert not any(w.label == 'Add variable' for w in app.button)
    field(app,'Shared public description','text_area').set_value('Shared public identity')
    button(app,'Save shared identity').click().run()
    assert all(app.session_state['agent_descriptors'][child]['narrative']=='Shared public identity' for child in children)
    assert app.session_state['agent_descriptors'][children[0]]['profile'] == {'age':35}
    button(app,'Add Generator Node').click().run()
    generator = next(iter(app.session_state['generator_descriptors']))
    open_element_editor(app,generator)
    button(app,'Generator design').click().run()
    assert not any(w.label == 'Add variable' for w in app.button)
    field(app,'Public description','text_area').set_value('Generator identity')
    for label in ('Role', 'When to send', 'Message requirements'):
        field(app, label, 'text_area').set_value(f'Generator {label}.')
    button(app,'Save generator design').click().run()
    assert not app.error
    assert app.session_state['generator_descriptors'][generator]['narrative'] == 'Generator identity'


@pytest.mark.parametrize('kind', ['agent', 'cluster'])
def test_tasks_scroll_contains_editors_and_not_save_actions(kind):
    from tests.test_preview_content_fixes import _cards_app, _button, _state
    app = _cards_app(kind)
    _button(app, 'Open ' + ('Tasks and outcomes' if kind == 'agent' else 'Tasks and behaviour')).click().run()
    _button(app,'Add task or question').click().run()
    field(app,'Task or question text','text_area').set_value('First task')
    _button(app,'Add task or question').click().run()
    rows = _state(app,kind)['authored_item_rows']
    field(app,'Edit task or question','selectbox').set_value(rows[1]['row_id']).run()
    field(app,'Task or question text','text_area').set_value('Second task')
    _button(app,'Move earlier').click().run()
    assert _state(app,kind)['authored_item_rows'][0]['text'] == 'Second task'
    _button(app,'Delete task or question').click().run()
    assert len(_state(app,kind)['authored_item_rows']) == 1
    assert _state(app,kind)['authored_item_rows'][0]['text'] == 'First task'
    field(app,'Response format','selectbox').set_value('catalogue').run()
    _button(app,'Add allowed response').click().run()
    options = len(_state(app,kind)['authored_item_rows'][0]['options'])
    _button(app,'Delete allowed response').click().run()
    assert len(_state(app,kind)['authored_item_rows'][0]['options']) == options - 1
    containers = [node for node in app.get('flex_container') if node.proto.id.endswith('preview_element_tasks_scroll')]
    assert len(containers) == 1
    scroll = containers[0]
    assert any(w.label=='Task context' for w in scroll.text_area)
    assert any(w.label=='Add task or question' for w in scroll.button)
    assert not any(w.label.startswith(('Save ', 'Publish ')) for w in scroll.button)
    assert not app.exception


def test_saved_identity_can_be_clean_before_task_design_exists():
    state = esc._new_agent_state({"age": 30}, None, None, False)
    state["preview_authored_selected"] = "remembered-selection"
    state["preview_option_selected"] = {"remembered-task": 1}
    esc.reconcile_preview_agent_save(
        state, profile={"age":30}, pathways=None, prompt_design=None,
        self_termination_access=False,
    )
    assert state["dirty"] is False
    assert state["preview_authored_selected"] == "remembered-selection"
    assert state["preview_option_selected"] == {"remembered-task":1}
    state["authored_item_rows"] = [{"row_id":"unsaved", "text":""}]
    esc.reconcile_preview_agent_save(
        state, profile={"age":30}, pathways=None, prompt_design=None,
        self_termination_access=False,
    )
    assert state["dirty"] is True
    assert state["authored_item_rows"] == [{"row_id":"unsaved", "text":""}]
