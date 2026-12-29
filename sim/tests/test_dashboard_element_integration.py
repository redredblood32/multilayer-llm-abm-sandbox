"""Production editor journeys in Preview, with isolated storage and no dispatch.

The Preview right panel is the Elements hierarchy and the single editor
lives in the full-width design window: journeys select rows through the
hierarchy and drive the window's own navigation, runtime widget keys and
save owners. Every canonical assertion (descriptor payloads, cluster
propagation, identity scoping, CSV atomicity) is retained from the
mounted-picker journeys this replaces.
"""
from copy import deepcopy


from tests.test_dashboard_topology_integration import (
    button,
    close_element_editor,
    open_element_editor,
    preview,
)
from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import preview_element_workspace as pew


def test_preview_runtime_saves_remain_independent_and_cluster_propagates(preview):
    app, calls = preview
    button(app, 'Add Generator Node').click().run()
    assert not app.exception
    generator = next(iter(app.session_state['generator_descriptors']))
    open_element_editor(app, generator)
    next(w for w in app.checkbox if w.label == 'Generator is active').set_value(False)
    app.selectbox(key=f'generator_abm_snapshot_access_{generator}').set_value('all')
    button(app, 'Save generator runtime settings').click().run()
    assert not app.exception
    assert app.session_state['generator_descriptors'][generator]['element_active'] is False
    assert app.session_state['generator_descriptors'][generator]['abm_snapshot_access'] == 'all'
    generator_saved = deepcopy(app.session_state['generator_descriptors'][generator])

    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app, agent)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(1234)
    app.selectbox(key=f'agent_abm_snapshot_access_{agent}').set_value('full')
    assert len([w for w in app.selectbox if w.key == f'agent_abm_snapshot_access_{agent}']) == 1
    assert app.selectbox(key=f'agent_abm_snapshot_access_{agent}').value == 'full'
    button(app, 'Save agent runtime settings').click().run()
    assert not app.exception
    assert app.session_state['agent_descriptors'][agent]['memory_token_limit'] == 1234
    assert app.session_state['agent_descriptors'][agent]['abm_snapshot_access'] == 'full'

    button(app, 'Add Agent Cluster').click().run()
    assert not app.exception
    state = app.session_state['interface_plotly_topology_state']
    cluster = next(n.id for n in pte.all_nodes(state) if pte.node_kind(n) == pte.NODE_CLUSTER)
    children = set(pte.get_layer(state, pte.node_layer_id(pte.node_by_id(state)[cluster])).cluster_membership[cluster])
    open_element_editor(app, cluster)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(4321)
    button(app, 'Save shared runtime settings').click().run()
    assert not app.exception
    assert all(app.session_state['agent_descriptors'][child]['memory_token_limit'] == 4321 for child in children)
    assert app.session_state['agent_descriptors'][agent]['memory_token_limit'] == 1234
    assert app.session_state['generator_descriptors'][generator] == generator_saved


def test_preview_identity_drafts_are_element_scoped_and_save_separately(preview):
    app, calls = preview
    first, second = sorted(app.session_state['agent_descriptors'])
    open_element_editor(app, first)
    button(app, 'Identity').click().run()
    assert not app.exception
    before = deepcopy(app.session_state['agent_descriptors'])
    count = len(calls)
    next(w for w in app.text_area if w.label == 'Public description').set_value('Draft for first Agent').run()
    assert not app.exception
    assert len(calls) == count
    assert app.session_state['agent_descriptors'] == before
    open_element_editor(app, second)
    button(app, 'Identity').click().run()
    assert next(w for w in app.text_area if w.label == 'Public description').value != 'Draft for first Agent'
    open_element_editor(app, first)
    assert next(w for w in app.text_area if w.label == 'Public description').value == 'Draft for first Agent'
    button(app, 'Add variable').click().run()
    next(w for w in app.text_input if w.label == 'Variable name').set_value('review_profile')
    button(app, 'Save identity').click().run()
    assert not app.exception
    assert app.session_state['agent_descriptors'][first]['narrative'] == 'Draft for first Agent'
    assert app.session_state['agent_descriptors'][second] == before[second]


def test_preview_cluster_csv_event_is_atomic_once_and_reports_invalid_data(preview):
    app, _ = preview
    button(app, 'Add Agent Cluster').click().run()
    assert not app.exception
    state = app.session_state['interface_plotly_topology_state']
    cluster = next(n.id for n in pte.all_nodes(state) if pte.node_kind(n) == pte.NODE_CLUSTER)
    children = [n.id for n in pte.child_agents_for_cluster(state, cluster)]
    open_element_editor(app, cluster)

    # Use the exact uploader callback event contract; file chooser behavior is
    # browser-verified separately. The design window body is the mounted
    # once-only processing owner.
    def queue(event_id, content):
        if not app.session_state['active_run_id']:
            app.session_state['active_run_id'] = 'review-csv-run'
        app.session_state['element_settings_cluster_profile_import_events'] = {
            event_id: dict(event_id=event_id, cluster_id=cluster, filename='profiles.csv',
                           content=content, run_id=app.session_state['active_run_id'])}
        app.run()
        assert not app.exception

    queue('valid', b'age,active\n35,true\n42,false\n')
    assert app.session_state['element_settings_cluster_profile_import_events'] == {}
    assert cluster in app.session_state['element_settings_cluster_profile_import_receipts']
    assert all('profile' in app.session_state['agent_descriptors'][child] for child in children), app.session_state['element_settings_cluster_profile_import_receipts']
    profiles = {child: deepcopy(app.session_state['agent_descriptors'][child]['profile']) for child in children}
    assert all(profile in ({'age': 35, 'active': True}, {'age': 42, 'active': False}) for profile in profiles.values())
    assert app.session_state['element_settings_cluster_profile_import_events'] == {}
    receipt = deepcopy(app.session_state['element_settings_cluster_profile_import_receipts'][cluster])
    app.run()
    assert app.session_state['element_settings_cluster_profile_import_receipts'][cluster] == receipt
    assert {child: app.session_state['agent_descriptors'][child]['profile'] for child in children} == profiles
    queue('invalid', b'age,age\n35,42\n')
    assert {child: app.session_state['agent_descriptors'][child]['profile'] for child in children} == profiles
    assert app.session_state['element_settings_cluster_profile_import_receipts'][cluster]['ok'] is False


def test_preview_runtime_staging_never_commits_until_save_and_survives_close(preview):
    app, _ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app, agent)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(43210).run()
    assert not app.exception

    # Staged input is a disposable draft: canonical payloads unchanged.
    assert app.session_state['agent_descriptors'][agent]['memory_token_limit'] != 43210
    assert pew.load_runtime_draft(app.session_state, agent)['memory_token_limit'] == 43210

    # Explicit Close keeps the draft; reopening prefills from it.
    close_element_editor(app)
    open_element_editor(app, agent)
    assert next(w for w in app.number_input if w.label == 'Memory limit (tokens)').value == 43210
    assert app.session_state['agent_descriptors'][agent]['memory_token_limit'] != 43210

    # Only the native runtime Save commits, and it clears the draft.
    button(app, 'Save agent runtime settings').click().run()
    assert not app.exception
    assert app.session_state['agent_descriptors'][agent]['memory_token_limit'] == 43210
    assert pew.load_runtime_draft(app.session_state, agent) == {}


def test_preview_runtime_save_clears_draft_only_after_transaction(preview, monkeypatch):
    app, _ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app, agent)
    next(w for w in app.number_input if w.label == 'Memory limit (tokens)').set_value(777).run()
    assert pew.load_runtime_draft(app.session_state, agent)['memory_token_limit'] == 777

    # The mounted save path must run the native transaction first and
    # clear the staged draft only afterwards (a failed transaction —
    # covered at the seam level — retains the draft because the clear
    # sits behind the successful commit call).
    order = []
    real_save = pte.save_node_settings

    def save_spy(*args, **kwargs):
        order.append('transaction')
        return real_save(*args, **kwargs)

    real_clear = pew.clear_runtime_draft

    def clear_spy(session_state, element_id):
        order.append('clear')
        assert order == ['transaction', 'clear']
        return real_clear(session_state, element_id)

    monkeypatch.setattr(pte, 'save_node_settings', save_spy)
    monkeypatch.setattr(pew, 'clear_runtime_draft', clear_spy)
    button(app, 'Save agent runtime settings').click().run()
    assert not app.exception
    assert order == ['transaction', 'clear']
    assert app.session_state['agent_descriptors'][agent]['memory_token_limit'] == 777
    assert pew.load_runtime_draft(app.session_state, agent) == {}


def test_preview_generator_design_validates_then_persists_all_sections(preview):
    from simulation_engine.interface_designs import contract_builder_helpers as cbh
    from simulation_engine.interface_designs import element_settings_card_editor as esc
    app, _ = preview
    button(app, 'Add Generator Node').click().run()
    generator = next(iter(app.session_state['generator_descriptors']))
    original_agents = deepcopy(app.session_state['agent_descriptors'])
    original_generator = deepcopy(app.session_state['generator_descriptors'][generator])
    open_element_editor(app, generator)
    expected = {
        'role_operational_scope': 'Coordinate visible incident reports.',
        'tool_planning_policy': 'Act when authored thresholds are met.',
        'content_requirements': 'Include evidence, uncertainty and intended action.',
    }
    button(app, 'Generator design').click().run()
    for label, field in [('Role', 'role_operational_scope'),
                         ('When to send', 'tool_planning_policy'),
                         ('Message requirements', 'content_requirements')]:
        next(w for w in app.text_area if w.label == label).set_value(expected[field]).run()
    limit_label = 'Maximum tool tasks per activation'
    next(w for w in app.text_input if w.label == limit_label).set_value('150').run()
    assert app.session_state['generator_descriptors'][generator] == original_generator
    next(w for w in app.checkbox if w.label=='Allow trend tracking').set_value(True).run()
    # An enabled tracker needs a directive; failed saves preserve all drafts.
    for _ in range(2):
        button(app,'Save generator design').click().run()
        assert not app.exception
        assert app.session_state['generator_descriptors'][generator] == original_generator
        assert len(app.error) == 1
    next(w for w in app.text_area if w.label=='Trend tracking directive').set_value('Track incident_count as a numerical trend.')
    next(w for w in app.selectbox if w.label=='Recipient policy').set_value(cbh.GENERATOR_BROADCAST_NEVER)
    button(app,'Save generator design').click().run()
    assert not app.exception
    descriptor = app.session_state['generator_descriptors'][generator]
    saved = descriptor[cbh.BUILDER_STATE_KEY]
    assert all(saved[field] == value for field,value in expected.items())
    assert saved['behaviour_domain_context'] == ''
    assert saved['broadcast_policy'] == cbh.GENERATOR_BROADCAST_NEVER
    assert saved['tracking']['trend'] == {'enabled':True,'directive':'Track incident_count as a numerical trend.'}
    assert saved['tracking']['snapshot'] == {'enabled':False,'directive':''}
    assert '## Trend Tracking' in descriptor['contract']
    assert '## Snapshot Tracking' not in descriptor['contract']
    assert not app.session_state[esc.CARD_STATE_REGISTRY_KEY][generator]['dirty']
    assert saved['max_tool_tasks'] == descriptor['max_tool_tasks'] == 150
    assert next(w for w in app.selectbox if w.label=='Recipient policy').value == cbh.GENERATOR_BROADCAST_NEVER
    assert app.session_state['agent_descriptors'] == original_agents
    saved_contract = descriptor['contract']
    # Runtime saves must preserve the design and other elements.
    button(app,'Generator runtime').click().run()
    for mode,active in [('local',False),('all',True),('none',False)]:
        app.selectbox(key=f'generator_abm_snapshot_access_{generator}').set_value(mode)
        next(w for w in app.checkbox if w.label=='Generator is active').set_value(active)
        button(app,'Save generator runtime settings').click().run()
        assert not app.exception
        current = app.session_state['generator_descriptors'][generator]
        assert current['abm_snapshot_access'] == mode
        assert current['element_active'] is active
        assert current['max_tool_tasks'] == 150
        assert current['contract'] == saved_contract
        assert current[cbh.BUILDER_STATE_KEY] == saved
        assert app.session_state['agent_descriptors'] == original_agents
    close_element_editor(app)
    open_element_editor(app,generator)
    assert app.selectbox(key=f'generator_abm_snapshot_access_{generator}').value == 'none'


def test_preview_pending_generator_edit_survives_runtime_identity_and_close(preview):
    from simulation_engine.interface_designs import element_settings_card_editor as esc
    app,_ = preview
    button(app,'Add Generator Node').click().run()
    generator = next(iter(app.session_state['generator_descriptors']))
    open_element_editor(app,generator)
    before = deepcopy(app.session_state['generator_descriptors'][generator])
    button(app, 'Generator design').click().run()
    next(w for w in app.text_area if w.label == 'Role').set_value('Pending role')
    button(app, 'Generator runtime').click().run()
    button(app, 'Generator design').click().run()
    assert next(w for w in app.text_area if w.label == 'Role').value == 'Pending role'
    assert app.session_state['generator_descriptors'][generator] == before
    next(w for w in app.text_area if w.label=='Role').set_value('Pending before Close')
    # Submit pending browser values along with the actual Close callback owner.
    # The native dialog is tested in-browser; the inline fixture has no Close button.
    app.run()
    close_element_editor(app)
    open_element_editor(app,generator)
    assert next(w for w in app.text_area if w.label=='Role').value == 'Pending before Close'
    assert app.session_state['generator_descriptors'][generator] == before
    assert app.session_state[esc.CARD_STATE_REGISTRY_KEY][generator]['dirty']


def test_preview_agent_save_and_cluster_publish_keep_current_section(preview):
    from simulation_engine.interface_designs import element_settings_card_editor as esc
    app,_ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app,agent)
    button(app,'Identity').click().run()
    button(app,'Add variable').click().run()
    next(w for w in app.text_input if w.label=='Variable name').set_value('review_criterion')
    # A non-empty profile can contain an empty starting text value.
    button(app,'Save identity').click().run()
    button(app,'Tasks and outcomes').click().run()
    next(w for w in app.text_area if w.label=='Task context').set_value('Assess the supplied evidence.')
    button(app,'Add task or question').click().run()
    next(w for w in app.text_area if w.label=='Task or question text').set_value('What does the evidence support?')
    button(app,'Behaviour instructions').click().run()
    next(w for w in app.text_area if w.label=='Behaviour instructions').set_value('Use evidence and identify uncertainty.')
    button(app,'Task selection rules').click().run()
    next(w for w in app.text_area if w.label=='Task selection rules').set_value('Choose the applicable authored question.')
    button(app,'Save agent design').click().run()
    assert not app.exception
    assert not app.error
    state = app.session_state[esc.CARD_STATE_REGISTRY_KEY][agent]
    assert state['expanded_section'] == esc.AGENT_SECTION_TASK_PLANNER
    saved_agent = deepcopy(app.session_state['agent_descriptors'][agent])
    assert saved_agent['agent_prompt_design']['responder_instructions'] == 'Use evidence and identify uncertainty.'
    assert 'review_criterion' in saved_agent['profile']

    button(app,'Add Agent Cluster').click().run()
    topology = app.session_state['interface_plotly_topology_state']
    cluster = next(n.id for n in pte.all_nodes(topology) if pte.node_kind(n)==pte.NODE_CLUSTER)
    children = [n.id for n in pte.child_agents_for_cluster(topology,cluster)]
    profiles = {child:deepcopy(app.session_state['agent_descriptors'][child].get('profile')) for child in children}
    open_element_editor(app,cluster)
    button(app,'Tasks and behaviour').click().run()
    next(w for w in app.text_area if w.label=='Task context').set_value('Assess the shared evidence.')
    button(app,'Add task or question').click().run()
    next(w for w in app.text_area if w.label=='Task or question text').set_value('Which shared finding is supported?')
    next(w for w in app.text_area if w.label=='Behaviour instructions').set_value('Respond using the shared evidence.')
    button(app,'Save tasks and behaviour draft').click().run()
    assert not app.exception
    button(app,'Task selection rules').click().run()
    next(w for w in app.text_area if w.label=='Task selection rules').set_value('Select the supported shared question.')
    button(app,'Save task-selection draft').click().run()
    assert not button(app,'Publish design to child agents').disabled
    button(app,'Publish design to child agents').click().run()
    assert not app.exception
    assert not app.error
    assert app.session_state[esc.CARD_STATE_REGISTRY_KEY][cluster]['expanded_section'] == esc.CLUSTER_SECTION_TASK_PLANNER
    assert all(app.session_state['agent_descriptors'][child]['agent_prompt_design']['responder_instructions']=='Respond using the shared evidence.' for child in children)
    assert {child:app.session_state['agent_descriptors'][child].get('profile') for child in children} == profiles
    assert app.session_state['agent_descriptors'][agent] == saved_agent


def test_preview_agent_validation_is_reported_once_and_preserves_canonical_data(preview):
    app,_ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app,agent)
    before = deepcopy(app.session_state['agent_descriptors'][agent])
    button(app,'Tasks and outcomes').click().run()
    button(app,'Save agent design').click().run()
    assert not app.exception
    assert len(app.error) == 1
    button(app,'Behaviour instructions').click().run()
    assert len(app.error) == 1
    button(app,'Save agent design').click().run()
    assert len(app.error) == 1
    assert not app.exception
    assert app.session_state['agent_descriptors'][agent] == before
