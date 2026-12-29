"""Only a caret opens a branch, and every load starts closed.

Real-page tests for the lazy Elements hierarchy check that canvas selections and
additions never open a branch, identity-keyed open state survives
deletions and swaps, a reused layer id starts closed, rolled-back
topology actions keep the branches, and both guarded callbacks ignore
stale queued arguments. Checkpoint restore and network import have
their own tests in their own files.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import dashboard_preview
from tests.test_dashboard_topology_integration import (
    PREFIX, add_cluster, button, caret, layer_caret, open_tree_branch,
    preview, tree_keys,
)
from tests.test_preview_element_workspace import _source_of


def open_branches(preview, element_ids):
    """Open the ancestors of the given elements and return their keys."""
    app, _ = preview
    for element_id in element_ids:
        open_tree_branch(app, element_id)
    return pew.load_expanded(app.session_state)


def select_rows(app):
    return {key for key in tree_keys(app) if key.startswith('preview_element_select_')}


def test_canvas_selection_mounts_nothing_until_a_caret_opens(preview):
    app, _ = preview
    cluster, children, layer_idx = add_cluster(app)
    # add_cluster opens the branch to return the children; close every
    # branch again so the test starts from the loaded, closed state.
    pew.save_expanded(app.session_state, set())
    app.run()
    child = children[0]
    assert pew.load_expanded(app.session_state) == set()

    # A canvas selection with both ancestors closed changes the selection
    # and nothing else: no branch opens, no row mounts, no window.
    app.session_state['interface_plotly_topology_pending_selected_element'] = child
    app.run()
    assert app.session_state['element_settings_selected_element_id'] == child
    assert pew.load_expanded(app.session_state) == set()
    assert not pew.window_requested(app.session_state)
    assert select_rows(app) == set()

    # Opening the layer shows the cluster row but not its children.
    caret(app, layer_caret(app, layer_idx)[1])
    assert f'preview_element_select_{cluster}' in select_rows(app)
    assert f'preview_element_select_{child}' not in select_rows(app)
    # Opening the cluster shows the selected child (highlighted by the
    # selected pair, which the pure row projection carries).
    caret(app, f'preview_element_cluster_toggle_{cluster}')
    assert f'preview_element_select_{child}' in select_rows(app)

    # A second canvas selection moves the highlight without remounting
    # anything else, and a collapsed branch stays closed on reruns.
    other = children[1]
    app.session_state['interface_plotly_topology_pending_selected_element'] = other
    app.run()
    assert app.session_state['element_settings_selected_element_id'] == other
    assert f'preview_element_select_{other}' in select_rows(app)
    caret(app, layer_caret(app, layer_idx)[1])
    app.run()
    assert layer_caret(app, layer_idx)[0] not in pew.load_expanded(app.session_state)
    assert select_rows(app) == set()


def test_add_element_cluster_and_duplicate_select_without_opening(preview):
    app, _ = preview
    agents = set(app.session_state['agent_descriptors'])

    # Adding an element selects it and opens no branch.
    button(app, 'Add Agent Node').click().run()
    added = (set(app.session_state['agent_descriptors']) - agents).pop()
    assert app.session_state['element_settings_selected_element_id'] == added
    assert pew.load_expanded(app.session_state) == set()
    assert select_rows(app) == set()

    # Adding a cluster selects it and still opens nothing.
    button(app, 'Add Agent Cluster').click().run()
    state = app.session_state[PREFIX + 'state']
    cluster = pte_cluster_options(state)
    assert app.session_state['element_settings_selected_element_id'] == cluster
    assert pew.load_expanded(app.session_state) == set()
    assert select_rows(app) == set()

    # Duplicating a layer leaves every branch where it was: the new
    # layer starts closed and nothing else opens.
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([1]).run()
    button(app, 'Duplicate Layers').click().run()
    assert not app.exception
    assert pew.load_expanded(app.session_state) == set()
    assert len(app.session_state['layer_']) == 3


def pte_cluster_options(state):
    from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
    return pte.cluster_options_across_layers(state)[-1]


def test_open_state_survives_middle_delete_and_content_swap(preview):
    app, _ = preview  # layers 1 (two agents) and 2 (empty)
    button(app, 'Add Layer').click().run()  # layer 3
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_tree_branch(app, agent)  # opens layer 1
    caret(app, layer_caret(app, 2)[1])  # opens layer 3
    first_key = layer_caret(app, 0)[0]
    third_key = layer_caret(app, 2)[0]
    assert pew.load_expanded(app.session_state) == {first_key, third_key}

    # Deleting the middle layer keeps the identity-keyed open state.
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([2]).run()
    button(app, 'Remove Layers').click().run()
    assert not app.exception
    assert [layer.layer_id for layer in app.session_state['layer_']] == [1, 3]
    assert pew.load_expanded(app.session_state) == {first_key, third_key}
    assert f'preview_element_select_{agent}' in select_rows(app)

    # Swap Contents exchanges the insides; open state stays with the
    # heading, so the agents stay visible under the open layer 3.
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([1, 3]).run()
    button(app, 'Swap Contents').click().run()
    assert not app.exception
    assert pew.load_expanded(app.session_state) == {first_key, third_key}
    agents = {f'preview_element_select_{element}' for element in app.session_state['agent_descriptors']}
    assert select_rows(app) == agents
    # The open layer 1 heading now holds the (empty) old layer-3 content.


def test_reused_layer_id_after_last_delete_starts_closed(preview):
    app, _ = preview  # layers 1 and 2
    button(app, 'Add Layer').click().run()  # layer 3
    caret(app, layer_caret(app, 2)[1])  # open the last layer
    third_key = layer_caret(app, 2)[0]
    assert third_key in pew.load_expanded(app.session_state)

    # Removing the last layer and adding one reuses its id; the render
    # between the two actions prunes the stale key, so it starts closed.
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([3]).run()
    button(app, 'Remove Layers').click().run()
    app.run()  # a render between the delete and the add applies the prune
    button(app, 'Add Layer').click().run()
    assert not app.exception
    layers = app.session_state['layer_']
    assert [layer.layer_id for layer in layers] == [1, 2, 3]
    assert pew.load_expanded(app.session_state) == set()


def test_failed_topology_action_keeps_open_branches(preview, monkeypatch):
    from simulation_engine.interface_designs.topology_action_transaction import (
        LazyRollbackTransaction,
    )

    app, _ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_keys = open_branches(preview, [agent])
    assert open_keys

    monkeypatch.setattr(
        LazyRollbackTransaction, 'commit', lambda self: False
    )
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([1]).run()
    button(app, 'Duplicate Layers').click().run()
    assert not app.exception
    # The rolled-back action leaves both the topology and the branches.
    assert pew.load_expanded(app.session_state) == open_keys
    assert len(app.session_state['layer_']) == 2
    assert f'preview_element_select_{agent}' in select_rows(app)


def test_window_open_without_run_id_keeps_the_tree_open(preview):
    app, _ = preview
    assert 'active_run_id' not in app.session_state or app.session_state['active_run_id'] is None
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_tree_branch(app, agent)
    layer_key = layer_caret(app, 0)[0]
    assert layer_key in pew.load_expanded(app.session_state)

    def inline_window(**kwargs):
        pass

    with patch.object(pew, 'element_window', inline_window):
        next(
            item for item in app.button
            if str(item.key or '') == f'preview_element_select_{agent}'
        ).click().run()
    assert not app.exception
    assert pew.window_requested(app.session_state) is True
    # Opening the window binds the first run id; the first-run rule
    # keeps the tree (and every draft) exactly where it was.
    assert layer_key in pew.load_expanded(app.session_state)


def test_project_switch_discards_open_state_even_with_shared_layer_ids(preview):
    from tests.test_dashboard_project_integration import open_project_panel, repository

    app, _ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_tree_branch(app, agent)
    first = app.session_state['active_simulation_project_id']
    assert pew.load_expanded(app.session_state)

    created = repository().create_project('Shared-id project')
    open_project_panel(app)
    app.selectbox(key='simulation_project_selector').set_value(created.project_id).run()
    assert not app.exception
    assert app.session_state['active_simulation_project_id'] == created.project_id
    assert pew.load_expanded(app.session_state) == set()

    # The second project grows a layer with the same id 1; opening it
    # must never leak back into the first project or survive a switch.
    button(app, 'Add Layer').click().run()
    button(app, 'Add Agent Node').click().run()
    assert not app.exception
    caret(app, layer_caret(app, 0)[1])
    assert layer_caret(app, 0)[0] in pew.load_expanded(app.session_state)

    # Switch back through the same pending-switch channel the popup
    # selector callback writes (the popup fragment flow itself has
    # pre-existing failures; the channel is the production path).
    app.session_state['pending_simulation_project_switch'] = first
    app.run()
    assert not app.exception
    assert app.session_state['active_simulation_project_id'] == first
    assert pew.load_expanded(app.session_state) == set()
    assert select_rows(app) == set()


# ---------------------------------------------------------------------------
# Guarded callbacks: queued clicks carry the previous render's arguments
# ---------------------------------------------------------------------------


class _Rerun(Exception):
    """Stand-in for the rerun the callbacks request."""


def _row_callback(branches, resolvable):
    """Exec the production row callback with isolated dependencies."""
    calls = []

    def resolve(layer_idx, element_id):
        calls.append(('resolve', int(layer_idx), str(element_id)))
        return {'layer_idx': int(layer_idx)} if (int(layer_idx), str(element_id)) in resolvable else None

    namespace = {
        '_preview_hierarchy_branches': lambda: (dict(branches), set()),
        '_resolve_element_settings_target': resolve,
        '_clear_stale_element_settings_selection': lambda: calls.append(('stale',)),
        '_sync_element_settings_selection_from_picker': lambda *a: calls.append(('sync', *a)),
        'pew': SimpleNamespace(
            open_element_window=lambda *a, **k: calls.append(('window',)),
            PREVIEW_ELEMENTS_FRAGMENT_KEY='simulation_preview_elements',
        ),
        'design_window_routing': SimpleNamespace(
            refresh_app=lambda reason: calls.append(('refresh', reason)),
        ),
        'st': SimpleNamespace(
            session_state={},
            rerun=lambda *a, **k: (_ for _ in ()).throw(_Rerun()),
        ),
    }
    exec(_source_of('_on_preview_element_row_select'), namespace)
    return namespace['_on_preview_element_row_select'], calls


def test_row_callback_ignores_stale_queued_arguments():
    # A deleted layer's key is no longer a source-layer branch key.
    callback, calls = _row_callback({'layer-id:1': 0}, {(0, 'agent-1')})
    with pytest.raises(_Rerun):
        callback('layer-id:2', 'agent-1')
    assert [call[0] for call in calls] == ['stale']

    # A synthetic cross layer also holds agent-3, but its key is
    # never in the source-layer index, so the wrong editor never opens.
    callback, calls = _row_callback({'layer-id:1': 0}, {(0, 'agent-3')})
    with pytest.raises(_Rerun):
        callback('layer-id:9', 'agent-3')
    assert [call[0] for call in calls] == ['stale']

    # A live layer whose element is gone opens nothing either.
    callback, calls = _row_callback({'layer-id:1': 0}, set())
    with pytest.raises(_Rerun):
        callback('layer-id:1', 'removed-agent')
    assert [call[0] for call in calls] == ['resolve', 'stale']

    # The live path still selects, opens the window once and refreshes.
    callback, calls = _row_callback({'layer-id:1': 0}, {(0, 'agent-1')})
    callback('layer-id:1', 'agent-1')
    assert [call[0] for call in calls] == ['resolve', 'sync', 'window', 'refresh']


def _toggle_callback(branches, clusters):
    calls = []

    namespace = {
        '_preview_hierarchy_branches': lambda: (dict(branches), set(clusters)),
        'pew': SimpleNamespace(
            toggle_expanded=lambda state, key: calls.append(('toggle', key)),
            PREVIEW_ELEMENTS_FRAGMENT_KEY='simulation_preview_elements',
        ),
        'st': SimpleNamespace(
            session_state={},
            rerun=lambda *a, **k: (_ for _ in ()).throw(_Rerun()),
        ),
    }
    exec(_source_of('_on_preview_element_branch_toggle'), namespace)
    return namespace['_on_preview_element_branch_toggle'], calls


def test_branch_toggle_ignores_stale_keys():
    branches, clusters = {'layer-id:1': 0}, {'cluster:cluster-1'}

    # A caret of a deleted layer or cluster flips nothing.
    callback, calls = _toggle_callback(branches, clusters)
    for stale_key in ('layer-id:2', 'cluster:cluster-gone'):
        with pytest.raises(_Rerun):
            callback(stale_key)
    assert calls == []

    # Live keys still toggle and rerun only the Elements fragment.
    callback, calls = _toggle_callback(branches, clusters)
    with pytest.raises(_Rerun):
        callback('layer-id:1')
    with pytest.raises(_Rerun):
        callback('cluster:cluster-1')
    assert [call for call in calls] == [
        ('toggle', 'layer-id:1'), ('toggle', 'cluster:cluster-1'),
    ]


def test_run_generation_replacement_discards_expanded_state(preview):
    app, _ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_tree_branch(app, agent)
    assert pew.load_expanded(app.session_state)
    # An ordinary rerun never discards the branches...
    app.run()
    assert pew.load_expanded(app.session_state)
    # ...but a genuine run-generation replacement does. (The first run
    # id is deliberately ignored, so start from a workspace that
    # already has one.)
    project = app.session_state['active_simulation_project_id']
    state = {
        'active_simulation_project_id': project,
        'active_run_id': 'previous-run',
        '_dashboard_draft_generation': (project, 'previous-run'),
        pew.EXPANDED_KEY: {'layer-id:1', 'cluster:cluster-1'},
    }
    dashboard_preview.reconcile_draft_generation(state)
    state['active_run_id'] = 'replaced-run'
    dashboard_preview.reconcile_draft_generation(state)
    assert pew.load_expanded(state) == set()
