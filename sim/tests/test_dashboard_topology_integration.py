"""Exercise the actual production page through its opt-in Preview route."""
from copy import deepcopy
from pathlib import Path

import pytest
import streamlit as st

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import preview_element_workspace as pew
from simulation_engine.interface_designs import topology_canvas_view as canvas
from tests.fragment_app_test import FragmentAppTest
from tests.test_toolbox_data_flow_parity import canonical_toolbox_snapshot

INTERFACE = Path(__file__).resolve().parents[1] / 'simulation_engine/interface_designs/interface_v0.0004_1.py'
PREFIX = 'interface_plotly_topology_'


def button(app, label):
    return next(item for item in app.button if item.label == label)


def hierarchy_row(app, element_id):
    """The one hierarchy row button for an element in the Preview tree."""
    return next(item for item in app.button
                if str(item.key or '') == f'preview_element_select_{element_id}')


def layer_caret(app, layer_idx):
    """Return one layer's open/closed key and its caret button key."""
    branch_key = pew.layer_branch_keys(app.session_state['layer_'])[layer_idx]
    return branch_key, f'preview_element_layer_toggle_{branch_key.partition(":")[2]}'


def open_tree_branch(app, element_id):
    """Open the closed layer and cluster carets above one element's row.

    Hierarchy branches start closed, so a row mounts only after its layer
    (and parent cluster, if any) is opened, as a user would.
    """
    for layer_idx, layer in enumerate(app.session_state['layer_']):
        if element_id not in {str(node.id) for node in layer.nodes}:
            continue
        keys = [layer_caret(app, layer_idx)]
        for cluster_id, child_ids in (getattr(layer, 'cluster_membership', {}) or {}).items():
            if element_id in {str(child) for child in child_ids}:
                keys.append((f'cluster:{cluster_id}', f'preview_element_cluster_toggle_{cluster_id}'))
        for node_key, button_key in keys:
            if node_key not in pew.load_expanded(app.session_state):
                app.button(key=button_key).click().run()
                assert not app.exception
        return


def open_element_editor(app, element_id):
    """Select an element in the Elements hierarchy and open its window.

    AppTest cannot parse the native dialog tree, so the shared fixture
    renders the production window body inline; the modal wrapper itself
    is browser-verified. Close/collapse behaviour is driven through the
    same session flags the real Close button sets.
    """
    open_tree_branch(app, element_id)
    hierarchy_row(app, element_id).click().run()
    assert not app.exception


def close_element_editor(app):
    """Explicit Close: same flag the dialog's Close button sets."""
    pew.close_element_window(app.session_state)
    app.run()
    assert not app.exception
    assert not pew.window_requested(app.session_state)


@pytest.fixture
def preview(tmp_path, monkeypatch):
    # Native toast and dialog deltas collide in AppTest's event tree parser.
    monkeypatch.setattr(st, 'toast', lambda *a, **k: None)
    monkeypatch.setenv('PRE_SIMULATION_PROJECT_ROOT', str(tmp_path / 'projects'))
    monkeypatch.setenv('SIMULATION_ARTIFACT_RUNTIME_ROOT', str(tmp_path / 'artifacts'))
    calls = []
    render = canvas.render_topology_chart

    def counted(*args, **kwargs):
        calls.append(1)
        return render(*args, **kwargs)

    monkeypatch.setattr(canvas, 'render_topology_chart', counted)

    # Inline stand-in for the native dialog wrapper: the production
    # window body (navigation, panels, runtime keys, save owners) renders
    # inside a fragment — like the real dialog scope — so editor typing
    # does not rebuild the canvas. AppTest cannot parse the native modal
    # tree; the wrapper itself is browser-verified.
    @st.fragment
    def inline_element_window(*, context, render_content, on_close):
        info = context() or {}
        st.caption(f"{info.get('type', '')} · {info.get('element_id', '')}")
        render_content(st.container(), st.container())

    monkeypatch.setattr(pew, 'element_window', inline_element_window)

    app = FragmentAppTest.from_file(INTERFACE, default_timeout=30).run()
    # This suite counts the existing interactive canvas; static mode has its
    # own production-page integration coverage.
    app.session_state['simulation_preview_static_chart'] = False
    app.run()
    for label in ('Add Layer', 'Add Agent Node', 'Add Agent Node', 'Add Layer'):
        button(app, label).click().run()
        assert not app.exception
    return app, calls


def snapshot(app):
    return canonical_toolbox_snapshot(deepcopy(app.session_state[PREFIX + 'state']))


def test_canvas_rebuild_copies_the_authoritative_pathways_once_per_agent(preview):
    app, _ = preview
    copied = []

    class Pathways(list):
        def __deepcopy__(self, memo):
            copied.append(self[0]['name'])
            return Pathways(deepcopy(list(self), memo))

    source = app.session_state['layer_'][0]
    descriptors = app.session_state['agent_descriptors']
    first, second = sorted(descriptors)
    shared_input = Pathways([{'name': 'current', 'values': [1]}])
    descriptors[first]['pathways'] = Pathways([{'name': 'superseded'}])
    source.node_form[first]['pathways'] = shared_input
    # A legacy descriptor-only agent may alias another agent's form.
    descriptors[second]['pathways'] = shared_input
    source.node_form[second].pop('pathways', None)

    app.run()
    assert not app.exception
    assert copied == ['current', 'current']
    canvas = app.session_state[PREFIX + 'state']
    first_paths = canvas.agent_descriptors[first]['pathways']
    second_paths = canvas.agent_descriptors[second]['pathways']
    assert first_paths is canvas.layer_[0].node_form[first]['pathways']
    assert second_paths is canvas.layer_[0].node_form[second]['pathways']
    first_paths[0]['values'].append(2)
    assert second_paths == shared_input == [{'name': 'current', 'values': [1]}]
    shared_input[0]['values'].clear()
    assert second_paths[0]['values'] == [1]
    assert descriptors[first]['pathways'] == [{'name': 'superseded'}]


def test_preview_staging_is_local_and_commits_refresh_once(preview):
    app, calls = preview
    state = app.session_state[PREFIX + 'state']
    source, target = sorted(state.agent_descriptors)
    before = snapshot(app)
    count = len(calls)
    for suffix, value in (
        ('visible_layers_widget', [1]),
        ('edge_sources', [source]),
        ('edge_targets', [target]),
        ('remove_elements', [target]),
        ('layer_action_layers', [1]),
    ):
        app.multiselect(key=PREFIX + suffix).set_value(value).run()
        assert not app.exception
        assert len(calls) == count, suffix
        assert snapshot(app) == before, suffix
    button(app, 'Add Directed Edges').click().run()
    assert not app.exception
    assert len(calls) == count + 1
    assert pte.edge_exists(app.session_state[PREFIX + 'state'], source, target)
    count = len(calls)
    app.multiselect(key=PREFIX + 'remove_edges').set_value([f'{source}->{target}']).run()
    assert len(calls) == count
    button(app, 'Remove Selected Edges').click().run()
    assert not app.exception
    assert len(calls) == count + 1
    assert not pte.edge_exists(app.session_state[PREFIX + 'state'], source, target)


def test_layer_selection_work_and_duplicate_rebuild(preview):
    from tests.test_dashboard_project_integration import count_calls

    app, canvas = preview
    targets = {
        (INTERFACE.name, '<module>'): 'app',
        (INTERFACE.name, '_render_embedded_plotly_layer_actions'): 'selector',
        (INTERFACE.name, '_render_preview_element_hierarchy_card'): 'elements',
        ('cross_layer_plotly_editor.py', 'normalize_topology_editor_state'): 'normalize',
        ('cross_layer_plotly_editor.py', 'duplicate_layers'): 'duplicate',
        ('topology_action_transaction.py', 'begin'): 'snapshot',
        ('dashboard_transition_view.py', 'signal_replacement'): 'bridge',
    }
    before = len(canvas)
    for selected in ([1], [1, 2], [], [2]):
        with count_calls(targets) as calls:
            app.multiselect(key=PREFIX + 'layer_action_layers').set_value(selected).run()
        assert not app.exception
        assert calls == {name: int(name == 'selector') for name in targets.values()}
        assert button(app, 'Duplicate Layers').disabled == (not selected)
        assert len(canvas) == before
    with count_calls(targets) as calls:
        button(app, 'Duplicate Layers').click().run()
    assert not app.exception
    assert calls['app'] == calls['snapshot'] == calls['duplicate'] == calls['elements'] == 1
    assert calls['bridge'] == 2
    assert len(canvas) == before + 1
    assert len(app.session_state[PREFIX + 'state'].layer_) == 3


def test_preview_visibility_remains_available_when_network_locked(preview):
    app, calls = preview
    app.session_state['is_network_locked'] = True
    app.run()
    # A new Network lock advances to Parameters; return for topology inspection.
    button(app, 'Layer view').click().run()
    assert app.session_state['simulation_dashboard_view'] == 'Layer view'
    assert button(app, 'Add Agent Node').disabled
    assert button(app, 'Add Generator Node').disabled
    app.multiselect(key=PREFIX + 'visible_layers_widget').set_value([1]).run()
    assert not button(app, 'Apply Visible Layers').disabled
    count = len(calls)
    button(app, 'Apply Visible Layers').click().run()
    assert not app.exception
    assert len(calls) == count + 1
    assert app.session_state[PREFIX + 'state'].visible_layer_ids == {1}


# ---------------------------------------------------------------------------
# Elements hierarchy: caret clicks rerun only the named Elements fragment
# ---------------------------------------------------------------------------


@pytest.fixture
def renders(monkeypatch):
    """Count parent, Elements, chart, normalization and commit work.

    Every wrapped function is looked up through its module at call time,
    including bare-name calls inside ``pte``, so the counts cover the
    production page without patching it.
    """
    from simulation_engine.interface_designs import dashboard_preview
    from simulation_engine.interface_designs.topology_action_transaction import LazyRollbackTransaction

    counts = {}

    def count(owner, name, label):
        original = getattr(owner, name)
        counts[label] = 0

        def counted(*args, **kwargs):
            counts[label] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    count(dashboard_preview, '_consume_route_intent', 'parent_workspace')
    count(pew, 'render_hierarchy_panel', 'elements')
    count(pew, 'element_window', 'window')
    count(pte, 'build_topology_figure', 'chart_builds')
    count(pte, 'build_camera_persistent_plotly_html', 'chart_html_builds')
    count(pte, 'normalize_topology_editor_state', 'normalizations')
    count(LazyRollbackTransaction, 'commit', 'structural_commits')
    return counts


def add_cluster(app):
    button(app, 'Add Agent Cluster').click().run()
    assert not app.exception
    state = app.session_state[PREFIX + 'state']
    cluster = pte.cluster_options_across_layers(state)[-1]
    children = sorted(pte.get_layer(state, pte.cluster_layer_id_map(state)[cluster]).cluster_membership[cluster])
    layer_idx = next(index for index, layer in enumerate(app.session_state['layer_'])
                     if cluster in {str(node.id) for node in layer.nodes})
    # Branches start closed: open the new cluster so its children mount.
    open_tree_branch(app, children[0])
    return cluster, children, layer_idx


def tree_keys(app):
    return {str(item.key) for item in app.button if str(item.key or '').startswith('preview_element_')}


def presentation_state(app):
    """Everything a caret click must leave untouched."""
    session = app.session_state
    state = session[PREFIX + 'state']
    return {
        'topology': snapshot(app),
        # Native flow objects compare by identity; compare their payloads.
        'layers': [(layer.layer_id, [deepcopy(node.asdict()) for node in layer.nodes],
                    [deepcopy(edge.asdict()) for edge in layer.edges]) for layer in session['layer_']],
        'selection': (session['element_settings_selected_layer_idx'], session['element_settings_selected_element_id']),
        'canvas_selection': state.selected_element_id,
        'visible_layers': set(state.visible_layer_ids),
        'canvas_hidden': deepcopy(state.collapsed_by_layer),
        'window': pew.window_requested(session),
        'drafts': deepcopy(session[pew.RUNTIME_DRAFTS_KEY]) if pew.RUNTIME_DRAFTS_KEY in session else None,
        'receipts': [deepcopy(session[key]) if key in session else None
                     for key in ('element_settings_save_receipts', 'element_identity_save_receipts')],
    }


def caret(app, key):
    """Click one caret and return the work it caused."""
    app.button(key=key).click().run()
    assert not app.exception


def test_caret_reruns_only_elements_and_preserves_presentation_state(preview, renders):
    app, calls = preview
    cluster, children, layer_idx = add_cluster(app)
    open_element_editor(app, children[0])
    pew.stage_runtime_input(app.session_state, children[0], 'memory_token_limit', 4321)
    app.session_state['element_settings_save_receipts'] = {children[0]: 'saved-fingerprint'}
    app.run()
    before = presentation_state(app)
    assert before['window'] is True
    opened = pew.load_expanded(app.session_state)
    assert {layer_caret(app, layer_idx)[0], f'cluster:{cluster}'} <= opened
    for key in (f'preview_element_cluster_toggle_{cluster}', layer_caret(app, layer_idx)[1],
                layer_caret(app, layer_idx)[1], f'preview_element_cluster_toggle_{cluster}'):
        for label in renders:
            renders[label] = 0
        charts = len(calls)
        caret(app, key)
        assert renders == {'parent_workspace': 0, 'elements': 1, 'window': 0, 'chart_builds': 0,
                           'chart_html_builds': 0, 'normalizations': 0, 'structural_commits': 0}, key
        assert len(calls) == charts, key
        assert presentation_state(app) == before, key
    assert pew.load_expanded(app.session_state) == opened
    # Every child row is back after the matching expand clicks.
    assert {f'preview_element_select_{child}' for child in children} <= tree_keys(app)


def test_nested_cluster_collapse_survives_layer_reopen_and_unrelated_reruns(preview, renders):
    app, _ = preview
    cluster, children, layer_idx = add_cluster(app)
    child_rows = {f'preview_element_select_{child}' for child in children}
    caret(app, f'preview_element_cluster_toggle_{cluster}')
    assert not child_rows & tree_keys(app)
    caret(app, layer_caret(app, layer_idx)[1])
    assert f'preview_element_select_{cluster}' not in tree_keys(app)
    caret(app, layer_caret(app, layer_idx)[1])
    assert f'preview_element_select_{cluster}' in tree_keys(app)
    assert not child_rows & tree_keys(app)
    # An unrelated parent-fragment rerun and a full-app rerun keep it closed.
    app.multiselect(key=PREFIX + 'visible_layers_widget').set_value([1]).run()
    app.run()
    assert not app.exception
    expanded = pew.load_expanded(app.session_state)
    assert layer_caret(app, layer_idx)[0] in expanded and f'cluster:{cluster}' not in expanded
    assert f'preview_element_select_{cluster}' in tree_keys(app)
    assert not child_rows & tree_keys(app)


def test_hidden_agent_row_opens_editor_without_expanding_canvas_cluster(preview, renders):
    app, _ = preview
    cluster, children, _ = add_cluster(app)
    widget = app.multiselect(key=PREFIX + 'hide_clusters')
    widget.set_value([cluster]).run()
    button(app, 'Apply').click().run()
    assert not app.exception
    state = app.session_state[PREFIX + 'state']
    assert children[0] not in pte.visible_node_ids(state)
    hidden = deepcopy(state.collapsed_by_layer)
    open_element_editor(app, children[0])
    state = app.session_state[PREFIX + 'state']
    assert app.session_state['element_settings_selected_element_id'] == children[0]
    assert pew.window_requested(app.session_state)
    assert renders['window'] == 1
    assert state.collapsed_by_layer == hidden
    assert children[0] not in pte.visible_node_ids(state)


def test_same_row_reopens_window_with_one_full_rerun(preview, renders):
    app, _ = preview
    agent = sorted(app.session_state['agent_descriptors'])[0]
    open_element_editor(app, agent)
    assert renders['window'] == 1
    close_element_editor(app)
    for label in renders:
        renders[label] = 0
    open_element_editor(app, agent)
    assert pew.window_requested(app.session_state)
    assert app.session_state['element_settings_selected_element_id'] == agent
    # One full-app rerun: the parent workspace, Elements and window each render once.
    assert (renders['parent_workspace'], renders['elements'], renders['window']) == (1, 1, 1)
    assert renders['structural_commits'] == 0


def test_stale_row_refreshes_elements_without_opening_wrong_editor(preview, renders):
    app, _ = preview
    first, second = sorted(app.session_state['agent_descriptors'])
    open_element_editor(app, first)
    close_element_editor(app)
    stale_row = hierarchy_row(app, second)
    # The canonical layer loses the element after the tree was rendered.
    layer = next(layer for layer in app.session_state['layer_']
                 if second in {str(node.id) for node in layer.nodes})
    layer.nodes = [node for node in layer.nodes if str(node.id) != second]
    for label in renders:
        renders[label] = 0
    stale_row.click().run()
    assert not app.exception
    assert not pew.window_requested(app.session_state)
    assert app.session_state['element_settings_selected_element_id'] == first
    assert renders['window'] == 0
    assert (renders['parent_workspace'], renders['elements']) == (0, 1)
    assert f'preview_element_select_{second}' not in tree_keys(app)


def test_elements_use_stored_layer_ids_after_delete_and_add(preview):
    app, _ = preview  # starts with layers 1 and 2
    button(app, 'Add Layer').click().run()
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([2]).run()
    button(app, 'Remove Layers').click().run()
    button(app, 'Add Layer').click().run()
    app.selectbox(key=PREFIX + 'add_layer_target').set_value(4).run()
    button(app, 'Add Agent Node').click().run()
    assert not app.exception

    layers = app.session_state['layer_']
    assert [layer.layer_id for layer in layers] == [1, 3, 4]
    for idx, layer in enumerate(layers):
        heading = app.button(key=layer_caret(app, idx)[1]).label
        assert heading.split(maxsplit=1)[1] == f'Layer {layer.layer_id}'

    agent = layers[2].nodes[0].id
    open_element_editor(app, layers[0].nodes[0].id)
    close_element_editor(app)
    open_element_editor(app, agent)
    assert pew.window_requested(app.session_state)
    assert app.session_state['element_settings_selected_layer_idx'] == 2
    assert app.session_state['element_settings_selected_element_id'] == agent
    assert app.session_state[PREFIX + 'state'].active_layer_id == 4


def test_structural_edits_and_project_replacement_refresh_the_tree(preview, renders):
    from tests.test_dashboard_project_integration import open_project_panel, repository

    app, _ = preview
    agents = set(app.session_state['agent_descriptors'])
    button(app, 'Add Agent Node').click().run()
    added = (set(app.session_state['agent_descriptors']) - agents).pop()
    # Adding selects the new element but no longer opens its branch.
    open_tree_branch(app, added)
    assert f'preview_element_select_{added}' in tree_keys(app)

    layer_count = len(app.session_state['layer_'])
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([1]).run()
    button(app, 'Duplicate Layers').click().run()
    assert not app.exception
    assert len(app.session_state['layer_']) == layer_count + 1
    assert f'preview_element_layer_toggle_{layer_count}' in tree_keys(app)

    app.multiselect(key=PREFIX + 'remove_elements').set_value([added]).run()
    button(app, 'Remove Selected Elements').click().run()
    assert not app.exception
    assert f'preview_element_select_{added}' not in tree_keys(app)

    agent = sorted(app.session_state['agent_descriptors'])[0]
    state = app.session_state[PREFIX + 'state']
    pte.set_node_label(pte.get_node(state, agent), 'Renamed resident')
    button(app, 'Add Generator Node').click().run()  # any committed edit
    assert not app.exception
    # The tree shows live data once the element's branch is open.
    open_tree_branch(app, agent)
    assert hierarchy_row(app, agent).label == 'Renamed resident'

    labels = [item.label for item in app.button if str(item.key or '').startswith('preview_element_layer_toggle_')]
    app.multiselect(key=PREFIX + 'layer_action_layers').set_value([1, 2]).run()
    button(app, 'Swap Contents').click().run()
    assert not app.exception
    swapped = [item.label for item in app.button if str(item.key or '').startswith('preview_element_layer_toggle_')]
    assert len(swapped) == len(labels)
    # Open state stays with the heading, so open the branch that now
    # holds the agent before looking for its row.
    open_tree_branch(app, agent)
    first_layer_rows = [str(item.key) for item in app.button if str(item.key or '').startswith('preview_element_select_')]
    assert f'preview_element_select_{agent}' in first_layer_rows

    created = repository().create_project('Replacement project')
    open_project_panel(app)
    app.selectbox(key='simulation_project_selector').set_value(created.project_id).run()
    assert not app.exception
    assert app.session_state['layer_'] == []
    assert not {key for key in tree_keys(app) if key.startswith('preview_element_select_')}
    assert 'No editable elements in the current view.' in [item.value for item in app.markdown] + [
        item.value for item in app.caption] + [item.body for item in app.info]


def test_locked_network_still_expands_and_collapses_the_tree(preview, renders):
    app, _ = preview
    cluster, children, layer_idx = add_cluster(app)
    app.session_state['is_network_locked'] = True
    app.run()
    button(app, 'Layer view').click().run()
    assert not app.exception
    for label in renders:
        renders[label] = 0
    caret(app, f'preview_element_cluster_toggle_{cluster}')
    assert f'preview_element_select_{children[0]}' not in tree_keys(app)
    caret(app, f'preview_element_cluster_toggle_{cluster}')
    assert f'preview_element_select_{children[0]}' in tree_keys(app)
    assert (renders['parent_workspace'], renders['elements']) == (0, 2)
    assert app.session_state['is_network_locked'] is True


def test_rapid_alternating_carets_settle_without_full_reruns(preview, renders):
    app, calls = preview
    cluster, children, layer_idx = add_cluster(app)
    for label in renders:
        renders[label] = 0
    charts = len(calls)
    layer_key = layer_caret(app, layer_idx)[1]
    cluster_key = f'preview_element_cluster_toggle_{cluster}'
    # 21 alternating clicks: each caret is visible when clicked, and the
    # odd final cluster click leaves only that cluster closed.
    sequence = [cluster_key, layer_key, layer_key, cluster_key] * 5 + [cluster_key]
    for key in sequence:
        caret(app, key)
    assert renders['elements'] == len(sequence)
    assert renders['parent_workspace'] == renders['chart_builds'] == renders['structural_commits'] == 0
    assert len(calls) == charts
    expanded = pew.load_expanded(app.session_state)
    assert layer_caret(app, layer_idx)[0] in expanded and f'cluster:{cluster}' not in expanded
    keys = tree_keys(app)
    assert f'preview_element_select_{cluster}' in keys
    assert not {f'preview_element_select_{child}' for child in children} & keys
