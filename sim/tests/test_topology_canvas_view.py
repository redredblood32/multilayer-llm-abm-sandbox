"""Step 2 tests for the topology canvas presentation adapter.

These tests cover only the adapter delegation contract: exact renderer
arguments, the post-render selection-sync callback, camera-before-selectable
branch precedence, pure output/mutation parity, stable chart identity, and
the Mermaid sequence mounting fallbacks. Adaptive geometry, density
thresholds, batched edges and sequence paging remain covered by the existing
production suites (cross-layer plotly editor, topology visibility/edge
batching, mermaid render) and are deliberately not re-implemented here.
"""

from __future__ import annotations

import inspect
import json
from copy import deepcopy

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import topology_canvas_view as tcv


MOUNTED_KEY_PREFIX = "interface_plotly_topology"


class _FakeStreamlit:
    def __init__(self, *, version: str = "1.59.0", mermaid=None):
        self.__version__ = version
        if mermaid is not None:
            self.mermaid_chart = mermaid
        self.code_calls: list[tuple[str, str | None]] = []

    def code(self, body, *, language=None):
        self.code_calls.append((body, language))


class _FakeLogger:
    def __init__(self):
        self.exception_calls: list[str] = []

    def exception(self, message, *args, **kwargs):
        self.exception_calls.append(str(message))


def _issue_recorder():
    calls: list[tuple[str, str, str]] = []

    def record(severity, title, guidance, **kwargs):
        calls.append((severity, title, guidance))

    return record, calls


# ---------------------------------------------------------------------------
# Plotly delegation
# ---------------------------------------------------------------------------


def test_plotly_delegation_uses_exact_mounted_renderer_arguments(monkeypatch):
    calls: list[tuple[tuple, dict]] = []

    def record_renderer(*args, **kwargs):
        calls.append((args, kwargs))
        return args[1]

    monkeypatch.setattr(tcv, "render_topology_chart", record_renderer)
    fake_st = _FakeStreamlit()
    state = pte.build_empty_topology_state()

    returned = tcv.render_embedded_topology_plotly_chart(fake_st, state)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (fake_st, state)
    assert kwargs == {
        "key_prefix": MOUNTED_KEY_PREFIX,
        "selectable": True,
        "persist_camera": True,
        "show_debug_nodes": False,
    }
    assert tcv.PRODUCTION_TOPOLOGY_KEY_PREFIX == MOUNTED_KEY_PREFIX
    assert returned is state


def test_after_render_selection_sync_callback_runs_once_with_state(monkeypatch):
    monkeypatch.setattr(
        tcv,
        "render_topology_chart",
        lambda *args, **kwargs: args[1],
    )
    fake_st = _FakeStreamlit()
    state = pte.build_empty_topology_state()
    callback_calls: list[object] = []

    tcv.render_embedded_topology_plotly_chart(
        fake_st,
        state,
        after_render=callback_calls.append,
    )

    assert callback_calls == [state]


def test_camera_persistent_branch_precedes_selectable_branch(monkeypatch):
    camera_calls: list[tuple[tuple, dict]] = []

    def record_camera(*args, **kwargs):
        camera_calls.append((args, kwargs))

    monkeypatch.setattr(pte, "render_camera_persistent_plotly_chart", record_camera)
    monkeypatch.setattr(
        pte,
        "normalize_topology_editor_state",
        lambda state: state,
    )

    def forbidden_selectable_chart(*args, **kwargs):
        raise AssertionError("selectable st.plotly_chart branch must not run")

    fake_st = _FakeStreamlit()
    fake_st.plotly_chart = forbidden_selectable_chart
    state = pte.build_empty_topology_state()

    returned = tcv.render_embedded_topology_plotly_chart(fake_st, state)

    assert len(camera_calls) == 1
    args, kwargs = camera_calls[0]
    assert args[0] is fake_st
    # The renderer restores its module key globals on exit; compare the
    # captured mount key, not the now-restored standalone default.
    assert kwargs["storage_key"] == "interface_plotly_topology_chart:scene_camera"
    assert kwargs["storage_key"].endswith(":scene_camera")
    assert returned is state


def test_adapter_preserves_state_identity_and_content(monkeypatch):
    snapshot_holder: list[object] = []

    def record_renderer(st, state, **kwargs):
        snapshot_holder.append(state)
        return state

    monkeypatch.setattr(tcv, "render_topology_chart", record_renderer)
    fake_st = _FakeStreamlit()
    state = pte.build_empty_topology_state()
    state.selected_element_id = "node-1"
    before = deepcopy(state)

    returned = tcv.render_embedded_topology_plotly_chart(fake_st, state)

    assert returned is state
    assert snapshot_holder == [state]
    assert state == before
    assert state.selected_element_id == "node-1"


def test_production_renderer_keeps_stable_chart_identity():
    # Existing production contract exercises edge/node/layer edits and revisions.
    pte._test_chart_key_and_uirevision_stay_stable_while_datarevision_changes()
    pte._test_camera_persistent_html_includes_scoped_storage_and_relayout_contract()
    pte._test_camera_persistent_html_contains_current_figure_data_after_edits()


# ---------------------------------------------------------------------------
# Mermaid sequence mounting
# ---------------------------------------------------------------------------


def test_sequence_mount_uses_stretch_renderer_when_available():
    mermaid_calls: list[tuple[tuple, dict]] = []

    def record_mermaid(*args, **kwargs):
        mermaid_calls.append((args, kwargs))
        return "diagram"

    fake_st = _FakeStreamlit(mermaid=record_mermaid)
    issue, issue_calls = _issue_recorder()

    outcome = tcv.mount_sequence_mermaid_source(
        fake_st,
        "sequenceDiagram\n    A->>B: hello",
        issue=issue,
    )

    assert outcome == "mounted"
    assert len(mermaid_calls) == 1
    args, kwargs = mermaid_calls[0]
    assert args == ("sequenceDiagram\n    A->>B: hello",)
    assert kwargs == {"width": "stretch"}
    assert issue_calls == []
    assert fake_st.code_calls == []


def test_sequence_mount_without_renderer_falls_back_to_readable_source():
    fake_st = _FakeStreamlit(version="1.57.0")
    issue, issue_calls = _issue_recorder()
    source = "sequenceDiagram\n    A->>B: hello"

    outcome = tcv.mount_sequence_mermaid_source(fake_st, source, issue=issue)

    assert outcome == "fallback"
    assert len(issue_calls) == 1
    severity, title, guidance = issue_calls[0]
    assert severity == "warning"
    assert title == "Sequence diagram unavailable"
    assert "Streamlit 1.59" in guidance
    assert "1.57.0" in guidance
    assert fake_st.code_calls == [(source, "mermaid")]


def test_sequence_mount_renderer_exception_falls_back_to_readable_source():
    def failing_renderer(*args, **kwargs):
        raise RuntimeError("mermaid exploded")

    fake_st = _FakeStreamlit(mermaid=failing_renderer)
    issue, issue_calls = _issue_recorder()
    fake_logger = _FakeLogger()
    source = "sequenceDiagram\n    A->>B: hello"

    outcome = tcv.mount_sequence_mermaid_source(
        fake_st,
        source,
        logger=fake_logger,
        issue=issue,
    )

    assert outcome == "fallback"
    assert fake_logger.exception_calls == ["Topology Mermaid rendering failed"]
    assert len(issue_calls) == 1
    severity, title, guidance = issue_calls[0]
    assert severity == "warning"
    assert title == "Sequence diagram could not be rendered"
    assert fake_st.code_calls == [(source, "mermaid")]


def test_sequence_mount_defaults_use_production_issue_renderer():
    signature = inspect.signature(tcv.mount_sequence_mermaid_source)
    assert signature.parameters["issue"].default is tcv.render_issue
    assert signature.parameters["logger"].default is None


@pytest.mark.parametrize(
    ("selectable", "persist_camera", "show_debug_nodes"),
    [
        (True, False, False),
        (False, True, False),
        (True, True, True),
    ],
)
def test_adapter_forwards_explicit_overrides(monkeypatch, selectable, persist_camera, show_debug_nodes):
    recorded_kwargs: dict = {}

    def record_renderer(st, state, **kwargs):
        recorded_kwargs.update(kwargs)
        return state

    monkeypatch.setattr(tcv, "render_topology_chart", record_renderer)
    state = pte.build_empty_topology_state()

    tcv.render_embedded_topology_plotly_chart(
        _FakeStreamlit(),
        state,
        selectable=selectable,
        persist_camera=persist_camera,
        show_debug_nodes=show_debug_nodes,
    )

    assert recorded_kwargs["selectable"] is selectable
    assert recorded_kwargs["persist_camera"] is persist_camera
    assert recorded_kwargs["show_debug_nodes"] is show_debug_nodes


# ---------------------------------------------------------------------------
# Chart preparation normalizes once (build_topology_figure owns it)
# ---------------------------------------------------------------------------


def _count_normalizations(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = pte.normalize_topology_editor_state

    def counting(state):
        calls.append(id(state))
        return real(state)

    monkeypatch.setattr(pte, "normalize_topology_editor_state", counting)
    return calls


def _capture_camera_figures(monkeypatch) -> list[dict]:
    figures: list[dict] = []

    def capture(st, fig, *, storage_key):
        figures.append(json.loads(fig.to_json()))

    monkeypatch.setattr(pte, "render_camera_persistent_plotly_chart", capture)
    return figures


def _two_pass_reference(state):
    """The pre-change chart preparation: normalize, then build the figure."""
    reference = deepcopy(state)
    pte.normalize_topology_editor_state(reference)
    return reference, json.loads(pte.build_topology_figure(reference).to_json())


def _cluster(state, layer_id=1):
    return next(
        node for node in pte.get_layer(state, layer_id).nodes
        if pte.node_kind(node) == pte.NODE_CLUSTER
    )


def _expanded_state():
    return pte._build_seeded_topology_state()


def _collapsed_state():
    state = pte._build_seeded_topology_state()
    state.collapsed_by_layer[1] = {_cluster(state).id}
    pte.touch_topology(state)
    return state


def _hidden_selected_agent_state():
    state = pte._build_seeded_topology_state()
    cluster = _cluster(state)
    state.selected_element_id = sorted(pte.get_layer(state, 1).cluster_membership[cluster.id])[0]
    state.collapsed_by_layer[1] = {cluster.id}
    pte.touch_topology(state)
    return state


def _legacy_state():
    """Imported-style metadata that the normalizer must repair."""
    layer_one = pte.layer_container(layer_id=1, layer_key="", layer_label="")
    layer_two = pte.layer_container(layer_id=2, layer_key="layer_2", layer_label=" ")
    layer_one.nodes.extend(
        [
            pte.make_node(node_id=" cluster-7 ", kind=pte.NODE_CLUSTER, layer_id=1, label="", x=0, y=0),
            pte.make_node(node_id="agent-3", kind=pte.NODE_AGENT, layer_id=1, label="", x=1, y=0),
            pte.make_node(node_id="agent-9", kind=pte.NODE_AGENT, layer_id=1, label="A9", x=1, y=1),
        ]
    )
    layer_two.nodes.append(
        pte.make_node(node_id="agent-20", kind=pte.NODE_AGENT, layer_id=2, label="B", x=0, y=0)
    )
    # Membership cache without edges, stale members, duplicate and misowned edges.
    layer_one.cluster_membership = {"cluster-7": {"agent-3", "agent-ghost"}, "gone": {"agent-9"}}
    layer_one.edges.extend(
        [
            pte.make_edge("agent-3", "agent-9", pte.EDGE_WITHIN_LAYER),
            pte.make_edge("agent-3", "agent-9", pte.EDGE_WITHIN_LAYER),
            pte.make_edge("agent-9", "agent-20", pte.EDGE_WITHIN_LAYER),
            pte.make_edge("agent-9", "agent-ghost", pte.EDGE_WITHIN_LAYER),
        ]
    )
    layer_two.edges.append(pte.make_edge("agent-9", "agent-3", pte.EDGE_WITHIN_LAYER))
    layer_one.edge_metadata = {"agent-3->ghost": {"w": 1}}
    return pte.TopologyEditorState(
        layer_=[layer_one, layer_two],
        cross_layer_definitions=[
            {
                "layer_id": "7",
                "layer_key": "",
                "bottom_layer_key": "layer_2",
                "top_layer_key": "layer_1",
                "participant_positions": {"agent-3": [1, "2"], "agent-ghost": [0, 0]},
            }
        ],
        agent_descriptors={"agent-3": {"narrative": "legacy"}, "agent-ghost": {}},
        element_import_context={"agent-ghost": {"source": "import"}},
        active_layer_id=42,
        visible_layer_ids={42},
        selected_element_id="agent-ghost",
        collapsed_by_layer={1: {"cluster-7", "agent-3"}, 42: {"cluster-7"}},
        render_revision=5,
    )


_PARITY_FIXTURES = {
    "empty": pte.build_empty_topology_state,
    "expanded": _expanded_state,
    "collapsed": _collapsed_state,
    "hidden_selected_agent": _hidden_selected_agent_state,
    "legacy_repairable": _legacy_state,
}


@pytest.mark.parametrize("fixture_name", sorted(_PARITY_FIXTURES))
def test_camera_chart_preparation_normalizes_once_with_two_pass_parity(monkeypatch, fixture_name):
    start = _PARITY_FIXTURES[fixture_name]()
    reference_state, reference_figure = _two_pass_reference(start)
    state = deepcopy(start)
    calls = _count_normalizations(monkeypatch)
    figures = _capture_camera_figures(monkeypatch)

    returned = tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), state)

    assert returned is state
    assert calls == [id(state)]
    assert figures == [reference_figure]
    assert state == reference_state
    assert pte.to_unified_network_json(deepcopy(state)) == pte.to_unified_network_json(
        deepcopy(reference_state)
    )


def test_legacy_fixture_actually_requires_repair():
    start = _legacy_state()
    repaired = deepcopy(start)
    pte.normalize_topology_editor_state(repaired)
    assert repaired != start
    assert repaired.selected_element_id != "agent-ghost"
    assert repaired.active_layer_id == 1


def test_direct_figure_builder_still_normalizes(monkeypatch):
    state = _legacy_state()
    calls = _count_normalizations(monkeypatch)

    pte.build_topology_figure(state)

    assert calls == [id(state)]
    assert state.active_layer_id == 1
    assert "agent-ghost" not in state.agent_descriptors


def test_hidden_selected_agent_stays_selected_through_render(monkeypatch):
    state = _hidden_selected_agent_state()
    selected = state.selected_element_id
    _capture_camera_figures(monkeypatch)

    tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), state)

    assert state.selected_element_id == selected
    assert selected not in pte.visible_node_ids(state)


def test_raw_membership_edits_without_revision_render_fresh(monkeypatch):
    state = _collapsed_state()
    figures = _capture_camera_figures(monkeypatch)
    tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), state)
    revision = state.render_revision

    layer = pte.get_layer(state, 1)
    cluster = _cluster(state)
    children = sorted(layer.cluster_membership[cluster.id])
    layer.cluster_membership[cluster.id] = {children[0]}
    free_agent = next(
        node for node in layer.nodes
        if pte.node_kind(node) == pte.NODE_AGENT and node.id not in children
    )
    free_agent.hidden = True
    reference_state, reference_figure = _two_pass_reference(state)

    tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), state)

    assert state.render_revision == revision
    assert figures[-1] == reference_figure
    assert state == reference_state
    visible = pte.visible_node_ids(state)
    assert free_agent.id not in visible
    assert children[0] not in visible


def _edit_add_layer_and_generator(state):
    layer = pte.add_layer(state)
    pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=layer.layer_id)


def _edit_duplicate_layer(state):
    pte.duplicate_layers(state, [1])


def _edit_delete_element(state):
    pte.remove_node_cascade(state, _cluster(state).id)


def _edit_rearrange_layers(state):
    pte.swap_layer_contents(state, 1, 3)


@pytest.mark.parametrize(
    "edit",
    [_edit_add_layer_and_generator, _edit_duplicate_layer, _edit_delete_element, _edit_rearrange_layers],
    ids=["add_layer_generator", "duplicate_layer", "delete_element", "rearrange_layers"],
)
def test_structural_edits_render_correct_subsequent_chart(monkeypatch, edit):
    state = _expanded_state()
    figures = _capture_camera_figures(monkeypatch)
    tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), state)
    before = figures[-1]

    edit(state)
    reference_state, reference_figure = _two_pass_reference(state)
    calls = _count_normalizations(monkeypatch)
    tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), state)

    assert calls == [id(state)]
    assert figures[-1] == reference_figure
    assert figures[-1] != before
    assert state == reference_state
    assert pte._figure_node_ids(pte.build_topology_figure(deepcopy(state))) == set(pte.node_by_id(state))


class _SelectableStreamlit(_FakeStreamlit):
    def __init__(self, event):
        super().__init__()
        self.session_state: dict = {}
        self.event = event
        self.chart_keys: list[str] = []

    def plotly_chart(self, fig, **kwargs):
        self.chart_keys.append(kwargs["key"])
        self.figure = json.loads(fig.to_json())
        return self.event


def test_selectable_branch_normalizes_once_and_syncs_selection(monkeypatch):
    state = _expanded_state()
    target = next(
        node.id for node in pte.get_layer(state, 2).nodes
        if pte.node_kind(node) == pte.NODE_AGENT
    )
    _, reference_figure = _two_pass_reference(state)
    fake_st = _SelectableStreamlit({"selection": {"points": [{"customdata": [target]}]}})
    calls = _count_normalizations(monkeypatch)

    pte.render_topology_chart(
        fake_st,
        state,
        key_prefix=MOUNTED_KEY_PREFIX,
        selectable=True,
        persist_camera=False,
        show_debug_nodes=False,
    )

    assert calls == [id(state)]
    assert fake_st.figure == reference_figure
    assert fake_st.chart_keys == [f"{MOUNTED_KEY_PREFIX}_chart"]
    assert state.selected_element_id == target
    assert fake_st.session_state[f"{MOUNTED_KEY_PREFIX}_selected_element"] == target


def test_non_selectable_branch_uses_camera_renderer_once(monkeypatch):
    state = _collapsed_state()
    _, reference_figure = _two_pass_reference(state)
    calls = _count_normalizations(monkeypatch)
    figures = _capture_camera_figures(monkeypatch)
    fake_st = _FakeStreamlit()

    def forbidden_selectable_chart(*args, **kwargs):
        raise AssertionError("non-selectable render must not mount st.plotly_chart")

    fake_st.plotly_chart = forbidden_selectable_chart

    pte.render_topology_chart(
        fake_st,
        state,
        key_prefix=MOUNTED_KEY_PREFIX,
        selectable=False,
        persist_camera=False,
        show_debug_nodes=False,
    )

    assert calls == [id(state)]
    assert figures == [reference_figure]


@pytest.mark.parametrize("failure_point", ["normalizer", "sink"])
def test_render_exceptions_restore_widget_key_globals(monkeypatch, failure_point):
    before = {name: getattr(pte, name) for name in pte._WIDGET_KEY_SUFFIXES}

    def boom(*args, **kwargs):
        raise RuntimeError(failure_point)

    if failure_point == "normalizer":
        monkeypatch.setattr(pte, "normalize_topology_editor_state", boom)
    else:
        monkeypatch.setattr(pte, "render_camera_persistent_plotly_chart", boom)

    with pytest.raises(RuntimeError, match=failure_point):
        tcv.render_embedded_topology_plotly_chart(_FakeStreamlit(), _expanded_state())

    assert {name: getattr(pte, name) for name in pte._WIDGET_KEY_SUFFIXES} == before


# ---------------------------------------------------------------------------
# Canvas captions show saved element names
# ---------------------------------------------------------------------------


def test_sparse_canvas_captions_show_saved_labels_with_id_fallback():
    state = _expanded_state()
    generator = next(
        node for node in pte.get_layer(state, 1).nodes
        if pte.node_kind(node) == pte.NODE_GENERATOR
    )
    pte.set_node_label(generator, "Flood Warning")

    captions = pte._figure_node_text_by_id(pte.build_topology_figure(state))

    assert captions[generator.id] == "Flood Warning"
    # Every other visible element captions as its saved name too.
    for node in pte.visible_nodes(state):
        assert captions[node.id] == (
            pte.node_label(node).strip() or node.id
        )
    # Tooltips keep both fields: the ID and the saved label.
    hovertext, _color = pte._figure_node_hover_and_color(
        pte.build_topology_figure(state), generator.id
    )
    assert f"ID: {generator.id}" in hovertext
    assert "Label: Flood Warning" in hovertext

    # A blank label falls back to the element ID as the caption.
    blank = next(
        node for node in pte.get_layer(state, 2).nodes
        if pte.node_kind(node) == pte.NODE_AGENT
    )
    blank.data = {**dict(blank.data), "label": "   ", "base_label": "   "}
    captions = pte._figure_node_text_by_id(pte.build_topology_figure(state))
    assert captions[blank.id] == blank.id


def _dense_by_node_count():
    state = _expanded_state()
    target = pte.get_layer(state, 3)
    while len(pte.visible_nodes(state)) <= pte.DENSE_LAYER_NODE_THRESHOLD:
        pte.add_node(state, kind=pte.NODE_AGENT, layer_id=target.layer_id)
    return state


def _dense_by_edge_count():
    state = _expanded_state()
    spare = pte.add_layer(state)
    agents = [
        pte.add_node(state, kind=pte.NODE_AGENT, layer_id=spare.layer_id)
        for _ in range(12)
    ]
    for source in agents:
        for target in agents:
            if source is not target:
                pte.add_directed_edge(state, source.id, target.id)
    return state


@pytest.mark.parametrize("dense_state", [_dense_by_node_count, _dense_by_edge_count], ids=["nodes", "edges"])
def test_dense_canvas_keeps_only_cluster_and_selected_captions(dense_state):
    state = dense_state()
    assert len(pte.visible_nodes(state)) > pte.DENSE_LAYER_NODE_THRESHOLD or (
        len(pte.visible_edges(state)) > pte.DENSE_LAYER_EDGE_THRESHOLD
    )
    cluster = _cluster(state)
    generator = next(
        node for node in pte.visible_nodes(state)
        if pte.node_kind(node) == pte.NODE_GENERATOR
    )
    pte.set_node_label(cluster, "Field Cluster Renamed")
    pte.set_node_label(generator, "Flood Warning")

    # Dense: clusters caption; agents and generators stay blank until selected.
    captions = pte._figure_node_text_by_id(pte.build_topology_figure(state))
    assert captions[cluster.id] == "Field Cluster Renamed"
    assert captions[generator.id] == ""

    # Selecting a generator reveals its name; clusters keep theirs.
    state.selected_element_id = generator.id
    pte.touch_topology(state)
    captions = pte._figure_node_text_by_id(pte.build_topology_figure(state))
    assert captions[generator.id] == "Flood Warning"
    assert captions[cluster.id] == "Field Cluster Renamed"

    # Selecting another element hides the generator caption again.
    other = next(
        node.id for node in pte.visible_nodes(state)
        if node.id not in {generator.id, cluster.id}
    )
    state.selected_element_id = other
    pte.touch_topology(state)
    captions = pte._figure_node_text_by_id(pte.build_topology_figure(state))
    assert captions[generator.id] == ""
    assert captions[cluster.id] == "Field Cluster Renamed"
