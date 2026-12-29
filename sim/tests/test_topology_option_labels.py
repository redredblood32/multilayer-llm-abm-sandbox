"""Option labels and the normalizer's cluster-form filter read one node lookup.

Option widgets label every option from a map built once per widget, with the
original label functions as the live fallback. The normalizer filters cluster
forms from the lookup it already builds. Labels, fallback errors and
normalized state must be unchanged; only the repeated map rebuilds go.
"""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import pytest
import streamlit as st

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte
from simulation_engine.interface_designs import preview_element_workspace as pew
from tests.fragment_app_test import FragmentAppTest


INTERFACE = Path(__file__).resolve().parents[1] / "simulation_engine/interface_designs/interface_v0.0004_1.py"
PREFIX = "interface_plotly_topology_"

# (node-based label, original id-based label) for each widget family.
LABEL_KINDS = {
    "layer_qualified": ("_layer_qualified_node_label", "_node_option_label"),
    "cluster_visibility": ("_layer_qualified_node_label", "cluster_visibility_option_label"),
    "element": ("_element_node_label", "element_option_label"),
}


def _count_calls(monkeypatch, *names):
    counts = {name: 0 for name in names}
    for name in names:
        real = getattr(pte, name)

        def counted(*args, _name=name, _real=real, **kwargs):
            counts[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(pte, name, counted)
    return counts


def _edited_state():
    """Seeded topology after the edits users make: add, connect, duplicate, delete, rearrange."""
    state = pte._build_seeded_topology_state()
    layer = pte.add_layer(state)
    pte.add_node(state, kind=pte.NODE_GENERATOR, layer_id=layer.layer_id)
    agent = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=2, label="  ")
    pte.add_directed_edge(state, agent.id, next(
        node.id for node in pte.get_layer(state, 1).nodes if pte.node_kind(node) == pte.NODE_AGENT
    ))
    pte.duplicate_layers(state, [1])
    pte.swap_layer_contents(state, 2, 3)
    pte.remove_node_cascade(state, next(
        node.id for node in pte.get_layer(state, 3).nodes if pte.node_kind(node) == pte.NODE_GENERATOR
    ))
    # Two nodes sharing one display name: labels may legitimately collide.
    for node in pte.get_layer(state, 1).nodes[:2]:
        pte.set_node_label(node, "Same name")
    pte.normalize_topology_editor_state(state)
    return state


STATES = {
    "empty": pte.build_empty_topology_state,
    "seeded": pte._build_seeded_topology_state,
    "edited": _edited_state,
}


# ---------------------------------------------------------------------------
# Formatter contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_name", sorted(STATES))
@pytest.mark.parametrize("kind", sorted(LABEL_KINDS))
def test_formatter_labels_match_original_label_functions(state_name, kind):
    state = STATES[state_name]()
    label_for_node, original = (getattr(pte, name) for name in LABEL_KINDS[kind])
    option_ids = sorted(pte.node_by_id(state))
    format_option = pte.option_label_formatter(state, option_ids, label_for_node, original)

    assert [format_option(option_id) for option_id in option_ids] == [
        original(state, option_id) for option_id in option_ids
    ]


def test_formatter_builds_one_lookup_and_never_calls_get_node_for_options(monkeypatch):
    state = _edited_state()
    option_ids = sorted(pte.node_by_id(state))
    counts = _count_calls(monkeypatch, "node_by_id", "get_node")

    format_option = pte.option_label_formatter(
        state, option_ids, pte._layer_qualified_node_label, pte._node_option_label
    )
    # Streamlit formats each option several times per widget.
    for _ in range(4):
        for option_id in option_ids:
            format_option(option_id)

    assert counts == {"node_by_id": 1, "get_node": 0}


def test_formatter_falls_back_to_live_state_outside_its_options():
    state = pte._build_seeded_topology_state()
    agent_ids = sorted(
        node.id for node in pte.all_nodes(state) if pte.node_kind(node) == pte.NODE_AGENT
    )
    shown, other = agent_ids[:-1], agent_ids[-1]
    format_option = pte.option_label_formatter(
        state, shown, pte._layer_qualified_node_label, pte._node_option_label
    )

    # Not an option: read from the state as it is now, like before. Labels
    # carry the node's layer, so a later layer move must show up.
    pte.set_node_layer_id(pte.get_node(state, other), 3)
    assert format_option(other) == pte._node_option_label(state, other)
    assert format_option(other).startswith("Layer 3 ")
    added = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    assert format_option(added.id) == pte._node_option_label(state, added.id)

    # Unknown ids keep the original failure.
    with pytest.raises(pte.TopologyValidationError, match="Unknown node id"):
        format_option("ghost-node")
    with pytest.raises(pte.TopologyValidationError, match="Unknown node id"):
        pte._node_option_label(state, "ghost-node")


# ---------------------------------------------------------------------------
# Widget wiring through the real render functions
# ---------------------------------------------------------------------------


class _StopRender(Exception):
    pass


class _RecordingStreamlit:
    """Permissive Streamlit stand-in that records option widgets."""

    def __init__(self, *, stop_after_selectbox: bool = False):
        self.session_state: dict = {"simulation_dashboard_layout": "Preview"}
        self.widgets: dict[str, tuple[list, object]] = {}
        self.stop_after_selectbox = stop_after_selectbox

    def __getattr__(self, name):
        return lambda *args, **kwargs: None

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [nullcontext() for _ in range(count)]

    def form(self, *args, **kwargs):
        return nullcontext()

    def expander(self, *args, **kwargs):
        return nullcontext()

    def container(self, *args, **kwargs):
        return nullcontext()

    def button(self, *args, **kwargs):
        return False

    def form_submit_button(self, *args, **kwargs):
        return False

    def multiselect(self, label, *, options, format_func=str, key=None, default=None, **kwargs):
        self.widgets[key] = (list(options), format_func)
        return list(default or [])

    def selectbox(self, label, *, options, format_func=str, key=None, index=0, **kwargs):
        self.widgets[key] = (list(options), format_func)
        if self.stop_after_selectbox:
            raise _StopRender()
        return list(options)[index]


def _render_all_option_widgets(state):
    fake = _RecordingStreamlit()
    pte._render_edge_tools(fake, state)
    pte._render_removal_tools(fake, state)
    pte._render_cluster_visibility_tools(fake, state)
    settings = _RecordingStreamlit(stop_after_selectbox=True)
    with pytest.raises(_StopRender):
        pte._render_settings_panel(settings, state)
    return {**fake.widgets, **settings.widgets}


def test_render_functions_wire_formatters_with_original_labels():
    state = _edited_state()
    widgets = _render_all_option_widgets(state)
    expected = {
        pte.EDGE_SOURCES_KEY: pte._node_option_label,
        pte.EDGE_TARGETS_KEY: pte._node_option_label,
        pte.REMOVE_ELEMENTS_KEY: pte._node_option_label,
        pte.HIDE_CLUSTERS_KEY: pte.cluster_visibility_option_label,
        pte.SELECTED_ELEMENT_KEY: pte.element_option_label,
    }

    assert set(expected) <= set(widgets)
    for key, original in expected.items():
        options, format_func = widgets[key]
        assert options, key
        assert [format_func(option) for option in options] == [
            original(state, option) for option in options
        ], key


def test_render_functions_do_not_rebuild_the_node_map_per_option(monkeypatch):
    state = _edited_state()
    widgets = _render_all_option_widgets(state)
    counts = _count_calls(monkeypatch, "node_by_id", "get_node")

    for options, format_func in widgets.values():
        for _ in range(3):
            for option in options:
                format_func(option)

    assert counts == {"node_by_id": 0, "get_node": 0}


# ---------------------------------------------------------------------------
# Normalizer cluster-form filter
# ---------------------------------------------------------------------------


def _clustered_state(cluster_count: int):
    state = pte.build_empty_topology_state()
    for _ in range(cluster_count):
        pte.add_cluster(state, layer_id=1, agent_count=2)
    return state


def test_normalizer_lookups_do_not_scale_with_cluster_count(monkeypatch):
    small, large = _clustered_state(3), _clustered_state(30)
    for layer_state in (small, large):
        for cluster_id in pte.cluster_options_across_layers(layer_state):
            pte.get_layer(layer_state, 1).cluster_form.setdefault(cluster_id, {})

    counts = _count_calls(monkeypatch, "node_by_id", "get_node")
    pte.normalize_topology_editor_state(small)
    small_counts = dict(counts)
    counts.update({name: 0 for name in counts})
    pte.normalize_topology_editor_state(large)

    assert counts == small_counts
    assert counts["get_node"] == 0


def test_normalizer_cluster_form_filter_semantics_are_unchanged():
    state = _clustered_state(2)
    layer = pte.get_layer(state, 1)
    cluster_ids = pte.cluster_options_across_layers(state)
    agent_id = next(node.id for node in layer.nodes if pte.node_kind(node) == pte.NODE_AGENT)
    layer.cluster_form = {
        cluster_ids[0]: {"element_active": False, "unknown_field": 1},
        f" {cluster_ids[1]} ": {"element_active": False},  # padded: not an exact id
        agent_id: {"element_active": False},  # not a cluster
        "cluster-ghost": {"element_active": False},  # stale
    }

    pte.normalize_topology_editor_state(state)

    # Matches the pre-change result: exact cluster ids only; every real
    # cluster keeps (or is seeded with) a normalized form.
    assert set(layer.cluster_form) == set(cluster_ids)
    assert layer.cluster_form[cluster_ids[0]] == pte._normalized_cluster_settings(
        {**pte.default_cluster_settings(), "element_active": False, "unknown_field": 1}
    )
    assert layer.cluster_form[cluster_ids[1]] == pte._normalized_cluster_settings(
        pte.default_cluster_settings()
    )


def test_normalizer_reads_nodes_after_identity_repairs():
    """Repairs before the lookup (id stripping, edge ownership) still apply."""
    state = _clustered_state(1)
    layer = pte.get_layer(state, 1)
    cluster = next(node for node in layer.nodes if pte.node_kind(node) == pte.NODE_CLUSTER)
    cluster.id = f"  {cluster.id}  "
    stripped = cluster.id.strip()
    layer.cluster_form = {stripped: {"element_active": False}}
    before = deepcopy(state)

    pte.normalize_topology_editor_state(state)

    assert cluster.id == stripped
    assert set(layer.cluster_form) == {stripped}
    assert state != before


# ---------------------------------------------------------------------------
# Option labels show saved element names
# ---------------------------------------------------------------------------


def test_layer_qualified_labels_use_saved_names_with_id_fallback():
    state = pte._build_seeded_topology_state()
    generator = next(
        node for node in pte.get_layer(state, 1).nodes
        if pte.node_kind(node) == pte.NODE_GENERATOR
    )
    pte.set_node_label(generator, "Flood Warning")
    assert pte._node_option_label(state, generator.id) == "Layer 1 · Flood Warning"
    cluster = _cluster_of(state)
    assert pte.cluster_visibility_option_label(state, cluster.id) == (
        f"Layer 1 · {pte.node_label(cluster).strip()}"
    )

    # Blank labels read as the element ID.
    blank = next(
        node for node in pte.get_layer(state, 2).nodes
        if pte.node_kind(node) == pte.NODE_AGENT
    )
    blank.data = {**dict(blank.data), "label": "   ", "base_label": "   "}
    assert pte._node_option_label(state, blank.id) == f"Layer 2 · {blank.id}"


def _cluster_of(state):
    return next(
        node for node in pte.get_layer(state, 1).nodes
        if pte.node_kind(node) == pte.NODE_CLUSTER
    )


def test_same_layer_name_clashes_show_the_id_beside_the_name():
    state = pte._build_seeded_topology_state()
    first, second = pte.get_layer(state, 1).nodes[:2]
    pte.set_node_label(first, "Shared Name")
    pte.set_node_label(second, "Shared Name")

    # Toolbox selectors qualify by layer only, so both need the ID.
    assert pte._node_option_label(state, first.id) == (
        f"Layer 1 · Shared Name ({first.id})"
    )
    assert pte._node_option_label(state, second.id) == (
        f"Layer 1 · Shared Name ({second.id})"
    )
    # Same-kind clashes read identically in the element selector as well.
    assert pte.element_option_label(state, first.id) == (
        f"Layer 1 / {pte.node_kind_label(pte.NODE_AGENT)} / "
        f"Shared Name ({first.id})"
    )

    # A different kind with the same name is already separated by the kind.
    generator = next(
        node for node in pte.get_layer(state, 1).nodes
        if pte.node_kind(node) == pte.NODE_GENERATOR
    )
    pte.set_node_label(generator, "Shared Name")
    assert pte.element_option_label(state, generator.id) == (
        f"Layer 1 / {pte.node_kind_label(pte.NODE_GENERATOR)} / Shared Name"
    )
    assert pte._node_option_label(state, generator.id) == (
        f"Layer 1 · Shared Name ({generator.id})"
    )

    # Same name on another layer needs no disambiguation.
    other_layer_peer = next(
        node for node in pte.get_layer(state, 2).nodes
        if pte.node_kind(node) == pte.NODE_AGENT
    )
    pte.set_node_label(other_layer_peer, "Shared Name")
    assert pte._node_option_label(state, other_layer_peer.id) == (
        "Layer 2 · Shared Name"
    )

    # Removing the rivals clears the suffix from the survivor.
    pte.set_node_label(generator, "Field Generator")
    pte.remove_node_cascade(state, second.id)
    assert pte._node_option_label(state, first.id) == "Layer 1 · Shared Name"
    assert pte.element_option_label(state, first.id) == (
        f"Layer 1 / {pte.node_kind_label(pte.NODE_AGENT)} / Shared Name"
    )

    # Two same-named agents of one kind in the element selector both show IDs.
    agent_one = next(
        node for node in pte.get_layer(state, 2).nodes
        if pte.node_kind(node) == pte.NODE_AGENT and node.id != other_layer_peer.id
    )
    pte.set_node_label(agent_one, "Shared Name")
    assert pte.element_option_label(state, other_layer_peer.id) == (
        f"Layer 2 / {pte.node_kind_label(pte.NODE_AGENT)} / "
        f"Shared Name ({other_layer_peer.id})"
    )
    assert pte.element_option_label(state, agent_one.id) == (
        f"Layer 2 / {pte.node_kind_label(pte.NODE_AGENT)} / "
        f"Shared Name ({agent_one.id})"
    )


def test_selector_values_stay_ids_and_connect_the_intended_element():
    state = pte._build_seeded_topology_state()
    first, second = pte.get_layer(state, 1).nodes[:2]
    pte.set_node_label(first, "Shared Name")
    pte.set_node_label(second, "Shared Name")

    options = pte.visible_element_options(state)
    assert first.id in options and second.id in options
    assert all(option in pte.node_by_id(state) for option in options)

    # Connecting still targets the exact chosen ID, not the shared display name.
    pte.remove_directed_edge(state, first.id, second.id)  # drop the seeded edge
    pte.add_directed_edge(state, second.id, first.id)
    assert pte.edge_exists(state, second.id, first.id)
    assert pte.edge_exists(state, first.id, second.id) is False
    pte.remove_directed_edge(state, second.id, first.id)
    assert pte.edge_exists(state, second.id, first.id) is False


# ---------------------------------------------------------------------------
# Real Preview edits: displayed labels always match the live state
# ---------------------------------------------------------------------------


def _assert_displayed_labels_are_live(app, step):
    assert not app.exception, (step, app.exception)
    state = app.session_state[PREFIX + "state"]
    live = {
        pte._node_option_label(state, node.id): node.id for node in pte.all_nodes(state)
    }
    for suffix in ("edge_sources", "edge_targets", "remove_elements", "hide_clusters"):
        try:
            widget = app.multiselect(key=PREFIX + suffix)
        except KeyError:
            continue
        displayed = list(widget.proto.options)
        assert all(label in live for label in displayed), (step, suffix, displayed)
        for value in widget.value:
            assert value in pte.node_by_id(state), (step, suffix, value)


def _click(app, label):
    next(item for item in app.button if item.label == label).click().run()


def test_preview_edits_never_show_stale_option_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("PRE_SIMULATION_PROJECT_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("SIMULATION_ARTIFACT_RUNTIME_ROOT", str(tmp_path / "artifacts"))

    @st.fragment
    def inline_element_window(*, context, render_content, on_close):
        render_content(st.container(), st.container())

    monkeypatch.setattr(pew, "element_window", inline_element_window)

    app = FragmentAppTest.from_file(INTERFACE, default_timeout=60).run()
    assert app.session_state["simulation_dashboard_layout"] == "Preview"
    for label in ("Add Layer", "Add Agent Node", "Add Agent Node", "Add Agent Cluster", "Add Layer", "Add Agent Node", "Add Generator Node"):
        _click(app, label)
        _assert_displayed_labels_are_live(app, label)
    state = app.session_state[PREFIX + "state"]
    agents = sorted(node.id for node in pte.all_nodes(state) if pte.node_kind(node) == pte.NODE_AGENT)
    generators = sorted(node.id for node in pte.all_nodes(state) if pte.node_kind(node) == pte.NODE_GENERATOR)

    app.multiselect(key=PREFIX + "edge_sources").set_value(agents[:2]).run()
    app.multiselect(key=PREFIX + "edge_targets").set_value([agents[-1], *generators]).run()
    _click(app, "Add Directed Edges")
    _assert_displayed_labels_are_live(app, "add edges")
    assert pte.edge_exists(app.session_state[PREFIX + "state"], agents[0], agents[-1])

    # Delete a node that is staged as an edge source.
    app.multiselect(key=PREFIX + "edge_sources").set_value(agents[:2]).run()
    app.multiselect(key=PREFIX + "remove_elements").set_value([agents[1]]).run()
    _click(app, "Remove Selected Elements")
    _assert_displayed_labels_are_live(app, "remove staged source")
    assert app.multiselect(key=PREFIX + "edge_sources").value == [agents[0]]

    # Duplicate a layer, then remove a layer that holds a staged target.
    app.multiselect(key=PREFIX + "layer_action_layers").set_value([1]).run()
    _click(app, "Duplicate Layers")
    _assert_displayed_labels_are_live(app, "duplicate layer")
    state = app.session_state[PREFIX + "state"]
    victim = max(layer.layer_id for layer in state.layer_)
    staged = [node.id for node in pte.get_layer(state, victim).nodes][:1]
    app.multiselect(key=PREFIX + "edge_targets").set_value(staged).run()
    app.multiselect(key=PREFIX + "layer_action_layers").set_value([victim]).run()
    _click(app, "Remove Layers")
    _assert_displayed_labels_are_live(app, "remove layer with staged target")
    state = app.session_state[PREFIX + "state"]
    assert victim not in {layer.layer_id for layer in state.layer_}
    assert app.multiselect(key=PREFIX + "edge_targets").value == []

    # Hide every cluster through the staged form.
    hide = app.multiselect(key=PREFIX + "hide_clusters")
    hide.set_value(pte.cluster_options_across_layers(state)).run()
    _click(app, "Apply")
    _assert_displayed_labels_are_live(app, "hide clusters")
    assert any(app.session_state[PREFIX + "state"].collapsed_by_layer.values())
