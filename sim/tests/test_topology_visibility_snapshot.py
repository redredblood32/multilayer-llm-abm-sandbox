from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import gc
import weakref
from typing import Any, Callable

import pytest

from simulation_engine.interface_designs import cross_layer_plotly_editor as pte


def _node(
    node_id: str,
    kind: str,
    layer_id: int,
    *,
    hidden: bool = False,
) -> pte.StreamlitFlowNode:
    node = pte.make_node(
        node_id=node_id,
        kind=kind,
        layer_id=layer_id,
        label=node_id,
        x=0.0,
        y=0.0,
    )
    node.hidden = hidden
    return node


def _visibility_state() -> pte.TopologyEditorState:
    layer_one = pte.layer_container(
        layer_id=1,
        layer_key="layer_1",
        layer_label="Layer 1",
    )
    layer_two = pte.layer_container(
        layer_id=2,
        layer_key="layer_2",
        layer_label="Layer 2",
    )
    cluster_one = _node("cluster-1", pte.NODE_CLUSTER, 1)
    agent_one = _node("agent-1", pte.NODE_AGENT, 1)
    agent_two = _node("agent-2", pte.NODE_AGENT, 1)
    hidden_agent = _node("agent-hidden", pte.NODE_AGENT, 1, hidden=True)
    generator = _node("generator-1", pte.NODE_GENERATOR, 1)
    layer_one.nodes.extend(
        [cluster_one, agent_one, agent_two, hidden_agent, generator]
    )
    # agent-1 exists only in the membership cache, agent-2 only in an edge.
    layer_one.cluster_membership[cluster_one.id] = {agent_one.id}
    layer_one.edges.extend(
        [
            pte.make_edge(
                cluster_one.id,
                agent_two.id,
                pte.EDGE_CLUSTER_MEMBERSHIP,
            ),
            pte.make_edge(agent_one.id, generator.id, pte.EDGE_WITHIN_LAYER),
            pte.make_edge(agent_two.id, generator.id, pte.EDGE_WITHIN_LAYER),
            pte.make_edge(hidden_agent.id, generator.id, pte.EDGE_WITHIN_LAYER),
        ]
    )

    cluster_two = _node("cluster-2", pte.NODE_CLUSTER, 2)
    cluster_three = _node("cluster-3", pte.NODE_CLUSTER, 2)
    agent_three = _node("agent-3", pte.NODE_AGENT, 2)
    agent_four = _node("agent-4", pte.NODE_AGENT, 2)
    layer_two.nodes.extend(
        [cluster_two, cluster_three, agent_three, agent_four]
    )
    layer_two.cluster_membership = {
        cluster_two.id: {agent_three.id},
        cluster_three.id: {agent_three.id, agent_four.id},
    }
    layer_two.edges.extend(
        [
            pte.make_edge(
                cluster_two.id,
                agent_three.id,
                pte.EDGE_CLUSTER_MEMBERSHIP,
            ),
            pte.make_edge(
                cluster_three.id,
                agent_four.id,
                pte.EDGE_CLUSTER_MEMBERSHIP,
            ),
            pte.make_edge(agent_three.id, agent_four.id, pte.EDGE_WITHIN_LAYER),
        ]
    )
    layer_one.edges.append(
        pte.make_edge(generator.id, agent_three.id, pte.EDGE_CROSS_LAYER)
    )
    return pte.TopologyEditorState(
        layer_=[layer_one, layer_two],
        active_layer_id=1,
        visible_layer_ids={1, 2},
        selected_element_id=agent_one.id,
        collapsed_by_layer={1: set(), 2: set()},
    )


def _legacy_visibility_oracle(
    state: pte.TopologyEditorState,
) -> tuple[list[pte.StreamlitFlowNode], set[str], list[pte.StreamlitFlowEdge]]:
    """Independent reference for the visibility behavior replaced by the cache."""

    nodes = [node for layer in state.layer_ for node in layer.nodes]
    edges = [edge for layer in state.layer_ for edge in layer.edges]
    layers = {int(layer.layer_id): layer for layer in state.layer_}
    hidden_by_layer: dict[int, set[str]] = {}
    for layer_id, layer in layers.items():
        hidden: set[str] = set()
        for cluster_id in state.collapsed_by_layer.get(layer_id, set()):
            hidden.update(
                str(child_id)
                for child_id in layer.cluster_membership.get(
                    str(cluster_id),
                    set(),
                )
            )
            hidden.update(
                str(edge.target)
                for edge in layer.edges
                if pte.edge_kind(edge) == pte.EDGE_CLUSTER_MEMBERSHIP
                and str(edge.source) == str(cluster_id)
            )
        hidden_by_layer[layer_id] = hidden
    visible = [
        node
        for node in nodes
        if pte.node_layer_id(node) in state.visible_layer_ids
        and not node.hidden
        and str(node.id)
        not in hidden_by_layer.get(pte.node_layer_id(node), set())
    ]
    visible_ids = {str(node.id) for node in visible}
    visible_edges = [
        edge
        for edge in edges
        if str(edge.source) in visible_ids and str(edge.target) in visible_ids
    ]
    return visible, visible_ids, visible_edges


def _assert_matches_oracle(state: pte.TopologyEditorState) -> None:
    expected_nodes, expected_ids, expected_edges = _legacy_visibility_oracle(state)
    actual_nodes = pte.visible_nodes(state)
    actual_ids = pte.visible_node_ids(state)
    actual_edges = pte.visible_edges(state)
    assert [node.id for node in actual_nodes] == [node.id for node in expected_nodes]
    assert actual_ids == expected_ids
    assert [
        (edge.source, edge.target, pte.edge_kind(edge)) for edge in actual_edges
    ] == [
        (edge.source, edge.target, pte.edge_kind(edge)) for edge in expected_edges
    ]
    assert all(actual is expected for actual, expected in zip(actual_nodes, expected_nodes))
    assert all(actual is expected for actual, expected in zip(actual_edges, expected_edges))


@pytest.mark.parametrize(
    "configure",
    [
        lambda state: None,
        lambda state: state.collapsed_by_layer[1].add("cluster-1"),
        lambda state: state.visible_layer_ids.remove(2),
        lambda state: state.collapsed_by_layer[2].add("cluster-2"),
        lambda state: state.collapsed_by_layer[2].update(
            {"cluster-2", "cluster-3"}
        ),
        lambda state: state.visible_layer_ids.clear(),
    ],
    ids=[
        "expanded",
        "cache-and-edge-membership",
        "hidden-layer",
        "one-overlapping-cluster",
        "both-overlapping-clusters",
        "no-visible-layers",
    ],
)
def test_visibility_matches_legacy_oracle(
    configure: Callable[[pte.TopologyEditorState], None],
) -> None:
    state = _visibility_state()
    configure(state)
    _assert_matches_oracle(state)


def test_empty_topology_matches_legacy_oracle() -> None:
    _assert_matches_oracle(pte.TopologyEditorState())


def test_visibility_results_are_fresh_mutable_containers() -> None:
    state = _visibility_state()
    expected_nodes, expected_ids, expected_edges = _legacy_visibility_oracle(state)
    nodes = pte.visible_nodes(state)
    node_ids = pte.visible_node_ids(state)
    edges = pte.visible_edges(state)
    nodes.clear()
    node_ids.clear()
    edges.clear()
    assert pte.visible_nodes(state) == expected_nodes
    assert pte.visible_node_ids(state) == expected_ids
    assert pte.visible_edges(state) == expected_edges


def test_all_visibility_readers_share_one_snapshot_per_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _visibility_state()
    pte._invalidate_visibility_snapshot(state)
    calls = 0
    original = pte._build_visibility_snapshot

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(pte, "_build_visibility_snapshot", counted)
    pte.visible_nodes(state)
    pte.visible_edges(state)
    pte.visible_node_ids(state)
    assert pte.is_node_visible(state, "agent-1") is True
    pte.hidden_child_ids_for_layer(state, state.layer_[0])
    assert calls == 1


class _CountingList(list[Any]):
    def __init__(self, values: list[Any]) -> None:
        super().__init__(values)
        self.visits = 0

    def __iter__(self):  # type: ignore[no-untyped-def]
        for value in super().__iter__():
            self.visits += 1
            yield value


@pytest.mark.parametrize("agent_count", [100, 400, 1_600])
def test_snapshot_scans_each_node_and_edge_once(agent_count: int) -> None:
    layer = pte.layer_container(layer_id=1)
    cluster = _node("cluster-1", pte.NODE_CLUSTER, 1)
    nodes = [cluster]
    edges: list[pte.StreamlitFlowEdge] = []
    children: set[str] = set()
    for index in range(agent_count):
        node_id = f"agent-{index}"
        nodes.append(_node(node_id, pte.NODE_AGENT, 1))
        children.add(node_id)
        edges.append(
            pte.make_edge(cluster.id, node_id, pte.EDGE_CLUSTER_MEMBERSHIP)
        )
    counted_nodes = _CountingList(nodes)
    counted_edges = _CountingList(edges)
    layer.nodes = counted_nodes
    layer.edges = counted_edges
    layer.cluster_membership[cluster.id] = children
    state = pte.TopologyEditorState(
        layer_=[layer],
        visible_layer_ids={1},
        collapsed_by_layer={1: {cluster.id}},
    )
    pte.visible_edges(state)
    pte.visible_nodes(state)
    assert counted_nodes.visits == len(counted_nodes)
    assert counted_edges.visits == len(counted_edges)


def test_collapse_expand_collapse_never_reuses_stale_snapshot() -> None:
    state = _visibility_state()
    pte.visible_nodes(state)
    for collapsed in ({"cluster-1"}, set(), {"cluster-1"}):
        changed = pte.apply_cluster_visibility_across_layers(state, collapsed)
        assert changed is True
        _assert_matches_oracle(state)


def test_visible_layer_mutation_invalidates_warm_snapshot() -> None:
    state = _visibility_state()
    pte.visible_nodes(state)
    pte.set_visible_layers(state, {2})
    _assert_matches_oracle(state)
    assert all(pte.node_layer_id(node) == 2 for node in pte.visible_nodes(state))


def test_structural_mutators_invalidate_warm_snapshot() -> None:
    state = _visibility_state()
    pte.normalize_topology_editor_state(state)
    pte.visible_nodes(state)
    added = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    assert added.id in pte.visible_node_ids(state)
    _assert_matches_oracle(state)

    pte.remove_node_cascade(state, added.id)
    assert added.id not in pte.visible_node_ids(state)
    _assert_matches_oracle(state)

    added_again = pte.add_node(state, kind=pte.NODE_AGENT, layer_id=1)
    pte.add_directed_edge(state, "generator-1", added_again.id)
    assert any(edge.target == added_again.id for edge in pte.visible_edges(state))
    _assert_matches_oracle(state)

    pte.remove_directed_edge(state, "generator-1", added_again.id)
    assert all(edge.target != added_again.id for edge in pte.visible_edges(state))
    _assert_matches_oracle(state)

    pte.swap_layer_contents(state, 1, 2)
    _assert_matches_oracle(state)


def test_forced_normalization_refreshes_same_revision_raw_edits() -> None:
    state = _visibility_state()
    state.collapsed_by_layer[1] = {"cluster-1"}
    pte.normalize_topology_editor_state(state)
    pte.visible_nodes(state)
    revision = state.render_revision

    layer = pte.get_layer(state, 1)
    layer.cluster_membership["cluster-1"] = {"agent-hidden"}
    pte.get_node(state, "agent-3").hidden = True
    within_edge = next(
        edge
        for edge in layer.edges
        if pte.edge_kind(edge) == pte.EDGE_WITHIN_LAYER
    )
    within_edge.target = "agent-2"
    pte.normalize_topology_editor_state(state)

    assert state.render_revision == revision
    _assert_matches_oracle(state)
    assert "agent-hidden" not in pte.visible_node_ids(state)
    assert "agent-3" not in pte.visible_node_ids(state)


def test_hidden_selection_remains_a_valid_editing_target() -> None:
    state = _visibility_state()
    state.selected_element_id = "agent-1"
    pte.visible_nodes(state)
    state.collapsed_by_layer[1] = {"cluster-1"}
    pte.normalize_topology_editor_state(state)
    assert state.selected_element_id == "agent-1"
    assert "agent-1" not in _legacy_visibility_oracle(state)[1]


def test_deepcopy_hydration_and_equal_revisions_do_not_share_snapshots() -> None:
    state = _visibility_state()
    first = pte._topology_visibility_snapshot(state)
    copied = deepcopy(state)
    copied_snapshot = pte._topology_visibility_snapshot(copied)
    hydrated = pte.hydrate_topology_editor_state(asdict(state))
    assert hydrated is not None
    hydrated_snapshot = pte._topology_visibility_snapshot(hydrated)
    second_state = _visibility_state()
    second_snapshot = pte._topology_visibility_snapshot(second_state)

    assert copied.render_revision == state.render_revision
    assert hydrated.render_revision == state.render_revision
    assert second_state.render_revision == state.render_revision
    assert copied_snapshot is not first
    assert hydrated_snapshot is not first
    assert second_snapshot is not first
    assert "_visibility" not in state.__dict__


def test_removed_id_reuse_after_normalization_is_not_stale() -> None:
    state = _visibility_state()
    pte.normalize_topology_editor_state(state)
    pte.visible_nodes(state)
    pte.remove_node_cascade(state, "agent-1")
    replacement = _node("agent-1", pte.NODE_AGENT, 1)
    pte.get_layer(state, 1).nodes.append(replacement)
    pte.normalize_topology_editor_state(state)
    assert pte._topology_visibility_snapshot(state).node_lookup["agent-1"] is replacement
    _assert_matches_oracle(state)


def test_snapshot_cache_entry_is_released_with_state() -> None:
    state = _visibility_state()
    identity = id(state)
    state_ref = weakref.ref(state)
    pte.visible_nodes(state)
    assert identity in pte._VISIBILITY_SNAPSHOT_CACHE
    del state
    gc.collect()
    assert state_ref() is None
    assert identity not in pte._VISIBILITY_SNAPSHOT_CACHE
